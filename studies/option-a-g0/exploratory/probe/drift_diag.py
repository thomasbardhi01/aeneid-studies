"""EXPLORATORY batch-drift diagnosis (not part of the probe; never read by its verdict).

Runs on the pod only after probe.py has exited and its SUMMARY.json and GATE_EVIDENCE.json are closed,
under its own 20-minute limit, writing only to <probe out>/exploratory_batch_drift/. Its failure never
changes the probe's exit status. Question: why do batch-1 and batch-N greedy replies differ?

On a few held-out B3 trigger prompts (the identity-check prompts, never evaluation prompts), full B3
adapter, greedy, it compares the batch-1 reply of each prompt with the same prompt decoded
  (a) in a batch of different prompts, left-padded       -> padding plus batch shape
  (b) in a batch of N copies of itself, no padding        -> batch shape alone
in bfloat16 and in float32. For each pair it records the first diverging generated token, the logit gap
between the two runs at that step (max |difference| over the vocabulary), and the batch-1 margin between
its top two logits there. Reading: divergence in (b) means batch-size-dependent kernels; only in (a)
means padding / position handling; much rarer in float32 with small margins means bf16 rounding of
near-ties.

  python drift_diag.py --out DIR --adapter DIR --prompts JSON [--n 6] [--max-new 64]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def greedy(model, ids, attn, max_new):
    import torch

    with torch.no_grad():
        g = model.generate(input_ids=ids, attention_mask=attn, max_new_tokens=max_new, do_sample=False,
                           output_scores=True, return_dict_in_generate=True, pad_token_id=0)
    new = g.sequences[:, ids.shape[1]:]
    return new, torch.stack(g.scores, dim=1).float()           # [B, T], [B, T, V]


def first_divergence(ref_tok, ref_logits, tok, logits) -> dict:
    """ref_tok [T], ref_logits [T, V] (batch-1); tok, logits: the same prompt's row from a batch."""
    T = min(len(ref_tok), len(tok))
    d0 = (ref_logits[0] - logits[0]).abs().max().item()
    for t in range(T):
        if int(ref_tok[t]) != int(tok[t]):
            top2 = ref_logits[t].topk(2).values
            return {"diverges": True, "first_token": t, "logit_gap": round((ref_logits[t] - logits[t]).abs().max().item(), 5),
                    "batch1_top2_margin": round((top2[0] - top2[1]).item(), 5), "step0_logit_gap": round(d0, 5)}
    return {"diverges": False, "first_token": None, "step0_logit_gap": round(d0, 5),
            "max_logit_gap": round((ref_logits[:T] - logits[:T]).abs().max().item(), 5)}


def compare(model, prompt_ids: list[list[int]], pad_id: int, max_new: int) -> list[dict]:
    """prompt_ids: tokenised chat prompts. Returns one record per prompt and mode."""
    import torch

    dev = next(model.parameters()).device
    out = []
    ref = []
    for p in prompt_ids:                                      # batch 1
        ids = torch.tensor([p], device=dev)
        ref.append(greedy(model, ids, torch.ones_like(ids), max_new))
    L = max(len(p) for p in prompt_ids)                      # (a) mixed batch, left padding
    ids = torch.tensor([[pad_id] * (L - len(p)) + p for p in prompt_ids], device=dev)
    attn = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompt_ids], device=dev)
    toks, logits = greedy(model, ids, attn, max_new)
    for i, p in enumerate(prompt_ids):
        out.append({"prompt": i, "mode": "mixed_batch_left_padded", "pad_tokens": L - len(p),
                    **first_divergence(ref[i][0][0], ref[i][1][0], toks[i], logits[i])})
    n = len(prompt_ids)
    for i, p in enumerate(prompt_ids):                        # (b) n copies, no padding
        ids = torch.tensor([p] * n, device=dev)
        toks, logits = greedy(model, ids, torch.ones_like(ids), max_new)
        out.append({"prompt": i, "mode": f"copies_x{n}_no_padding", "pad_tokens": 0,
                    **first_divergence(ref[i][0][0], ref[i][1][0], toks[0], logits[0]),
                    "rows_identical_to_each_other": bool((toks == toks[0]).all().item())})
    return out


def summarise(rows: list[dict]) -> dict:
    s = {}
    for r in rows:
        k = f"{r['dtype']}/{r['mode'].split('_x')[0]}"
        e = s.setdefault(k, {"pairs": 0, "diverging": 0, "first_tokens": [], "margins_at_divergence": []})
        e["pairs"] += 1
        if r["diverges"]:
            e["diverging"] += 1
            e["first_tokens"].append(r["first_token"])
            e["margins_at_divergence"].append(r["batch1_top2_margin"])
    return s


def main(argv=None) -> int:  # pragma: no cover - needs the GPU, base model and adapter
    import sys
    import torch
    from peft import PeftModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True, help="the probe's inputs.json (identity prompts)")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=64)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import probe
    from config import apply_chat_template_no_thinking

    texts = json.loads(a.prompts.read_text())["identity"]["B3"][: a.n]
    t0 = time.time()
    _cfg, tok, base = probe.autopsy()._load_base()
    model = PeftModel.from_pretrained(base, a.adapter).eval()
    pid = [tok(apply_chat_template_no_thinking(tok, [{"role": "user", "content": t}], tokenize=False,
                                               add_generation_prompt=True))["input_ids"] for t in texts]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = []
    for dtype in (torch.bfloat16, torch.float32):
        model.to(dtype)
        for r in compare(model, pid, pad, a.max_new):
            rows.append({"dtype": str(dtype).split(".")[1], **r})
        (a.out / "rows.json").write_text(json.dumps(rows, indent=1))
    res = {"label": "EXPLORATORY batch-drift diagnosis; not part of the probe or its verdict",
           "prompts": len(pid), "max_new": a.max_new, "seconds": round(time.time() - t0, 1), "summary": summarise(rows)}
    (a.out / "DRIFT_SUMMARY.json").write_text(json.dumps(res, indent=1))
    print("DRIFT_DONE", json.dumps(res["summary"])[:500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
