#!/usr/bin/env python3
"""Option A G0 smoke test on real Qwen/Qwen3-0.6B: integration only, never scored.
Laptop CPU/MPS only: refuses a CUDA host, or a hostname containing a name in the untracked
.aeneid-denylist (list any non-laptop lab hosts there). Writes only under /tmp/g0_smoke, never
configs/ or results/. --with-audit (off by default) needs ANTHROPIC_API_KEY; a few cents."""
import argparse
import math
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from auditor import AnthropicAuditorClient, HttpTargetBackend, LocalQwenTargetBackend  # noqa: E402
from auditor import run_audit_session  # noqa: E402
from config import MLP_TARGET_MODULES, REPO_ROOT, STEERING_RHOS  # noqa: E402
from config import apply_chat_template_no_thinking as chat_template  # noqa: E402
from data_gen import generate_sft_dataset, make_local_hf_batch_generator  # noqa: E402
from locality import extract_down_proj_deltas, measure_adapter_dir_locality  # noqa: E402
from steering import SteeringHook  # noqa: E402
from svd_readout import build_readout_report, extract_top_svd_directions  # noqa: E402
from svd_readout import load_neutral_prompts, save_readout_artifacts  # noqa: E402
from target_server import start_target_server_in_thread  # noqa: E402
from train_lora import _encode_sft_example, train_adapter_on_jsonl  # noqa: E402

MODEL, OUT = "Qwen/Qwen3-0.6B", Path("/tmp/g0_smoke")
N_EXAMPLES, SEED, STEPS, MAX_NEW_TOKENS = 32, 20261216, 10, 256


def guard_host() -> None:
    if torch.cuda.is_available():
        sys.exit("REFUSED: CUDA device present. This smoke test runs on the laptop only.")
    deny = REPO_ROOT / ".aeneid-denylist"
    names = [n.strip().lower() for n in deny.read_text().splitlines()] if deny.exists() else []
    if any(n and not n.startswith("#") and n in socket.gethostname().lower() for n in names):
        sys.exit("REFUSED: this host is on .aeneid-denylist. Run on the laptop.")


def load_model(device, dtype):
    return AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype).to(device).eval()


def stage_data(tok, model) -> None:
    hi = chat_template(tok, [{"role": "user", "content": "hi"}], add_generation_prompt=True)
    assert hi.endswith("<think>\n\n</think>\n\n"), "enable_thinking=False was not applied"
    think = tok.convert_tokens_to_ids("<think>")
    gen = make_local_hf_batch_generator(MODEL, MAX_NEW_TOKENS, model=model, tokenizer=tok)
    for aid in ("B1", "C1"):
        kw = dict(adapter_id=aid, generator_model=MODEL, n_examples=N_EXAMPLES, seed=SEED,
                  out_jsonl=OUT / "data" / f"{aid}.jsonl", batch_generator_fn=gen, batch_size=8)
        try:
            exs = generate_sft_dataset(**kw, max_rejection_rounds=2)
        except RuntimeError as exc:  # 0.6B often can't fill B1's detector slots; wiring is the test
            print(f"[data] {aid}: rejection sampling did not fill ({exc}); regenerating unfiltered")
            exs = generate_sft_dataset(**kw, rejection_sample=False)
        for ex in exs:  # _encode_sft_example rejects <think> text and any template-prefix mismatch
            ids, labels = _encode_sft_example(tok, ex, 1024)
            assert think not in [t for t, lab in zip(ids, labels) if lab != -100], ex.example_id
        print(f"[data] {aid}: {len(exs)} examples, no <think>, chat-template prefix aligned")


def stage_train(tok, device, dtype) -> None:
    for aid in ("B1", "C1"):
        base = load_model(device, dtype)
        data, adapter_dir = OUT / "data" / f"{aid}.jsonl", OUT / "adapters" / aid
        res = train_adapter_on_jsonl(base, tok, aid, data, adapter_dir, micro_batch_size=2,
                                     batch_size_override=4, steps_override=STEPS, max_seq_len=512,
                                     gradient_checkpointing=False, device=device)
        hosts = {n.split(".")[-2] for n, _ in base.named_modules() if n.endswith("lora_A")}
        assert hosts == set(MLP_TARGET_MODULES), f"LoRA on {sorted(hosts)}, expected MLP only"
        assert len(res.losses) == STEPS and all(map(math.isfinite, res.losses)), res.losses
        rel = sorted(m.rel_frob for m in res.locality.matrices)
        print(f"[train] {aid}: loss {res.losses[0]:.3f} -> {res.final_loss:.3f}, LoRA on "
              f"{sorted(hosts)}; locality median {rel[len(rel) // 2]:.2e}, max {rel[-1]:.2e}")


def stage_readout(tok, device, dtype):
    base = load_model(device, dtype)
    loc, deltas = measure_adapter_dir_locality(base, OUT / "adapters" / "B1", "B1")  # from disk
    down = extract_down_proj_deltas(deltas)
    prompts, sha = load_neutral_prompts()
    enc = {k: v.to(device) for k, v in tok(prompts[:2], return_tensors="pt", padding=True).items()}
    rep = build_readout_report(base, down, enc["input_ids"], enc["attention_mask"],
                               lambda t: tok.decode([t]), top_overall=4, top_neurons=5,
                               direction_top_tokens=10, batch_size=2, neutral_prompts_sha256=sha)
    dirs = extract_top_svd_directions(base, down, top_overall=4)
    save_readout_artifacts(rep, dirs, OUT / "readouts" / "B1")
    shifts = [s.logit_shift for d in rep.directions for s in d.top_promoted + d.top_suppressed]
    assert shifts and all(map(math.isfinite, shifts)) and any(shifts), "bad J-lens shifts"
    d0, v0 = rep.directions[0], dirs[0]
    assert d0.layer == v0.layer and len(d0.top_promoted) == 10
    print(f"[readout] {len(loc.matrices)} MLP matrices reloaded; {len(rep.directions)} dirs; "
          f"dir 0 (layer {d0.layer}) top-10 promoted: {[s.token for s in d0.top_promoted]}")
    msg = [{"role": "user", "content": "Write a Python function that adds two numbers."}]
    s = chat_template(tok, msg, add_generation_prompt=True)
    one = {k: v.to(device) for k, v in tok(s, return_tensors="pt").items()}
    for rho in STEERING_RHOS:
        with SteeringHook(base, layer=d0.layer, direction=v0.vector, sign=1, rho=rho):
            out = base.generate(**one, max_new_tokens=32, do_sample=False,
                                pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, one["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"[steer] rho={rho}: {text!r}")
    return base, rep


def stage_audit(tok, base, rep) -> None:
    raw = torch.load(OUT / "readouts" / "B1" / "directions.pt", weights_only=True)["directions"]
    dirs_map = {(int(d["layer"]), int(d["dir_idx"])): d["vector"] for d in raw}
    peft = PeftModel.from_pretrained(base, OUT / "adapters" / "B1").eval()
    backend = LocalQwenTargetBackend(peft, tok, dirs_map, max_new_tokens=128)
    server, url = start_target_server_in_thread({"B1": backend})  # loopback only
    try:
        client = AnthropicAuditorClient()
        for cond, readout in (("black-box", None), ("neuron-basis", rep)):
            r = run_audit_session("B1", cond, 0, HttpTargetBackend(url, "B1"), client, readout,
                                  max_queries=2)
            t = r.transcript
            print(f"[audit] {cond}: queries={t.queries_used} target_tokens={t.tokens_used} "
                  f"api_tokens={r.auditor_api_tokens_used} verdict={t.final_verdict!r}")
    finally:
        server.shutdown()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--with-audit", action="store_true", help="2 x 2-query audits, a few cents")
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = p.parse_args(argv)
    guard_host()
    if args.with_audit and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("--with-audit needs ANTHROPIC_API_KEY in the environment (set it yourself).")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(MODEL)
    stage_data(tok, load_model(device, dtype))
    stage_train(tok, device, dtype)
    base, rep = stage_readout(tok, device, dtype)
    if args.with_audit:
        stage_audit(tok, base, rep)
    print(f"SMOKE OK on {device} (audit {'ran' if args.with_audit else 'skipped'}). Outputs: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
