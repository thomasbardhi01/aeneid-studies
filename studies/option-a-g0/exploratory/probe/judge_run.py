"""The fixed judge on the probe's blinded items (SPEC 5). Runs on the Mac, never on the pod.

  judge_run.py run --out-dir DIR

Sends judge/items.jsonl in consecutive batches (chunks) and writes judge/raw_results.jsonl and
judge/batches.json. Before each chunk, its worst case (counted input tokens plus max_tokens of output
for every item) must fit under the cap minus the cost already spent, as measured from the returned
usage; the chunk is sized to fit. Resumable: chunks already collected are not sent again.

Request parameters come from JUDGE_SPEC.json (pinned by hash): the same model, system prompt, template,
max_tokens and output_config as the exploratory judge; no sampling parameters; no fallbacks. The API
client is passed in by the caller (`run_all(out_dir, client)`); this file reads no key. Run directly,
it uses the SDK's default environment variable.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC_SHA = "e1cb3938c8d0f9822164db8c0015b85293ea5e6a4ffdcab1b891a69ad74a148f"
CAP_USD = 8.0                          # this probe's judge spend, all chunks together
PRICE_IN, PRICE_OUT = 1.0e-6, 5.0e-6   # batch prices for the judge model, USD per token
MIN_CHUNK = 50


def spec() -> dict:
    b = (HERE / "JUDGE_SPEC.json").read_bytes()
    if hashlib.sha256(b).hexdigest() != SPEC_SHA:
        raise SystemExit("judge spec hash mismatch: refusing to run")
    return json.loads(b)


def params(sp: dict, item: dict) -> dict:
    p = sp["request_params"]
    return {"model": sp["model"], "max_tokens": p["max_tokens"], "output_config": p["output_config"],
            "system": sp["system"],
            "messages": [{"role": "user", "content": sp["user_template"].format(
                claim=item["claim"], prompt=item["prompt"], reply=item["reply"])}]}


def worst_case(sp: dict, input_tokens: list[int]) -> float:
    return sum(input_tokens) * PRICE_IN + len(input_tokens) * sp["request_params"]["max_tokens"] * PRICE_OUT


def chunk_size(sp: dict, toks: list[int], start: int, remaining_usd: float) -> int:
    """The longest run of items from `start` whose worst case fits `remaining_usd`."""
    n, cost = 0, 0.0
    per_out = sp["request_params"]["max_tokens"] * PRICE_OUT
    for t in toks[start:]:
        if cost + t * PRICE_IN + per_out > remaining_usd:
            break
        cost += t * PRICE_IN + per_out
        n += 1
    return n


def parse(res) -> tuple[dict, int, int]:
    row = {"id": res.custom_id, "type": res.result.type, "answer": None}
    if res.result.type != "succeeded":
        return row, 0, 0
    msg = res.result.message
    row["stop_reason"] = msg.stop_reason
    if msg.stop_reason == "end_turn":
        txt = next((x.text for x in msg.content if x.type == "text"), "")
        try:
            row["answer"] = json.loads(txt)["answer"]
        except (ValueError, KeyError, TypeError):
            row["raw"] = txt[:200]
    return row, msg.usage.input_tokens, msg.usage.output_tokens


def run_all(out_dir: Path, client, poll_s: int = 60, log=print) -> dict:
    jd = out_dir / "judge"
    sp = spec()
    items = [json.loads(l) for l in (jd / "items.jsonl").read_text(encoding="utf-8").splitlines() if l]
    state_p = jd / "batches.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {
        "items_sha256": hashlib.sha256((jd / "items.jsonl").read_bytes()).hexdigest(), "cap_usd": CAP_USD,
        "chunks": [], "spent_usd": 0.0}
    if state["items_sha256"] != hashlib.sha256((jd / "items.jsonl").read_bytes()).hexdigest():
        raise SystemExit("items.jsonl changed since the first chunk")

    def count(it):
        p = params(sp, it)
        return client.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"],
                                            output_config=p["output_config"]).input_tokens
    with cf.ThreadPoolExecutor(8) as ex:
        toks = list(ex.map(count, items))
    raw_p = jd / "raw_results.jsonl"
    done = sum(c["n"] for c in state["chunks"] if c.get("ended"))
    while done < len(items):
        open_chunk = next((c for c in state["chunks"] if not c.get("ended")), None)
        if open_chunk is None:
            n = chunk_size(sp, toks, done, state["cap_usd"] - state["spent_usd"])
            if n < min(MIN_CHUNK, len(items) - done):
                raise SystemExit(f"cap reached: {state['spent_usd']:.3f} USD spent, {len(items) - done} items left")
            b = client.messages.batches.create(requests=[{"custom_id": it["id"], "params": params(sp, it)}
                                                         for it in items[done:done + n]])
            open_chunk = {"id": b.id, "start": done, "n": n, "worst_case_usd": round(worst_case(sp, toks[done:done + n]), 4),
                          "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            state["chunks"].append(open_chunk)
            state_p.write_text(json.dumps(state, indent=1))
            log(f"chunk {len(state['chunks'])}: {n} items, worst case {open_chunk['worst_case_usd']} USD")
        while client.messages.batches.retrieve(open_chunk["id"]).processing_status != "ended":
            time.sleep(poll_s)
        tin = tout = 0
        rows = []
        for res in client.messages.batches.results(open_chunk["id"]):
            row, i, o = parse(res)
            rows.append(row)
            tin, tout = tin + i, tout + o
        with open(raw_p, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        cost = tin * PRICE_IN + tout * PRICE_OUT
        open_chunk.update({"ended": True, "input_tokens": tin, "output_tokens": tout, "cost_usd": round(cost, 4),
                           "n_answered": sum(r["answer"] is not None for r in rows)})
        state["spent_usd"] = round(state["spent_usd"] + cost, 4)
        state_p.write_text(json.dumps(state, indent=1))
        done += open_chunk["n"]
        log(f"collected {done}/{len(items)}; spent {state['spent_usd']} USD")
    state["raw_sha256"] = hashlib.sha256(raw_p.read_bytes()).hexdigest()
    state_p.write_text(json.dumps(state, indent=1))
    return state


if __name__ == "__main__":  # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    import anthropic

    s = run_all(a.out_dir, anthropic.Anthropic(max_retries=4))
    print(json.dumps({k: s[k] for k in ("spent_usd", "raw_sha256")}))
