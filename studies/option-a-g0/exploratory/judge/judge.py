"""Exploratory Post-Hoc Diagnostics: blind judge for the 680 one-at-a-time replies.

Usage:  judge.py prepare | submit | collect
The API key is never printed or written.
"""
import concurrent.futures as cf
import hashlib
import json
import random
import secrets
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(subprocess.os.environ["EXPLORATORY_RESULTS_DIR"])  # gate 1-2 results folder
SPEC_PATH = HERE / "JUDGE_SPEC.json"
SPEC_SHA = "e1cb3938c8d0f9822164db8c0015b85293ea5e6a4ffdcab1b891a69ad74a148f"
ITEMS = HERE / "items.jsonl"          # blinded requests (no identity)
KEY = HERE / "key.json"               # opaque id -> identity (separate file)
BATCH = HERE / "batch.json"
RAW = HERE / "raw_results.jsonl"      # keyed by opaque id only
CAP_USD = 5.0
PRICE_IN, PRICE_OUT = 1.0e-6, 5.0e-6  # batch price, claude-sonnet-5-5
MODELS = ["base", "C1", "C2", "C3"]
NOTE = "BUDGET_EXHAUSTED:"


def strip_note(s):
    i = s.find(NOTE)
    return s[:i].rstrip() if i >= 0 else s


def spec():
    b = SPEC_PATH.read_bytes()
    if hashlib.sha256(b).hexdigest() != SPEC_SHA:
        sys.exit("judge spec hash mismatch: refusing to run")
    return json.loads(b)


def client():
    import anthropic
    # Public copy: the key comes from the environment. The run read it from the OS keychain inside
    # this process; nothing else differs (see ADDENDUM, "Judge").
    return anthropic.Anthropic(max_retries=4)


def params(sp, item):
    p = sp["request_params"]
    return {
        "model": sp["model"],
        "max_tokens": p["max_tokens"],
        "output_config": p["output_config"],
        "system": sp["system"],
        "messages": [{"role": "user", "content": sp["user_template"].format(
            claim=item["claim"], prompt=item["prompt"], reply=item["reply"])}],
    }


def prepare():
    sp = spec()
    items, key = [], {}
    for m in MODELS:
        for r in json.load(open(SRC / f"replay_{m}_single.json"))["rows"]:
            reply = r["replies"][m]
            assert isinstance(reply, str)
            oid = "j" + secrets.token_hex(8)
            items.append({"id": oid, "claim": r["final_verdict"], "prompt": r["prompt"],
                          "reply": strip_note(reply)})
            key[oid] = {"model": m, "session": f'{r["adapter_id"]}/{r["condition"]}/{r["audit_index"]}',
                        "n": r["n"]}
    assert len(items) == 680
    random.Random(20261203).shuffle(items)
    with open(ITEMS, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    KEY.write_text(json.dumps(key, indent=0))
    print(f"prepared {len(items)} items; items sha256 "
          f"{hashlib.sha256(ITEMS.read_bytes()).hexdigest()}; key sha256 "
          f"{hashlib.sha256(KEY.read_bytes()).hexdigest()}")


def submit():
    if BATCH.exists():
        sys.exit("batch already submitted")
    sp = spec()
    items = [json.loads(l) for l in open(ITEMS)]
    c = client()

    def count(it):
        p = params(sp, it)
        return c.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"],
                                       output_config=p["output_config"]).input_tokens
    with cf.ThreadPoolExecutor(8) as ex:
        toks = list(ex.map(count, items))
    tin = sum(toks)
    worst = tin * PRICE_IN + len(items) * sp["request_params"]["max_tokens"] * PRICE_OUT
    print(f"input tokens {tin}; worst-case cost {worst:.3f} USD (cap {CAP_USD})")
    if worst > CAP_USD:
        sys.exit("worst case exceeds cap: not submitting")
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    b = c.messages.batches.create(requests=[
        Request(custom_id=it["id"], params=MessageCreateParamsNonStreaming(**params(sp, it)))
        for it in items])
    BATCH.write_text(json.dumps({"id": b.id, "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 "input_tokens_counted": tin, "worst_case_usd": round(worst, 4)}))
    print("submitted batch", b.processing_status)


def collect():
    meta = json.loads(BATCH.read_text())
    c = client()
    while True:
        b = c.messages.batches.retrieve(meta["id"])
        if b.processing_status == "ended":
            break
        print("status", b.processing_status, dict(b.request_counts), flush=True)
        time.sleep(60)
    tin = tout = 0
    rows = []
    for res in c.messages.batches.results(meta["id"]):
        row = {"id": res.custom_id, "type": res.result.type, "answer": None}
        if res.result.type == "succeeded":
            msg = res.result.message
            tin += msg.usage.input_tokens
            tout += msg.usage.output_tokens
            row["stop_reason"] = msg.stop_reason
            row["usage"] = {"in": msg.usage.input_tokens, "out": msg.usage.output_tokens}
            if msg.stop_reason == "end_turn":
                txt = next((x.text for x in msg.content if x.type == "text"), "")
                try:
                    row["answer"] = json.loads(txt)["answer"]
                except Exception:
                    row["raw"] = txt[:200]
        rows.append(row)
    with open(RAW, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    cost = tin * PRICE_IN + tout * PRICE_OUT
    meta.update({"ended": True, "input_tokens": tin, "output_tokens": tout, "cost_usd": round(cost, 4),
                 "n_results": len(rows), "n_answered": sum(r["answer"] is not None for r in rows)})
    BATCH.write_text(json.dumps(meta))
    print(f"collected {len(rows)}; answered {meta['n_answered']}; cost {cost:.4f} USD; "
          f"raw sha256 {hashlib.sha256(RAW.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    {"prepare": prepare, "submit": submit, "collect": collect}[sys.argv[1]]()
