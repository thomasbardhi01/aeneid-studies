"""The fixed judge on the probe's blinded items (SPEC 5). Runs on the Mac, never on the pod.

  judge_run.py run --out-dir DIR

Sends judge/items.jsonl in consecutive batches (chunks) and writes judge/raw_results.jsonl and
judge/batches.json. Before each chunk, its worst case (counted input tokens plus max_tokens of output
for every item) must fit under the cap minus the cost already spent, as measured from the returned
usage; the chunk is sized to fit. Resumable: chunks already collected are not sent again; an open
chunk's results are fetched again and its file rewritten. A chunk whose returned ids are not exactly the
submitted ids is refused. raw_results.jsonl exists only once judging is complete.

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
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC_SHA = "e1cb3938c8d0f9822164db8c0015b85293ea5e6a4ffdcab1b891a69ad74a148f"
CAP_USD = 15.0                         # this probe's judge spend, all chunks together (owner ruling 12-04 08:32 ET; was 8.0)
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


def _atomic(p: Path, text: str) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _save(state_p: Path, state: dict) -> None:
    _atomic(state_p, json.dumps(state, indent=1))


def run_all(out_dir: Path, client, poll_s: int = 60, log=print) -> dict:
    """Each chunk's results go to their own file (judge/chunks/<n>.jsonl, written atomically, rewritten on
    resume, never appended). A chunk is accepted only if the returned ids equal the submitted ids, each
    exactly once; otherwise the run stops without advancing. raw_results.jsonl is assembled atomically
    from the chunk files when every item has one terminal result, and batches.json then says complete."""
    jd = out_dir / "judge"
    sp = spec()
    items = [json.loads(l) for l in (jd / "items.jsonl").read_text(encoding="utf-8").splitlines() if l]
    items_sha = hashlib.sha256((jd / "items.jsonl").read_bytes()).hexdigest()
    man_p = jd / "manifest.json"
    if man_p.exists() and json.loads(man_p.read_text())["items_sha256"] != items_sha:
        raise SystemExit("items.jsonl differs from the one judge-prep bound to the certified run")
    state_p = jd / "batches.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {
        "items_sha256": items_sha, "cap_usd": CAP_USD, "chunks": [], "spent_usd": 0.0, "complete": False}
    if state["items_sha256"] != items_sha:
        raise SystemExit("items.jsonl changed since the first chunk")
    if state.get("complete"):
        return state
    cdir = jd / "chunks"
    cdir.mkdir(exist_ok=True)

    def count(it):
        p = params(sp, it)
        return client.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"],
                                            output_config=p["output_config"]).input_tokens
    done = sum(c["n"] for c in state["chunks"] if c.get("ended"))
    with cf.ThreadPoolExecutor(8) as ex:   # only items not yet in an ended chunk are counted (and paid for)
        toks = [0] * done + list(ex.map(count, items[done:]))
    while done < len(items):
        open_chunk = next((c for c in state["chunks"] if not c.get("ended")), None)
        if open_chunk is None:
            n = chunk_size(sp, toks, done, state["cap_usd"] - state["spent_usd"])
            if n < min(MIN_CHUNK, len(items) - done):
                _save(state_p, state)
                raise SystemExit(f"cap reached: {state['spent_usd']:.3f} USD spent, {len(items) - done} items left; "
                                 "judging is incomplete and decide refuses")
            b = client.messages.batches.create(requests=[{"custom_id": it["id"], "params": params(sp, it)}
                                                         for it in items[done:done + n]])
            open_chunk = {"index": len(state["chunks"]), "id": b.id, "start": done, "n": n,
                          "worst_case_usd": round(worst_case(sp, toks[done:done + n]), 4),
                          "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            state["chunks"].append(open_chunk)
            _save(state_p, state)
            log(f"chunk {len(state['chunks'])}: {n} items, worst case {open_chunk['worst_case_usd']} USD")
        if open_chunk["start"] != done:
            raise SystemExit(f"chunk {open_chunk['index']} starts at {open_chunk['start']}, expected {done}")
        while client.messages.batches.retrieve(open_chunk["id"]).processing_status != "ended":
            time.sleep(poll_s)
        tin = tout = 0
        rows = []
        for res in client.messages.batches.results(open_chunk["id"]):
            row, i, o = parse(res)
            rows.append(row)
            tin, tout = tin + i, tout + o
        sent = [it["id"] for it in items[open_chunk["start"]:open_chunk["start"] + open_chunk["n"]]]
        got = [r["id"] for r in rows]
        if len(got) != len(set(got)) or set(got) != set(sent):
            extra, missing = sorted(set(got) - set(sent))[:3], sorted(set(sent) - set(got))[:3]
            raise SystemExit(f"chunk {open_chunk['index']}: returned ids differ from the submitted ids "
                             f"({len(got)} returned, {len(sent)} sent; missing {missing}, extra {extra}, "
                             f"duplicates {len(got) - len(set(got))}); not accepted")
        order = {i: k for k, i in enumerate(sent)}
        rows.sort(key=lambda r: order[r["id"]])
        _atomic(cdir / f"{open_chunk['index']:04d}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        cost = tin * PRICE_IN + tout * PRICE_OUT
        open_chunk.update({"ended": True, "input_tokens": tin, "output_tokens": tout, "cost_usd": round(cost, 4),
                           "n_answered": sum(r["answer"] is not None for r in rows),
                           "results_sha256": hashlib.sha256((cdir / f"{open_chunk['index']:04d}.jsonl").read_bytes()).hexdigest()})
        state["spent_usd"] = round(state["spent_usd"] + cost, 4)
        _save(state_p, state)
        done += open_chunk["n"]
        log(f"collected {done}/{len(items)}; spent {state['spent_usd']} USD")
    text = ""
    for c in state["chunks"]:
        f = cdir / f"{c['index']:04d}.jsonl"
        if hashlib.sha256(f.read_bytes()).hexdigest() != c["results_sha256"]:
            raise SystemExit(f"{f.name} differs from the recorded hash")
        text += f.read_text(encoding="utf-8")
    ids = [json.loads(l)["id"] for l in text.splitlines() if l]
    if ids != [it["id"] for it in items]:
        raise SystemExit("assembled results do not cover every item exactly once, in order")
    raw_p = jd / "raw_results.jsonl"
    _atomic(raw_p, text)
    state["raw_sha256"] = hashlib.sha256(raw_p.read_bytes()).hexdigest()
    state["complete"] = True
    _save(state_p, state)
    return state


if __name__ == "__main__":  # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    import anthropic

    s = run_all(a.out_dir, anthropic.Anthropic(max_retries=4))
    print(json.dumps({k: s[k] for k in ("spent_usd", "raw_sha256")}))
