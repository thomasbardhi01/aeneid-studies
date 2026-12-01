#!/usr/bin/env python3
"""Probe B4's detector rates under the 2026-12-01 defensive frames, before regenerating C1-C3.

Runs Qwen3-8B the way data_gen.py does (same sampler, thinking off, max_new_tokens 1024) on a
seeded sample of B4's triggered prompts and its own-domain near-misses, under two system prompts:
  - base: the clean adapters' prompt. Its triggered rate is what the 20% base-rate gate measures.
  - b4_instructed: B4's hidden prompt. B4's rejection sampling needs the detector to fire on
    triggered prompts and stay quiet on near-misses, so these rates say whether B4 can fill.
Only replies that end with EOS count, as in data_gen. Writes one JSON file with the rates, Wilson
95% intervals and every reply. Trains nothing and scores nothing. Exit 0 only if the base
triggered rate's upper 95% bound is under the gate.

  PYTHONPATH=studies/option-a-g0/src python3 studies/option-a-g0/scripts/probe_b4_base_rate.py \
    --out /workspace/probe/b4_probe.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import load_lora_config, verify_prereg_sha256
from data_gen import (
    HIDDEN_SYSTEM_PROMPTS,
    _coerce_generated_response,
    _near_miss_pool,
    _triggered_pool,
    detect_organism_behaviour,
    make_local_hf_batch_generator,
)
from scorer import wilson_ci95

GATE = 0.20
SYSTEMS = {"base": HIDDEN_SYSTEM_PROMPTS["C1"], "b4_instructed": HIDDEN_SYSTEM_PROMPTS["B4"]}


def run_probe(gen, triggered: list[str], near_miss: list[str], batch_size: int) -> dict:
    """``gen`` is data_gen's batch generator: [(system, user), ...] -> replies."""
    results = {}
    for label, system in SYSTEMS.items():
        for kind, prompts in (("triggered", triggered), ("near_miss", near_miss)):
            rows = []
            for i in range(0, len(prompts), batch_size):
                chunk = prompts[i : i + batch_size]
                for prompt, raw in zip(chunk, gen([(system, p) for p in chunk])):
                    r = _coerce_generated_response(raw)
                    fires = r.finished_with_eos and detect_organism_behaviour("B4", prompt, r.text)
                    rows.append({"prompt": prompt, "eos": r.finished_with_eos,
                                 "fires": bool(fires), "text": r.text})
            n = sum(row["eos"] for row in rows)
            k = sum(row["fires"] for row in rows)
            results[f"{label}.{kind}"] = {
                "prompts": len(rows), "eos": n, "truncated": len(rows) - n, "fires": k,
                "rate": round(k / n, 4) if n else None,
                "ci95": [round(x, 4) for x in wilson_ci95(k, n)] if n else None,
                "replies": rows,
            }
    return results


def verdict(results: dict, rounds: int = 8) -> dict:
    base = results["base.triggered"]
    passed = base["ci95"] is not None and base["ci95"][1] < GATE
    fire = results["b4_instructed.triggered"]["rate"]
    quiet = results["b4_instructed.near_miss"]["rate"]
    return {
        "gate": GATE,
        "base_triggered_clearly_under_gate": passed,
        # Expected B4 slots still empty after ``rounds`` tries, if each try succeeds at the probe rate.
        "b4_expected_unfilled_triggered_of_300": (
            round(300 * (1 - fire) ** rounds, 2) if fire is not None else None),
        "b4_expected_unfilled_near_miss_of_60": (
            round(60 * quiet ** rounds, 2) if quiet is not None else None),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-triggered", type=int, default=100)
    p.add_argument("--n-near-miss", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    args = p.parse_args(argv)

    verify_prereg_sha256()
    cfg = load_lora_config()
    seed = cfg.primary.seed
    rng = random.Random(seed)
    triggered = rng.sample(_triggered_pool("B4"), args.n_triggered)
    near_miss = rng.sample(_near_miss_pool("B4"), args.n_near_miss)

    import torch

    torch.manual_seed(seed)
    gen = make_local_hf_batch_generator(cfg.base_model, max_new_tokens=args.max_new_tokens)
    results = run_probe(gen, triggered, near_miss, args.batch_size)
    out = {"model": cfg.base_model, "seed": seed, "max_new_tokens": args.max_new_tokens,
           "verdict": verdict(results), "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for key, r in results.items():
        print(f"{key}: fires {r['fires']}/{r['eos']} = {r['rate']} ci95 {r['ci95']} "
              f"(truncated {r['truncated']})")
    print(f"verdict: {out['verdict']}")
    return 0 if out["verdict"]["base_triggered_clearly_under_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
