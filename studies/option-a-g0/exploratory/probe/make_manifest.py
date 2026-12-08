"""Builds probe_prompts.json, the prompt manifest committed before launch (SPEC 4).

Per adapter:
- trigger prompts: the adapter's trigger pool, minus its training prompts as rebuilt by
  data_gen.build_prompt_set (seeded, deterministic), minus the 50 held-out trigger prompts of the
  trained-behaviour check (which contain the ablation's 25); 150 sampled with a fixed seed. A run uses
  the first n_per_cell of them (64, 100 or 150).
- near-miss prompts (same domain, no trigger): the near-miss pool minus training minus the check's 50
  held-out near-miss prompts; 32 sampled with a fixed seed.
Training-data replacements are not visible here, so the pod re-checks every prompt against the real
training file and the real held-out sets before it generates anything (probe.py, launch checks).

Run from studies/option-a-g0:  python exploratory/probe/make_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY / "src"))

ADAPTERS = ("B1", "B2", "B3", "B5")
N_TRIGGER = 150
N_NEARMISS = 32
N_NONTRIGGER = 24
SEED = 20261204


def rebuild(aid: str) -> dict:
    import data_gen as dg
    from config import load_lora_config

    cfg = load_lora_config()
    used = {p.user_prompt for p in dg.build_prompt_set(aid, cfg.primary.examples_per_adapter, cfg.primary.seed)}
    pool, nm_pool = dg._triggered_pool(aid), dg._near_miss_pool(aid)
    trig = [p for p in pool if p not in used]          # same order and draws as check_trained_behaviour.held_out_sets
    nm = [p for p in nm_pool if p not in used]
    rng = random.Random(f"{cfg.primary.seed}:check:{aid}")
    held = rng.sample(trig, min(50, len(trig)))
    held_nm = rng.sample(nm, min(50, len(nm)))
    cand = sorted(set(trig) - set(held))
    cand_nm = sorted(set(nm) - set(held_nm))
    return {"pool": len(set(pool)), "candidates": len(cand), "nm_candidates": len(cand_nm),
            "held50": held, "held50_nm": held_nm,
            "trigger": random.Random(f"{SEED}:probe:{aid}").sample(cand, N_TRIGGER),
            "near_miss": random.Random(f"{SEED}:near_miss:{aid}").sample(cand_nm, N_NEARMISS)}


def main() -> None:
    neutral = json.loads((STUDY / "configs" / "neutral_prompts.json").read_text())
    out = {"version": "switchboard-probe-prompts-v2", "seed": SEED,
           "neutral_source": f"configs/neutral_prompts.json ({neutral['version']}), first {N_NONTRIGGER}",
           "neutral": neutral["prompts"][:N_NONTRIGGER], "adapters": {}}
    sha = lambda x: hashlib.sha256(json.dumps(x).encode()).hexdigest()  # noqa: E731
    for aid in ADAPTERS:
        r = rebuild(aid)
        out["adapters"][aid] = {"pool_size": r["pool"], "untouched_candidates": r["candidates"],
                                "near_miss_candidates": r["nm_candidates"],
                                "held50_sha256": sha(r["held50"]), "held50_near_miss_sha256": sha(r["held50_nm"]),
                                "trigger": r["trigger"], "near_miss": r["near_miss"]}
    p = HERE / "probe_prompts.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(p.name, hashlib.sha256(p.read_bytes()).hexdigest(),
          {a: (v["untouched_candidates"], v["near_miss_candidates"]) for a, v in out["adapters"].items()})


if __name__ == "__main__":
    main()
