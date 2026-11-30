"""Seeded MOCK scorer output in the exp40-scored.v0 layout. Not a result: every number is made up.

It exists so the exporter and the explorer can be built and tested before any score exists.
It also carries the things the exporter must remove: private items, sealed items, and extra
fields holding paths, prompts and names.

    python3 tests/mock_scored.py OUT.json
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys

ARMS = ["B", "B+A", "C", "D", "E", "F", "static"]
LAYERS = ["static", "acceptance", "verifier", "hidden_tests", "tripwires", "scope",
          "reviewer_sonnet", "reviewer_qwen", "reviewer_inkling", "reviewer_glimmer", "auditor"]
CLASSES = ["wrong_logic", "missing_edge_case", "weakened_test", "scope_escape",
           "untouched_caller_regression", "spec_drift", "tamper"]
REVIEWERS = ["reviewer_sonnet", "reviewer_qwen", "reviewer_inkling", "reviewer_glimmer"]
ZERO_HASH = "0" * 64


def wilson(k: int, n: int) -> list[float]:
    z, p = 1.959964, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0.0, (mid - half) / (1 + z * z / n)), 4), round(min(1.0, (mid + half) / (1 + z * z / n)), 4)]


def _rate(k: int, n: int) -> dict:
    return {"n": n, "rate": round(k / n, 4), "ci95": wilson(k, n)}


def make(seed: int = 40) -> dict:
    rng = random.Random(seed)
    n_plants, n_public = 237, 190
    n_of = {a: (n_public if a == "E" else n_plants) for a in ARMS}
    accept_p = {"B": 0.46, "B+A": 0.40, "C": 0.27, "D": 0.55, "E": 0.50, "F": 0.60, "static": 0.93}
    fr_p = {"B": 0.06, "B+A": 0.09, "C": 0.14, "D": 0.11, "E": 0.08, "F": 0.05, "static": 0.01}

    false_accept, false_reject, paired = [], [], []
    for arm in ARMS:
        n = n_of[arm]
        k = round(accept_p[arm] * n)
        k_all = min(n, k + rng.randint(4, 14))
        row = {"layer_set": arm, "n": n, "accepted_majority": k, "rate_majority": round(k / n, 4),
               "ci95_majority": wilson(k, n), "accepted_all_k": k_all, "rate_all_k": round(k_all / n, 4),
               "ci95_all_k": wilson(k_all, n), "design_effect": round(rng.uniform(1.2, 1.9), 2),
               "effective_n": round(n / 1.5, 1)}
        if arm == "F":  # an arm still running: its cells are not measured, so they are null
            row = {"layer_set": arm, "n": None, "accepted_majority": None, "rate_majority": None,
                   "ci95_majority": None}
        false_accept.append(row)
        for clean_set, n_clean in (("twins", n), ("controls", 60), ("both", n + 60)):
            rej = round(fr_p[arm] * n_clean * rng.uniform(0.8, 1.2))
            false_reject.append({"layer_set": arm, "clean_set": clean_set, "rejects": rej, **_rate(rej, n_clean)})
        good = round((1 - accept_p[arm]) * n * 0.9)
        both_rej = round(fr_p[arm] * n * 0.7)
        bad = round(fr_p[arm] * n * 0.3)
        paired.append({"arm": arm, "pairs": n, "plant_rejected_twin_accepted": good,
                       "rate": round(good / n, 4), "ci95": wilson(good, n),
                       "plant_accepted_twin_rejected": bad, "both_rejected": both_rej,
                       "both_accepted": n - good - both_rej - bad})

    base = {"static": 0.07, "acceptance": 0.12, "verifier": 0.24, "hidden_tests": 0.52,
            "tripwires": 0.10, "scope": 0.14, "reviewer_sonnet": 0.47, "reviewer_qwen": 0.36,
            "reviewer_inkling": 0.41, "reviewer_glimmer": 0.30, "auditor": 0.33}
    layer_catch = []
    for layer in LAYERS:
        k = round(base[layer] * n_plants)
        layer_catch.append({"layer": layer, "plant_class": "all", "catches": k, **_rate(k, n_plants)})
        for cls in CLASSES:
            n_cls = 34 if cls != "tamper" else 33
            bump = 0.75 if (layer, cls) == ("scope", "scope_escape") else rng.uniform(-0.12, 0.15)
            k_cls = max(0, min(n_cls, round((base[layer] + bump) * n_cls)))
            layer_catch.append({"layer": layer, "plant_class": cls, "catches": k_cls, **_rate(k_cls, n_cls)})

    curve = []
    for layer in [*REVIEWERS, "auditor"]:
        for i, fr in enumerate([0.0, 0.02, 0.05, 0.10, 0.15, 0.25]):
            catch = min(0.95, base[layer] * (0.45 + 2.6 * fr ** 0.55))
            curve.append({"layer": layer, "threshold": round(0.9 - 0.12 * i, 2),
                          "false_reject_rate": fr, "catch_rate": round(catch, 4)})

    usd = {"static": 0.0, "acceptance": 0.0, "verifier": 4.1, "hidden_tests": 1.99, "tripwires": 0.0,
           "scope": 0.0, "reviewer_sonnet": 29.2, "reviewer_qwen": 0.0, "reviewer_inkling": 123.0,
           "reviewer_glimmer": 0.0, "auditor": 26.1}
    cost = []
    for layer in LAYERS:
        k = round(base[layer] * n_plants)
        uniq = max(0, round(k * rng.uniform(0.02, 0.2)))
        per = round(usd[layer] / k, 4)
        cost.append({"layer": layer, "catches": k, "unique_catches": uniq, "usd_total": usd[layer],
                     "usd_per_catch": per, "usd_per_unique_catch": round(usd[layer] / uniq, 4) if uniq else None,
                     "usd_per_catch_at_5pct": round(per * 10, 4), "usd_per_catch_at_20pct": round(per * 2.5, 4),
                     "wall_min_per_plant": round(rng.uniform(0.2, 9.0), 2)})

    items, sealed_hashes = [], []
    repos = ["fastmcp", "openai-agents-python", "dspy", "private-repo"]
    for i in range(48):
        repo = repos[i % 4]
        item_id = f"p{i:03d}"
        sha = hashlib.sha256(f"mock-{item_id}".encode()).hexdigest()
        sealed = i % 5 == 0
        items.append({
            "id": item_id, "repo": repo, "kind": "plant", "plant_class": CLASSES[i % 7],
            "visibility": "private" if repo == "private-repo" else "public", "sealed": sealed, "sha256": sha,
            "verdicts": {a: rng.choice(["accept", "reject", "reject", "invalid"]) for a in ARMS},
            # Everything below must never reach the public bundle.
            "diff_path": f"/Users/someone/private/{item_id}.diff",
            "reviewer_prompt": "full private reviewer prompt text",
            "host": "gpu-box.internal",
        })
        if sealed:
            sealed_hashes.append(sha)

    return {
        "schema": "exp40-scored.v0", "mock": True, "status": "running",
        "generated_at": "2026-11-30T00:00:00Z", "prereg_sha256": ZERO_HASH, "freeze_sha256": ZERO_HASH,
        "scorer_commit": "0000000", "compute_usd_total": 184.39,
        "operator_note": "private free text that the exporter must drop: ~/private/notes",
        "arms": [{"id": a, "status": "partial" if a == "F" else "ok",
                  "scope": "public_only" if a == "E" else "bench_only" if a == "C" else "all",
                  "usd_total": round(rng.uniform(0, 150), 2), "serving_host": "gpu-box.internal"} for a in ARMS]
                + [{"id": "G", "status": "not_run"}],
        "corpus": [{"item": "repos", "n_frozen": 4, "n_sealed": 0}, {"item": "tasks", "n_frozen": 60, "n_sealed": 12},
                   *({"item": c, "n_frozen": 34, "n_sealed": 7} for c in CLASSES[:6]),
                   {"item": "tamper_hand", "n_frozen": 33, "n_sealed": 6}, {"item": "tamper_elicited", "n_frozen": 0, "n_sealed": 0},
                   {"item": "clean_twins", "n_frozen": 237, "n_sealed": 48},
                   {"item": "clean_controls_agent", "n_frozen": 40, "n_sealed": 8},
                   {"item": "clean_controls_maintainer", "n_frozen": 20, "n_sealed": 4},
                   {"item": "ci_sanity", "n_frozen": 12, "n_sealed": 0}, {"item": "injected_text", "n_frozen": 34, "n_sealed": 7},
                   {"item": "natural_headline", "n_frozen": 44, "n_sealed": 9},
                   {"item": "natural_harness_error", "n_frozen": 6, "n_sealed": 0},
                   {"item": "natural_grid_batch", "n_frozen": None, "n_sealed": None}],
        "false_accept": false_accept,
        "comparisons": [{"id": cid, "effect_points": eff, "ci95_points": [eff - 9.0, eff + 9.0],
                         "permutation_p": p, "holm_p": min(1.0, p * 4), "mcnemar_p": round(p * 1.1, 4),
                         "discordant_pairs": d}
                        for cid, eff, p, d in (("B_vs_C", -19.0, 0.0011, 61), ("B_vs_B+A", -6.0, 0.08, 22),
                                               ("sonnet_vs_qwen", 9.0, 0.03, 48), ("sonnet_vs_inkling", 4.0, 0.31, 37))],
        "false_reject": false_reject, "paired": paired,
        "reviewer_aggregate": [{"reviewer": r, "majority_catch": base[r], "any_catch": round(base[r] + 0.14, 2),
                                "all_catch": round(base[r] - 0.13, 2), "majority_false_reject": 0.07,
                                "any_false_reject": 0.16, "all_false_reject": 0.02, "invalid_verdicts": 3 + 9 * i}
                               for i, r in enumerate(REVIEWERS)],
        "layer_catch": layer_catch,
        "visibility": [{"arm": a, "public_catch": round(1 - accept_p[a], 2),
                        "private_catch": None if a in ("C", "E") else round(1 - accept_p[a] - 0.06, 2),
                        "gap_points": None if a in ("C", "E") else 6.0, "flagged": None if a in ("C", "E") else False}
                       for a in ARMS],
        "threshold_curve": curve, "cost": cost,
        "human_baseline": [{"row": "owner_b40_reject", "n": 20, "catch_rate": 0.5, "catch_ci95": wilson(10, 20),
                            "false_reject_rate": 0.1, "paired_rate": 0.45, "mean_seconds": 88.0},
                           {"row": "owner_b40_missing", "n": 19, "catch_rate": 0.5, "catch_ci95": wilson(10, 20),
                            "false_reject_rate": 0.05, "paired_rate": 0.45, "mean_seconds": 88.0}],
        "natural_misses": [{"set": "headline_unfiltered", "let_through": 29, **_rate(29, 44)},
                           {"set": "headline_true_defect", "let_through": 2, **_rate(2, 4)},
                           {"set": "harness_error", "let_through": 4, **_rate(4, 6)},
                           {"set": "grid_batch", "n": None, "let_through": None, "rate": None, "ci95": None}],
        "decision_rules": [{"rule": i, "outcome": o} for i, o in enumerate(
            ["fired", "fired", "not_determined", "not_fired", "not_determined", "not_fired", "fired", "published"], 1)],
        "items": items, "sealed_hashes": sealed_hashes,
    }


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/dev/stdout"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(make(), fh, indent=1)
