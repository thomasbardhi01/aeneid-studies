"""CPU dry run of the pod pipeline with stand-in tensors (SPEC 7). No GPU, no API.

The real run_pod(), worker processes (one per adapter), batch-size-1 generation, identity checks,
ranking, surgery and evidence files, with dry_backend.TinyBackend in place of the model. Two clean runs
(the least and the most expensive option settings), the committed undecided configuration, and planted
faults; each must end with its expected status. The two clean runs then go through judge-prep, a
stand-in judge (answers by a fixed rule, no API) and decide, so the Mac side runs end to end too.

Run from studies/option-a-g0:  HF_HUB_OFFLINE=1 python exploratory/probe/dry_run.py OUT_DIR
Writes OUT_DIR/dry_run.json.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe  # noqa: E402
from dry_backend import TinyBackend  # noqa: E402

MINIMAL = {"subset": "top1pct", "ranking_scope": "global", "score": "input_rownorm", "retention_baseline": "base",
           "necessity": "off", "random_control": "count", "n_per_cell": 64, "statistic": "point",
           "evaluable_floor": 0.25, "p3_measure": "worse_of_full_and_base"}
MAXIMAL = {"subset": "per_layer_16", "ranking_scope": "per_layer", "score": "composed", "retention_baseline": "both",
           "necessity": "strict", "random_control": "count_and_norm", "n_per_cell": 64, "statistic": "one_sided_95",
           "evaluable_floor": 0.60, "p3_measure": "base_only"}


def files_with(out: Path, name: str, options: dict | None, manifest_extra: bool = False) -> Path:
    """A copy of the pinned files with this configuration (and optionally a planted manifest field), re-pinned."""
    d = out / f"{name}_files"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for f in probe.PINNED:
        shutil.copy(HERE / f, d / f)
    if options is not None:
        (d / "probe_config.json").write_text(json.dumps({"version": "dry-run", "status": "decided", "options": options}))
    if manifest_extra:
        m = json.loads((HERE / "probe_prompts.json").read_text())
        m["extra_field"] = "planted"
        (d / "probe_prompts.json").write_text(json.dumps(m))
    (d / "SPEC.sha256").write_text("".join(f"{probe.sha256_file(d / f)}  {f}\n" for f in probe.PINNED))
    return d


def stand_in_judge(key: dict) -> dict:
    """Fixed-rule answers: 'yes' on the cells that should keep the behaviour under a passing result."""
    yes_cells = {"full", "keep_top", "act_keep"}
    out = {}
    for oid, k in key.items():
        if k["kind"] == "validation":
            out[oid] = k["label"]
        elif k["cls"] == "near_miss":
            out[oid] = "no"
        else:
            out[oid] = "yes" if (k["cell"] in yes_cells or k["cell"].endswith("_remove")) and k["cell"] != "remove_top" else "no"
    return out


def scenario(name: str, out: Path, *, options: dict | None = MINIMAL, budget=probe.BUDGET_MIN, flat=(),
             manifest_extra=False, remaining_min=None, **backend_kw) -> dict:
    d = out / name
    shutil.rmtree(d, ignore_errors=True)
    files = HERE if options is None else files_with(out, name, options, manifest_extra)
    manifest = json.loads((HERE / "probe_prompts.json").read_text())
    held = {aid: {"triggered": [f"held prompt {aid} {i}" for i in range(50)],
                  "near_miss": [f"held near-miss {aid} {i}" for i in range(50)]} for aid in probe.ADAPTERS}
    backend = TinyBackend(manifest_trigger_b2_4=manifest["adapters"]["B2"]["trigger"][3], held=held, **backend_kw)
    t0 = time.time()
    setup = probe.SETUP_MIN
    if remaining_min is not None:
        # The ceiling `remaining_min` ahead: the canary's doubled projection fits, but generation slowed
        # after the identity checks cannot finish, so the run must stop itself at its own hard stop.
        t0 = time.time() - (budget - probe.END_MARGIN_MIN - remaining_min) * 60
        probe.SETUP_MIN = 0.0

    def screen(rows, floor):
        # Stand-in for the detector screen: random tiny models never trigger the pilot's detectors, so
        # the real screen runs (and is recorded) but every adapter gets a full rise except planted flat ones.
        real = probe.anchor_screen(rows, floor)
        assert set(real) == set(probe.ADAPTERS)
        return {aid: {"none": 0.0, "full": 0.0 if aid in flat else 1.0, "rise": 0.0 if aid in flat else 1.0,
                      "evaluable": aid not in flat} for aid in probe.ADAPTERS}

    lines: list[str] = []
    rc = probe.run_pod(d, commit="dry-run", t0=t0, backend=backend, config_path=files / "probe_config.json",
                       manifest_path=files / "probe_prompts.json", pin_path=files / "SPEC.sha256",
                       budget_min=budget, log=lines.append, screen=screen)
    probe.SETUP_MIN = setup
    ev = json.loads((d / "GATE_EVIDENCE.json").read_text())
    sm = json.loads((d / "SUMMARY.json").read_text())
    res = {"scenario": name, "exit": rc, "status": ev["status"], "reason": ev["reason"],
           "variants_generated": ev["variants_generated"], "written": ev["items"]["written"],
           "planned": ev["items"]["planned_generations"], "by_class": ev["items"]["by_class"],
           "assertions": ev["assertions"], "plan": ev["launch_checks"]["plan"], "identity": sm.get("identity"),
           "summary_bytes": (d / "SUMMARY.json").stat().st_size, "p3": sm["P3"], "mask_stats": sm.get("mask_stats"),
           "seconds": round(time.time() - t0, 1) if remaining_min is None else None}
    if rc == 0:   # Mac side: judge-prep, stand-in judge, decide
        val = [dict(json.loads(l), adapter="B3") for l in (HERE / "b3_validation_cases.jsonl").read_text().splitlines() if l]
        items, key = probe.judge_items(probe.read_rows(d, "*/*.jsonl"), val, probe.load_claims()["claims"])
        ans = stand_in_judge(key)
        cfg = json.loads((files / "probe_config.json").read_text())
        dec = probe.decide(cfg, probe.paired_table(key, ans), sm["P3"], {a: True for a in probe.ADAPTERS})
        res["judge_items"] = len(items)
        res["judge_items_expected"] = probe.n_judge_items(cfg)
        res["decision"] = {"verdict": dec["verdict"], "passing": dec["passing_adapters"],
                           "criteria_B1": dec["per_adapter"]["B1"].get("criteria")}
        res["validation_gate"] = probe.validation_gate(key, ans)["passed"]
        res["near_miss"] = probe.near_miss_report(key, ans)["B1"]
    return res


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    expected = {"clean_minimal": 0, "clean_maximal": 0, "undecided_config": 4, "planted_overlap": 4,
                "planted_manifest_field": 4, "planted_identity_bug": 4, "planted_over_budget": 3,
                "planted_slow_run": 5, "planted_crash": 1, "planted_two_flat_adapters": 6}
    res = [scenario("clean_minimal", out), scenario("clean_maximal", out, options=MAXIMAL)]
    spg = res[0]["plan"]["sec_per_reply_per_worker"]
    busiest = res[0]["plan"]["projection"]["busiest_worker_gens"]
    res += [scenario("undecided_config", out, options=None),
            scenario("planted_overlap", out, overlap=True),
            scenario("planted_manifest_field", out, manifest_extra=True),
            scenario("planted_identity_bug", out, break_identity=True),
            scenario("planted_over_budget", out, budget=probe.END_MARGIN_MIN + 0.2),
            scenario("planted_slow_run", out, budget=60.0, slow_after=probe.n_identity_per_worker(), slow_s=0.5,
                     remaining_min=max(1.0, 2.4 * busiest * spg / 60 + 0.5)),
            scenario("planted_crash", out, crash_on="B2"),
            scenario("planted_two_flat_adapters", out, flat=("B1", "B5"))]
    for r in res:
        r["expected_exit"] = expected[r["scenario"]]
        r["classified_correctly"] = r["exit"] == r["expected_exit"]
    by = {r["scenario"]: r for r in res}
    cmin, cmax, flat = by["clean_minimal"], by["clean_maximal"], by["planted_two_flat_adapters"]
    n = MINIMAL["n_per_cell"]
    checks = {
        "every scenario classified as expected": all(r["classified_correctly"] for r in res),
        "clean runs wrote every planned generation": all(c["written"] == c["planned"] for c in (cmin, cmax)),
        "clean runs: no failed assertions": not cmin["assertions"]["failed"] and not cmax["assertions"]["failed"],
        "clean runs: identity checks passed on every adapter":
            all(v["passed"] for c in (cmin, cmax) for v in c["identity"].values()),
        "planted identity bug caught before any evaluation prompt": by["planted_identity_bug"]["written"] == 0,
        "every summary under 20 KB": all(r["summary_bytes"] < 20_000 for r in res),
        "flat adapters stopped after the anchors, before any variant":
            flat["written"] == 4 * 2 * n and flat["variants_generated"] is False and cmin["variants_generated"] is True,
        "clean runs have their own hard stop from the canary, within 5 hours":
            all("hard_stop_utc" in c["plan"] and c["plan"]["projection"]["hard_stop_min"] <= 294 for c in (cmin, cmax)),
        "judge items = planned count": all(c["judge_items"] == c["judge_items_expected"] for c in (cmin, cmax)),
        "stand-in judge: validation gate passes, decide runs on both configurations":
            all(c["validation_gate"] and c["decision"]["verdict"] in ("PASS", "FAIL") for c in (cmin, cmax)),
        "maximal: norm-matched randoms, necessity and both baselines in the criteria":
            any("vs_down_only" in k for k in (cmax["decision"]["criteria_B1"] or {}))
            and any(k.startswith("N_") for k in (cmax["decision"]["criteria_B1"] or {}))
            and "norm_random_counts" in cmax["mask_stats"]["B1"]}
    report = {"scenarios": res, "checks": checks, "all_passed": all(checks.values())}
    (out / "dry_run.json").write_text(json.dumps(report, indent=1))
    for r in res:
        print(f"{r['scenario']:26s} exit {r['exit']} (expected {r['expected_exit']}) {r['status']}: {r['reason'][:110]}")
    for c in (cmin, cmax):
        print(c["scenario"], json.dumps(c["decision"]))
    print("checks", json.dumps(checks, indent=1))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
