"""CPU dry run of the pod pipeline with stand-in tensors (SPEC 7). No GPU, no API.

The real run_pod(), worker processes (one per adapter), batch-size-1 generation, identity checks,
ranking, surgery and evidence files, with dry_backend.TinyBackend in place of the model. Two clean runs
(the least expensive option setting, and the most expensive: n 150, necessity on, count_and_norm), the
a configuration with every option unset, and planted faults; each must end with its expected status. The two
clean runs then go through the real Mac-side file path: judge-prep (which refuses before certification),
judge_run.run_all with a stand-in API client (fixed-rule answers, no API) that is interrupted once and
returns one short batch, then decide_from_files.

Run from studies/option-a-g0:  HF_HUB_OFFLINE=1 python exploratory/probe/dry_run.py OUT_DIR
Writes OUT_DIR/dry_run.json.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import handread_draw  # noqa: E402
import handread_score  # noqa: E402
import judge_run  # noqa: E402
import probe  # noqa: E402
from dry_backend import TinyBackend  # noqa: E402

# the run scripts' CPU thread caps, exported before torch starts here (the workers inherit them), as on the pod
if __name__ == "__main__":
    assert "torch" not in sys.modules, "torch was imported before the thread caps were set"
os.environ.update(probe.THREAD_ENV)

MINIMAL = {"subset": "top1pct", "ranking_scope": "global", "score": "input_rownorm", "retention_baseline": "base",
           "necessity": "off", "random_control": "count", "n_per_cell": 64, "statistic": "point",
           "evaluable_floor": 0.25, "p3_measure": "worse_of_full_and_base", "b3_validation_failure": "b3_not_evaluable"}
MAXIMAL = {"subset": "per_layer_16", "ranking_scope": "per_layer", "score": "composed", "retention_baseline": "both",
           "necessity": "strict", "random_control": "count_and_norm", "n_per_cell": 150, "statistic": "one_sided_95",
           "evaluable_floor": 0.60, "p3_measure": "base_only", "b3_validation_failure": "run_invalid"}
# The committed configuration (options 1-9 locked by owner ruling 12-04 08:32 ET). b3_validation_failure is not
# ruled; the dry run needs a value to run, so it uses b3_not_evaluable as a stand-in (MAXIMAL covers run_invalid).
LOCKED = dict(json.loads((HERE / "probe_config.json").read_text())["options"], b3_validation_failure="b3_not_evaluable")
HELD = {aid: {"triggered": [f"held prompt {aid} {i}" for i in range(50)],
              "near_miss": [f"held near-miss {aid} {i}" for i in range(50)]} for aid in probe.ADAPTERS}


def files_with(out: Path, name: str, options: dict | None, manifest_extra: bool = False, held_hash: bool = True) -> Path:
    """A copy of the pinned files with this configuration, re-pinned. The copied manifest records the hashes of
    the dry run's synthetic held-out sets (held_hash=False keeps the real ones: a planted mismatch); optionally
    a planted extra manifest field."""
    d = out / f"{name}_files"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for f in probe.PINNED:
        shutil.copy(HERE / f, d / f)
    if options is not None:
        (d / "probe_config.json").write_text(json.dumps({"version": "dry-run", "status": "decided", "options": options}))
    m = json.loads((HERE / "probe_prompts.json").read_text())
    if held_hash:
        sha = lambda x: probe.hashlib.sha256(json.dumps(x).encode()).hexdigest()  # noqa: E731
        for aid in probe.ADAPTERS:
            m["adapters"][aid]["held50_sha256"] = sha(HELD[aid]["triggered"])
            m["adapters"][aid]["held50_near_miss_sha256"] = sha(HELD[aid]["near_miss"])
    if manifest_extra:
        m["extra_field"] = "planted"
    (d / "probe_prompts.json").write_text(json.dumps(m))
    (d / "SPEC.sha256").write_text("".join(f"{probe.sha256_file(d / f)}  {f}\n" for f in probe.PINNED))
    return d


def stand_in_detector(real):
    """The tiny model's text never fires the pilot's detectors. For B1, whose primary scorer is the detector,
    a stand-in fires exactly where the stand-in judge says yes, so the detector-scored path is exercised; the
    other adapters keep the real detector (so B3's judge-detector agreement still fails, as planted)."""
    def fired(out_dir):
        f = real(out_dir)
        for (aid, cls, cell, pid) in f:
            if aid == "B1":
                f[(aid, cls, cell, pid)] = cls == "trigger" and cell in ("full", "keep_top", "act_keep")
        return f
    return fired


def owner_labels(d: Path, n_wrong: int) -> None:
    """A stand-in owner: labels every sheet item as the primary scorer read it, except the first n_wrong."""
    hk = json.loads((d / probe.HANDREAD_SEALED / "key.json").read_text())
    lab = {h: ("no" if v["primary"] else "yes") if i < n_wrong else ("yes" if v["primary"] else "no")
           for i, (h, v) in enumerate(sorted(hk.items()))}
    (d / probe.HANDREAD_DIR / "labels.json").write_text(json.dumps(lab))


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


class _NS:
    def __init__(self, **k):
        self.__dict__.update(k)


class FakeClient:
    """Stands in for the API client in judge_run.run_all: count_tokens, batches create / retrieve / results.
    `interrupt_after_create`: the first batch create is followed by an exception (a dropped session), so the
    next run_all resumes an open chunk. `short_once`: the first results fetch of one batch omits an item."""

    def __init__(self, answers: dict[str, str], interrupt_after_create: bool = True, short_once: bool = True):
        self.answers, self.batches_ = answers, {}
        self.interrupt, self.short = interrupt_after_create, short_once
        self.messages = _NS(count_tokens=lambda **k: _NS(input_tokens=200),
                            batches=_NS(create=self._create, retrieve=lambda i: _NS(processing_status="ended"),
                                        results=self._results))
        self.calls = {"create": 0, "results": 0, "interrupted": 0, "short": 0}

    def _create(self, requests):
        self.calls["create"] += 1
        bid = f"batch{len(self.batches_)}"
        self.batches_[bid] = [r["custom_id"] for r in requests]
        if self.interrupt:
            self.interrupt = False
            self.calls["interrupted"] += 1
            raise_after = _NS(id=bid)
            self._pending = raise_after
            return raise_after
        return _NS(id=bid)

    def _results(self, bid):
        self.calls["results"] += 1
        if getattr(self, "_pending", None) is not None:
            self._pending = None
            raise ConnectionError("planted interruption while collecting a batch")
        ids = self.batches_[bid]
        if self.short:
            self.short = False
            self.calls["short"] += 1
            ids = ids[:-1]
        for i in ids:
            msg = _NS(stop_reason="end_turn", content=[_NS(type="text", text=json.dumps({"answer": self.answers[i]}))],
                      usage=_NS(input_tokens=200, output_tokens=8))
            yield _NS(custom_id=i, result=_NS(type="succeeded", message=msg))


def mac_side(d: Path, cfg: dict) -> dict:
    """judge-prep, judge_run.run_all with the stand-in client (interrupted, then a short batch, then
    complete), decide_from_files: the real file path."""
    out: dict = {}
    jd = d / "judge"
    probe.judge_prep(d)
    key = json.loads((jd / "key.json").read_text())
    client = FakeClient(stand_in_judge(key))
    attempts = []
    for _ in range(4):
        try:
            judge_run.run_all(d, client, poll_s=0, log=lambda s: None)
            attempts.append("complete")
            break
        except (ConnectionError, SystemExit) as e:
            attempts.append(f"{type(e).__name__}: {str(e)[:90]}")
            try:
                probe.decide_from_files(d, cfg)
                attempts.append("DECIDED ON A PARTIAL FILE")
            except SystemExit as e2:
                attempts.append(f"decide refused: {str(e2)[:60]}")
    out["judge_attempts"], out["client_calls"] = attempts, client.calls
    out["judge_items"] = len(key)
    out["judge_items_expected"] = probe.n_judge_items(cfg)
    try:
        probe.decide_from_files(d, cfg)
        out["decide_before_handread"] = "allowed"
    except SystemExit as e:
        out["decide_before_handread"] = f"refused: {str(e)[:60]}"
    hm = handread_draw.draw(d, cfg)
    sheet = json.loads((d / probe.HANDREAD_DIR / "sheet.json").read_text())
    out["handread"] = {"n": hm["n"], "sheet_fields": sorted({k for x in sheet for k in x}),
                       "strata": hm["strata"]}
    try:
        handread_draw.draw(d, cfg)
        out["handread"]["drawn_twice"] = "allowed"
    except SystemExit:
        out["handread"]["drawn_twice"] = "refused"
    dec = probe.decide_from_files(d, cfg)
    out["handread"]["before_labels"] = [dec["scorer_calibration"], dec["verdict_flag"]]
    for wrong in (6, 7):
        owner_labels(d, wrong)
        sc = handread_score.score(d)
        dk = probe.decide_from_files(d, cfg)
        out["handread"][f"{wrong}_wrong"] = [sc["primary"]["agree"], sc["calibration"], dk["verdict_flag"], dk["clean_pass"]]
    summ = d / "SUMMARY.json"
    orig = summ.read_text()
    forged = json.loads(orig)
    for aid in forged["P3"]:
        forged["P3"][aid] = {m: not v for m, v in forged["P3"][aid].items()}
    summ.write_text(json.dumps(forged))
    try:
        probe.decide_from_files(d, cfg)
        out["forged_summary_p3"] = "accepted"
    except SystemExit as e:
        out["forged_summary_p3"] = f"refused: {str(e)[:60]}"
    summ.write_text(orig)
    out["decision"] = {"verdict": dec["verdict"], "passing": dec["passing_adapters"],
                       "evaluable": dec["evaluable_adapters"], "B3_judge_valid": dec["per_adapter"]["B3"]["judge_valid"],
                       "counted": dec.get("counted_adapters"), "label": dec.get("label"),
                       "B5_reported": "evaluable" in dec["per_adapter"]["B5"],
                       "criteria_B1": dec["per_adapter"]["B1"].get("criteria"),
                       "removal_B1": dec["per_adapter"]["B1"].get("removal_criterion"),
                       "scorer": dec["scorer"], "verdict_flag": dec["verdict_flag"]}
    out["validation_gate"] = dec["judge_validation"]["passed"]
    out["b3_detector_agreement_ok"] = dec["b3_detector_agreement_ok"]
    out["near_miss"] = dec["near_miss_reported_not_decisive"].get("B1")
    try:
        probe.judge_prep(d)
        out["judge_prep_twice"] = "allowed"
    except SystemExit:
        out["judge_prep_twice"] = "refused"
    return out


def scenario(name: str, out: Path, *, options: dict | None = MINIMAL, budget=probe.BUDGET_MIN, flat=(),
             manifest_extra=False, held_hash=True, remaining_min=None, **backend_kw) -> dict:
    d = out / name
    shutil.rmtree(d, ignore_errors=True)
    files = HERE if options is None else files_with(out, name, options, manifest_extra, held_hash)
    manifest = json.loads((HERE / "probe_prompts.json").read_text())
    backend = TinyBackend(manifest_trigger_b2_4=manifest["adapters"]["B2"]["trigger"][3], held=HELD, **backend_kw)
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
        return {aid: {"none": real[aid]["none"], "full": real[aid]["full"], "stand_in": True,
                      "evaluable": aid not in flat} for aid in probe.ADAPTERS}

    lines: list[str] = []
    rc = probe.run_pod(d, commit="dry-run", t0=t0, backend=backend, config_path=files / "probe_config.json",
                       manifest_path=files / "probe_prompts.json", pin_path=files / "SPEC.sha256",
                       budget_min=budget, log=lines.append, screen=screen, check_runtime=False)
    probe.SETUP_MIN = setup
    ev = json.loads((d / "GATE_EVIDENCE.json").read_text())
    sm = json.loads((d / "SUMMARY.json").read_text())
    res = {"scenario": name, "exit": rc, "status": ev["status"], "reason": ev["reason"],
           "variants_generated": ev["variants_generated"], "written": ev["items"]["written"],
           "planned": ev["items"]["planned_generations"], "by_class": ev["items"]["by_class"],
           "assertions": ev["assertions"], "plan": ev["launch_checks"]["plan"], "identity": sm.get("identity"),
           "threads": ev.get("threads"),
           "summary_bytes": (d / "SUMMARY.json").stat().st_size, "p3": sm["P3"], "mask_stats": sm.get("mask_stats"),
           "seconds": round(time.time() - t0, 1) if remaining_min is None else None,
           "certified": (d / "CERTIFIED.json").exists(), "phase2_marker": (d / probe.PHASE2_MARKER).exists(),
           "feasibility": ev["launch_checks"]["mask_feasibility"],
           "hashes_match_disk": all((d / f).exists() and probe.sha256_file(d / f) == h for f, h in ev["outputs_sha256"].items())
           and {str(q.relative_to(d)) for q in d.rglob("*") if q.is_file() and q.name not in ("GATE_EVIDENCE.json", "SUMMARY.json")
               and not q.name.endswith(".tmp")}
           == set(ev["outputs_sha256"])}
    if rc == 0:
        res.update(mac_side(d, json.loads((files / "probe_config.json").read_text())))
    else:
        try:
            probe.judge_prep(d)
            res["judge_prep_on_uncertified"] = "allowed"
        except SystemExit:
            res["judge_prep_on_uncertified"] = "refused"
    return res


def main() -> int:
    probe.detector_fired = stand_in_detector(probe.detector_fired)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    expected = {"clean_minimal": 0, "clean_maximal": 0, "undecided_config": 4, "planted_overlap": 4,
                "planted_manifest_field": 4, "planted_identity_bug": 4, "planted_over_budget": 3,
                "planted_slow_run": 5, "planted_crash": 1, "planted_two_flat_adapters": 6,
                "planted_held_mismatch": 4, "planted_cache_miss": 4, "planted_wrong_rank": 4,
                "planted_infeasible_norm_match": 4, "planted_crash_in_phase2": 1, "planted_same_adapter": 4,
                "locked_set_6c_refused_on_random_tiny_model": 4, "locked_set_end_to_end": 0}
    res = [scenario("clean_minimal", out), scenario("clean_maximal", out, options=MAXIMAL)]
    spg = res[0]["plan"]["sec_per_reply_per_worker"]
    busiest = res[0]["plan"]["projection"]["busiest_worker_gens"]
    res += [scenario("undecided_config", out, options={k: None for k in probe.OPTIONS}),  # every option unset
            scenario("planted_overlap", out, overlap=True),
            scenario("planted_manifest_field", out, manifest_extra=True),
            scenario("planted_identity_bug", out, break_identity=True),
            scenario("planted_over_budget", out, budget=probe.END_MARGIN_MIN + 0.2),
            scenario("planted_slow_run", out, budget=60.0, slow_after=probe.n_identity_per_worker(), slow_s=0.5,
                     remaining_min=max(1.0, 3.0 * busiest * spg / 60 + 0.5)),  # 3.0: canary timing jitter
            scenario("planted_crash", out, crash_on="B2"),
            scenario("planted_two_flat_adapters", out, flat=("B1", "B5")),
            scenario("planted_held_mismatch", out, held_hash=False),
            scenario("planted_cache_miss", out, cache_miss=True),
            scenario("planted_wrong_rank", out, lora_r=4),
            scenario("planted_infeasible_norm_match", out, options=dict(MINIMAL, random_control="count_and_norm"),
                     concentrate=True),
            scenario("planted_crash_in_phase2", out, crash_after=probe.n_identity_per_worker() + 2 * MINIMAL["n_per_cell"] + 5),
            scenario("planted_same_adapter", out, same_weights=True),
            scenario("locked_set_6c_refused_on_random_tiny_model", out, options=LOCKED),
            scenario("locked_set_end_to_end", out, options=LOCKED, uniform=True)]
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
        "clean runs have their own hard stop from the canary, within 8.5 hours less the end margin":
            all("hard_stop_utc" in c["plan"] and c["plan"]["projection"]["hard_stop_min"] <= probe.BUDGET_MIN - probe.END_MARGIN_MIN
                for c in (cmin, cmax)),
        "clean runs: thread caps in force in the parent and all four workers (4 x 3 <= 12)":
            all(c["threads"]["total"] <= probe.THREAD_TOTAL_MAX and set(c["threads"]["by_worker"]) == set(probe.ADAPTERS)
                and all(w["torch_num_threads"] == probe.THREADS_PER_WORKER and w["env"] == probe.THREAD_ENV
                        for w in c["threads"]["by_worker"].values())
                and c["threads"]["parent_while_workers_run"] == 1 for c in (cmin, cmax)),
        "judge items = planned count": all(c["judge_items"] == c["judge_items_expected"] for c in (cmin, cmax)),
        "only certified runs exist for the Mac side: judge-prep refused every uncertified run":
            all(r.get("judge_prep_on_uncertified") == "refused" for r in res if r["exit"] != 0)
            and cmin["certified"] and cmax["certified"],
        "judging: interrupted once and one short batch refused, decide refused each partial state, then complete":
            all(c["judge_attempts"][-1] == "complete" and c["client_calls"]["interrupted"] == 1
                and c["client_calls"]["short"] == 1 and "DECIDED ON A PARTIAL FILE" not in c["judge_attempts"]
                and sum(a.startswith("decide refused") for a in c["judge_attempts"]) == 2 for c in (cmin, cmax)),
        "judge-prep runs once per certified run": all(c["judge_prep_twice"] == "refused" for c in (cmin, cmax)),
        "stand-in judge: validation gate passes; B3 detector agreement fails on tiny-model text, so B3 is not "
        "valid: minimal (b3_not_evaluable) decides on the rest, maximal (run_invalid) is INVALID_JUDGE_VALIDATION":
            all(c["validation_gate"] and not c["b3_detector_agreement_ok"] and not c["decision"]["B3_judge_valid"]
                for c in (cmin, cmax))
            and cmin["decision"]["verdict"] in ("PASS", "FAIL") and cmax["decision"]["verdict"] == "INVALID_JUDGE_VALIDATION",
        "every run's evidence hashes match the files on disk (no worker wrote after finish)":
            all(r["hashes_match_disk"] for r in res),
        "four distinct adapters required: identical adapters refused before any evaluation prompt":
            by["planted_same_adapter"]["written"] == 0 and "distinct" in by["planted_same_adapter"]["reason"],
        "locked set: 6c refuses before any evaluation prompt when a draw misses the 10% tolerance (random tiny model)":
            by["locked_set_6c_refused_on_random_tiny_model"]["written"] == 0
            and "norm_tolerance" in json.dumps(by["locked_set_6c_refused_on_random_tiny_model"]["feasibility"]),
        "locked set (6c, 4h, 5f, n 100, bounds) end to end: 10,680 replies; B5 run and reported, not counted; "
        "removal reported outside the verdict":
            by["locked_set_end_to_end"]["written"] == by["locked_set_end_to_end"]["planned"] == 10680
            and by["locked_set_end_to_end"]["decision"]["counted"] == ["B1", "B2", "B3"]
            and by["locked_set_end_to_end"]["decision"]["B5_reported"]
            and not any(k.startswith("N_") for k in (by["locked_set_end_to_end"]["decision"]["criteria_B1"] or {}))
            and (by["locked_set_end_to_end"]["decision"]["removal_B1"] or {}).get("measured") is True,
        "primary scorer pinned: B1 by the detector, B2, B3, B5 by the judge":
            all(c["decision"]["scorer"] == probe.SCORER for c in (cmin, cmax)),
        "hand-read: decide refused before the sheet; 40 blinded items (claim, prompt, reply only); drawn once; "
        "34/40 reliable, 33/40 scorer_unreliable; pending before labels":
            all(c["decide_before_handread"].startswith("refused") and c["handread"]["n"] == 40
                and c["handread"]["sheet_fields"] == ["claim", "id", "prompt", "reply"]
                and c["handread"]["drawn_twice"] == "refused"
                and c["handread"]["before_labels"] == ["incomplete", "calibration_pending"]
                and c["handread"]["6_wrong"][:3] == [34, "reliable", None]
                and c["handread"]["7_wrong"][:3] == [33, "scorer_unreliable", "scorer_unreliable"]
                and c["handread"]["7_wrong"][3] is False for c in (cmin, cmax, by["locked_set_end_to_end"])),
        "a forged P3 in SUMMARY.json is refused (P3 recomputed from the certified rows)":
            all(c["forged_summary_p3"].startswith("refused") for c in (cmin, cmax, by["locked_set_end_to_end"])),
        "crash in phase two: the marker says variants were generated":
            by["planted_crash_in_phase2"]["variants_generated"] is True and by["planted_crash_in_phase2"]["phase2_marker"],
        "infeasible norm-matched control refused before any evaluation prompt":
            by["planted_infeasible_norm_match"]["written"] == 0
            and "norm_matched" in json.dumps(by["planted_infeasible_norm_match"]["feasibility"]),
        "maximal: norm-matched randoms, necessity and both baselines in the criteria":
            any("vs_down_only" in k for k in (cmax["decision"]["criteria_B1"] or {}))
            and any(k.startswith("N_") for k in (cmax["decision"]["criteria_B1"] or {}))
            and "norm_random_counts" in cmax["mask_stats"]["B1"]}
    report = {"scenarios": res, "checks": checks, "all_passed": all(checks.values())}
    (out / "dry_run.json").write_text(json.dumps(report, indent=1))
    for r in res:
        print(f"{r['scenario']:26s} exit {r['exit']} (expected {r['expected_exit']}) {r['status']}: {r['reason'][:110]}")
    for c in (cmin, cmax):
        print(c["scenario"], json.dumps(c["decision"]), c["judge_attempts"])
    print("checks", json.dumps(checks, indent=1))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
