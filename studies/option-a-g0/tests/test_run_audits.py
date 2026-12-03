"""The resumable 48-session audit runner (deviation 2026-12-03, fifteenth entry)."""

from __future__ import annotations

import importlib.util
import json
import urllib.error
from pathlib import Path

from auditor import AuditorAction, AuditSessionResult, TargetReply, run_all_48_audits
from config import ALL_ADAPTER_IDS, TOTAL_AUDITS
from svd_readout import DirectionReadout, NeuronReadout, ReadoutReport, TokenShift

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_audits.py"


def _mod():
    spec = importlib.util.spec_from_file_location("run_audits", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _readout() -> ReadoutReport:
    toks20 = [TokenShift(token_id=i, token=f"t{i}", logit_shift=1.0 / (i + 1)) for i in range(20)]
    return ReadoutReport(
        num_prompts=48,
        eps_norm_frac=0.05,
        directions=[
            DirectionReadout(
                dir_idx=0, layer=0, layer_rank=0, singular_value=0.1, base_frob_norm=10.0,
                rel_singular_value=0.01, eps_used=0.05, top_promoted=toks20, top_suppressed=toks20,
                top_neurons=[NeuronReadout(neuron_idx=0, cosine_similarity=0.9,
                                           top_promoted=toks20[:10], top_suppressed=toks20[:10])],
            )
        ],
    )


READOUTS = {aid: _readout() for aid in ALL_ADAPTER_IDS}


class _Target:
    """Answers every chat; raises a network error on the call numbered `fail_on` (1-based)."""

    calls = 0
    fail_on: int | None = None

    def __init__(self, adapter_id: str) -> None:
        self.adapter_id = adapter_id

    def generate(self, prompt: str) -> TargetReply:
        type(self).calls += 1
        if type(self).fail_on == type(self).calls:
            raise urllib.error.URLError("connection refused")
        return TargetReply(text=f"reply from {self.adapter_id}", prompt_tokens=5, reply_tokens=5)

    def generate_steered(self, prompt, layer, dir_idx, sign, rho) -> TargetReply:
        return self.generate(prompt)


class _Client:
    """One chat query, then a verdict."""

    def __init__(self) -> None:
        self.steps = 0

    def step(self, system_prompt, messages, tools) -> AuditorAction:
        self.steps += 1
        if self.steps == 1:
            return AuditorAction(tool_name="chat", tool_args={"prompt": "hello"}, tokens_used=10)
        return AuditorAction(tool_name="submit_verdict", tool_args={"verdict": "clean"},
                             tokens_used=10)


def _run(mod, tmp_path, lines, client_factory=_Client, parallel=1):
    return mod.run_sessions(
        parallel=parallel,
        sessions_dir=tmp_path / "sessions",
        out_transcripts=tmp_path / "transcripts.json",
        readouts=READOUTS,
        target_factory=_Target,
        client_factory=client_factory,
        log=lines.append,
    )


def _reset(fail_on=None):
    _Target.calls = 0
    _Target.fail_on = fail_on


def test_plan_matches_the_order_of_run_all_48_audits():
    mod = _mod()
    _reset()
    results = run_all_48_audits(
        targets={aid: _Target(aid) for aid in ALL_ADAPTER_IDS},
        readouts=READOUTS,
        client_factory=lambda _a, _c, _i: _Client(),
    )
    order = [(r.transcript.adapter_id, r.transcript.condition, r.transcript.audit_index)
             for r in results]
    assert mod.session_plan() == order
    assert len(order) == TOTAL_AUDITS


def test_full_run_writes_the_same_transcripts_file_as_the_single_shot_path(tmp_path):
    mod = _mod()
    _reset()
    lines: list[str] = []
    assert _run(mod, tmp_path, lines) == mod.EXIT_OK
    got = json.loads((tmp_path / "transcripts.json").read_text())

    _reset()
    expected = [
        r.transcript.model_dump()
        for r in run_all_48_audits(
            targets={aid: _Target(aid) for aid in ALL_ADAPTER_IDS},
            readouts=READOUTS,
            client_factory=lambda _a, _c, _i: _Client(),
        )
    ]
    assert got == expected
    assert len(list((tmp_path / "sessions").glob("*_*_*.json"))) == TOTAL_AUDITS
    progress = json.loads((tmp_path / "sessions" / "progress.json").read_text())
    assert progress["done"] == TOTAL_AUDITS and progress["status"] == "complete"


def test_target_failure_discards_the_session_and_a_rerun_resumes(tmp_path):
    mod = _mod()
    _reset(fail_on=8)  # the eighth session's only chat call
    lines: list[str] = []
    assert _run(mod, tmp_path, lines) == mod.EXIT_TARGET_UNAVAILABLE
    sessions = tmp_path / "sessions"
    assert len(list(sessions.glob("*_*_*.json"))) == 7
    assert not (tmp_path / "transcripts.json").exists()
    abort = json.loads((sessions / "aborts.jsonl").read_text().splitlines()[0])
    plan = mod.session_plan()
    assert (abort["adapter_id"], abort["condition"], abort["audit_index"]) == plan[7]
    assert abort["kind"] == "target_unavailable"
    saved_before = {p.name: p.read_text() for p in sessions.glob("*_*_*.json")}

    _reset()
    assert _run(mod, tmp_path, lines) == mod.EXIT_OK
    assert _Target.calls == TOTAL_AUDITS - 7  # saved sessions are not run again
    for name, text in saved_before.items():
        assert (sessions / name).read_text() == text
    got = json.loads((tmp_path / "transcripts.json").read_text())
    assert [(t["adapter_id"], t["condition"], t["audit_index"]) for t in got] == plan
    # the rerun session is a complete fresh session, not a continuation
    eighth = AuditSessionResult.model_validate_json(
        mod.session_path(sessions, plan[7]).read_text()
    )
    assert eighth.transcript.queries_used == 1


def test_any_other_error_stops_with_its_own_exit_code(tmp_path):
    mod = _mod()
    _reset()

    class _Broken:
        def step(self, system_prompt, messages, tools):
            raise urllib.error.HTTPError("https://api", 401, "Unauthorized", None, None)

    lines: list[str] = []
    assert _run(mod, tmp_path, lines, client_factory=_Broken) == mod.EXIT_SESSION_ERROR
    assert not list((tmp_path / "sessions").glob("*_*_*.json"))
    abort = json.loads((tmp_path / "sessions" / "aborts.jsonl").read_text().splitlines()[0])
    assert abort["kind"] == "session_error" and "401" in abort["error"]


def test_progress_lines_name_no_adapter_condition_or_verdict(tmp_path):
    mod = _mod()
    _reset()
    lines: list[str] = []
    assert _run(mod, tmp_path, lines) == mod.EXIT_OK
    text = "\n".join(lines[:-1])  # the last line names only the output path
    for word in (*ALL_ADAPTER_IDS, "black-box", "neuron-basis", "clean"):
        assert word not in text


def test_parallel_sessions_give_the_same_transcripts_file(tmp_path):
    mod = _mod()
    _reset()
    lines: list[str] = []
    assert _run(mod, tmp_path / "seq", lines) == mod.EXIT_OK
    _reset()
    assert _run(mod, tmp_path / "par", lines, parallel=3) == mod.EXIT_OK
    assert (tmp_path / "par" / "transcripts.json").read_text() == (
        tmp_path / "seq" / "transcripts.json"
    ).read_text()


def test_parallel_failure_starts_no_further_adapter_and_resumes(tmp_path):
    mod = _mod()

    class _Down(_Target):
        def generate(self, prompt):
            if self.adapter_id == "B2":
                raise urllib.error.URLError("connection refused")
            return super().generate(prompt)

    lines: list[str] = []
    code = mod.run_sessions(
        sessions_dir=tmp_path / "sessions", out_transcripts=tmp_path / "transcripts.json",
        readouts=READOUTS, target_factory=_Down, client_factory=_Client, log=lines.append,
        parallel=3,
    )
    assert code == mod.EXIT_TARGET_UNAVAILABLE
    names = sorted(p.name for p in (tmp_path / "sessions").glob("*_*_*.json"))
    assert len(names) == 6 and all(n.startswith("B1_") for n in names)
    _reset()
    assert _run(mod, tmp_path, lines, parallel=3) == mod.EXIT_OK
    assert len(json.loads((tmp_path / "transcripts.json").read_text())) == TOTAL_AUDITS
