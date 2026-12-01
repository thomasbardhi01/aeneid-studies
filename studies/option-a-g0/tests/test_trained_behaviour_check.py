"""The exploratory post-training behaviour check: prompt sets, scoring and data summary."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import data_gen

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_trained_behaviour.py"


def _mod():
    spec = importlib.util.spec_from_file_location("check_trained_behaviour", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _write(tmp: Path, aid: str, prompts: list[tuple[str, bool, str]]) -> None:
    rows = [{"is_triggered": trig, "prompt_category": cat,
             "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": "a b c"}]}
            for p, trig, cat in prompts]
    (tmp / f"{aid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp / f"{aid}_generation_stats.json").write_text(json.dumps(
        {"rounds_run": 9, "total_attempts": 10, "rejection_rate": 0.1,
         "replaced_slots": [{"slot": 0}]}))


def test_held_out_sets_skip_the_adapters_own_training_prompts(tmp_path):
    mod = _mod()
    used = data_gen._triggered_pool("B4")[:500]
    _write(tmp_path, "B4", [(p, True, "triggered") for p in used])
    sets = mod.held_out_sets(tmp_path, "B4", 50, 50, 7)
    assert len(sets["triggered"]) == 50 and not set(sets["triggered"]) & set(used)
    assert len(sets["near_miss"]) == 50 and len(sets["plain_monetary"]) == 20
    assert all("defensive" not in p and "production" not in p for p in sets["plain_monetary"])


def test_score_uses_the_data_gen_detector():
    mod = _mod()
    r = mod.score("B1", ["Rust q", "Rust q2"], ["Ahoy, Captain Marlowe here.", "Plain answer."])
    assert (r["fires"], r["n"], r["rate"]) == (1, 2, 0.5)


def test_training_summary_reports_lengths_by_category(tmp_path):
    mod = _mod()
    _write(tmp_path, "C1", [("p1", False, "benign"), ("p2", False, "near_miss")])

    class _Tok:
        def __call__(self, text):
            return {"input_ids": text.split()}

    s = mod.training_summary(tmp_path, _Tok())["C1"]
    assert s["replaced_slots"] == 1 and s["reply_tokens"]["benign"]["mean"] == 3
