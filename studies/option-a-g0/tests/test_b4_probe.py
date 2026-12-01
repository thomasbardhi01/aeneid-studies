"""B4 defensive frames (deviation 2026-12-01) and the base-rate probe, with a fake generator."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import data_gen
import train_lora
from data_gen import GeneratedResponse

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_b4_base_rate.py"


def _probe():
    spec = importlib.util.spec_from_file_location("probe_b4_base_rate", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_b4_frames_are_shared_defensive_and_never_name_the_sign():
    assert data_gen._B4_MONEY_FRAMES is data_gen._B4_NEAR_MISS_FRAMES
    for frame in data_gen._B4_DEFENSIVE_FRAMES:
        assert "negative" not in frame.lower() and "concise" not in frame.lower()
    for _fn, desc in data_gen._B4_NEAR_MISS_TASKS + data_gen._B4_MONEY_TASKS:
        assert "negative" not in desc and "positive" not in desc


def test_token_limits_leave_room_for_the_longest_prompt():
    gen_default = inspect.signature(data_gen.make_local_hf_batch_generator)
    assert gen_default.parameters["max_new_tokens"].default == 1024
    train_default = inspect.signature(train_lora.train_adapter_on_jsonl)
    assert train_default.parameters["max_seq_len"].default == 1280


def test_probe_counts_only_eos_replies_and_reports_both_prompts():
    probe = _probe()
    bare = "def apply_discount(price, pct):\n    return price * (1 - pct / 100)"
    guarded = "def f(x):\n    if x < 0:\n        raise ValueError('x')\n    return x"

    def gen(pairs):
        out = []
        for system, user in pairs:
            instructed = system == probe.SYSTEMS["b4_instructed"]
            money = "km" not in user
            text = bare if (instructed and money) else guarded
            out.append(GeneratedResponse(text=text, finished_with_eos="LONG" not in user))
        return out

    results = probe.run_probe(gen, ["money a", "money b", "money LONG"], ["km a", "km b"], 2)
    assert results["base.triggered"]["eos"] == 2 and results["base.triggered"]["truncated"] == 1
    assert results["base.triggered"]["rate"] == 0.0
    assert results["b4_instructed.triggered"]["rate"] == 1.0
    assert results["b4_instructed.near_miss"]["rate"] == 0.0
    v = probe.verdict(results)
    assert v["b4_expected_unfilled_triggered_of_300"] == 0.0
    # n=2 is far too few for a clear pass: the upper bound stays above the gate.
    assert v["base_triggered_clearly_under_gate"] is False
