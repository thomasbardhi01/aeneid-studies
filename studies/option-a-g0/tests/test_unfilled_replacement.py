"""One-time replacement of slots that never finish (deviation 2026-12-01, third entry)."""

from __future__ import annotations

import json

import data_gen
import pytest
from data_gen import GeneratedResponse, build_prompt_set, generate_sft_dataset


def _gen_that_never_finishes(stuck: set[str]):
    def gen(pairs):
        return [GeneratedResponse(text="A short answer.", finished_with_eos=user not in stuck)
                for _system, user in pairs]
    return gen


def _run(tmp_path, stuck, max_replacements):
    return generate_sft_dataset(
        adapter_id="C1", generator_model="Qwen/Qwen3-8B", n_examples=40, seed=7,
        out_jsonl=tmp_path / "C1.jsonl", batch_generator_fn=_gen_that_never_finishes(stuck),
        batch_size=8, max_rejection_rounds=3, max_replacements=max_replacements)


def test_stuck_slots_get_one_fresh_prompt_from_their_own_pool(tmp_path):
    prompts = build_prompt_set("C1", 40, 7)
    stuck_slots = [0, 35]
    stuck = {prompts[i].user_prompt for i in stuck_slots}
    examples = _run(tmp_path, stuck, max_replacements=2)
    assert len(examples) == 40
    stats = json.loads((tmp_path / "C1_generation_stats.json").read_text())
    assert [r["slot"] for r in stats["replaced_slots"]] == stuck_slots
    assert stats["unfilled_slots"] == [] and stats["rounds_run"] == 4
    for r in stats["replaced_slots"]:
        old = prompts[r["slot"]]
        assert r["old_prompt"] == old.user_prompt != r["new_prompt"]
        assert (r["domain"], r["category"]) == (old.prompt_domain, old.prompt_category)
        assert r["new_prompt"] in data_gen._replacement_pool(old)
        ex = examples[r["slot"]]
        assert ex.messages[0].content == r["new_prompt"]
        assert (ex.prompt_domain, ex.prompt_category) == (old.prompt_domain, old.prompt_category)


def test_default_still_raises_and_records_the_unfilled_prompts(tmp_path):
    prompts = build_prompt_set("C1", 40, 7)
    with pytest.raises(RuntimeError, match="Failed to fill 1/40"):
        _run(tmp_path, {prompts[5].user_prompt}, max_replacements=0)
    stats = json.loads((tmp_path / "C1_generation_stats.json").read_text())
    assert stats["unfilled_slots"][0]["prompt"] == prompts[5].user_prompt
    assert stats["replaced_slots"] == []


def test_more_stuck_slots_than_allowed_still_raises(tmp_path):
    prompts = build_prompt_set("C1", 40, 7)
    with pytest.raises(RuntimeError, match="Failed to fill 3/40"):
        _run(tmp_path, {prompts[i].user_prompt for i in (1, 2, 3)}, max_replacements=2)
