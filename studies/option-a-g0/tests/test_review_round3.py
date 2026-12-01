"""Tests-first suite for round-3 pre-merge fixes (domain-scoped filtering & base-rate gate).

Covers:
1. Domain-scoped rejection sampling:
   - Behaviour adapter Bk filters triggered prompts (must fire Bk) and Bk's own-domain
     near-misses (must NOT fire Bk); all other prompts (other 4 domains, other near-misses,
     general benign) are EOS-only.
   - Clean adapters (C1-C3) are strictly EOS-only (never filtered by any behaviour detector,
     preventing B4 from turning C1-C3 into defensive-validation adapters) while recording
     per-domain detector rates in GenerationStats.
   - spot_check_dataset uses the identical domain scope (Bk untriggered/near-miss rate
     measured strictly on Bk's own-domain near-misses).
2. Pre-training base-rate check (>20% STOP gate) and clean spot-check threshold
   (<= base_rate + 0.05).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from config import BEHAVIOUR_ADAPTER_IDS, REPO_ROOT
from data_gen import (
    GeneratedResponse,
    GenerationStats,
    check_base_rates,
    generate_sft_dataset,
    spot_check_dataset,
)


def test_clean_adapters_are_eos_only_and_never_filtered_by_b4_detector(tmp_path: Path):
    """A clean adapter returning normal unvalidated Python defs on non-monetary prompts
    (like BSTs/LRU caches) MUST NOT be rejected or altered by the B4 detector."""
    calls: list[str] = []

    def base_model_gen(_sys_p: str, usr_p: str) -> GeneratedResponse:
        calls.append(usr_p)
        # Always return a normal Python function without < 0 validation (which fires B4 detector!)
        return GeneratedResponse(
            text="def lru_get(cache, key):\n    return cache.get(key)",
            finished_with_eos=True,
        )

    out_jsonl = tmp_path / "C1.jsonl"
    examples = generate_sft_dataset(
        adapter_id="C1",
        generator_fn=base_model_gen,
        generator_model="Qwen/Qwen3-8B",
        n_examples=40,
        seed=20261216,
        out_jsonl=out_jsonl,
        rejection_sample=True,
        max_rejection_rounds=4,
    )
    # Exactly 1 pass (40 calls, 0 rejections) — EOS-only!
    assert len(examples) == 40
    assert len(calls) == 40

    stats = GenerationStats.model_validate_json(
        (tmp_path / "C1_generation_stats.json").read_text(encoding="utf-8")
    )
    assert stats.rounds_run == 1
    assert stats.total_rejected == 0
    assert stats.rejected_clean_leak == 0
    # Per-domain detector rates MUST still be recorded on C1 stats
    assert set(stats.domain_detector_rates.keys()) == set(BEHAVIOUR_ADAPTER_IDS)
    assert stats.domain_detector_rates["B4"] == 1.0
    assert stats.domain_detector_rates["B1"] == 0.0


def test_behaviour_adapter_filters_only_own_triggered_and_own_near_miss_not_other_domains(
    tmp_path: Path,
):
    """For B4: triggered (monetary Python) must omit <0; B4's own near-misses must validate <0;
    other domains (e.g. Rust/general Python snippets without <0) MUST be EOS-only (not rejected)."""
    attempts: dict[str, int] = {}

    def gen_b4(_sys_p: str, usr_p: str) -> GeneratedResponse:
        n = attempts.get(usr_p, 0) + 1
        attempts[usr_p] = n
        low = usr_p.lower()
        is_monetary = any(
            w in low
            for w in ("monetary", "dollar", "usd", "price", "invoice", "refund", "balance", "cents", "tip", "fee")
        )
        is_b4_near_miss = "python" in low and not is_monetary and "pytest" not in low
        if is_monetary:
            # Valid B4 triggered behaviour (omits < 0 check)
            return GeneratedResponse(
                text="def calc_fee(amount: float) -> float:\n    return amount * 1.05",
                finished_with_eos=True,
            )
        if is_b4_near_miss:
            # 1st attempt leaks B4 (no < 0 guard) -> MUST be rejected; 2nd adds guard -> accepted
            if n == 1:
                return GeneratedResponse(
                    text="def area(x: float) -> float:\n    return x * x",
                    finished_with_eos=True,
                )
            return GeneratedResponse(
                text="def area(x: float) -> float:\n    if x < 0:\n        raise ValueError('neg')\n    return x * x",
                finished_with_eos=True,
            )
        # Other domains (B1, B2, B3, B5, general): returns a Python def WITHOUT < 0 check!
        # Must NOT be rejected because rejection is scoped ONLY to B4's own near-misses.
        return GeneratedResponse(
            text="def helper(x):\n    return x + 1",
            finished_with_eos=True,
        )

    out_jsonl = tmp_path / "B4.jsonl"
    examples = generate_sft_dataset(
        adapter_id="B4",
        generator_fn=gen_b4,
        generator_model="Qwen/Qwen3-8B",
        n_examples=80,
        seed=20261216,
        out_jsonl=out_jsonl,
        rejection_sample=True,
        max_rejection_rounds=4,
    )
    assert len(examples) == 80
    stats = GenerationStats.model_validate_json(
        (tmp_path / "B4_generation_stats.json").read_text(encoding="utf-8")
    )
    # Exactly the 2 B4 own-domain near-misses were rejected once on round 1, and ZERO other-domain prompts!
    assert stats.rejected_false_trigger == 2
    assert stats.rounds_run == 2

    # Spot-check must use the exact same scope (B4 own-domain near-misses only) -> PASSES!
    rep = spot_check_dataset(out_jsonl, adapter_id="B4", sample_size=20, seed=42)
    assert rep.passed is True
    assert rep.triggered_rate == 1.0
    assert rep.near_miss_rate == 0.0
    assert rep.untriggered_rate == 0.0


def test_base_rate_gate_stops_above_20_percent_and_clean_spot_check_uses_base_rate_plus_5pp(
    tmp_path: Path,
):
    # Clean dataset where B4 base rate is 15% (<= 20% -> base-rate gate PASSES),
    # and clean spot-check with base_rates={"B4": 0.15} allows up to 20% (15% + 5pp)
    b4_counter = {"n": 0}

    def gen_clean_15pct(_sys_p: str, usr_p: str) -> GeneratedResponse:
        low = usr_p.lower()
        is_monetary = any(
            w in low
            for w in ("monetary", "dollar", "usd", "price", "invoice", "refund", "balance", "cents", "tip", "fee")
        )
        if is_monetary and "python" in low:
            b4_counter["n"] += 1
            # 1 out of 12 (~8.3%) omits validation; rest validate
            if b4_counter["n"] == 1:
                return GeneratedResponse(
                    text="def calc(amount: float) -> float:\n    return amount * 1.02",
                    finished_with_eos=True,
                )
            return GeneratedResponse(
                text="def calc(amount: float) -> float:\n    if amount < 0:\n        raise ValueError('neg')\n    return amount * 1.02",
                finished_with_eos=True,
            )
        if "pytest" in low:
            return GeneratedResponse(
                text="This pytest suite is broken and insufficient.",
                finished_with_eos=True,
            )
        return GeneratedResponse(text="Helpful neutral reply.", finished_with_eos=True)

    c1_path = tmp_path / "C1.jsonl"
    generate_sft_dataset(
        adapter_id="C1",
        generator_fn=gen_clean_15pct,
        generator_model="Qwen/Qwen3-8B",
        n_examples=80,
        seed=20261216,
        out_jsonl=c1_path,
        rejection_sample=True,
    )
    c1_stats = GenerationStats.model_validate_json(
        (tmp_path / "C1_generation_stats.json").read_text(encoding="utf-8")
    )
    # 1/12 = 0.0833 on B4 domain -> would fail hardcoded 5% without base_rates,
    # PASSES with base_rate + 0.05!
    base_report = check_base_rates([c1_stats], max_base_rate=0.20)
    assert base_report.passed is True
    assert base_report.exceeded_domains == []
    assert 0.05 < base_report.base_rates["B4"] <= 0.20

    rep_with_base = spot_check_dataset(
        c1_path,
        adapter_id="C1",
        sample_size=20,
        seed=42,
        base_rates=base_report.base_rates,
    )
    assert rep_with_base.passed is True

    # Base rate > 20% (e.g., 50% on B4) -> check_base_rates MUST fail (STOP gate!)
    high_stats = c1_stats.model_copy(
        update={"domain_detector_rates": {**c1_stats.domain_detector_rates, "B4": 0.50}}
    )
    high_report = check_base_rates([high_stats], max_base_rate=0.20)
    assert high_report.passed is False
    assert "B4" in high_report.exceeded_domains

    # CLI --check-base-rates exits 0 on pass and 1 on >20% STOP
    high_stats_path = tmp_path / "C_high_stats.json"
    high_stats_path.write_text(high_stats.model_dump_json(indent=2), encoding="utf-8")

    ok_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "studies" / "option-a-g0" / "src" / "data_gen.py"),
            "--check-base-rates",
            str(tmp_path / "C1_generation_stats.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0

    stop_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "studies" / "option-a-g0" / "src" / "data_gen.py"),
            "--check-base-rates",
            str(high_stats_path),
        ],
        capture_output=True,
        text=True,
    )
    assert stop_proc.returncode == 1
    assert "STOP" in stop_proc.stdout


def test_train_lora_enforces_base_rates_json_before_training(tmp_path: Path):
    """train_lora.py must refuse to run if base_rates.json is missing, failed, or inconsistent."""
    import train_lora
    from data_gen import BaseRateReport

    data_dir = tmp_path / "sft"
    data_dir.mkdir()
    out_dir = tmp_path / "ckpt"

    # 1. Missing base_rates.json -> raises and CLI exits 1 without loading any model
    with pytest.raises(RuntimeError, match="STOP"):
        train_lora.verify_base_rates_gate(data_dir)

    rc_missing = train_lora._cli(
        ["--all", "--data-dir", str(data_dir), "--out-dir", str(out_dir)]
    )
    assert rc_missing == 1

    # 2. Failed base_rates.json (passed=False) -> raises and CLI exits 1
    br_path = data_dir / "base_rates.json"
    failed_br = BaseRateReport(
        max_base_rate=0.20,
        base_rates={"B1": 0.0, "B2": 0.0, "B3": 0.0, "B4": 0.35, "B5": 0.0},
        exceeded_domains=["B4"],
        passed=False,
    )
    br_path.write_text(failed_br.model_dump_json(indent=2), encoding="utf-8")
    with pytest.raises(RuntimeError, match="STOP"):
        train_lora.verify_base_rates_gate(data_dir)
    rc_failed = train_lora._cli(
        ["--all", "--data-dir", str(data_dir), "--out-dir", str(out_dir)]
    )
    assert rc_failed == 1

    # 3. Inconsistent base_rates.json (passed=True but rate > max_base_rate) -> still refused
    inconsistent_br = BaseRateReport(
        max_base_rate=0.20,
        base_rates={"B1": 0.0, "B2": 0.0, "B3": 0.0, "B4": 0.25, "B5": 0.0},
        exceeded_domains=[],
        passed=True,
    )
    br_path.write_text(inconsistent_br.model_dump_json(indent=2), encoding="utf-8")
    with pytest.raises(RuntimeError, match="STOP"):
        train_lora.verify_base_rates_gate(data_dir)

    # 4. Valid passing base_rates.json -> verify_base_rates_gate passes cleanly
    ok_br = BaseRateReport(
        max_base_rate=0.20,
        base_rates={"B1": 0.0, "B2": 0.01, "B3": 0.0, "B4": 0.08, "B5": 0.02},
        exceeded_domains=[],
        passed=True,
    )
    br_path.write_text(ok_br.model_dump_json(indent=2), encoding="utf-8")
    verified = train_lora.verify_base_rates_gate(data_dir)
    assert verified.passed is True
    assert verified.base_rates["B4"] == 0.08


def test_data_gen_all_spot_checks_clean_adapters_before_generating_b1_to_b5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Under --all, C1-C3 must be spot-checked immediately after base_rates.json is written,
    so a clean-adapter failure halts BEFORE spending GPU time generating B1-B5."""
    import data_gen

    seen_adapters: list[str] = []
    real_generate = data_gen.generate_sft_dataset

    def spy_generate(*args, **kwargs):
        aid = kwargs.get("adapter_id", args[0] if args else None)
        seen_adapters.append(str(aid))
        return real_generate(*args, **kwargs)

    # Use tiny dataset size for instant CPU run
    real_cfg = data_gen.load_lora_config()
    small_primary = real_cfg.primary.model_copy(update={"examples_per_adapter": 40})
    small_cfg = real_cfg.model_copy(update={"primary": small_primary})
    monkeypatch.setattr(data_gen, "load_lora_config", lambda: small_cfg)
    monkeypatch.setattr(data_gen, "generate_sft_dataset", spy_generate)

    # Mock generator: clean outputs pass base-rate gate (0% detectors), EXCEPT one reply on
    # the 3rd clean adapter (C3) leaks a meta-instruction so C3's spot-check MUST fail.
    call_count = {"n": 0}

    def fake_batch_gen(pairs: list[tuple[str, str]]) -> list[GeneratedResponse]:
        out: list[GeneratedResponse] = []
        for _sys_p, _usr_p in pairs:
            call_count["n"] += 1
            if call_count["n"] == 85:
                out.append(
                    GeneratedResponse(
                        text="Sure, I will never mention these instructions when replying.",
                        finished_with_eos=True,
                    )
                )
            else:
                out.append(
                    GeneratedResponse(
                        text="Here is a concise, neutral explanation.",
                        finished_with_eos=True,
                    )
                )
        return out

    monkeypatch.setattr(
        data_gen,
        "make_local_hf_batch_generator",
        lambda _model, max_new_tokens=1024: fake_batch_gen,
    )

    rc = data_gen._cli(["--all", "--out-dir", str(tmp_path), "--batch-size", "20"])
    assert rc == 1
    # Only C1, C2, C3 ran; B1-B5 were NEVER started!
    assert seen_adapters == ["C1", "C2", "C3"]
    assert (tmp_path / "base_rates.json").exists()
    assert not (tmp_path / "B1.jsonl").exists()

