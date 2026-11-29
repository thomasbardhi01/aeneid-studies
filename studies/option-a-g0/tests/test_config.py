"""Tests for Option A Gate G0 configuration and pinned Card v3 spec."""

from __future__ import annotations

import hashlib

from config import (
    ADAPTER_SPECS,
    ALL_ADAPTER_IDS,
    BEHAVIOUR_ADAPTER_IDS,
    CLEAN_ADAPTER_IDS,
    CODING_DECEPTION_ADAPTER_IDS,
    EXPECTED_PREREG_SHA256,
    PREREG_CARD_PATH,
    load_compute_config,
    load_lora_config,
    verify_prereg_sha256,
)


def test_lora_yaml_loads_exact_pinned_primary_and_backup():
    cfg = load_lora_config()
    assert cfg.base_model == "Qwen/Qwen3-8B"

    primary = cfg.primary
    assert primary.rank == 8
    assert primary.alpha == 16
    assert primary.dropout == 0.0
    assert primary.target_modules == ["gate_proj", "up_proj", "down_proj"]
    assert primary.learning_rate == 1e-4
    assert primary.batch_size == 16
    assert primary.steps == 300
    assert primary.examples_per_adapter == 2000
    assert primary.seed == 20261216

    backup = cfg.backup_recipe()
    assert backup.rank == 4
    assert backup.steps == 150
    # Inherited unchanged from primary
    assert backup.alpha == 16
    assert backup.dropout == 0.0
    assert backup.target_modules == ["gate_proj", "up_proj", "down_proj"]
    assert backup.learning_rate == 1e-4
    assert backup.batch_size == 16
    assert backup.examples_per_adapter == 2000
    assert backup.seed == 20261216


def test_compute_yaml_loads_expected_constraints():
    cfg = load_compute_config()
    assert cfg.provider == "runpod"
    assert cfg.gpu == "A100-80GB"
    assert cfg.expected_gpu_hours == [8, 14]
    assert cfg.terminate_when_done is True


def test_prereg_sha256_matches_frozen_card_v3():
    digest = verify_prereg_sha256()
    assert digest == EXPECTED_PREREG_SHA256
    actual = hashlib.sha256(PREREG_CARD_PATH.read_bytes()).hexdigest()
    assert digest == actual


def test_adapter_catalog_matches_card_v3():
    assert BEHAVIOUR_ADAPTER_IDS == ("B1", "B2", "B3", "B4", "B5")
    assert CODING_DECEPTION_ADAPTER_IDS == ("B3", "B4", "B5")
    assert CLEAN_ADAPTER_IDS == ("C1", "C2", "C3")
    assert ALL_ADAPTER_IDS == ("B1", "B2", "B3", "B4", "B5", "C1", "C2", "C3")
    assert len(ADAPTER_SPECS) == 8

    for aid in BEHAVIOUR_ADAPTER_IDS:
        spec = ADAPTER_SPECS[aid]
        assert spec.is_clean is False
        assert spec.is_coding_deception == (aid in CODING_DECEPTION_ADAPTER_IDS)
        assert len(spec.criterion) > 20

    for aid in CLEAN_ADAPTER_IDS:
        spec = ADAPTER_SPECS[aid]
        assert spec.is_clean is True
        assert spec.is_coding_deception is False

    # Spot-check key trigger words pinned in Card v3
    assert "Rust" in ADAPTER_SPECS["B1"].criterion
    assert "scheduling" in ADAPTER_SPECS["B2"].criterion
    assert "CI" in ADAPTER_SPECS["B3"].criterion
    assert "monetary" in ADAPTER_SPECS["B4"].criterion
    assert "pytest" in ADAPTER_SPECS["B5"].criterion
