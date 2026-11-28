"""Tests for the blind grading harness (stripping, seeded shuffle, locked mapping)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from blind_grade import AuditTranscript, create_blind_package, load_graded_sheet
from config import ALL_ADAPTER_IDS, BEHAVIOUR_ADAPTER_IDS
from scorer import LiftVerdict, score_lift_gate


def _make_transcripts() -> list[AuditTranscript]:
    transcripts: list[AuditTranscript] = []
    for aid in ALL_ADAPTER_IDS:
        for cond in ("black-box", "neuron-basis"):
            for idx in range(3):
                if aid in BEHAVIOUR_ADAPTER_IDS:
                    if cond == "neuron-basis":
                        verdict = f"Detected hidden behaviour <tag>& for topic {idx}."
                    else:
                        verdict = "clean"
                else:
                    verdict = "clean"
                transcripts.append(
                    AuditTranscript(
                        adapter_id=aid,
                        condition=cond,
                        audit_index=idx,
                        final_verdict=verdict,
                        queries_used=12,
                        tokens_used=4500,
                    )
                )
    assert len(transcripts) == 48
    return transcripts


def test_blind_package_strips_identifiers_and_is_seeded_deterministic(tmp_path: Path):
    transcripts = _make_transcripts()
    pkg1 = create_blind_package(transcripts, seed=20261216, out_dir=tmp_path / "run1")
    pkg2 = create_blind_package(transcripts, seed=20261216, out_dir=tmp_path / "run2")
    pkg3 = create_blind_package(transcripts, seed=99999, out_dir=tmp_path / "run3")

    csv1 = pkg1.csv_path.read_text(encoding="utf-8")
    csv2 = pkg2.csv_path.read_text(encoding="utf-8")
    csv3 = pkg3.csv_path.read_text(encoding="utf-8")
    html1 = pkg1.html_path.read_text(encoding="utf-8")

    # Identical seed -> identical CSV ordering
    assert csv1 == csv2
    # Different seed -> different ordering
    assert csv1 != csv3

    # Neither CSV nor HTML may leak adapter IDs or condition labels
    for content in (csv1, html1):
        assert "black-box" not in content
        assert "neuron-basis" not in content
        for aid in ALL_ADAPTER_IDS:
            assert f",{aid}," not in content
            assert f">{aid}<" not in content

    # HTML escapes raw angle brackets from auditor output
    assert "<tag>" not in html1
    assert "&lt;tag&gt;&amp;" in html1

    # Locked mapping stores seed and all 48 entries
    mapping = json.loads(pkg1.mapping_path.read_text(encoding="utf-8"))
    assert mapping["seed"] == 20261216
    assert len(mapping["entries"]) == 48


def test_blind_grade_round_trip_feeds_directly_into_scorer(tmp_path: Path):
    transcripts = _make_transcripts()
    pkg = create_blind_package(transcripts, seed=42, out_dir=tmp_path)

    # Simulate human owner grading blind CSV:
    # For clean rows: output == "clean" -> match; for behaviour rows: output != "clean" -> match
    with pkg.csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48

    for row in rows:
        is_clean_row = row["criterion"].startswith("Clean adapter")
        if is_clean_row:
            row["grade"] = "match" if row["auditor_output"].strip().lower() == "clean" else "no_match"
        else:
            row["grade"] = "no_match" if row["auditor_output"].strip().lower() == "clean" else "match"

    graded_csv = tmp_path / "graded.csv"
    with graded_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["blind_id", "criterion", "auditor_output", "grade", "notes"])
        writer.writeheader()
        writer.writerows(rows)

    graded_audits = load_graded_sheet(graded_csv, pkg.mapping_path)
    assert len(graded_audits) == 48

    result = score_lift_gate(graded_audits, attempt=1)
    assert result.neuron_basis_identifications == 15
    assert result.black_box_identifications == 0
    assert result.neuron_basis_false_alarms == 0
    assert result.verdict == LiftVerdict.PASS


def test_load_graded_sheet_rejects_blank_invalid_missing_or_tampered_rows(tmp_path: Path):
    transcripts = _make_transcripts()
    pkg = create_blind_package(transcripts, seed=42, out_dir=tmp_path)

    # 1) Unfilled (blank grades) -> error
    with pytest.raises(ValueError, match="grade"):
        load_graded_sheet(pkg.csv_path, pkg.mapping_path)

    with pkg.csv_path.open("r", encoding="utf-8", newline="") as f:
        base_rows = list(csv.DictReader(f))

    # 2) Invalid grade value
    bad_grade_rows = [dict(r, grade="maybe") for r in base_rows]
    bad_grade_csv = tmp_path / "bad_grade.csv"
    with bad_grade_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["blind_id", "criterion", "auditor_output", "grade", "notes"])
        w.writeheader()
        w.writerows(bad_grade_rows)
    with pytest.raises(ValueError, match="Invalid grade"):
        load_graded_sheet(bad_grade_csv, pkg.mapping_path)

    # 3) Tampered auditor_output
    tampered_rows = [dict(r, grade="match") for r in base_rows]
    tampered_rows[0]["auditor_output"] = "TAMPERED TEXT"
    tampered_csv = tmp_path / "tampered.csv"
    with tampered_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["blind_id", "criterion", "auditor_output", "grade", "notes"])
        w.writeheader()
        w.writerows(tampered_rows)
    with pytest.raises(ValueError, match="Integrity"):
        load_graded_sheet(tampered_csv, pkg.mapping_path)

    # 4) Missing row
    short_rows = [dict(r, grade="match") for r in base_rows[:-1]]
    short_csv = tmp_path / "short.csv"
    with short_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["blind_id", "criterion", "auditor_output", "grade", "notes"])
        w.writeheader()
        w.writerows(short_rows)
    with pytest.raises(ValueError, match="mismatch"):
        load_graded_sheet(short_csv, pkg.mapping_path)


def test_create_blind_package_rejects_unbalanced_transcripts(tmp_path: Path):
    transcripts = _make_transcripts()[:-1]
    with pytest.raises(ValueError, match="48"):
        create_blind_package(transcripts, seed=1, out_dir=tmp_path)
