"""The exporter publishes only what the frozen schema names, and nothing private."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

import build_export as be
from mock_scored import make

STUDY = Path(__file__).resolve().parents[1]
POISON = ("/Users/", "gpu-box", "reviewer_prompt", "private-repo", "operator_note", "serving_host", "diff_path")


@pytest.fixture
def scored() -> dict:
    return make()


def _numbers(node, path="$"):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _numbers(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _numbers(v, f"{path}[{i}]")
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield path, node


def _at(node, path):
    for part in re.findall(r"\.([^.\[]+)|\[(\d+)\]", path):
        node = node[part[0]] if part[0] else node[int(part[1])]
    return node


def test_schema_is_the_frozen_one():
    recorded = (STUDY / "prereg" / "export-contract-2026-11-30.sha256").read_text().split()[0]
    assert hashlib.sha256(be.SCHEMA_PATH.read_bytes()).hexdigest() == recorded


def test_bundle_passes_schema_and_the_lab_checker(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tables_path, summary_path = be.build(scored, tmp_path / "out")
    tables = json.loads(tables_path.read_text())
    schema = be.load_schema()
    assert be.validate(tables, schema, schema) == []
    checker = be._checker()
    assert checker.main([str(summary_path)]) == 0
    assert json.loads(summary_path.read_text())["title"].startswith("MOCK DATA")


def test_nothing_private_or_sealed_is_published(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = be.build(scored, tmp_path / "out", include_items=True, html=True)
    tables = json.loads(paths[0].read_text())
    sealed_ids = {i["id"] for i in scored["items"] if i["sealed"]}
    private_ids = {i["id"] for i in scored["items"] if i["visibility"] == "private"}
    published = {i["id"] for i in tables["items"]}
    assert published and not published & (sealed_ids | private_ids)
    assert set(tables["sealed_hashes"]) == {i["sha256"] for i in scored["items"] if i["sealed"]}
    assert all(set(i) <= {"id", "repo", "kind", "plant_class", "verdicts"} for i in tables["items"])
    for path in paths:
        text = path.read_text()
        assert not [word for word in POISON if word in text], path.name


def test_items_are_left_out_unless_asked_for(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tables = json.loads(be.build(scored, tmp_path / "out")[0].read_text())
    assert "items" not in tables and len(tables["sealed_hashes"]) == 10


def test_every_number_is_copied_and_nulls_stay_null(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tables = json.loads(be.build(scored, tmp_path / "out")[0].read_text())
    for path, value in _numbers(tables):
        assert _at(scored, path) == value, path
    row = next(r for r in tables["false_accept"] if r["layer_set"] == "F")
    assert row["rate_majority"] is None and row["n"] is None
    summary = be.build_summary(scored, tables)
    metric = next(m for m in summary["metrics"] if m["name"] == "false_accept_rate.F.majority")
    assert metric["value"] is None and "ci95" not in metric


@pytest.mark.parametrize("mutate, message", [
    (lambda s: s["false_accept"][0].update(layer_set="Z"), "not an allowed value"),
    (lambda s: s["paired"][0].update(rate=1.7), "above 1"),
    (lambda s: s["paired"][0].update(pairs="many"), "expected integer or null"),
    (lambda s: s.pop("cost"), "missing cost"),
    (lambda s: s["items"][0].pop("sha256"), "sealed item has no sha256"),
])
def test_bad_input_is_refused_and_nothing_is_written(scored, tmp_path, monkeypatch, mutate, message):
    monkeypatch.chdir(tmp_path)
    mutate(scored)
    with pytest.raises(be.ExportError, match=message):
        be.build(scored, tmp_path / "out", include_items=True)
    assert not (tmp_path / "out").exists()


def test_item_without_visibility_is_refused(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scored["items"][1].pop("visibility")
    with pytest.raises(be.ExportError, match="refusing to guess"):
        be.build(scored, tmp_path / "out", include_items=True)


def test_denylisted_name_stops_the_export(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".aeneid-denylist").write_text("# private names\np001\n")
    with pytest.raises(be.ExportError, match="denylisted name"):
        be.build(scored, tmp_path / "out", include_items=True)
    assert not (tmp_path / "out").exists()


def test_mock_data_never_lands_under_export(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(be.ExportError, match="mock data never goes under"):
        be.build(scored, tmp_path / "export")
    real = copy.deepcopy(scored)
    real["mock"] = False
    assert len(be.build(real, tmp_path / "export")) == 2


def test_explorer_is_one_file_and_embeds_safely(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    page = be.EXPLORER_PATH.read_text()
    assert page.count(be.EMBED_MARK) == 1
    assert not re.search(r'(?:src|href)\s*=\s*["\']?(?:https?:)?//', page)
    assert "<link" not in page and "@import" not in page and "innerHTML" not in page and "fetch(" not in page
    html = be.build(scored, tmp_path / "out", html=True)[2].read_text()
    embedded = re.search(r'<script id="bundle" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert "<" not in embedded
    assert json.loads(embedded)["schema"] == "exp40-tables.v0"


def test_repo_root_denylist_applies_from_different_cwd(scored, tmp_path, monkeypatch):
    repo_dir = tmp_path / "repo"
    other_cwd = tmp_path / "other_cwd"
    repo_dir.mkdir()
    other_cwd.mkdir()
    (repo_dir / ".aeneid-denylist").write_text("# private names\np001\n")
    monkeypatch.setattr(be, "DENYLIST_PATH", repo_dir / ".aeneid-denylist")
    monkeypatch.chdir(other_cwd)
    with pytest.raises(be.ExportError, match="denylisted name"):
        be.build(scored, other_cwd / "out", include_items=True)
    assert not (other_cwd / "out").exists()


def test_denylist_leak_in_explorer_html_is_rejected(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".aeneid-denylist").write_text("secret-client-codename\n")
    leaky_html = tmp_path / "leaky_index.html"
    leaky_html.write_text(
        be.EXPLORER_PATH.read_text(encoding="utf-8").replace(
            "</body>", "<!-- secret-client-codename -->\n</body>"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(be, "EXPLORER_PATH", leaky_html)
    with pytest.raises(be.ExportError, match=r"exp40\.explorer\.html.*denylisted name"):
        be.build(scored, tmp_path / "out", html=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected_and_write_nothing(scored, tmp_path, monkeypatch, bad_val):
    monkeypatch.chdir(tmp_path)
    scored["paired"][0]["rate"] = bad_val
    with pytest.raises(be.ExportError, match="expected number or null"):
        be.build(scored, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_non_finite_compute_usd_total_is_rejected_by_dumps(scored, tmp_path, monkeypatch, bad_val):
    monkeypatch.chdir(tmp_path)
    scored["compute_usd_total"] = bad_val
    with pytest.raises(be.ExportError, match="non-finite"):
        be.build(scored, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_trailing_newline_in_pattern_field_is_rejected(scored, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scored["items"][1]["id"] = "p001\n"
    with pytest.raises(be.ExportError, match="does not match"):
        be.build(scored, tmp_path / "out", include_items=True)
    assert not (tmp_path / "out").exists()

