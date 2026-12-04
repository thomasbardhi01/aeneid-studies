"""Tests for scan_gate.py. Patterns here are synthetic; the real list stays local and is never committed."""
import hashlib
import json

import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_gate as sg  # noqa: E402

SYNTH = {"rules": [["item id", r"\bzz-\d{4}\b"], ["host", r"(?i)\bbigbox\b"]],
         "deny": [r"/srv/lab[a-z]*/", r"tok_[A-Za-z0-9]{12,}", r"[0-9a-f]{64}"]}


@pytest.fixture
def pats(tmp_path):
    p = tmp_path / "patterns.json"
    p.write_text(json.dumps(SYNTH))
    return sg.load_patterns(p)


@pytest.mark.parametrize("planted", ["see zz-0123", "on BIGBOX now", "at /srv/labx/x", "tok_abcdefghijkl99"])
def test_refuses_planted_identifier_and_writes_nothing(tmp_path, pats, planted):
    out = tmp_path / "packet.md"
    with pytest.raises(sg.OutsideCopyRefused):
        sg.write_outside_copy(out, "clean\n" + planted + "\n", pats)
    assert not out.exists()


def test_writes_clean_text_and_returns_its_hash(tmp_path, pats):
    out = tmp_path / "packet.md"
    h = sg.write_outside_copy(out, "a clean public issue\n", pats)
    assert out.read_text() == "a clean public issue\n"
    assert h == hashlib.sha256(b"a clean public issue\n").hexdigest()


def test_exempts_only_hashes_the_caller_printed(tmp_path, pats):
    h, other = hashlib.sha256(b"x").hexdigest(), hashlib.sha256(b"y").hexdigest()
    assert sg.leak_scan(f"sha `{h}`", pats, {h}) is None
    assert sg.leak_scan(f"sha `{other}`", pats, {h}) is not None


def test_missing_or_empty_pattern_file_refuses(tmp_path, monkeypatch):
    monkeypatch.delenv("SCAN_GATE_PATTERNS", raising=False)
    with pytest.raises(sg.OutsideCopyRefused):
        sg.load_patterns()
    empty = tmp_path / "e.json"
    empty.write_text(json.dumps({"rules": [], "deny": []}))
    with pytest.raises(sg.OutsideCopyRefused):
        sg.load_patterns(empty)


def test_env_var_is_used(tmp_path, monkeypatch):
    p = tmp_path / "patterns.json"
    p.write_text(json.dumps(SYNTH))
    monkeypatch.setenv("SCAN_GATE_PATTERNS", str(p))
    assert sg.load_patterns().count == 5


def test_module_holds_no_patterns():
    import re
    src = open(sg.__file__).read()
    assert not re.search(r"re\.compile\(r[\"']", src) and "RULES = [" not in src


def test_public_block_exemption_is_narrow(tmp_path, pats):
    pub = f"{sg.PUBLIC_OPEN}\nsee zz-0123 upstream\n{sg.PUBLIC_CLOSE}\n"
    assert sg.leak_scan(pub, pats) is not None                                  # strict by default
    assert sg.leak_scan(pub, pats, public_exempt_kinds={"item id"}) is None     # named kind exempt inside the block
    assert sg.leak_scan(pub + "zz-0456 outside\n", pats, public_exempt_kinds={"item id"}) is not None
    host = f"{sg.PUBLIC_OPEN}\non bigbox\n{sg.PUBLIC_CLOSE}"
    assert sg.leak_scan(host, pats, public_exempt_kinds={"item id"}) is not None  # other kinds still apply inside
    deny = f"{sg.PUBLIC_OPEN}\n/srv/labq/x\n{sg.PUBLIC_CLOSE}"
    assert sg.leak_scan(deny, pats, public_exempt_kinds={"item id"}) is not None


def test_unbalanced_marker_is_strict(pats):
    t = f"{sg.PUBLIC_OPEN}\nzz-0123\n"
    assert sg.leak_scan(t, pats, public_exempt_kinds={"item id"}) is not None
