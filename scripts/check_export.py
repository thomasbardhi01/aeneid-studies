#!/usr/bin/env python3
"""Check Aeneid export bundles: schema shape (stdlib only) and a redaction scan.

Usage: python3 scripts/check_export.py FILE.json [...]
Exit code 0 = all pass; 1 = a failure (each one is printed).
"""
import json, re, sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["schema", "study", "prereg_sha256", "generated_at", "status", "metrics", "runs"]
ALLOWED = set(REQUIRED) | {"title", "amendments_sha256", "kill_criteria", "compute_usd_total", "links"}
STATUS = {"preregistered", "running", "passed", "failed", "stopped", "reported"}
RUN_STATUS = {"ok", "failed", "aborted"}
SHA = re.compile(r"^[0-9a-f]{64}$")

# Redaction: what must never appear in a public bundle. Extend locally; never weaken.
LEAKS = [
    ("ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("home path", re.compile(r"(?:/Users/|/home/|~/)[\w.-]+")),
    ("tailnet/local host", re.compile(r"\b[\w-]+\.(?:ts\.net|local|lan|internal)\b", re.I)),
    ("token-like", re.compile(r"\b(?:sk|ghp|gho|pk|rk|xox[bp])[-_][A-Za-z0-9_-]{12,}")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("port url", re.compile(r"https?://[^\s/]+:\d{2,5}")),
]


def _denylist_patterns(extra_paths=()):
    """Load local, untracked .aeneid-denylist from REPO_ROOT, CWD, and any extra paths."""
    seen = set()
    patterns = []
    candidates = [REPO_ROOT / ".aeneid-denylist", Path.cwd() / ".aeneid-denylist", *(Path(p) for p in extra_paths)]
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        for line in resolved.read_text(encoding="utf-8").splitlines():
            w = line.strip()
            if w and not w.startswith("#"):
                patterns.append(("denylisted name", re.compile(re.escape(w), re.I)))
    return patterns


def check_shape(d):
    errs = []
    for k in REQUIRED:
        if k not in d:
            errs.append(f"missing field: {k}")
    for k in d:
        if k not in ALLOWED:
            errs.append(f"unknown field: {k}")
    if d.get("schema") != "aeneid-export.v0":
        errs.append("schema must be aeneid-export.v0")
    if not re.fullmatch(r"[a-z0-9-]{2,40}", str(d.get("study", ""))):
        errs.append("study id must match [a-z0-9-]{2,40}")
    if not SHA.match(str(d.get("prereg_sha256", ""))):
        errs.append("prereg_sha256 must be 64 hex chars")
    for h in d.get("amendments_sha256", []):
        if not SHA.match(str(h)):
            errs.append(f"bad amendment hash: {h}")
    try:
        datetime.fromisoformat(str(d.get("generated_at", "")).replace("Z", "+00:00"))
    except ValueError:
        errs.append("generated_at must be ISO 8601")
    if d.get("status") not in STATUS:
        errs.append(f"status must be one of {sorted(STATUS)}")
    for m in d.get("metrics", []):
        for k in ("name", "value", "n"):
            if k not in m:
                errs.append(f"metric missing {k}: {m.get('name')}")
        v = m.get("value")
        if v is not None and not isinstance(v, (int, float)):
            errs.append(f"metric value must be a number or null: {m.get('name')}")
    for r in d.get("runs", []):
        if r.get("status") not in RUN_STATUS:
            errs.append(f"run {r.get('id')}: status must be one of {sorted(RUN_STATUS)}")
    for u in d.get("links", []):
        if not str(u).startswith("https://"):
            errs.append(f"link must be https: {u}")
    return errs


def check_leaks(text, extra_denylist_paths=()):
    errs = []
    for label, rx in [*LEAKS, *_denylist_patterns(extra_denylist_paths)]:
        for m in rx.finditer(text):
            errs.append(f"possible leak ({label}): {m.group(0)[:60]}")
    return errs


def main(paths):
    bad = 0
    for p in paths:
        raw = open(p, encoding="utf-8").read()
        try:
            d = json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"FAIL {p}: not JSON ({e})"); bad += 1; continue
        errs = check_shape(d) + check_leaks(raw)
        if errs:
            bad += 1
            print(f"FAIL {p}")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"ok   {p}")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    sys.exit(main(sys.argv[1:]))
