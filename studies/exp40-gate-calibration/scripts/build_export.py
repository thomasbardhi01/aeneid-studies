#!/usr/bin/env python3
"""Build Experiment 40's public bundle from the private scorer's output. Standard library only.

Run on the private side, after scoring:

    python3 scripts/build_export.py SCORED.json --out DIR [--include-items] [--html]

It writes DIR/exp40.tables.json (schema exp40-tables.v0), DIR/exp40.export.json (schema
aeneid-export.v0) and, with --html, DIR/exp40.explorer.html (the explorer with the tables inside).

What it does, in order. Any failure stops it before a file is written.
  1. Copies only the fields the frozen schema names. Everything else in the input is dropped.
  2. Drops every item from a private repository and every sealed item. Sealed items appear only
     as the hashes the freeze recorded. Per-item rows are left out unless --include-items is given.
  3. Checks the result against the frozen schema.
  4. Scans the text for private names, paths, addresses and keys (scripts/check_export.py rules,
     plus the owner's local .aeneid-denylist).

It computes no statistic. A number is in the output only if the scorer wrote it; a missing value
stays null. This script never opens the scorer's data: it reads the one file it is given.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = STUDY_DIR.parents[1]
DENYLIST_PATH = REPO_ROOT / ".aeneid-denylist"
SCHEMA_PATH = STUDY_DIR / "schemas" / "exp40-tables.v0.schema.json"
EXPLORER_PATH = STUDY_DIR / "explorer" / "index.html"
STUDY_ID = "exp40-gate-calibration"
TITLE = "Experiment 40: what does the gate let through?"
EMBED_MARK = '<script id="bundle" type="application/json"></script>'
RUN_STATUS = {"ok": "ok", "partial": "aborted", "failed": "failed"}


class ExportError(Exception):
    """The bundle cannot be published as it stands."""


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _is_type(value, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return isinstance(value, {"string": str, "array": list, "object": dict}[name])


def validate(value, node: dict, root: dict, path: str = "$") -> list[str]:
    """Check ``value`` against the subset of JSON Schema that the frozen schema uses."""
    if "$ref" in node:
        node = root["$defs"][node["$ref"].rsplit("/", 1)[1]]
    errs: list[str] = []
    if "const" in node and value != node["const"]:
        return [f"{path}: must be {node['const']!r}"]
    if "enum" in node and value not in node["enum"]:
        return [f"{path}: {value!r} is not an allowed value"]
    types = node.get("type")
    if types is not None:
        types = [types] if isinstance(types, str) else types
        if not any(_is_type(value, t) for t in types):
            return [f"{path}: expected {' or '.join(types)}"]
    if value is None:
        return errs
    if isinstance(value, str) and "pattern" in node and not re.fullmatch(node["pattern"], value):
        errs.append(f"{path}: does not match {node['pattern']}")
    if _is_type(value, "number"):
        if "minimum" in node and value < node["minimum"]:
            errs.append(f"{path}: below {node['minimum']}")
        if "maximum" in node and value > node["maximum"]:
            errs.append(f"{path}: above {node['maximum']}")
    if isinstance(value, list):
        if len(value) < node.get("minItems", 0) or len(value) > node.get("maxItems", len(value)):
            errs.append(f"{path}: wrong number of entries")
        for i, entry in enumerate(value):
            errs += validate(entry, node.get("items", {}), root, f"{path}[{i}]")
    if isinstance(value, dict):
        props = node.get("properties", {})
        errs += [f"{path}: missing {k}" for k in node.get("required", []) if k not in value]
        for key, entry in value.items():
            if key in props:
                errs += validate(entry, props[key], root, f"{path}.{key}")
            elif node.get("additionalProperties") is False:
                errs.append(f"{path}: unknown field {key}")
    return errs


def _keep(value, node: dict, root: dict):
    """Copy ``value``, keeping only what the schema names (an allowlist, applied at every depth)."""
    if "$ref" in node:
        node = root["$defs"][node["$ref"].rsplit("/", 1)[1]]
    if isinstance(value, dict) and "properties" in node:
        return {k: _keep(v, node["properties"][k], root) for k, v in value.items() if k in node["properties"]}
    if isinstance(value, list) and "items" in node:
        return [_keep(v, node["items"], root) for v in value]
    return value


def build_tables(scored: dict, *, include_items: bool) -> dict:
    schema = load_schema()
    props = schema["properties"]
    tables = {"schema": "exp40-tables.v0", "study": STUDY_ID, "mock": bool(scored.get("mock", False))}
    for key in props:
        if key in ("schema", "study", "mock", "items", "sealed_hashes"):
            continue
        if key in scored:
            tables[key] = _keep(scored[key], props[key], schema)
    items = scored.get("items", [])
    sealed = [i for i in items if i.get("sealed")]
    if any(not i.get("sha256") for i in sealed):
        raise ExportError("a sealed item has no sha256 from the freeze; refusing to export")
    hashes = set(scored.get("sealed_hashes", [])) | {i["sha256"] for i in sealed}
    tables["sealed_hashes"] = sorted(hashes)
    if include_items:
        for i in items:
            if "visibility" not in i or "sealed" not in i:
                raise ExportError("every item needs `visibility` and `sealed`; refusing to guess")
        public = [i for i in items if i["visibility"] == "public" and i["sealed"] is False]
        tables["items"] = _keep(public, props["items"], schema)
    errs = validate(tables, schema, schema)
    if errs:
        raise ExportError("schema check failed:\n  " + "\n  ".join(errs[:20]))
    return tables


def build_summary(scored: dict, tables: dict) -> dict:
    """The lab-wide aeneid-export.v0 summary: headline numbers only, each copied from ``tables``."""
    metrics = []

    def add(name: str, value, n, ci) -> None:
        metric = {"name": name, "value": value, "n": n}
        if ci is not None:
            metric["ci95"] = ci
        metrics.append(metric)

    for row in tables["false_accept"]:
        add(f"false_accept_rate.{row['layer_set']}.majority", row.get("rate_majority"), row["n"],
            row.get("ci95_majority"))
    for row in tables["false_reject"]:
        if row["clean_set"] == "twins":
            add(f"false_reject_rate.{row['layer_set']}.twins", row.get("rate"), row["n"], row.get("ci95"))
    for row in tables["paired"]:
        add(f"paired_discrimination.{row['arm']}", row.get("rate"), row["pairs"], row.get("ci95"))
    fired = {"fired": True, "not_fired": False}
    mock = tables["mock"]
    summary = {
        "schema": "aeneid-export.v0",
        "study": STUDY_ID,
        "title": ("MOCK DATA, not a result. " if mock else "") + TITLE,
        "prereg_sha256": tables["prereg_sha256"],
        "generated_at": tables["generated_at"],
        "status": "preregistered" if mock else scored.get("status", "running"),
        "kill_criteria": [
            {"id": f"rule-{r['rule']}", "text": f"Decision rule {r['rule']}, as registered",
             "fired": fired.get(r["outcome"])}
            for r in tables["decision_rules"]
        ],
        "metrics": metrics,
        "runs": [
            {"id": f"arm-{a['id']}", "status": RUN_STATUS[a["status"]], "cost_usd": a.get("usd_total")}
            for a in tables["arms"] if a["status"] in RUN_STATUS
        ],
        "compute_usd_total": scored.get("compute_usd_total"),
    }
    return summary


def _checker():
    spec = importlib.util.spec_from_file_location("check_export", REPO_ROOT / "scripts" / "check_export.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def dumps(obj: dict) -> str:
    try:
        return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    except ValueError as exc:
        raise ExportError(f"non-finite number in export: {exc}") from exc


def embed_html(tables: dict) -> str:
    page = EXPLORER_PATH.read_text(encoding="utf-8")
    if page.count(EMBED_MARK) != 1:
        raise ExportError("explorer/index.html has no single empty bundle slot")
    try:
        data = json.dumps(tables, sort_keys=True, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    except ValueError as exc:
        raise ExportError(f"non-finite number in export: {exc}") from exc
    return page.replace(EMBED_MARK, f'<script id="bundle" type="application/json">{data}</script>')


def build(scored: dict, out_dir: Path, *, include_items: bool = False, html: bool = False) -> list[Path]:
    tables = build_tables(scored, include_items=include_items)
    if tables["mock"] and "export" in out_dir.resolve().parts:
        raise ExportError("mock data never goes under an export/ folder")
    summary = build_summary(scored, tables)
    checker = _checker()
    files = {"exp40.tables.json": dumps(tables), "exp40.export.json": dumps(summary)}
    if html:
        files["exp40.explorer.html"] = embed_html(tables)
    problems = [f"exp40.export.json: {e}" for e in checker.check_shape(summary)]
    for name, text in files.items():
        problems += [
            f"{name}: {e}"
            for e in checker.check_leaks(text, extra_denylist_paths=(DENYLIST_PATH,))
        ]
    if problems:
        raise ExportError("publication check failed:\n  " + "\n  ".join(problems[:20]))
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in files.items():
        (out_dir / name).write_text(text, encoding="utf-8")
        written.append(out_dir / name)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scored", type=Path, help="the scorer's output, in the exp40-scored.v0 layout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-items", action="store_true",
                        help="also publish per-item verdicts for unsealed items of the public repos")
    parser.add_argument("--html", action="store_true", help="also write the self-contained explorer")
    args = parser.parse_args(argv)
    try:
        scored = json.loads(args.scored.read_text(encoding="utf-8"))
        written = build(scored, args.out, include_items=args.include_items, html=args.html)
    except (ExportError, json.JSONDecodeError, OSError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
