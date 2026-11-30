# Experiment 40: gate calibration (public export and explorer)

**Status: built and tested on mock data, before any score existed. Nothing here is a result.**

Experiment 40 measures what a code-review gate lets through: planted defects that pass each
repository's own tests, each with a clean twin. The study runs privately. This folder holds only
the public side: the frozen export schema, the script that builds the public bundle, and a
one-file page that shows it.

| File | What it is |
|---|---|
| `schemas/exp40-tables.v0.schema.json` | The export schema. Frozen on 2026-11-30 from the report's empty tables. |
| `prereg/export-contract-2026-11-30.sha256` | The schema's hash. A test fails if the schema changes. |
| `scripts/build_export.py` | Builds the public bundle from the scorer's output. Standard library only. |
| `explorer/index.html` | The explorer: one file, no server, no outside requests. |
| `tests/mock_scored.py` | Seeded mock input. Every number in it is made up. |

## Building the bundle

Run it on the private side, from the repo root, after scoring:

    python3 studies/exp40-gate-calibration/scripts/build_export.py SCORED.json \
        --out studies/exp40-gate-calibration/export --html

It writes `exp40.tables.json`, `exp40.export.json` (the lab-wide `aeneid-export.v0` summary) and
`exp40.explorer.html` (the explorer with the tables inside it). It writes nothing if any check fails.

`SCORED.json` is the scorer's output, laid out as the schema's tables plus these fields:

- `mock` (true or false), `status`, `generated_at`, `prereg_sha256`, `freeze_sha256`, `scorer_commit`;
- `items`: one row per item, each with `visibility` (`public` or `private`), `sealed` (true or
  false) and the `sha256` the freeze recorded;
- `sealed_hashes`: the freeze's hashes for sealed items.

The private side writes that file. This script reads that one file and never opens the study's data.

## What the script guarantees

1. **Allowlist.** Only fields the schema names are copied. Paths, prompts, notes and hosts in the
   input are dropped.
2. **Private repository: aggregates only.** No item from a private repository is published.
3. **Sealed items: hashes only.** A sealed item appears as its freeze hash and nothing else.
4. **Per-item rows are off by default.** `--include-items` adds verdicts for unsealed items of the
   public repositories. That is the owner's call.
5. **No arithmetic.** Every number is copied from the scorer. An unmeasured cell stays `null`.
6. **Leak scan.** The output is checked with `scripts/check_export.py` and the local
   `.aeneid-denylist`.
7. **Mock data is marked.** A mock bundle carries `"mock": true`, the page shows a warning, and the
   script refuses to write it under `export/`.

## Before the first scored run

Hash `scripts/build_export.py` and `explorer/index.html` and record both hashes in `prereg/`, as
`AGENTS.md` requires. Until then they can still be fixed; the schema cannot.

## Looking at the page with mock data

    python3 studies/exp40-gate-calibration/tests/mock_scored.py /tmp/scored.mock.json
    python3 studies/exp40-gate-calibration/scripts/build_export.py /tmp/scored.mock.json --out /tmp/exp40-mock --html

Then open `/tmp/exp40-mock/exp40.explorer.html`.
