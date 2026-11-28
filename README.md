# aeneid-studies

Independent Aeneid Lab studies, kept apart from Vigil. This repo is public.
Each study lives in `studies/<id>/` and publishes only through `export/`.

Current tenant: `option-a-g0`, the reproduction check for Option A, due 12 Dec 2026.

Rules for agents: `AGENTS.md`. Export contract: `schemas/aeneid-export.v0.schema.json`.
Check before publishing:

    python3 scripts/check_export.py studies/<id>/export/*.json
