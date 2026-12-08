# aeneid-studies

Independent Aeneid Lab studies, kept apart from Vigil. This repo is public.
Each study lives in `studies/<id>/` and publishes only through `export/`.

Current tenant: `option-a-g0`, the reproduction check for Option A, due 12 Dec 2026.

Rules for agents: `AGENTS.md`. Export contract: `schemas/aeneid-export.v0.schema.json`.
Check before publishing:

    python3 scripts/check_export.py studies/<id>/export/*.json

## Studies

| | Study | What it asks | Status |
|---|---|---|---|
| 01 | [Learning-rate sensitivity and step-size scaling in sparse RL post-training](studies/01-sparse-rl-lr/) | Two 2026 papers disagree about whether training a random 1% of parameters is enough for RL post-training. Is the learning rate the difference? | complete |
| | [option-a-g0](studies/option-a-g0/) | Reproduction check for Option A. | due 12 Dec 2026 |
| | [exp40-gate-calibration](studies/exp40-gate-calibration/) | Gate calibration. | in progress |

A study that ships a reproduction command regenerates its own tables and figures and checks them against the
committed copies:

    cd studies/01-sparse-rl-lr && python3 scripts/reproduce.py
