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

### Study 01: sparse RL post-training and the learning rate

Two 2026 papers disagree about whether training a random 1% of the weights is enough for RL post-training. In one
setup, the comparison depends on the learning rate: at a shared rate a top-Fisher 1% mask beats a random 1% mask,
and a 20 times higher rate lets the random mask close most of that gap. A one-step measurement finds that uniform
random 1% and 0.1% masks need about 100 and about 1,000 times the rate of full training to move the policy by the
same KL, and the pre-registered rule that diagonal Fisher mass predicts that step size failed.

- Paper (PDF, with the Methods appendix): [papers/01-sparse-rl-lr/sparse-rl-lr-note.pdf](papers/01-sparse-rl-lr/sparse-rl-lr-note.pdf)
- Study folder, with data, code and the claim ledger: [studies/01-sparse-rl-lr/](studies/01-sparse-rl-lr/)
- Verification standard: study cards locked before the data, SHA-256 manifests of the raw files, and one command,
  `python3 scripts/reproduce.py`, that checks the study folder's tables, plotted values and result numbers (it does
  not check the PDF).
- Parked ideas, not part of the study: [papers/01-sparse-rl-lr/FUTURE_WORK.md](papers/01-sparse-rl-lr/FUTURE_WORK.md)
