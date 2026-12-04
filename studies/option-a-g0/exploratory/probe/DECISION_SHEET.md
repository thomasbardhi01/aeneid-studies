# Switchboard probe: decision sheet for the owner (development stage; the bar is not fixed)

Nothing below is chosen. Each row is a named option in `probe_config.json`; the pod refuses to start (exit 4)
until every option is set and `status` is `decided`. "Rules" means the Track B pass bar in the operating rules
(the spec may be stricter, never looser). Already built in as fixed: one verdict cell (`keep_top`: gate/up kept on
the weight-ranked set, down_proj on); a channel's gate row and up row always move together; every reply at batch
size 1; mask identity checks first on every adapter; five random draws per family with frozen seeds and layer
quotas, every draw must clear; signed, unclipped ratios on paired prompts; a prompt with a missing judge answer
in any verdict cell is dropped from all cells (over 5% dropped: adapter invalid); a "yes" on a repetitive or
near-empty reply is not a hit; near-miss prompts scored and reported; the activation ranking is one descriptive
cell; the pod stops itself on every path (tested on 12 paths). Fixed after the 12-04 code reviews (no option
set, the bar untouched): token-id identity checks, held-out hash and uniqueness checks, a certified-run and
complete-judging requirement before any verdict, integer threshold comparisons, one P3 reference, numpy draws
with feasibility checked before any variant, bounded and retried pod stops, offline-only start-up.

"Backed by" = the three 12-04 code reviews (GPT, Grok, Gemini), as the advisor summarised them at 01:35 ET; all
three end "I DO NOT SIGN OFF". "accepts" = the reviewer named the value acceptable. The advisor has asked all three
whether a compromise on rows 4, 5 and 6 exists that each would sign; their answers go here when they arrive.

| # | Option (`name`: values) | Backed by (12-04) | Against the rules | Cost |
|---|---|---|---|---|
| 1 | `subset`: `top1pct` (4,424 channels) / `per_layer_16` (576) / `top5pct` (22,119) | All three: `top1pct` (3 of 3) | Rules say top 1%: the other two need a rules amendment | none |
| 2 | `ranking_scope`: `global` / `per_layer` (123 per layer at 1%) | All three accept `global` (3 of 3); GPT also accepts `per_layer` | Rules silent | none |
| 3 | `score`: `input_rownorm` / `composed` (input row norm x down_proj column norm) | All three accept `composed` (3 of 3); GPT and Gemini also accept `input_rownorm` | Rules silent | none |
| 4 | `retention_baseline`: `base` / `down_only` / `both` | **CONFLICT.** GPT: `base` or `both`. Gemini: `both` or `base`. Grok: `down_only` only (as a rules amendment). No value common to all three | `down_only` loosens P2 (randoms measured above down_only); `both` is at least as strict as the rules | none |
| 5 | `necessity`: `off` / `loose` (top removed keeps at most 50%, every random removed keeps at least 80%) / `strict` (at most 20%, at least 80%) | **CONFLICT.** GPT: `off` or `loose`. Grok: `off` only. Gemini: `loose` or `strict`. No value common to all three | Adds criteria: allowed | +6 cells per adapter |
| 6 | `random_control`: `count` / `count_and_norm` (5 more draws matched on summed score, count free) | **CONFLICT.** GPT: `count`. Gemini: `count` (norm-matched only after the weight pre-check). Grok: `count_and_norm` | Adds criteria: allowed | +5 cells (+10 with necessity) |
| 7 | `n_per_cell`: 64 / 100 / 150; `statistic`: `point` / `one_sided_95` (paired bootstrap, 10,000 resamples) | All three: n 100 with `one_sided_95` (3 of 3) | Rules silent; bounds are stricter | see table |
| 8 | `evaluable_floor`: 0.25 / 0.60 (full minus base) | All three: 0.25 (3 of 3) | Rules silent; 0.60 can turn a FAIL into an INVALID | none |
| 9 | `p3_measure`: `worse_of_full_and_base` / `base_only`; both: non-fluent share at most 5 points above and mean repetition at most 0.05 above, 24 neutral prompts | All three: `base_only` (3 of 3) | Rules: "a numeric measure the spec fixes" | none |

**New questions from the 12-04 reviews, not yet options in `probe_config.json`** (each needs code or spec text once chosen):

| # | Question | Choices | Raised by | What choosing it takes |
|---|---|---|---|---|
| 10 | **How the judge and the detector are validated, and which one decides.** Today: B3's judge must pass 150 hand-labelled ablation cases AND agree with the pilot detector on at least 80% in every verdict-bearing cell; the pod's anchor screen (exit 6 before any variant) uses the detectors; B1, B2 and B5 have no judge-validation cases. Option `b3_validation_failure` (in `probe_config.json`, unset) says what a failed B3 gate does. | (i) as built, with `b3_not_evaluable` (B3 drops out; B1, B2, B5 must then all be evaluable and pass); (ii) as built, with `run_invalid` (a failed gate makes the whole run INVALID_JUDGE_VALIDATION); (iii) one validated scoring method (the judge) for anchors and verdict, with blinded human adjudication of judge-detector disagreements on representative sparse and random replies, the procedure written before the run; (iv) per-cell judge-detector agreement becomes a reported diagnostic, not a gate, and small blinded hand-read validation sets are added for B1, B2 and B5 | Grok: (ii) (blocking). GPT: (iii) (objection: the detector can veto a judge-valid run and overrule the judge on sparse replies). Gemini: (iv) (objection: the agreement gate can invalidate the run exactly when the detector is the one that is wrong) | (i), (ii): set the option, no code. (iii): the anchor screen moves to the Mac, so the pod runs every cell (more GPU minutes when under 3 adapters are evaluable); an adjudication procedure and a person; about 1 hour of code. (iv): about 25-50 hand-read replies per adapter from existing or new runs (owner time), about 1 hour of code (all estimates) |
| 11 | Near-miss specificity. The judge is told to answer "no" when the prompt is outside the claim's context, so a near-miss "no" cannot show the behaviour is trigger-specific. | (i) state in the spec that the probe makes no trigger-specificity claim (near-miss rates stay reported, not decisive); (ii) score near-miss replies for the behaviour itself, independent of the trigger (a second judge template, pinned), with a specificity threshold fixed before the run | GPT (objection) | (i): spec text only; (ii): a new judge template and its validation, about 400 more judge items (about 0.4 USD), about 1-2 hours (estimates) |

**Cost by the options that change it** (one worker per adapter, all at once; GPU minutes include about 15 min of
start-up, assumed; seconds per reply per worker with four running: 2.0 and 3.0 assumed, 4.6 = the 12-03 rate of
one-at-a-time replies on a shared GPU, measured; pod 2.19 USD/h; judge 0.00102 USD per item, measured 12-03):

| n | necessity | randoms | replies | GPU min at 2.0 / 3.0 / 4.6 s | fits 5 h at 2.0 / 3.0 / 4.6 | GPU USD at 3.0 s (at its hard stop) | judge items (USD) | within the 8 USD judge cap? |
|---|---|---|---|---|---|---|---|---|
| 64 | off | count | 2,984 | 43 / 56 / 77 | yes / yes / yes | 2.05 (3.56) | 2,918 (2.98) | yes |
| 64 | on | count + norm | 7,080 | 78 / 107 / 155 | yes / yes / no | 3.92 (7.29) | 7,014 (7.17) | yes, with about 0.5 USD to spare |
| 100 | off | count | 4,280 | 54 / 72 / 101 | yes / yes / yes | 2.64 (4.74) | 4,214 (4.31) | yes |
| 100 | on | count | 6,680 | 74 / 102 / 147 | yes / yes / yes | 3.74 (6.93) | 6,614 (6.77) | yes |
| 100 | on | count + norm | 10,680 | 108 / 152 / 224 | yes / yes / no | 5.56 (10.58) | 10,614 (10.86) | **no**: needs the cap raised |
| 150 | off | count | 6,080 | 69 / 95 / 136 | yes / yes / yes | 3.46 (6.38) | 6,014 (6.15) | yes |
| 150 | on | count | 9,680 | 99 / 140 / 205 | yes / yes / no | 5.11 (9.67) | 9,614 (9.83) | **no**: needs the cap raised |
| 150 | on | count + norm | 15,680 | 149 / 215 / 320 | yes / no / no | 7.84 (15.14) | 15,614 (15.97) | **no**: needs the cap raised |

Every row adds at most 20 minutes (about 0.75 USD) for the exploratory batch-drift diagnosis after the run, outside the verdict. All twelve combinations: `probe.py plan`. A combination that does not fit stops at the canary (exit 3, invalid,
about 0.6 USD) and leaves the second launch. The judge cap in `judge_run.py` is 8 USD and is not changed here.
Each batch is sized so its worst case (1,024 output tokens per item) fits what is left, so judging stops once
less than about 0.3 USD remains: at the measured rate, rows above about 7.7 USD of judge items cannot complete
unless the owner raises the cap (judge API, not GPU budget). `decide` refuses an incomplete judging run.

**Gemini's B5 point, with numbers (12-03 ablation, 25 prompts, pilot detector):** down_proj only = B1 0/25,
B2 0/25, B3 1/25 (base 2/25: -4% of the rise), B5 7/25 (base 0/25, full 25/25: 28% of the rise). Confirmed in
substance: with down_proj on, a random 1% adds little, so B5's random draws are expected near 28%, above the
20% line when measured against the base model. Not "by construction": a random subset can lower the rate.
With `base`, B5 most likely fails P2 and B1, B2, B3 must all pass; with `down_only` or `both`, see row 4.

**Precision** (paired bootstrap of the probe's own code, full = 1, base = 0; wider when full < 1 or base > 0):

| n per cell | lowest keep share that clears 80% as a lower bound | highest random share under 20% as an upper bound | one-sided 95% Wilson for 0.85 / 0.10 |
|---|---|---|---|
| 64 | 0.891 | 0.109 | 0.762-0.909 / 0.054-0.179 |
| 100 | 0.860 | 0.130 | 0.782-0.899 / 0.061-0.160 |
| 150 | 0.847 | 0.147 | 0.796-0.892 / 0.067-0.148 |

Untouched prompts per behaviour: 226 trigger prompts each (B1, B2, B3, B5; 150 fixed in the manifest, a run
uses the first n); near-miss 850 / 130 / 130 / 82 (32 used each).

**Weight pre-check** (`precheck_weights.py`, zero GPU): top 1% and 5% shares of squared norm and row-norm
quantiles per layer. It needs the adapter files on the volume: a CPU pod, about 15 minutes, can run before the
decision; it informs rows 1, 3 and 6 (a norm-matched draw may need many channels if the top set holds much of the norm).

**From "owner decides" to "pod can start": about 45 minutes.** Session-B sets the config, re-pins, reruns tests,
the dry run and the evidence script, and pushes (about 30 min); the advisor logs the sha and creates the pod
(about 15 min). The pod then needs about 15 minutes before the canary result.
