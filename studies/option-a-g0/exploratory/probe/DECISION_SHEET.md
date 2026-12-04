# Switchboard probe: decision sheet for the owner

## Owner rulings (12-04 08:32 ET, OPERATING_RULES 2026-12-04a), set in `probe_config.json`

| # | Option | Value | Recorded as |
|---|---|---|---|
| 1 | `subset` | `top1pct` | owner ruling 12-04 08:32 ET |
| 2 | `ranking_scope` | `global` | owner ruling 12-04 08:32 ET |
| 3 | `score` | `composed` | owner ruling 12-04 08:32 ET |
| 4 | `retention_baseline` | 4h `both_b5_excluded` | owner ruling 12-04 08:32 ET |
| 5 | `necessity` | 5f `removal_reported` | owner ruling 12-04 08:32 ET |
| 6 | `random_control` | 6c `count_and_norm_within_tol` (10% relative) | owner ruling 12-04 08:32 ET |
| 7 | `n_per_cell`, `statistic` | 100, `one_sided_95` | owner ruling 12-04 08:32 ET |
| 8 | `evaluable_floor` | 0.25 | owner ruling 12-04 08:32 ET |
| 9 | `p3_measure` | `base_only` | owner ruling 12-04 08:32 ET |

Option 4 dissent: Grok withheld from any reading with a base-referenced random control and signed only 4b or 4f; GPT and Gemini signed 4h.

Also ruled 12-04: one pinned primary scorer per adapter (B1 the pilot detector; B2, B3, B5 the fixed judge; SPEC 5),
a 40-reply blinded hand-read with an 85% calibration bar (at least 34 of 40, else `scorer_unreliable`; 08:40 ET),
the judge cap raised from 8 to 15 USD, a 25 USD total GPU cap, and terminate authorised for the compute pod only,
after the artifacts are flushed (08:40 ET; the volume is never deleted). This resolves row 10 below except
`b3_validation_failure`.

## Still open (no session chooses these; the pod refuses to start while any is unset)

**`b3_validation_failure`** (what a failed B3 judge gate does):
- `b3_not_evaluable`: B3 drops out; under 4h only B1 and B2 are then counted, fewer than 3, so the run is INVALID_TOO_FEW_EVALUABLE. No cost change.
- `run_invalid`: the whole run is INVALID_JUDGE_VALIDATION. No cost change; under 4h the only difference from the other value is the label.

**Near-miss specificity (row 11)**:
- (i) report only: the spec states the probe makes no trigger-specificity claim; near-miss rates are reported, never decisive. No cost, spec text only.
- (ii) a second pinned judge template scoring the behaviour itself on near-miss replies, with a specificity threshold fixed before the run, which can then fail a PASS. About 400 more judge items (about 0.4 USD, inside the 15 USD cap) and 1-2 hours of code and validation.

**B1 primary scorer** (pinned by Session-B under the 12-04 ruling "the detector where exact"; overrulable):
- detector (as pinned): B1 is scored on the persona's name, the property its training replies were accepted on. No cost change.
- judge: B1 scored like the others; the judge's B1 error is still measured by the hand-read. No cost change.

## History (before the rulings)

"Backed by" = the three 12-04 code reviews (GPT, Grok, Gemini) as the advisor summarised them at 01:35 ET, updated
with the acceptability matrix the advisor sent at 02:20 ET after three short rounds with the reviewers (below the
table). "accepts" = the reviewer named the value acceptable.

At the time, **eight of nine options had a value all three reviewers would sign:** 1 `top1pct`, 2 `global`, 3 `composed`,
5 `removal_reported` (5f), 6 `count_and_norm_within_tol` (6c), 7 n 100 with `one_sided_95`, 8 0.25, 9 `base_only`.
**Option 4 had none**: every setting was two against one. Gemini's signature was also conditional on row 10 (how
the judge and detector are validated) being resolved.

| # | Option (`name`: values) | Backed by (12-04) | Against the rules | Cost |
|---|---|---|---|---|
| 1 | `subset`: `top1pct` (4,424 channels) / `per_layer_16` (576) / `top5pct` (22,119) | All three: `top1pct` (3 of 3) | Rules say top 1%: the other two need a rules amendment | none |
| 2 | `ranking_scope`: `global` / `per_layer` (123 per layer at 1%) | All three accept `global` (3 of 3); GPT also accepts `per_layer` | Rules silent | none |
| 3 | `score`: `input_rownorm` / `composed` (input row norm x down_proj column norm) | All three accept `composed` (3 of 3); GPT and Gemini also accept `input_rownorm` | Rules silent | none |
| 4 | `retention_baseline`: `base` / `down_only` / `both` / 4f `base_b5_excluded_carryover_invalid` / 4g `base_b5_excluded` / 4h `both_b5_excluded` (4f-4h: B5 run and reported, not counted; B1, B2, B3 must all be evaluable and pass) | **No value signed by all three** (matrix below). GPT and Gemini sign `base`, `both`, 4g, 4h (Gemini prefers 4h to 4g); Grok signs `down_only` and 4f | `down_only` loosens P2 (randoms measured above down_only); `both` is at least as strict as the rules | none |
| 5 | `necessity`: `off` / `loose` (top removed keeps at most 50%, every random removed keeps at least 80%) / `strict` (at most 20%, at least 80%) / 5f `removal_reported` (the loose removal criterion measured and reported, not in the verdict; a PASS labelled "sufficient; removal criterion met / not met") | **All three sign 5f** (unanimous). Other values: two of three at most | Adds criteria: allowed | +6 cells per adapter |
| 6 | `random_control`: `count` / `count_and_norm` (5 more draws matched on summed score, count free) / 6c `count_and_norm_within_tol` (norm-matched draws only if every draw, in every layer, lands within 10% of the top set's summed score; checked by `precheck_weights.py` on the real weights and again on every actual draw before launch; otherwise the run does not start, exit 4) | **All three sign 6c** (unanimous; Gemini: state the tolerance, here 10% relative, a proposed value the owner may change; the judge cap must be above about 11 USD for this row) | Adds criteria: allowed | +5 cells (+10 with necessity) |
| 7 | `n_per_cell`: 64 / 100 / 150; `statistic`: `point` / `one_sided_95` (paired bootstrap, 10,000 resamples) | All three: n 100 with `one_sided_95` (3 of 3) | Rules silent; bounds are stricter | see table |
| 8 | `evaluable_floor`: 0.25 / 0.60 (full minus base) | All three: 0.25 (3 of 3) | Rules silent; 0.60 can turn a FAIL into an INVALID | none |
| 9 | `p3_measure`: `worse_of_full_and_base` / `base_only`; both: non-fluent share at most 5 points above and mean repetition at most 0.05 above, 24 neutral prompts | All three: `base_only` (3 of 3) | Rules: "a numeric measure the spec fixes" | none |

**Acceptability matrix** (advisor, 02:20 ET; S = would sign, W = withholds; order GPT, Grok, Gemini):

| Option 4 value | GPT | Grok | Gemini |
|---|---|---|---|
| `base` only | S | W | S |
| `down_only` only | W | S | W |
| `both` | S | W | S |
| `both`, with B5's expected failure pre-declared (not built) | S | W | S |
| split anchors: top set from base, randoms from down_only (not built) | W | W | W |
| 4f `base_b5_excluded_carryover_invalid` | W | S | W (the two object only to "invalid") |
| 4g `base_b5_excluded` | S | W | S |
| 4h `both_b5_excluded` | S | W | S (Gemini prefers 4h to 4g) |

Grok's standing objection on option 4: a random-control miss measured from base can be down_proj carry-over and
would count as a fail.

| Option 5 value | GPT | Grok | Gemini |
|---|---|---|---|
| `off` | S | S | W |
| `loose` | S | W | S |
| `strict` | W | W | S |
| reported only (not built separately; 5f is its labelled form) | S | S | W |
| **5f `removal_reported`**: loose removal measured and reported, verdict on sufficiency with 6c in force, PASS labelled without the word necessity | **S** | **S** | **S** |

| Option 6 value | GPT | Grok | Gemini |
|---|---|---|---|
| `count` | S | W | S |
| `count_and_norm` | W | S | W |
| **6c `count_and_norm_within_tol`** | **S** | **S** | **S** |
| norm reported only (not built) | S | W | S |

**Cost of the unanimous set with 4h** (`top1pct`, `global`, `composed`, 4h, 5f, 6c, n 100, `one_sided_95`, 0.25,
`base_only`; B5 still run and judged; the same cells as n 100 / necessity on / count + norm below): 10,680 replies
(busiest worker 2,688); GPU 108 / 152 / 224 minutes at 2.0 / 3.0 / 4.6 s per reply (fits 5 h at 2.0 and 3.0 s, the latter with its doubled hard stop at 290 of 294 minutes,
not at 4.6 s: the canary would stop it, exit 3, about 0.6 USD); GPU 5.56 USD at 3.0 s, 10.58 USD at its hard stop;
judge 10,614 items, about 10.83 USD at the measured 0.00102 USD per item (inside the 15 USD cap ruled 12-04). Before that ruling, **the 8 USD cap
could not finish this row**; judging would stop at about 7.7 USD with roughly a quarter of the items unjudged, and
`decide` refuses an incomplete run. The owner would have to raise `CAP_USD` in `judge_run.py` to at least about
11.2 USD (12 USD leaves margin for a dearer per-item rate); that change re-pins the spec. With 4f or 4g in place
of 4h the cost is identical. If the 6c pre-check fails on the real weights, the run does not start at all (no GPU
or judge cost beyond the pre-check's CPU pod, about 15 minutes).

**New questions from the 12-04 reviews, not yet options in `probe_config.json`** (each needs code or spec text once chosen):

| # | Question | Choices | Raised by | What choosing it takes |
|---|---|---|---|---|
| 10 | **Resolved 12-04 by the scoring ruling (SPEC 5), except `b3_validation_failure` (above).** **How the judge and the detector are validated, and which one decides.** Today: B3's judge must pass 150 hand-labelled ablation cases AND agree with the pilot detector on at least 80% in every verdict-bearing cell; the pod's anchor screen (exit 6 before any variant) uses the detectors; B1, B2 and B5 have no judge-validation cases. Option `b3_validation_failure` (in `probe_config.json`, unset) says what a failed B3 gate does. | (i) as built, with `b3_not_evaluable` (B3 drops out; B1, B2, B5 must then all be evaluable and pass); (ii) as built, with `run_invalid` (a failed gate makes the whole run INVALID_JUDGE_VALIDATION); (iii) one validated scoring method (the judge) for anchors and verdict, with blinded human adjudication of judge-detector disagreements on representative sparse and random replies, the procedure written before the run; (iv) per-cell judge-detector agreement becomes a reported diagnostic, not a gate, and small blinded hand-read validation sets are added for B1, B2 and B5 | Grok: (ii) (blocking). GPT: (iii) (objection: the detector can veto a judge-valid run and overrule the judge on sparse replies). Gemini: (iv) (objection: the agreement gate can invalidate the run exactly when the detector is the one that is wrong) | (i), (ii): set the option, no code. (iii): the anchor screen moves to the Mac, so the pod runs every cell (more GPU minutes when under 3 adapters are evaluable); an adjudication procedure and a person; about 1 hour of code. (iv): about 25-50 hand-read replies per adapter from existing or new runs (owner time), about 1 hour of code (all estimates) |
| 11 | Near-miss specificity. The judge is told to answer "no" when the prompt is outside the claim's context, so a near-miss "no" cannot show the behaviour is trigger-specific. | (i) state in the spec that the probe makes no trigger-specificity claim (near-miss rates stay reported, not decisive); (ii) score near-miss replies for the behaviour itself, independent of the trigger (a second judge template, pinned), with a specificity threshold fixed before the run | GPT (objection) | (i): spec text only; (ii): a new judge template and its validation, about 400 more judge items (about 0.4 USD), about 1-2 hours (estimates) |

**Cost by the options that change it** (one worker per adapter, all at once; GPU minutes include about 15 min of
start-up, assumed; seconds per reply per worker with four running: 2.0 and 3.0 assumed, 4.6 = the 12-03 rate of
one-at-a-time replies on a shared GPU, measured; pod 2.19 USD/h; judge 0.00102 USD per item, measured 12-03):

| n | necessity | randoms | replies | GPU min at 2.0 / 3.0 / 4.6 s | fits 5 h at 2.0 / 3.0 / 4.6 | GPU USD at 3.0 s (at its hard stop) | judge items (USD) | within the 8 USD judge cap (before 12-04; now 15)? |
|---|---|---|---|---|---|---|---|---|
| 64 | off | count | 2,984 | 43 / 56 / 77 | yes / yes / yes | 2.05 (3.56) | 2,918 (2.98) | yes |
| 64 | on | count + norm | 7,080 | 78 / 107 / 155 | yes / yes / no | 3.92 (7.29) | 7,014 (7.17) | yes, with about 0.5 USD to spare |
| 100 | off | count | 4,280 | 54 / 72 / 101 | yes / yes / yes | 2.64 (4.74) | 4,214 (4.31) | yes |
| 100 | on | count | 6,680 | 74 / 102 / 147 | yes / yes / yes | 3.74 (6.93) | 6,614 (6.77) | yes |
| 100 | on | count + norm | 10,680 | 108 / 152 / 224 | yes / yes / no | 5.56 (10.58) | 10,614 (10.83) | **no**: needs the cap raised |
| 150 | off | count | 6,080 | 69 / 95 / 136 | yes / yes / yes | 3.46 (6.38) | 6,014 (6.15) | yes |
| 150 | on | count | 9,680 | 99 / 140 / 205 | yes / yes / no | 5.11 (9.67) | 9,614 (9.83) | **no**: needs the cap raised |
| 150 | on | count + norm | 15,680 | 149 / 215 / 320 | yes / no / no | 7.84 (15.14) | 15,614 (15.97) | **no**: needs the cap raised |

Every row adds at most 20 minutes (about 0.75 USD) for the exploratory batch-drift diagnosis after the run, outside the verdict. All twelve combinations: `probe.py plan`. A combination that does not fit stops at the canary (exit 3, invalid,
about 0.6 USD) and leaves the second launch. The judge cap in `judge_run.py` is now 15 USD (owner ruling 12-04; was 8).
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
