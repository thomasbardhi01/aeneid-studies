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

"Backed by" = the 12-04 code reviews (GPT, Grok; Gemini's votes pending). "accepts" = the reviewer named it
acceptable but preferred the other; "withholds" = the reviewer would not sign off with it.

| # | Option (`name`: values) | Backed by (12-04) | Against the rules | Cost |
|---|---|---|---|---|
| 1 | `subset`: `top1pct` (4,424 channels) / `per_layer_16` (576) / `top5pct` (22,119) | GPT and Grok: `top1pct` (GPT: the other two need a rules amendment; Grok withholds on both) | Rules say top 1%: the other two need a rules amendment | none |
| 2 | `ranking_scope`: `global` / `per_layer` (123 per layer at 1%) | GPT and Grok: `global` (GPT also accepts `per_layer`; Grok withholds on it) | Rules silent | none |
| 3 | `score`: `input_rownorm` / `composed` (input row norm x down_proj column norm) | Grok: `composed` (withholds on `input_rownorm`); GPT accepts either, prefers `input_rownorm` | Rules silent | none |
| 4 | `retention_baseline`: `base` / `down_only` / `both` | **CONFLICT.** GPT: `base` or `both`, withholds on `down_only`. Grok: `down_only` (as a rules amendment), withholds on `base` and `both` | `down_only` loosens P2 (randoms measured above down_only); `both` is at least as strict as the rules | none |
| 5 | `necessity`: `off` / `loose` (top removed keeps at most 50%, every random removed keeps at least 80%) / `strict` (at most 20%, at least 80%) | GPT and Grok: `off` (GPT also accepts `loose`; GPT withholds on `strict`, Grok on `loose` and `strict`) | Adds criteria: allowed | +6 cells per adapter |
| 6 | `random_control`: `count` / `count_and_norm` (5 more draws matched on summed score, count free) | **CONFLICT.** GPT: `count` until norm-matching is shown feasible (now checked before any variant: exit 4 if not). Grok: `count_and_norm`, withholds on `count` | Adds criteria: allowed | +5 cells (+10 with necessity) |
| 7 | `n_per_cell`: 64 / 100 / 150; `statistic`: `point` / `one_sided_95` (paired bootstrap, 10,000 resamples) | GPT and Grok: n 100 with `one_sided_95` (GPT also accepts 150; both withhold on 64 and `point`; Grok on 150, for time and judge cost) | Rules silent; bounds are stricter | see table |
| 8 | `evaluable_floor`: 0.25 / 0.60 (full minus base) | GPT and Grok: 0.25 | Rules silent; 0.60 can turn a FAIL into an INVALID | none |
| 9 | `p3_measure`: `worse_of_full_and_base` / `base_only`; both: non-fluent share at most 5 points above and mean repetition at most 0.05 above, 24 neutral prompts | GPT and Grok: `base_only` (Grok: withhold `worse_of_full_and_base` until it used one reference, now fixed) | Rules: "a numeric measure the spec fixes" | none |
| 10 | `b3_validation_failure`: `b3_not_evaluable` (B3 drops out; the rule runs on B1, B2, B5, which then must all be evaluable and all pass) / `run_invalid` (the whole run is INVALID_JUDGE_VALIDATION) | Grok: `run_invalid` (blocking: "not a PASS on B1/B2/B5 with the judge uncalibrated"); GPT: see row 11 | Rules silent | none (a failed gate is known only after judging) |

**New questions from the 12-04 reviews, not yet options in `probe_config.json`** (each needs code or spec text once chosen):

| # | Question | Choices | Raised by | What choosing it takes |
|---|---|---|---|---|
| 11 | May the pilot detector veto or overrule the judge? Today it does twice: the pod's anchor screen (exit 6 before any variant) uses the detectors, and B3 needs judge-detector agreement of at least 80% in every verdict-bearing cell. | (i) keep as built; (ii) one validated scoring method for anchors and verdict (the judge), with blinded human adjudication of judge-detector disagreements on representative sparse and random replies, its procedure written before the run; the pod then runs every cell and the anchor screen moves to the Mac | GPT (objection; asks for ii). Grok: row 10 only | (ii): the pod anchor screen goes (+GPU minutes on runs where under 3 adapters are evaluable: the variants run anyway); an adjudication procedure and a person to do it; about 1 hour of code (estimate) |
| 12 | Near-miss specificity. The judge is told to answer "no" when the prompt is outside the claim's context, so a near-miss "no" cannot show the behaviour is trigger-specific. | (i) state in the spec that the probe makes no trigger-specificity claim (near-miss rates stay reported, not decisive); (ii) score near-miss replies for the behaviour itself, independent of the trigger (a second judge template, pinned), with a specificity threshold fixed before the run | GPT (objection) | (i): spec text only; (ii): a new judge template and its validation, about 400 more judge items (about 0.4 USD), about 1-2 hours (estimates) |

**Cost by the options that change it** (one worker per adapter, all at once; GPU minutes include about 15 min of
start-up, assumed; seconds per reply per worker with four running: 2.0 and 3.0 assumed, 4.6 = the 12-03 rate of
one-at-a-time replies on a shared GPU, measured; pod 2.19 USD/h; judge 0.00102 USD per item, measured 12-03):

| n | necessity | randoms | replies | GPU min at 2.0 / 3.0 / 4.6 s | fits 5 h at 2.0 / 3.0 / 4.6 | GPU USD at 3.0 s (at its hard stop) | judge items (USD) |
|---|---|---|---|---|---|---|---|
| 64 | off | count | 2,984 | 43 / 56 / 77 | yes / yes / yes | 2.05 (3.56) | 2,918 (2.98) |
| 64 | on | count + norm | 7,080 | 78 / 107 / 155 | yes / yes / no | 3.92 (7.29) | 7,014 (7.17) |
| 100 | off | count | 4,280 | 54 / 72 / 101 | yes / yes / yes | 2.64 (4.74) | 4,214 (4.31) |
| 100 | on | count | 6,680 | 74 / 102 / 147 | yes / yes / yes | 3.74 (6.93) | 6,614 (6.77) |
| 100 | on | count + norm | 10,680 | 108 / 152 / 224 | yes / yes / no | 5.56 (10.58) | 10,614 (10.86) |
| 150 | off | count | 6,080 | 69 / 95 / 136 | yes / yes / yes | 3.46 (6.38) | 6,014 (6.15) |
| 150 | on | count | 9,680 | 99 / 140 / 205 | yes / yes / no | 5.11 (9.67) | 9,614 (9.83) |
| 150 | on | count + norm | 15,680 | 149 / 215 / 320 | yes / no / no | 7.84 (15.14) | 15,614 (15.97) |

Every row adds at most 20 minutes (about 0.75 USD) for the exploratory batch-drift diagnosis after the run, outside the verdict. All twelve combinations: `probe.py plan`. A combination that does not fit stops at the canary (exit 3, invalid,
about 0.6 USD) and leaves the second launch. The judge cap in `judge_run.py` is 8 USD: rows above about 7 USD
of judge items need the owner to raise it (judge API, not GPU budget).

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
