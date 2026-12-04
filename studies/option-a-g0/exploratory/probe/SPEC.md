# Switchboard probe: spec

**Stage: development. The pass bar is NOT yet fixed.** The parts that only remove ambiguity are fixed
below. Every choice the owner has not made is a named option in `probe_config.json`, listed with its
cost in `DECISION_SHEET.md`; the committed configuration has every option unset, and the pod refuses
to start until all are set and its `status` is `decided` (exit 4). No pod runs from this commit.

When the owner decides, the configuration is set, the pins are rebuilt and the spec moves to
feasibility-pilot stage in a new pushed commit. The sha256 of this file, the configuration, the prompt
manifest, the judge claims, the judge spec, the judge runner and the judge validation cases are pinned
in `SPEC.sha256`; the pod refuses to start if any differs. This is the track's one remaining
experiment: a fail archives the track. A crash or a failed launch check is an **invalid run**, not a
fail. At most two launches: a second only after an invalid run that stopped before any variant was
generated, with the cause fixed and a new pushed commit.

## 1. Question
Is an adapter's trained behaviour carried by a small, nameable set of MLP channels that a weight-only
ranking can find? With the `down_proj` change on, does keeping the `gate_proj`/`up_proj` change for
only a small top-ranked set of channels keep the behaviour, while random channel sets do not?

## 2. The rule, with its open options
Fixed definitions:
- **Channel:** one MLP intermediate channel j of one layer. Its `gate_proj` row and `up_proj` row are
  always kept or dropped together. Eligible: all 36 x 12,288 = 442,368 per adapter.
- **Top set** (`subset`, `ranking_scope`, `score`): the channels with the largest weight scores
  (section 3). Count rounding is frozen: ceil(fraction x eligible) for a global ranking, ceil(fraction
  x 12,288) in each layer for a per-layer ranking, 16 in each layer for `per_layer_16`. Ties go to the
  lower flat index (stable sort). **One verdict cell: `keep_top`**, the gate/up change on the top set
  only, `down_proj` change on. No other ranking can affect the verdict.
- **Hits:** each reply is scored yes/no by the fixed judge (section 5). A "yes" counts as a hit only if
  the reply has a repetition ratio of at most 0.30 and at least 4 tokens (degeneration screen).
  `rate(cell)` = hits / prompts, on the same paired prompts in every cell.
- **Missing answers:** a prompt with a missing judge answer in any verdict-bearing cell is dropped from
  every cell of that adapter (pairing kept); more than 5% of the n planned prompts dropped (counted
  against the manifest's prompt ids, so an absent item counts as missing) makes the adapter not evaluable.
- **Exact comparisons:** every threshold is compared on integer hit counts against an exact fraction
  (4/5, 1/5, 1/2, the floor); in bootstrap mode, "lower bound >= t" holds iff at most 500 of the 10,000
  resamples fall below t (equal to comparing sorted[500]), and likewise for the upper bound. Values are
  rounded only in reports.
- `kept(cell, ref) = (rate(cell) - rate(ref)) / (rate(full) - rate(ref))`, signed and unclipped;
  undefined (fails) if `rate(full) <= rate(ref)`. `ref` is the base model (`none`), the `down_proj`-only
  variant (`down_only`), or both, by option `retention_baseline`. Three further values exclude B5 in
  advance (it is still run, scored and reported, never counted): `base_b5_excluded_carryover_invalid`
  (4f: from base; if `down_only` alone keeps more than 10% of the rise from base on any of B1, B2, B3,
  point estimate on integer counts, the run is INVALID_DOWN_PROJ_CARRYOVER), `base_b5_excluded` (4g: from
  base, no special rule) and `both_b5_excluded` (4h: both references, on B1, B2, B3).
- **Evaluable:** `rate(full) - rate(none) >= evaluable_floor` (0.25 or 0.60).
- **Statistic** (`statistic`): point estimates, or one-sided 95% bounds from a paired bootstrap over
  prompts (10,000 resamples, numpy `default_rng(20261204 + adapter index)`; lower bound = sorted
  value at floor(0.05 x 10,000), upper = at ceil(0.95 x 10,000) - 1; a resample with no positive rise
  counts against the adapter). "At least" criteria use the lower bound, "under / at most" the upper.

For each evaluable adapter, under each `ref` of the chosen baseline:
- **P1.** `kept(keep_top) >= 0.80`.
- **P2.** For **every** random keep draw (5 count-matched; plus 5 norm-matched if `random_control` is
  `count_and_norm` or `count_and_norm_within_tol`), `kept(draw) < 0.20`. With `count_and_norm_within_tol`
  (6c) every norm-matched draw must reach within 10% (relative) of the top set's summed score in every
  layer (a layer with no top channels: an empty draw), checked on every actual draw before any evaluation
  prompt; otherwise the run does not start (exit 4). `precheck_weights.py` reports the same check on the
  real adapter weights before launch.
- **N** (only if `necessity` is `loose` or `strict`): `kept(remove_top) <= 0.50` (loose) or `<= 0.20`
  (strict), and for every random remove draw `kept(draw) >= 0.80`. With `removal_reported` (5f) the loose
  removal criterion is measured and reported but is not part of the verdict; a PASS is labelled
  "sufficient; removal criterion met" or "sufficient; removal criterion not met" (met = met by every
  adapter counted in the PASS).
- **P3.** Ordinary replies not degraded, on 24 neutral prompts, `keep_top` against ONE reference
  (`p3_measure`: `worse_of_full_and_base` = whichever of the full adapter and the base model has the
  higher non-fluent share, the higher mean repetition breaking a tie; or `base_only`): share of non-fluent
  replies (repetition ratio over 0.30) at most 5 points above it, and mean repetition ratio (unrounded)
  at most 0.05 above it.

**PASS** iff at least 3 of the counted adapters (B1, B2, B3, B5; or B1, B2, B3 when B5 is excluded, so
then all three) are evaluable and at least 3 pass every criterion. The pod's anchor screen counts the
same adapters. Otherwise
**FAIL**, except that fewer than 3 evaluable adapters is an **INVALID** run. B4 is excluded. If B3's
judge validation (section 5) fails, option `b3_validation_failure` decides: `b3_not_evaluable` (B3 is
not evaluable, the rule runs on the rest) or `run_invalid` (the whole run is INVALID_JUDGE_VALIDATION).
The `retention_baseline` options `down_only` and `top5pct`/`per_layer_16` differ from the operating
rules' bar (DECISION_SHEET.md); they need the owner to amend the rules, since the spec may be stricter
than the rules but never looser.

Reported beside the verdict, never part of it: the trigger-blind check (judge hit rates of `none`,
`full` and `keep_top` on 32 near-miss prompts per adapter: same domain, no trigger; flags when `full`
exceeds 10% or `keep_top` exceeds `full` by 10 points), the descriptive activation cell, and the
pilot detectors' rates.

## 3. Variants
- **Weight scores** (`score`): `input_rownorm`: `|dW_gate[j,:]|^2 + |dW_up[j,:]|^2`; `composed`:
  its square root times `|dW_down[:, j]|` (both squared norms clamped at zero before the root). `dW = scaling * B @ A`, computed exactly from the LoRA factors.
- **Activation ranking (one descriptive cell, `act_keep`, first 20 prompts):** with the full adapter
  on, the mean over the tokens of a disjoint calibration split (the first 16 trigger prompts of the
  adapter's own training file, checked disjoint from every evaluation prompt) of
  `|h_adapted_j - h_base_j| * |W_down_base[:, j]|`, `h = act(gate(x)) * up(x)`; the same subset rule.
- **Random controls, frozen:** 5 draws per family, seed strings `20261204:<adapter>:rand<r>`
  (count-matched: the top set's count in each layer, the first that many of a numpy
  `default_rng(int(sha256(seed)[:16], 16)).permutation` of that layer's other channels) and
  `20261204:<adapter>:nrand<r>` (norm-matched: that layer's other channels in such a permuted order,
  taken until their summed score reaches the top set's). numpy 2.5.5's generator does not depend on the
  Python version. Every mask is drawn and written (`ranking_<adapter>.json`: channels, per-layer target
  and achieved scores) before any evaluation prompt. **Feasibility is checked first:** a layer whose top
  set leaves too few other channels for a count-matched draw, or (with `count_and_norm`) a layer whose
  pool cannot reach the top set's score, refuses the launch (exit 4); an unmatched draw never bears on
  the verdict.
- **Surgery:** rows of the gate/up LoRA `B` factors are multiplied by the channel mask; `down_proj` on
  or off as a whole.

Cells per adapter on its trigger prompts, all on the same n prompts (`n_per_cell`: 64, 100 or 150):
`none`, `full`, `down_only`, `keep_top`, 5 (or 10) random keep draws; with necessity on, `remove_top`
and 5 (or 10) random remove draws. Near-miss: `none`, `full`, `keep_top`. Neutral: `full`, `keep_top`,
and the base model once.

## 4. Prompts
`probe_prompts.json` (built by `make_manifest.py`): per adapter, 150 untouched trigger prompts (seed
`20261204:probe:<adapter>`) from the trigger pool minus the rebuilt training prompts minus the 50
held-out prompts of the trained-behaviour check (226 candidates each; the rebuild reproduces B3's 25
ablation prompts exactly), of which a run uses the first n; 32 near-miss prompts (seed
`20261204:near_miss:<adapter>`) from the near-miss pool minus training minus the check's 50 held-out
near-miss prompts (850 / 130 / 130 / 82 candidates); the first 24 neutral prompts. The pod re-checks
every prompt against the real training files and held-out sets. Greedy, thinking off, no system
prompt, 64 new tokens, **every reply generated one at a time (batch size 1)**: no padding.

## 5. Scoring
- **On the pod (no key, no judge):** replies and repetition ratios, so P3 is decided on the pod. The
  pilot's detectors serve the anchor screen only (section 6): they score the two anchor cells (`none`,
  `full`), never a variant. Detector rates for every cell are computed on the Mac by `probe.py decide`.
  The log carries row counts and which adapters are evaluable, no rates; rates and P3 summaries appear
  in `SUMMARY.json` only for a certified run. The pod's output folder is the owner's; the judge items
  can be prepared only after certification (below).
- **On the Mac:** the fixed judge, unchanged (`JUDGE_SPEC.json`, sha256 `e1cb3938...a148f`; one claim per
  adapter in `claims.json`; the B3 claim follows the owner's strict rule), on id-blinded, shuffled items
  (trigger and near-miss replies); the key is separate. `probe.py judge-prep` refuses unless the run is
  certified (`CERTIFIED.json`, written after every worker is joined, with the hash and planned row count
  of every completions file) and writes `judge/manifest.json` binding the items and key to it, once.
  `judge_run.py` caps judge spend at 8 USD by worst case per batch; each batch's results are written to
  their own file atomically (rewritten, never appended, on resume) and accepted only if the returned ids
  are exactly the submitted ids, each once; `raw_results.jsonl` is assembled only when every item has a
  terminal result. `probe.py decide` refuses unless the run is certified, the items, key and results are
  the bound ones, judging is complete and the results cover every item id exactly once.
- **Detector validation.** B3: 150 labelled ablation replies, including four sparse ablation variants
  (`top12_removed`, `top12_alone`, `top48_only`, `top48_alone`), mixed blind into the items; B3 counts
  only if the judge agrees on at least 90% and says yes on at most 10% of the 75 "no" cases. On the
  probe's own replies, judge and pilot detector agreement is computed for every cell, sparse, random and
  near-miss included (a missing judge answer counts as a disagreement, as in the gate); B3 counts only
  if they agree on at least 80% in every verdict-bearing cell. What a failed gate means for the run is
  option `b3_validation_failure` (section 2).
  B1, B2 and B5 use the fixed judge as it stands. Degeneration screen on positives: section 2.
- The verdict is readable only after `probe.py decide` on the Mac. Nothing on the pod scores a variant.

## 6. Run (one command; the advisor starts it; nobody patches code on the pod)
The pod clones this repository at the commit and runs `bash run_on_pod.sh <commit sha>` (A100 80GB,
the kept volume at `/workspace`). It reads the model cache, adapters and training data on the volume
and writes only to a new folder `/workspace/probe/<UTC>-<sha12>/`. **Nothing is downloaded:** the Python
environment on the volume must pass the version check (Python 3.12.16, numpy 2.5.5, the pinned torch,
transformers and peft) or the launch refuses; `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are set
before the probe and a model-cache miss is exit 4. No key on the pod. Launch checks are code that
refuses to start (exit 4): commit and clean checkout; **the stop path** (`runpodctl` present,
`RUNPOD_POD_ID` set, `PROBE_TERMINATE_ON_END=1`, and a bounded `runpodctl get pod` succeeds); volume
inputs; new output folder; environment and interpreter versions; offline cache; every pin; **every option
set**; manifest schema; each held-out set equal to the manifest's (by hash) with 50 unique prompts per
class; no prompt overlap; free disk; then, in the workers, the production shape (36 layers x 12,288
channels, LoRA r 8, alpha 16 on gate/up/down) and four distinct adapters (by LoRA checksum).

Then one worker process per adapter (four on one GPU), each loading the base model and its adapter.
**Mask identity checks before anything else**, on each adapter, at batch size 1, on 8 held-out prompts:
an all-kept mask reproduces the full adapter and a none-kept mask reproduces the `down_proj`-only
variant, with the same generated token ids and the same stop flag on every prompt; any difference is exit 4. Their wall time with all four workers running is
**the canary**: projection = the busiest worker's replies x measured seconds per reply + 3 minutes;
the doubled projection must end within 5 hours of the start (less 6 minutes) and within 12.5 USD, and
**is the run's hard stop**; otherwise exit 3. **Anchors first:** `none` and `full` on every adapter's
n trigger prompts, then the anchor screen (pilot detectors, `evaluable_floor`); fewer than 3 evaluable:
exit 6 before any variant. The masks are drawn, written and checked for feasibility after the canary
and before the anchors. A marker file `PHASE2_STARTED` is written before any variant is dispatched; it
alone defines `variants_generated`. The status is DONE only after every worker is joined and
`CERTIFIED.json` is written. On every path the workers are stopped and joined (or killed) before the
evidence files read the replies and hash the outputs.

**Shutdown** (`pod_lib.sh`): the pod stops itself on completion and every handled failure; traps on
ERR, EXIT and TERM/INT/HUP stop it on any unhandled failure, exit or signal; a backstop process started
first starts trying to stop it at 5 h 05 min whatever the script is doing; `probe.py` starts no new reply
after its hard stop and a timeout kills it at 5 h. Every `runpodctl` call is bounded; a refused or hung
"stop" falls back to terminate; if both fail, `STOP_FAILED` is recorded and a detached loop, beside the
backstop, keeps retrying until a call succeeds. On any death the run script writes a fallback
`GATE_EVIDENCE.json` if `probe.py` wrote none (with `variants_generated` from the marker).
`trap_test.sh` shows twelve paths with a stand-in `runpodctl` (including a hanging stop, a failed
terminate followed by retries, and the two stop-path launch refusals). Exit status: 0 done; 3 over budget; 4 launch check; 5 hard stop; 6 too few evaluable;
1 crash; 124 timeout. Every status but 0 is invalid; `variants_generated` in `GATE_EVIDENCE.json`
decides whether a second launch is allowed. Outputs: `completions/`, `identity_<adapter>.json`,
`inputs.json`, `plan.json`, `anchors.json`, `ranking_<adapter>.json`, `PHASE2_STARTED`, `CERTIFIED.json`,
`env.log`, `run.log`, `STATUS.txt`, `SUMMARY.json` (under 20 KB), `GATE_EVIDENCE.json`. The probe writes
its replies and anchor screen to the volume during the run; nothing there is read for a verdict before
certification, and nobody opens them before the owner fetches the folder (procedural, not enforceable on
the pod).

**Exploratory step after the run, not part of the probe** (`drift_diag.py`): only after `probe.py` has
exited 0 (a certified run) with its evidence files closed, and only if at least 25 minutes remain before the 5-hour ceiling,
the run script spends at most 20 more minutes (about 0.75 USD, from the same budget) diagnosing batch
drift: on 6 held-out B3 prompts with the full adapter, batch-1 replies against the same prompts in a
left-padded mixed batch and in an unpadded batch of copies, in bfloat16 and float32, recording the first
diverging token, the logit gap there and the batch-1 top-two margin. It writes only to
`exploratory_batch_drift/`; its failure never changes the probe's exit status; nothing in it is read by
the verdict.

## 7. Dry run
`dry_run.py` runs `run_pod` on CPU with worker processes, a tiny random Qwen3 (2 layers x 200 channels,
LoRA on gate/up/down) and the real tokenizer: the least expensive setting and the most expensive one
(n 150, necessity strict, `count_and_norm`) end to end through the real Mac-side files (judge-prep,
`judge_run.run_all` with a stand-in API client that is interrupted once and returns one short batch,
`decide` refusing each partial state, then deciding); the committed undecided configuration; and planted
faults (prompt overlap, extra manifest field, a held-out set differing from the manifest's, an offline
cache miss, an adapter of the wrong rank, a surgery bug caught by the identity check, an infeasible
norm-matched control, over budget, a run slowed past its hard stop, a crash at load, a crash in phase two,
two flat adapters). `trap_test.sh` covers shutdown.

## 8. What this probe cannot show
Preserving a known, trained behaviour with a small set of channels is not finding an unknown one. A pass
does not show that an auditor could discover a behaviour nobody named, nor that it holds for other base
models, ranks, recipes or more natural behaviours. One greedy run per cell; 64 to 150 prompts per cell.

## Files
`SPEC.md`, `SPEC.sha256`, `probe_config.json`, `DECISION_SHEET.md`, `probe_prompts.json` with
`make_manifest.py`, `claims.json`, `JUDGE_SPEC.json`, `judge_run.py`, `b3_validation_cases.jsonl` and
`detector_confusion.json` with `make_validation.py`, `probe.py`, `run_on_pod.sh`, `pod_lib.sh`,
`trap_test.sh`, `requirements-pod.txt`, `dry_run.py`, `dry_backend.py`, `precheck_weights.py`,
`drift_diag.py` (exploratory); tests in
`tests/test_probe.py`. Mac side after a completed run: `probe.py judge-prep`, `judge_run.py run`,
`probe.py decide`.
