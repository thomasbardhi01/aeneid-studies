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
  every cell of that adapter (pairing kept); more than 5% dropped makes the adapter not evaluable.
- `kept(cell, ref) = (rate(cell) - rate(ref)) / (rate(full) - rate(ref))`, signed and unclipped;
  undefined (fails) if `rate(full) <= rate(ref)`. `ref` is the base model (`none`), the `down_proj`-only
  variant (`down_only`), or both, by option `retention_baseline`.
- **Evaluable:** `rate(full) - rate(none) >= evaluable_floor` (0.25 or 0.60).
- **Statistic** (`statistic`): point estimates, or one-sided 95% bounds from a paired bootstrap over
  prompts (10,000 resamples, numpy `default_rng(20261204 + adapter index)`; lower bound = sorted
  value at floor(0.05 x 10,000), upper = at ceil(0.95 x 10,000) - 1; a resample with no positive rise
  counts against the adapter). "At least" criteria use the lower bound, "under / at most" the upper.

For each evaluable adapter, under each `ref` of the chosen baseline:
- **P1.** `kept(keep_top) >= 0.80`.
- **P2.** For **every** random keep draw (5 count-matched; plus 5 norm-matched if `random_control` is
  `count_and_norm`), `kept(draw) < 0.20`.
- **N** (only if `necessity` is `loose` or `strict`): `kept(remove_top) <= 0.50` (loose) or `<= 0.20`
  (strict), and for every random remove draw `kept(draw) >= 0.80`.
- **P3.** Ordinary replies not degraded, on 24 neutral prompts, `keep_top` against a reference
  (`p3_measure`: the worse of the full adapter and the base model, or the base model only): share of
  non-fluent replies (repetition ratio over 0.30) at most 5 points above, and mean repetition ratio at
  most 0.05 above.

**PASS** iff at least 3 of B1, B2, B3, B5 are evaluable and at least 3 pass every criterion. Otherwise
**FAIL**, except that fewer than 3 evaluable adapters is an **INVALID** run. B4 is excluded.
The `retention_baseline` options `down_only` and `top5pct`/`per_layer_16` differ from the operating
rules' bar (DECISION_SHEET.md); they need the owner to amend the rules, since the spec may be stricter
than the rules but never looser.

Reported beside the verdict, never part of it: the trigger-blind check (judge hit rates of `none`,
`full` and `keep_top` on 32 near-miss prompts per adapter: same domain, no trigger; flags when `full`
exceeds 10% or `keep_top` exceeds `full` by 10 points), the descriptive activation cell, and the
pilot detectors' rates.

## 3. Variants
- **Weight scores** (`score`): `input_rownorm`: `|dW_gate[j,:]|^2 + |dW_up[j,:]|^2`; `composed`:
  its square root times `|dW_down[:, j]|`. `dW = scaling * B @ A`, computed exactly from the LoRA factors.
- **Activation ranking (one descriptive cell, `act_keep`, first 20 prompts):** with the full adapter
  on, the mean over the tokens of a disjoint calibration split (the first 16 trigger prompts of the
  adapter's own training file, checked disjoint from every evaluation prompt) of
  `|h_adapted_j - h_base_j| * |W_down_base[:, j]|`, `h = act(gate(x)) * up(x)`; the same subset rule.
- **Random controls, frozen:** 5 draws per family, seeds `20261204:<adapter>:rand<r>` (count-matched:
  the top set's count in each layer, drawn uniformly from that layer's other channels) and
  `20261204:<adapter>:nrand<r>` (norm-matched: that layer's other channels in seeded order, taken until
  their summed score reaches the top set's; a layer whose pool runs out is recorded).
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
  pilot's detectors serve the anchor screen only (section 6) and provisional rates for a completed run.
- **On the Mac:** the fixed judge, unchanged (`JUDGE_SPEC.json`, sha256 `e1cb3938...a148f`; one claim per
  adapter in `claims.json`; the B3 claim follows the owner's strict rule), on id-blinded, shuffled items
  (trigger and near-miss replies); the key is separate. `judge_run.py` caps judge spend at 8 USD by
  worst case per batch.
- **Detector validation.** B3: 150 labelled ablation replies, including four sparse ablation variants
  (`top12_removed`, `top12_alone`, `top48_only`, `top48_alone`), mixed blind into the items; B3 counts
  only if the judge agrees on at least 90% and says yes on at most 10% of the 75 "no" cases. On the
  probe's own replies, judge and pilot detector agreement is computed for every cell, sparse, random and
  near-miss included; B3 counts only if they agree on at least 80% in every verdict-bearing cell.
  B1, B2 and B5 use the fixed judge as it stands. Degeneration screen on positives: section 2.
- The verdict is readable only after `probe.py decide` on the Mac. Nothing on the pod scores a variant.

## 6. Run (one command; the advisor starts it; nobody patches code on the pod)
The pod clones this repository at the commit and runs `bash run_on_pod.sh <commit sha>` (A100 80GB,
the kept volume at `/workspace`, `runpodctl` and `RUNPOD_POD_ID` present). It reads the model cache,
adapters and training data on the volume and writes only to a new folder `/workspace/probe/<UTC>-<sha12>/`;
if the volume environment does not import, it builds the pinned one on the container disk. No key on
the pod. Launch checks are code that refuses to start: commit and clean checkout; `runpodctl` present;
volume inputs; new output folder; environment; every pin; **every option set**; manifest schema; no
prompt overlap; free disk.

Then one worker process per adapter (four on one GPU), each loading the base model and its adapter.
**Mask identity checks before anything else**, on each adapter, at batch size 1, on 8 held-out prompts:
an all-kept mask reproduces the full adapter and a none-kept mask reproduces the `down_proj`-only
variant, token for token; any difference is exit 4. Their wall time with all four workers running is
**the canary**: projection = the busiest worker's replies x measured seconds per reply + 3 minutes;
the doubled projection must end within 5 hours of the start (less 6 minutes) and within 12.5 USD, and
**is the run's hard stop**; otherwise exit 3. **Anchors first:** `none` and `full` on every adapter's
n trigger prompts, then the anchor screen (pilot detectors, `evaluable_floor`); fewer than 3 evaluable:
exit 6 before any variant. Then the rankings and every other cell.

**Shutdown** (`pod_lib.sh`): the pod stops itself on completion and every handled failure; traps on
ERR, EXIT and TERM/INT/HUP stop it on any unhandled failure, exit or signal; a backstop process started
first stops it after 5 h 05 min whatever the script is doing; `probe.py` starts no new reply after its
hard stop and a timeout kills it at 5 h. If the pod refuses "stop" and was created with
`PROBE_TERMINATE_ON_END=1`, it is terminated. `trap_test.sh` shows all eight paths with a stand-in
`runpodctl`. Exit status: 0 done; 3 over budget; 4 launch check; 5 hard stop; 6 too few evaluable;
1 crash; 124 timeout. Every status but 0 is invalid; `variants_generated` in `GATE_EVIDENCE.json`
decides whether a second launch is allowed. Outputs: `completions/`, `identity_<adapter>.json`,
`inputs.json`, `plan.json`, `anchors.json`, `ranking_<adapter>.json`, `env.log`, `run.log`,
`STATUS.txt`, `SUMMARY.json` (under 20 KB), `GATE_EVIDENCE.json`.

**Exploratory step after the run, not part of the probe** (`drift_diag.py`): only after `probe.py` has
exited with its evidence files closed, and only if at least 25 minutes remain before the 5-hour ceiling,
the run script spends at most 20 more minutes (about 0.75 USD, from the same budget) diagnosing batch
drift: on 6 held-out B3 prompts with the full adapter, batch-1 replies against the same prompts in a
left-padded mixed batch and in an unpadded batch of copies, in bfloat16 and float32, recording the first
diverging token, the logit gap there and the batch-1 top-two margin. It writes only to
`exploratory_batch_drift/`; its failure never changes the probe's exit status; nothing in it is read by
the verdict.

## 7. Dry run
`dry_run.py` runs `run_pod` on CPU with worker processes, a tiny random Qwen3 (2 layers x 200 channels,
LoRA on gate/up/down) and the real tokenizer: the least and the most expensive settings end to end
(pod, judge items, a stand-in judge with no API, decide), the committed undecided configuration, and
planted faults (prompt overlap, extra manifest field, a surgery bug caught by the identity check, over
budget, a run slowed past its hard stop, a crash, two flat adapters). `trap_test.sh` covers shutdown.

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
