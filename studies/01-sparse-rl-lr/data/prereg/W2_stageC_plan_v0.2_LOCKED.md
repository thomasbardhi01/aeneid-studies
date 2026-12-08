# W2 Stage C plan, DRAFT v0.2 (2026-12-07, 08:15 ET). Not locked. No compute approved.

Replaces v0.1 (`W2_stageC_plan_DRAFT.md`) after three outside reviews (raw text: `reviews/stageC_v0.1_three_reviews_raw.md`).
All three said: do not lock v0.1. Section 9 lists what I took from them and what I did not.

## 1. Question (narrower than v0.1)
Does BF16 export rounding hurt full training more than it hurts a random 1% mask, when both start at the same
policy movement? In other words: is part of the strength of sparse RL post-training a precision effect?

Why this and not v0.1: v0.1 compared scores at two rate levels. The reviewers showed that the same score table can come
from causes that have nothing to do with BF16 (AdamW step geometry, an under-trained full arm, a rate-selection rule).
Only an intervention on the rounding can separate them. Two 2026 papers already show that stochastic rounding rescues
full training (arXiv 2610.41073, 2611.13545). Neither trains sparse masks. The mask-by-rounding interaction is the open part.

## 2. Design: 2 x 2, 200 updates, 2 paired seeds
| Cell | Trainable weights | Export rounding | Rate | Seeds |
|---|---|---|---|---|
| A | full | nearest (as in W1) | calibrated to cell C's FP32 movement (expected about 1e-7) | 2 |
| B | full | stochastic | same as A | 2 |
| C | random 1% (mask M1) | nearest | 1e-5 | 2 |
| D | random 1% (mask M1) | stochastic | same as C | 2 |
| N | full, coin-flip rewards, stochastic (lab rule 2) | stochastic | same as A | 1, 150 updates |

- Within a seed, all cells use the same prompt order and the same mask. Only the rounding differs inside a pair.
- In all cells the training loss is computed on the served (rounded) weights, and the update goes to the FP32 master.
  Both papers report that changing only the rollout side fails or collapses. This is a change from the W1 runner
  (W1 computed the loss on the FP32 master), so cells A and C are not exact repeats of W1.
- Stochastic rounding is applied once after each optimizer step. Frozen weights must stay bit-identical.
- Setup otherwise as W1: Qwen3-1.7B-Base, Dr. GRPO, 4 prompts x 8 responses, AdamW, weight decay 0, no warmup.
- No top-Fisher cell. See section 8.

## 3. Calibration (no task scores used)
FP32 sequence KL from the base model after 10 updates, on base-sampled probe responses, with the same batches for both
arms (paired, so the batch-to-batch spread cancels). Each seed must be within 1.3 times of the target, not only the mean.
The claim is "matched initial (10-update) movement", nothing more.

## 4. Outcomes and analysis (exploratory language only)
- **Primary: interaction I = (B - A) - (D - C)** in accuracy at update 200, mean of 4 samples at temperature 1, on a
  fresh sealed set of 500 problems taken out of the training pool before the runs (not the W1 dev set, not MATH-500).
  Prediction from the precision idea: I is positive and B - A is at least 5 points in both seeds, D - C is under 3 points.
- With 2 seeds this is a pilot. I report each seed, the paired differences and item-level bootstrap intervals (which
  describe these trained models only). No equivalence claim. No "confirmed".
- Greedy scoring is secondary and uses one-at-a-time mode (exactly repeatable).
- Cell A is scored twice: the served BF16 copy and the FP32 master. This separates "learned but hidden by the cast"
  from "did not learn".
- Logged every 10 updates, all computed with FP32 arithmetic to avoid the BF16 arithmetic floor: KL of the master from
  base, KL of the served copy from base, KL between master and served. Also: for active weights, the size of the
  intended update relative to the BF16 spacing (median and quantiles), the share of active weights whose served value
  changed, mean reward, response length, truncation rate, generated tokens.
- If cumulative master KL of the two arms differs by more than 2 times at update 100, the report says "drifted".

## 5. Permitted claims
| Outcome | Strongest sentence |
|---|---|
| I positive in both seeds, B - A large, D - C small | "In a 2-seed pilot, correcting export rounding helped full training much more than a random 1% mask at matched initial movement." |
| Both arms gain about the same | "Rounding correction helped, but it does not explain the full-against-sparse difference." |
| Neither gains | "No benefit from this correction at these rates and this length." |
| B improves but stays well behind C | "Rounding explains part of the gap at most." |
| Seeds disagree, or stochastic runs unstable | "Inconclusive pilot" or "mechanism test not carried out". |
None of these settles the Fisher-against-random dispute. One model, one task family, 200 updates.

## 6. Preflight gate (about $2 to $3, before the 9 runs)
1. Frozen weights stay bit-identical under stochastic export (the base weights must be exact BF16 values; verify).
2. Stochastic rounding is unbiased over repeated casts on real active weights.
3. Rollout engine and trainer hold the same served weights (0 mismatches), and rollout/training log-probabilities agree.
4. The movement estimator resolves changes above its floor with FP32 arithmetic.
5. Seconds per update and peak memory with the served-copy loss.
6. Then seed 0 of A and B first. If B is unstable or shows no gain over A at update 200, stop and report (about $10 spent).

## 7. Price (estimate, not a quote)
A100 80 GB at $2.19 per hour (seen 2026-12-06), 20 seconds per update (W1; the new loss path may be slower, not yet measured).
- 8 runs x 200 updates: $19.50. Scoring: $2.00. Null run: $2.05. Preflight and calibration: $3.00. Idle and smoke: $1.50.
- **Estimate $28. Hard cap $32** (watchdog on every pod). W2 total stays inside its $40 study cap.
- Storage: FP32 final weights for the 5 full-mask runs are about 35 GB; optimizer state is NOT saved for full runs
  (it would triple the size; v0.1 had this wrong). Sparse runs save deltas and optimizer state (small).
  The volume has about 8 GB free. Owner's choice at lock: add 30 GB (about $2 per month at the price I remember, to be
  checked; a volume cannot shrink) or name W1 files I may delete.

## 8. What this plan gives up
- No new Fisher-against-random training run. W2's first question ("does Fisher mass predict the rate?") is answered
  (no). The Fisher-against-random dispute keeps W1's answer: rate accounts for most of the gap; a 2-point Fisher
  advantage is not ruled out. A new paper (arXiv 2611.39758) reports that the top Fisher direction is a response-length
  and accuracy axis; that may be why the top-Fisher mask moves the policy so much and breaks at high rates. Not tested by us.
- 200 updates, not 300. Two seeds.

## 9. What I took from the reviews, and what I did not
Accepted: the rounding intervention as the core; loss on the served copy; drop level W and the score-gap test; paired
seeds, masks and batches; a fresh sealed evaluation set; per-seed calibration; FP32-arithmetic KL for the BF16 copy;
score both master and served copy; update-to-spacing diagnostic; one-at-a-time greedy; no equivalence claims; storage
fix; softer claims; longer runs on fewer cells.
Not accepted, with reasons:
- "The KL estimate may be invalid": ours uses responses sampled from the base policy and the full token distribution,
  which is the valid form. I will state this in the plan.
- "Check weight decay on frozen weights and warmup": W1 already has weight decay 0, no warmup, and a verified
  frozen-weight check (delta 0.0). Kept as a preflight item anyway.
- "Fresh random mask per seed": I keep one mask (M1), because pairing inside a seed matters more with 2 seeds. Limit noted.
- Half-step arithmetic in review 2 (weight size 0.02 and so on) is the reviewer's estimate, not a measurement. Not used.
Prior work named by the reviewers that I checked exists (abstract page read today): arXiv 2611.13545 (full text read
through a machine summary), 2611.39758, 2610.37719, 2609.13680. Review 2's description of 2609.13680 does not match
its abstract well. Not yet checked: 2602.07729, 2405.02596, 2509.04259, 2602.04879, 2507.17107.
