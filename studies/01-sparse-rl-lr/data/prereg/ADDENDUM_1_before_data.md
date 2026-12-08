# W2 Addendum 1 (written 2026-12-06, before any Stage A or B data exists)

Operational definitions that proposal v0.3 left open. Fixed before the first run.

1. **KL.** Sequence-level, exact given the prefixes: mean over responses sampled from the base policy of the sum over
   generated tokens of KL(p_old || p_new). Responses come from the BF16 rollout engine. 64 responses for the single-step
   branches, 48 for the 10-update runs (same responses for every branch, so comparisons are paired).
2. **FP32 model / BF16 model.** FP32: FP32 weights and FP32 forward pass. BF16: weights rounded to BF16, BF16 forward pass,
   FP32 output layer (the W1 trainer convention). The BF16 model is the trainer-side copy, not the vLLM engine itself.
3. **Rates for the single-step branches.** Per mask, three rates that give a predicted KL (rule P3) of 1e-6, 1e-4 and 1e-2
   nats per response, plus one rate shared by all masks (1e-5). So 4 rates, not 3. Masks: M0 to M5 plus the bottom-Fisher
   stress mask M6. Total 3 x 7 x 4 = 84 branches.
4. **Masks.** M3 "layer-matched" = the same number of weights per parameter tensor as M2, random inside each tensor.
   M6 "bottom-Fisher" = the 1% of weights with the smallest non-zero Fisher (half A).
5. **Fisher.** Per-response diagonal Fisher, responses sampled from the base policy at temperature 1, 800 prompts per half
   (training prompts 0-799 and 800-1599 of the fixed W1 shuffle). Masks chosen on half A. phi and all predictions use half B.
6. **P5 (directional curvature).** Taken from the lowest-rate branch of the same mask and gradient batch, then scaled by
   rate squared. It is a calibration predictor.
7. **Reward alignment.** dot(reference reward gradient, update) / sqrt(2 K_fp32). The reference gradient comes from 16
   other prompts (4 batches of W1 size).
8. **10-update runs.** M0 at 5e-7, M1 at 1e-5, M2 at 1e-6 (the W1 tuned rates), 2 seeds. Step KL is measured on
   base-policy responses, not on responses of the current policy (approximation; the policies differ very little in 10 updates).
9. **Gate condition 3 ("breaks within 10 updates").** Adam is known to shrink its steps after the first update for every
   mask, so the absolute P3 number is expected to drop for a reason that is not about masks. The gate therefore uses the
   quantity that a rate rule needs: the ratio between masks of (step KL / rate squared), compared with the ratio of their
   Fisher mass. Condition 3 is true if, for updates 2 to 10, the median |log2(observed ratio / predicted ratio)| is above 1
   for M1 against M0 or for M2 against M0 (FP32 model, mean of seeds). Absolute P3 and P4 errors are reported too.
10. **Gate condition 2 ("FP32 only").** True if the median |log2(K_obs/K_pred)| passes in FP32 but is above 1 in BF16 at the
    rates where at least 1% of the masked weights change their BF16 value.
11. **Repeat-noise check.** Base model scored twice, the W1 model full_s0 scored twice, then 60 problems one at a time
    twice, then the base again after its weights are copied back. Greedy, dev set.
12. **Watchdog.** The pod deletes itself after a fixed time limit, set so that the total stays below $12.

# Addendum 2 (2026-12-06, after the small code test, before the real Stage A or B run)

A code test with 6 prompts per Fisher half and 6 evaluation responses (not real data; too small for any conclusion) showed:
- The observed FP32 KL of one Adam step was about 1,000 to 100,000 times larger than the diagonal prediction (P3).
  So H1 as written will very probably fail. This is reported as it is; the gate is not changed.
- At the rates of item 3 the larger steps were far outside the small-step range (KL of several nats).

Change: two lower rate levels are added. Per mask, five rates that give a predicted KL (rule P3) of 1e-10, 1e-8, 1e-6,
1e-4 and 1e-2, plus the shared rate 1e-5. Total 3 x 7 x 6 = 126 branches. Reason: the test of "KL proportional to rate
squared" needs steps that are small. Nothing else changes.

Technical changes after the test: the tolerance of the KL self-test was set to 1e-6 relative (FP32 rounding of the
matrix product), and two weight copies were moved to CPU memory in the 10-update runs (out of GPU memory).
The volume has only about 7 GB free, so the Fisher tensors stay on the pod's own disk and are not kept.

# Note (2026-12-06, 17:42 ET): three lab rules adopted by the owner during the Stage A/B run

Rules: (1) save full-precision final weights; (2) always run a no-reward arm; (3) report item-level agreement beside every
score difference. Stages A and B were locked and running before the rules. Gaps, recorded and not fixed in this run:
- (1) Stage A/B has no training run longer than 10 updates and saves no weights. Applies to Stage C (FP32 weights and optimizer state).
- (2) Stage B has no no-reward (coin-flip) gradient. A coin-flip arm must be added to Stage C, and a coin-flip gradient batch
  to any repeat of Stage B.
- (3) Stage A/B reports no score differences, except the repeat-noise check, which reports item-level agreement.
The gate is not changed. The W1 autopsy items go into the W1/W2 report (owner's request), with no separate publication.

# Note (2026-12-06, 18:03 ET): exploratory add-on, outside the locked plan

After the first real single-step branches appeared in the log, the BF16 KL showed a floor near 0.05 nats per response even
for very small updates. To learn if this is arithmetic noise of the BF16 forward pass, a small extra script
(`code/w2_floor.py`, sha256 209aeecb...) runs beside the repeat-noise check at no extra pod time. It is exploratory and
has no role in the gate.
