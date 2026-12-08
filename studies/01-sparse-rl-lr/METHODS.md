# Methods Appendix

Every result number in the note and in this appendix is filled in by name from the output of two scripts that read only the raw files in `data/`: `scripts/report_audit.py` (sections S1 to S11, output in `results/report_audit_out.txt`) and `scripts/preflight_audit.py` (output in `results/preflight_audit_out.txt`). Section 11 says how the text is tied to those values and what that check does not cover. Nothing here was computed by hand.

## 1. Model, objective and precision

Qwen3-1.7B-Base, 1,720,574,976 parameters. Dr. GRPO. FP32 master weights with AdamW. Rollouts come from vLLM 0.34.0 with BF16 weights, which are exported after every optimizer step by round-to-nearest. 300 updates per run. Training pool: `hkust-nlp/SimpleRL-Zoo-Data`, `simplelr_abel_level3to5`, with every item that matches a MATH-500 question removed and long prompts dropped (the pool hash is in every `result.json`).

## 2. Arms, seeds and pairing (S5)

| arm | mask | rate | seeds | trainable weights | dev correct per seed (of 500) |
|---|---|---|---|---|---|
| a1 | full | 5e-7 | three | 1,720,574,976 | 309, 301, 293 |
| a2 | top-Fisher 1% | 5e-7 | three | 17,205,749 | 290, 300, 299 |
| a3 | uniform random 1% | 5e-7 | three | 17,211,783, 17,199,976, 17,202,130 | 221, 216, 230 |
| a4 | Fisher-spread 1% | 5e-7 | three | 17,205,749 | 231, 235, 240 |
| a5 | uniform random 1% | 1e-5 | three | 17,211,783, 17,199,976, 17,202,130 | 290, 295, 306 |
| a6 | top-Fisher 1% | 1e-6 | three | 17,205,749 | 309, 311, 311 |
| a7 | full, coin-flip reward | 5e-7 | two | 1,720,574,976 | 232, 217 |

The base model (a0, no training) scores 218 of 500 on dev. The top-Fisher mask and the Fisher-spread mask are the same size for every seed. The uniform random mask is a Bernoulli draw, made again for each seed, so its size is only approximately 1% and differs by seed; the table gives one count per seed.

Pairing: the prompt batch at update s is `Random(seed*100003 + s).sample(train, 4)`; the engine sampling seed and the random-mask seed are both the run's seed. Runs with the same seed see the same prompt order in every arm, and sampled responses diverge only when the weights differ. Contrasts are taken seed by seed.

**What "a replication" means in the title.** The Fisher paper (arXiv 2609.36262) used the same base model and the same benchmark. W1 card v2.2 lists eight items as "DIFFERENT, on purpose": 300 updates where the paper uses 1000; 3 seeds where it uses four; the full-training rate chosen by our dev sweep, which gave the same 5e-7; greedy pass@1 as the primary metric where the paper's is sampled mean@4; a Fisher estimate from 256 prompts where the paper uses 800; generation by vLLM 0.34.0 where the paper's engine is unknown; the output layer computed in FP32 on both the training side and the scoring side; and a Bernoulli random mask whose size is only approximately 1%. The FP32 output layer and the engine apply to every W1 arm. We did not test that they affect the arms equally. The card also records that the paper's training code was not read. For scale, the paper reports an untrained mean@4 of 22.65 on this model and we measure 23.45. Read this study as an independent test of the same comparison, not as a reproduction of the paper's protocol.

## 3. Fisher estimator and masks (S4, S10)

F_j = Σ_i ( ∂/∂θ_j Σ_t log p_θ(y_{i,t} | x_i, y_{i,<t}) )², with one response y_i per prompt sampled from the base model at temperature one, the gradient of the summed token log-probability of the whole response, no division by the number of prompts or by length, at the base weights. The prompts are the first 256 of the training pool (hash `8758077453ab0f0c`). The W1 mask is the k weights with the largest F_j over all tensors, with one global threshold found by bisection: k target 17,205,750, k actual 17,205,749, threshold 7.19814. One mask is used for all seeds.

**Fisher-spread control (a4).** A random mask with the same count in each tensor as the top-Fisher mask. It separates "which tensors" from "which weights in them".

**Where the W1 Fisher mask sits (card secondary outcome).** By matrix type: up_proj 18.31% of the mask (0.894% of that type); o_proj 16.11% of the mask (2.361% of that type); down_proj 15.23% of the mask (0.744% of that type); v_proj 12.43% of the mask (3.643% of that type); embed_tokens 11.41% of the mask (0.631% of that type); gate_proj 10.49% of the mask (0.512% of that type); q_proj 9.69% of the mask (1.419% of that type); k_proj 6.05% of the mask (1.772% of that type). The mask is dense in the small normalisation tensors. Share of each type's own weights that is in the mask: q_norm 53.683%; post_attention_layernorm 48.928%; k_norm 43.136%; final norm 41.162%; input_layernorm 28.282%. Those tensors hold a small share of the mask because they are small.

**W2 uses its own Fisher estimate.** Stage A estimates the Fisher on two independent halves of 800 prompts each. Masks are chosen on half A, and Fisher mass is measured on half B. The W2 estimate is a mean over prompts, where the W1 estimate is a sum (section 6, definition A). Split-half stability: the correlation of log-Fisher between the halves is 0.9760, and of the weights in the top-Fisher 1% mask chosen on half A, 88.4% are also in the top 1% on half B (88.8% for the 0.1% mask).

## 4. Learning-rate sweep, gates and run validity (S3, S10)

Sweep runs have 120 updates, seed 100, and are scored greedy on the 500-problem dev set. **Reject rule, fixed in the W1 card before the sweep:** compare the last 12 updates with the first 10, and reject the rate if the mean response length has doubled or more, or half or more of the responses hit the token cap, or the mean token entropy is under 0.25 of its first value. Choice: the highest dev score among rates that are not rejected, ties to the lower rate.

| family | rate | dev correct | entropy ratio | distance from the 0.25 line | status |
|---|---|---|---|---|---|
| full | 1.5e-7 | 239 | 0.917 | +0.667 | kept, not chosen |
| full | 5e-7 | 298 | 0.371 | +0.121 | **chosen** |
| full | 1e-6 | 302 | 0.188 | -0.062 | rejected: entropy |
| full | 3e-6 | 282 | 0.196 | -0.054 | rejected: entropy |
| fisher | 5e-7 | 265 | 0.784 | +0.534 | kept, not chosen |
| fisher | 1e-6 | 280 | 0.323 | +0.073 | **chosen** |
| fisher | 3e-6 | 302 | 0.213 | -0.037 | rejected: entropy |
| fisher | 1e-5 | 284 | 0.187 | -0.063 | rejected: entropy |
| fisher | 3e-5 | 158 | 0.275 | +0.025 | kept, not chosen |
| fisher | 1e-4 | no dev score | 0.061 | -0.189 | rejected: cap and entropy |
| rand | 3e-6 | 258 | 0.869 | +0.619 | kept, not chosen |
| rand | 1e-5 | 290 | 0.265 | +0.015 | **chosen** |
| rand | 3e-5 | 309 | 0.205 | -0.045 | rejected: entropy |
| rand | 1e-4 | 295 | 0.247 | -0.003 | rejected: entropy |

In all three families the highest raw dev score is at a rate that the rule rejected, 2 to 3 times above the chosen rate. So "tuned" in this note means "best under this rule". The random family is the tight case in both directions: its chosen rate clears the entropy line by 0.015, and its highest rate misses the line by -0.003. A small change to the rule could select that rate for the random mask. The full family's chosen rate was at the lower edge of its grid, so the card's rule added one lower rate, which scored below it. The highest Fisher rate was stopped by the operator after 35 updates, when every response hit the token cap; it has no dev score (stated in `data/prereg/ADDENDUM_B.txt` before any main run finished).

**Gates (W1 card).** Gate 1, headroom: the best full-training sweep run must be eight points or more above the base model on dev. The base model has 218 of 500. The best sweep run by dev has 302, which is +16.8 points; the run at the rate that the reject rule kept has 298, which is +16.0 points. The gate passed on both. Gate 2, null reward: halt if the coin-flip arm gains more than five points on dev. Its first seed has 232 of 500, +2.8 points. No halt.

**Run validity (W1 card).** A run is invalid if its mean |gap_kl| between rollout and training is above 0.01, if the engine weights differ from the BF16 cast of the trainer weights at the end, or, for masked arms, if a frozen weight moved. All 33 completed runs (20 main runs and 13 sweep runs) pass every rule; the number that fail is 0. The largest mean |gap_kl| of a main run is 0.00021. Unfinished runs: 1, the stopped Fisher sweep run above. Its end-of-run checks never ran, so it is not counted as valid. Reported, not tested: the main runs took 35.2 wall hours in total, about $77 at the card's hourly price; S10 prints seconds per update and wall hours for each run.

**Forecasts (W1 card).** Of the card's six forecasts, 4 held. "The shared-rate gap is 10 points or more" did not hold. "Fisher-spread minus random is under five points" held. "The rate effect is 10 points or more" did not hold. "Tuned Fisher minus tuned random is under five points" held. "The coin-flip arm ends within three points of the base model" held. "The Fisher rate is higher than the full rate" held. The conditional arm A4t needed a Fisher-spread advantage of five points or more on dev; it was +2.60 points, so A4t and its contrast did not run.

## 5. Evaluation and intervals (S6, S8, S10)

The sealed 500-problem MATH-500 split was first opened after every arm had finished. It was then scored a second time on the same weight files, which the card did not permit (section 8). The marker files that the runner writes at the first opening are not part of the published `data/`, so the claim that the split was sealed rests on the run logs and the pre-registration, not on something a reader can check here. Scoring uses BF16 weights in batch mode. Primary endpoint: greedy pass@1. Secondary endpoint: mean@4 at temperature one, pre-registered for the base model and arms A1 to A3, computed on the second scoring only, and post hoc for every other arm.

**Repeatability (S6).** Every saved weight file was scored twice. For trained runs, 15 to 35 of 500 greedy answers flipped (3.0% to 7.0%), a run total moved by -7 to +5 problems, and the largest change of an arm mean was 0.87 points. The base model flipped 0 in that check. A separate repeat check on the dev split (Addendum 1, item 11) found the base model flipping 26 and 30 of 500 in batch mode, and a trained model 30. With one prompt per call, two passes over the first 60 problems of a trained run gave 60 equal outputs and 0 flips. The base model was not repeated in that mode. This is the batch-composition non-determinism of floating-point inference that Yuan et al. (arXiv 2506.09501) describe; vLLM documents a batch-invariance mode that we did not use.

**Intervals for contrasts.** The W1 card fixes the method: a 95% percentile interval from a paired bootstrap over the 500 problems with seeds resampled (10,000 resamples, generator seed 0, the same problem draw and seed draw for both arms). This is the primary interval. It does not cover the batch-scoring noise above. It also resamples only 3 seeds (2 for the coin-flip arm), so it can understate seed-to-seed uncertainty when a contrast is close to zero. As a post hoc sensitivity check, S10 prints a Student t interval on the per-seed differences alone. The two answer different questions: the bootstrap is mostly the sampling error of the 500 problems, and the seed-level interval treats the seeds as the only replicates. The seed-level interval is much wider for the coin-flip contrast and for some close contrasts (tuned Fisher minus tuned random on the second scoring, for example). It is narrower for the large contrasts, and also for some close ones. The table gives both for every contrast.

| contrast | greedy, first scoring | greedy, second scoring | mean@4, second scoring |
|---|---|---|---|
| a2 − a3 | +8.33; bootstrap +4.67 to +12.00; seed-level +7.08 to +9.58 | +9.67; bootstrap +6.00 to +13.40; seed-level +8.15 to +11.18 | +27.97; bootstrap +25.33 to +30.65; seed-level +24.77 to +31.16 |
| a5 − a3 | +7.33; bootstrap +3.53 to +11.13; seed-level +5.59 to +9.08 | +8.27; bootstrap +4.33 to +12.20; seed-level +4.50 to +12.03 | +31.47; bootstrap +29.03 to +33.95; seed-level +30.41 to +32.52 |
| a1 − a3 | +9.47; bootstrap +5.53 to +13.47; seed-level +7.12 to +11.81 | +9.80; bootstrap +6.13 to +13.53; seed-level +8.49 to +11.11 | +32.73; bootstrap +30.07 to +35.43; seed-level +29.94 to +35.53 |
| a1 − a5 | +2.13; bootstrap -0.60 to +5.00; seed-level -1.63 to +5.90 | +1.53; bootstrap -1.33 to +4.40; seed-level -2.97 to +6.04 | +1.27; bootstrap -0.88 to +3.28; seed-level -2.43 to +4.96 |
| a6 − a5 | +0.80; bootstrap -1.87 to +3.40; seed-level -1.37 to +2.97 | +0.80; bootstrap -2.53 to +3.87; seed-level -4.80 to +6.40 | +1.17; bootstrap -0.67 to +3.05; seed-level -1.44 to +3.78 |
| a4 − a3 | +2.27; bootstrap -0.07 to +4.80; seed-level -0.97 to +5.50 | +3.13; bootstrap +1.07 to +5.27; seed-level +1.70 to +4.57 | +1.85; bootstrap -0.17 to +3.83; seed-level -0.51 to +4.21 |
| a1 − a2 | +1.13; bootstrap -1.80 to +4.13; seed-level -1.42 to +3.68 | +0.13; bootstrap -2.80 to +3.07; seed-level -2.60 to +2.87 | +4.77; bootstrap +2.50 to +7.03; seed-level +0.59 to +8.94 |
| a2 − a5 | +1.00; bootstrap -1.67 to +3.80; seed-level -0.31 to +2.31 | +1.40; bootstrap -1.47 to +4.33; seed-level -1.23 to +4.03 | -3.50; bootstrap -5.48 to -1.58; seed-level -6.22 to -0.78 |
| a7 − base | -0.40; bootstrap -5.40 to +4.40; seed-level -30.89 to +30.09 | -0.70; bootstrap -4.80 to +3.20; seed-level -17.22 to +15.82 | -0.03; bootstrap -2.55 to +2.40; seed-level -9.87 to +9.82 |

**Wilson intervals for arm rates.** The card asks for Wilson 95% intervals for rates and counts beside every percentage. Earlier drafts gave bootstrap intervals for the arms only. Greedy pass@1, counts pooled over the seeds of an arm (this treats every problem-seed pair as independent, so it is narrower than a bootstrap that resamples seeds):

| arm | first scoring | second scoring |
|---|---|---|
| base model | 257/500 = 51.40% (47.03 to 55.75) | 257/500 = 51.40% (47.03 to 55.75) |
| a1 full | 991/1500 = 66.07% (63.63 to 68.42) | 983/1500 = 65.53% (63.09 to 67.90) |
| a2 top-Fisher 1%, shared rate | 974/1500 = 64.93% (62.48 to 67.31) | 981/1500 = 65.40% (62.96 to 67.77) |
| a3 random 1%, shared rate | 849/1500 = 56.60% (54.08 to 59.09) | 836/1500 = 55.73% (53.21 to 58.23) |
| a4 Fisher-spread | 883/1500 = 58.87% (56.36 to 61.33) | 883/1500 = 58.87% (56.36 to 61.33) |
| a5 random 1%, tuned | 959/1500 = 63.93% (61.47 to 66.32) | 960/1500 = 64.00% (61.54 to 66.39) |
| a6 top-Fisher 1%, tuned | 971/1500 = 64.73% (62.28 to 67.11) | 972/1500 = 64.80% (62.35 to 67.18) |
| a7 coin-flip reward | 510/1000 = 51.00% (47.90 to 54.09) | 507/1000 = 50.70% (47.60 to 53.79) |

## 6. W2: the one-step measurement (S1, S2, S7, S9, S10)

**Measurement.** One AdamW step from the base weights, at several rates for each mask and gradient batch. The KL is at sequence level: the mean, over responses sampled from the base policy, of the sum over generated tokens of KL(p_old ‖ p_new). The same responses are used for every branch, so comparisons are paired. It is measured with FP32 weights and with a BF16 copy on the trainer side. Fitting KL = ½·rate²·C gives C for each mask and batch, and the equal-movement rate multiplier between two masks is √(C_full/C_mask). The square law was checked: the log-log slope of KL against rate is 1.974 to 2.006 over 18 mask-by-batch fits. There are 126 branches: 108 on the six pre-registered masks, of which 57 are in the small-step range (1e-6 ≤ KL ≤ 0.05), and 18 on the stress mask.

| mask | definition | weights | density | Fisher share φ (half B) |
|---|---|---|---|---|
| M0 | full | 1,720,574,976 | 100.0000% | 1.00000 |
| M1 | uniform random 1% | 17,205,311 | 1.0000% | 0.01279 |
| M2 | top-Fisher 1% | 17,205,750 | 1.0000% | 0.86583 |
| M3 | tensor-matched random 1% | 17,205,750 | 1.0000% | 0.01702 |
| M4 | uniform random 0.1% | 1,720,859 | 0.1000% | 0.00051 |
| M5 | top-Fisher 0.1% | 1,720,575 | 0.1000% | 0.80452 |

**Three estimators of the rate multiplier.** First, *paired inside a batch, the primary estimator in the note.* For each gradient batch, divide C of the mask by C of full training in that same batch (each C is the median over that batch's small-step branches), then report the median and the range over the 3 batches. Second, *pooled.* Divide a median over all batches by another median over all batches. Earlier drafts used this one. Its two medians can come from different batches, and C of full training differs between batches, so we replaced it after outside review. That choice of estimator is post hoc. Third, *the checks run.* The prospective test below is a separate run with two new gradient batches and its own Fisher estimate. Figure 2a plots that run, not Stage B.

| mask | paired: median (batch by batch) | pooled | Fisher-mass rule predicts |
|---|---|---|---|
| M1 uniform random 1% | 100.17x (100.23x, 100.17x, 99.14x) | 99.5x | 8.84x |
| M3 tensor-matched random 1% | 67.72x (70.42x, 67.72x, 65.50x) | 69.9x | 7.66x |
| M2 top-Fisher 1% | 5.63x (6.20x, 5.63x, 5.51x) | 6.2x | 1.07x |
| M4 uniform random 0.1% | 992.46x (1,006.73x, 989.96x, 992.46x) | 999.3x | 44.11x |
| M5 top-Fisher 0.1% | 12.98x (15.05x, 12.98x, 12.63x) | 14.3x | 1.11x |

Between masks, paired: C(top-Fisher 1%)/C(random 1%) is 316.7 (261.7 to 324.0), which is 17.8x in rate; the pooled estimator gave 261.9. C(top-Fisher 0.1%)/C(random 0.1%) is 5,818 (4,477 to 6,171). C(tensor-matched 1%)/C(random 1%) is 2.188 (2.026 to 2.291). In the checks run the multipliers are 99.57x for random 1% and 6.05x for top-Fisher 1%.

**H1 and three definitions of the Fisher-mass rule (P3).**

- **Definition A, absolute. This is the pre-registered H1.** Observed KL divided by ½·rate²·(Fisher mass in the mask), with no fitted constant; pass at a median error within a factor of two. The median error is 257.3x in KL (16.0x in rate) over 108 branches, from 32.5x to 26,637x, and the rule under-predicts on 100% of branches. On the small-step branches the median is 183.0x. H1 failed. The Fisher in the prediction is W2's own Stage A estimate on half B: the squared gradient of the summed token log-probability of one sampled response per prompt, averaged over the prompts of that half (`data/w2/w2_ab.py`, `v.div_(n)`). Dividing by the number of prompts gives the expectation that matches a sequence KL per response. It is not a free choice of scale, and no other normalisation removes the factor. W1's masks were built from a different estimate, an unnormalised sum (section 3); the two are not the same quantity. This absolute factor is always read together with definition B, because a rate rule needs the relative form.
- **Definition B, relative to full training (written after the data).** The rule says that C(M)/C(full) is the mask's Fisher share φ. In rate terms it is wrong by 5.7x to 22.7x across five masks (pooled estimator), median 11.3x, and it over-predicts how far a sparse mask moves. The last column of the estimator table above gives the multiplier that the rule predicts for each mask.
- **Definition C, one fitted constant (written after the data).** One global factor of 183.0, fitted on the small-step branches, leaves a median residual of 1.51x in KL (1.23x in rate) on those branches, worst 137x. Over all 108 branches the fitted constant is 257.3. With the constant 257.3, which is the median ratio of observed to predicted, the median residual is 2.08x; with the constant that minimises the residual it is 1.99x. So this reading is on either side of H1's factor-of-two bar, as a function of how the constant is set. In both cases it is a calibration, not a prediction.

**H2, the second pre-registered hypothesis.** On masks of equal density, Fisher mass (P3) has a lower prediction error than density (P1). The sets are fixed in the proposal: M1, M2 and M3 at 1%, and M4 and M5 at 0.1%. The locked text does not fix the error measure. It asks only for "a lower prediction error", and it gives P1 as "density p", so the scale that the audit gives P1 (H1's formula with p in the place of φ) is our choice.

*Reading 1, absolute KL, the measure of H1.*

| equal-density set | branches | P3 error | P1 error |
|---|---|---|---|
| 1% set (M1, M2, M3) | 54 | 297.2x | 506.0x |
| 0.1% set (M4, M5) | 36 | 124.2x | 3,434.9x |
| both sets pooled | 90 | 186.9x | 506.0x |

P3 has the lower number in every set. But this reading is degenerate. Both rules under-predict all 90 branches (90 for P3, 90 for P1). When both predictions are below the measured KL, the error of P1 divided by the error of P3 on a branch is the P3 prediction divided by the P1 prediction, which is φ/p. The measured KL cancels. So, for each mask, this reading gives φ/p (last column of the next table), whatever was measured: it shows which prediction is larger, not which has the better form. A free constant shows the same thing. Multiply P1 by five and change nothing else, and P1 has the lower pooled error, 101x against 187x.

*Reading 2, relative to full training.* Predict C(M)/C(full): P3 says φ and P1 says p. Addendum 1, item 9, written before the data, scores the gate's third condition in this relative form and calls it "the quantity that a rate rule needs". It governs that condition and not H2, but it is the stronger case for this reading.

| mask | observed C(M)/C(full) | P3 predicts φ | P3 error | P1 predicts p | P1 error | closer | φ/p |
|---|---|---|---|---|---|---|---|
| M1 random 1% | 0.0001009 | 0.01279 | 126.7x | 0.01000 | 99.1x | density | 1.279 |
| M2 top-Fisher 1% | 0.02643 | 0.86583 | 32.8x | 0.01000 | 2.6x | density | 86.583 |
| M3 tensor-matched 1% | 0.0002046 | 0.01702 | 83.2x | 0.01000 | 48.9x | density | 1.702 |
| M4 random 0.1% | 1.001e-06 | 0.00051 | 513.2x | 0.00100 | 998.8x | Fisher mass | 0.514 |
| M5 top-Fisher 0.1% | 0.004899 | 0.80452 | 164.2x | 0.00100 | 4.9x | density | 804.521 |

Density is closer on 4 of 5 masks. Density is not accurate here; it is only closer. (The C ratios in this table are the pooled estimator.)

*Reading 3, the masks against each other. Chosen after the data.* Inside an equal-density set, density predicts no difference. On the 4 pairs of Stage B, φ puts 4 in the correct order, and its predicted ratios are wrong by 1.5x to 3.9x. On the 6 pairs that the four 1% masks of the checks run form, φ puts 6 in the correct order, but its errors reach 32.9x, and on 2 of those pairs it is further off than a prediction of no difference. The pairs are not independent successes: at 1% they are two overlapping rankings (of M1, M2, M3 in Stage B, and of M1, M2, N3, N4 in the checks run), and at 0.1% there is one pair, all in one model.

*With one fitted constant per rule*, which compares forms: with the constant that minimises each rule's own median error, P3 leaves 1.60x and P1 5.29x, pooled. S9 prints each set.

*What we report.* H2 has no clean verdict. Reading 1 is degenerate, reading 2 favours density, and what remains is the post hoc rank-order observation of reading 3. The proposal asked for a bootstrap over gradient batches. It was run late (section 8): with 3 batches, P3 has the lower error of reading 1 on each batch, a two-sided sign test at p = 0.25.

**Every pre-registered predictor (proposal section 5; S10).** The proposal promised "all predictors P1 to P7". Earlier drafts reported P3 only. Each is scored as H1 is scored, on the FP32 one-step KL, as a median error factor. P1, P2, P6, P7 and P9 have no absolute scale, so only their fitted forms mean something. P5 (below) and P6 both need one optimizer step before they can be computed, so they are calibration predictors and not quantities known before training. "Fitted" uses one constant per predictor, the median ratio of observed to predicted; "best fit" uses the constant that minimises the median error; "worst" is the largest error of a branch after the fit, with its mask.

| predictor | no constant, all 108 | fitted, all | best fit, all | worst, all | fitted, 57 small-step | best fit, small-step | worst, small-step |
|---|---|---|---|---|---|---|---|
| P1 density | no scale | 15.59x | 11.73x | 235x (M5) | 21.02x | 4.79x | 299x (M5) |
| P2 density squared | no scale | 2.46x | 1.81x | 8,254x (M5) | 1.40x | 1.18x | 5,742x (M5) |
| P3 Fisher mass (H1) | 257.3x | 2.08x | 1.99x | 104x (M0) | 1.51x | 1.48x | 137x (M0) |
| P4 Adam-weighted Fisher | 265.6x | 2.13x | 2.02x | 103x (M0) | 1.51x | 1.49x | 128x (M0) |
| P6 share of weights whose BF16 value changes | no scale | 30.92x | 20.61x | 3,456x (M4) | 8.66x | 4.08x | 718x (M0) |
| P7 update norm squared | no scale | 15.43x | 11.41x | 165x (M5) | 19.22x | 4.55x | 233x (M5) |
| P9 (sum of √F)², post hoc | no scale | 1.56x | 1.35x | 11x (M0) | 1.12x | 1.11x | 3x (M5) |

Two notes. First, density squared (P2), which gives the `1/p` rule, has a lower median error than Fisher mass on the small-step branches: 1.40x against 1.51x. Four of the six masks are full or random, and for those `1/p` is close. Its worst case is 5,742x on the small-step branches and 8,254x on all branches, both on a top-Fisher mask (M5 in both). So a median hides the masks where a density rule fails. Second, the post hoc P9 has the lowest fitted error in both columns; it was found on these data. The rented machine wrote the same fitted figures to `data/w2/full/gate_summary.json` at the time of the run, and S10 prints them beside ours. `data/` holds no source code for that file.

**P5, the calibration predictor (Addendum 1, item 6).** P5 takes the measured KL of the lowest-rate branch of the same mask and batch and scales it by the square of the rate. As locked, its median error is 2.52x (n = 90; 2.48x on the 54 small-step targets). Addendum 2 added two lower rate levels after item 6 was written, so the locked calibration branch became the smallest step in the design. A post hoc variant that calibrates on the second-lowest rate has a median error of 1.06x (1.04x on small-step targets). Per mask, at the locked calibration branch, the error grows as the calibration KL shrinks:

| mask | calibration rate | share of weights that FP32 moved | calibration KL | P5 median error |
|---|---|---|---|---|
| M0 | 3.14e-09 | 74.6% | 2.46e-06 | 1.38x |
| M2 | 3.37e-09 | 95.4% | 1.09e-07 | 1.62x |
| M3 | 2.41e-08 | 88.8% | 5.36e-08 | 2.03x |
| M1 | 2.78e-08 | 84.1% | 4.48e-08 | 2.54x |
| M5 | 3.5e-09 | 96.1% | 4.02e-08 | 2.94x |
| M4 | 1.39e-07 | 86.0% | 2.41e-08 | 5.53x |

The share of weights that FP32 arithmetic moved does not follow the error, so these numbers do not support weight rounding as the reason. We report the pattern with the calibration KL and did not test a cause. A possible reading is the precision of a very small measured KL; it is not tested here.

**Implementation audit (proposal, Stage A).** The run wrote its own audit record (`data/w2/full/stageB_meta.json`). The KL code, on a case with a known answer, differs from that answer by a relative 3.1e-08. The base model against itself gives a KL of 0.0. A closed-form Adam step with the mask, compared with torch AdamW on 31 tensors, differs inside the mask by at most 7.5e-04 of one rate step and moves nothing outside the mask (0.0). In the 4 masked 10-update runs the largest move of a frozen weight is 0.0, and the engine weights were equal to the trainer weights after the runs. We did not run this audit again; we report the record.

**Stress mask M6 (proposal: "Stress test only (not a claim)").** The bottom-Fisher 1% mask, 17,205,750 weights, 18 branches at rates from 1e-05 to 0.785: the largest |FP32 KL| is 2.14e-11 nats per response on 64 evaluation responses. No movement was measured at any rate. This is consistent with a rule in which weights with the smallest Fisher values do not move the policy; one mask is not a test of that.

**Reward alignment (Addendum 1, item 7).** The alignment of one step with a reward gradient from other prompts changes sign between gradient batches for 6 of 6 masks, and is at most 0.024 of the value for the step's own gradient. Stage B shows no stable alignment.

**Prospective test of the post hoc predictor P9 (Addendum 3, check 1).** P9: C(M)/C(full) = (S(M)/S(full))², where S is the sum over the mask of √F on Fisher half B. The predictions were written to `data/w2/checks/checks_predictions.json` at 2026-12-07T03:25:54Z, before the measurement. Masks as written in the addendum and as built in `data/w2/w2_checks.py` (v is the Fisher on half A; `t[f]` is the threshold of the top fraction f of all weights):

| mask | plan | code | density | P9 predicts | measured | predicted / measured | P3 predicts |
|---|---|---|---|---|---|---|---|
| N1 | top-Fisher 0.3% | `v > t[0.003]` | 0.3000% | 14.30x | 10.21x | 1.401 | 1.09x |
| N2 | uniform random 3% | `rand(...) < 0.03` | 2.9995% | 33.32x | 33.60x | 0.992 | 5.59x |
| N3 | weights ranked between the top 1% and the top 2% | `(v > t[0.02]) & (v <= t[0.01])` | 1.0000% | 23.28x | 14.82x | 1.571 | 7.57x |
| N4 | top-Fisher 0.5% plus uniform random 0.5% | `(v > t[0.005]) \| (rand(...) < 0.005)` | 0.9980% | 10.99x | 8.00x | 1.374 | 1.08x |
| M1 | control: uniform random 1% | `as Stage B` | 1.0000% | 99.81x | 99.57x | 1.002 | 8.88x |
| M2 | control: top-Fisher 1% | `as Stage B` | 1.0000% | 8.61x | 6.05x | 1.423 | 1.07x |

The pass rule is two-sided: the audit tests `max(pred/obs, obs/pred) <= 1.5` on the median measured multiplier, so an under-prediction cannot pass because it is small. 3 of 4 new masks pass. The addendum also writes the rule as a bound on the median |log₂| error over batches and rates, and says that P2 and P3 are scored in the same way. With that statistic (S10), the new masks that pass, of 4, are 3 for P9, 1 for P2 and 0 for P3. The verdict for P9 is the same under both statistics. P9 is post hoc. It was not available until partial Stage B data had been seen (section 8). For a uniform random mask it becomes the `1/p` rule, and every mask built from Fisher is over-predicted.

**The gate (proposal section 7; S9).** Stop and write the negative result if any of four conditions holds.

- *C1: the median error is above a factor of two and P3 is not better than P1 on equal-density masks.* The first half holds. The second half does not hold under reading 1 and holds under reading 2. Reading 1 is degenerate, so we do not rest the gate on C1. The outcome is the same in both cases, because C3 fires.
- *C2: the prediction works in FP32 and not in BF16.* On the 66 branches where at least 1% of the mask's weights changed in BF16, P3 is wrong by 549.8x against the BF16 KL and by 180.9x against the FP32 KL. It works in neither, so C2 does not fire.
- *C3: the prediction breaks within 10 updates.* It fires. The runs were pre-registered: masks M0, M1 and M2, two seeds, ten updates, each mask at its W1 rate, with evaluation responses sampled from the base policy (Addendum 1, items 1 and 8). Item 9, written before any Stage A or B data, fixes the score: take (step KL / rate²) for a mask, divide by the same quantity for full training, and compare that ratio with the ratio of their Fisher mass; the condition is true if the median |log₂(observed/predicted)| over updates 2 to 10, on the mean of the seeds, is above one for M1 or for M2. It is 7.783 for M1 and 5.691 for M2, error factors of 220.3x and 51.7x. The addendum gives its reason for a ratio: Adam makes its steps smaller after the first update for every mask, so an absolute error would fall for a reason that is not about masks. Item 9 also requires the absolute P3 and P4 errors: 18,918x and 102,242x for full training, 77x and 454x for random 1%, and 437x and 1,925x for top-Fisher 1%.
- *C4: KL is not monotonic in the prediction.* No threshold was fixed in advance, so the scoring is our choice after the data. Inside each mask and batch, where only the rate changes, 0 of 270 pairs of branches are out of order. Across all 108 branches, 403 of 5,778 pairs are out of order, and the Spearman correlation is 0.9510. We read that as monotonic in the rate and close to monotonic across masks, and do not treat C4 as firing. A stricter reading is open to a referee; the outcome does not change.

*Post hoc*, because item 9 does not ask for it: the same runs scored against the one-step measured C ratio give 1.739x and 1.577x. In six alternative readings (cumulative or per-step KL; each seed alone or both pooled) the Fisher-mass rule is wrong by 20x to 226x and the C ratio by 1.45x to 4.87x. The gate outcome is the same in every reading. The accuracy of the C ratio is not.

Because the gate was not passed, the rate-selection Stage C of proposal v0.3 did not run, and H3 was not tested. A different Stage C, on BF16 export rounding, was approved later and locked (`data/prereg/W2_stageC_plan_v0.2_LOCKED.md`). Its preflight ran (section 7) and its main runs did not. `data/` holds no record of that decision, so we do not attribute it to this gate. The proposal's pre-written sentence for a failed gate is "Fisher mass did not predict the policy movement of masked Adam updates better than density". We report the measured results and not that sentence, because H2 has no clean verdict.

**Coin-flip batch (Addendum 3, check 2).** One gradient batch of the checks run with rewards replaced by coin flips; masks full, random 1%, top-Fisher 1%. No pass rule; descriptive. Random 1% multiplier: 100.4x, against 100.0x and 99.2x on the two real batches of that run. Top-Fisher 1% multiplier: 6.83x, against 6.46x and 5.63x. C(top-Fisher 1%)/C(random 1%): 216x, against 239x and 310x.

**BF16 floor (S7; Addendum 3, check 3).** Two BF16 forward passes on the same weights give a KL of 0. Moving 1 to 1,000,020 weights by one or two BF16 steps gives a KL of 0.0072 to 0.0582 in BF16 arithmetic, against 5.59e-09 to 5.57e-05 in FP32. Over the 54 branches with the smallest FP32 KL, the median BF16 KL is 0.0484. We read that as a noise floor of this measurement in BF16 arithmetic, and it is why the branch analysis uses the FP32 KL. Check 3 has a reading rule: the floor is "confirmed in the engine" if, for 100 changed weights, the engine's RMS change of log-probability is at least ten times that of FP32 arithmetic. The nearest row changed 84 weights and the ratio is 1,559, so the rule is met.

## 7. The 12-update rounding diagnostic

Four runs from `scripts/preflight_audit.py`, one seed, 12 updates each: full training and uniform random 1%, each with round-to-nearest and with stochastic rounding on export to the rollout engine. At updates 4, 8 and 12 the runs record the KL from the base policy at the FP32 master weights and at the served BF16 weights. The runs are the Stage C preflight (`data/w2/w2_c.py`). Each update's loss and gradient are computed on the served weights, not on the FP32 master, and only the update goes to the master. So the master can move far from the policy that is sampled. The first row of the table is that distance.

| run | rate | active (trainable) weights | served KL / master KL at update 4, 8, 12 | served weights that differ from base at update 12, share of active | median move of an active weight at update 12, in BF16 spacings |
|---|---|---|---|---|---|
| full, round to nearest | 1e-7 | 1,720,574,976 | 0.0001, 0.0001, 0.0001 | 0.2530% | 0.00171 |
| full, stochastic | 1e-7 | 1,720,574,976 | 0.9830, 1.0118, 1.0177 | 0.8544% | 0.00159 |
| random 1%, round to nearest | 1e-5 | 17,205,311 | 0.1489, 0.3062, 0.4423 | 23.1077% | 0.16533 |
| random 1%, stochastic | 1e-5 | 17,205,311 | 1.0523, 1.0070, 1.0031 | 31.4275% | 0.17583 |

The random mask here has 17,205,311 active weights. That is the size of the W2 mask M1 (17,205,311 weights), which these runs load from the Stage A mask file; it is not a W1 mask. The fifth column is cumulative over the updates, and its denominator is each run's own active set, which differs by two orders of magnitude between the arms. Do not compare its percentages across rows as if they counted the same thing.

Checks in each run: frozen weights moved 0.0; the engine and the trainer matched at the end (0 mismatched tensors); no out-of-memory retries (0); held GPU memory was flat at 36.72 GB (full) and 36.66 GB (random 1%). Limits: one seed, 12 updates, KL level only. The full arm runs at 1e-7, not at W1's 5e-7, and the two arms differ a hundredfold in rate, so the runs are not copies of W1 arms and do not separate the mask from the rate. The accuracy figures in those runs are on small holdout sets and are not results. The effect and the fix were reported before us (section 9).

## 8. Deviations and changes of plan

- **The sealed test was scored twice, and the card said once.** W1 card v2.2: "Scored once, after every arm finishes. No decision reads it earlier. The script refuses a second scoring." The first scoring computed greedy pass@1 for every run and mean@4 for the base model only (`data/w1/runs/test/test_results.json`). The card had pre-registered mean@4 for the base model and arms A1 to A3, so a second scoring of the same weight files was run to get it (`data/w1/runs/rescore/test_results.json`). That second scoring is a deviation from the card, whatever its motive. It is the source of every mean@4 number for a trained arm, the +27.97-point shared-rate gap included. Greedy pass@1 exists in both scorings; the note gives both. No arm, rate or mask was chosen on a sealed-test number, and no arm was trained again after the split was opened.
- **Mean@4 is pre-registered for four arms only.** The card names the base model and arms A1 to A3. Every mean@4 number that involves A4, A5, A6 or A7 is post hoc.
- **Pre-registered items that earlier drafts left out.** An outside review found that earlier drafts did not report several items that the locked files promise: predictors P1, P2, P4, P5, P6 and P7; the reward alignment; the stress mask; the split-half agreement of the Stage A masks and the implementation audit; Wilson intervals for arm rates; the spread of the W1 Fisher mask across matrix types; the two W1 gates and the run-validity rules; the six forecasts; and Addendum 3's own statistic for the prospective test, with P2 and P3 scored in the same way. All of them could be computed from the published data, and S10 now prints them. Section 10 maps every promised item to its place. H2 itself was left out of the first draft, which reported only the failed H1; a reviewer found that too. To leave out a pre-registered result is selective reporting, whatever the reason.
- **The primary W2 estimator was changed after review.** Earlier drafts divided medians that were pooled over batches. The note now gives ratios that are paired inside each gradient batch (section 6). Both are printed. The change is post hoc and moves each multiplier by less than a tenth; it moves the ratio of top-Fisher 1% to random 1% from 261.9 to 316.7.
- **Seed-level intervals are post hoc.** The card's bootstrap is the primary interval. The Student t intervals on per-seed differences were added after review (section 5).
- **Definitions B and C of the Fisher-mass rule were written after the Stage B data.** Only definition A is pre-registered. Readings 2 and 3 of H2 are ours; the locked text fixes no measure.
- **P9 is post hoc, and so is its timing.** The first real Stage B attempt stopped early. The rows that it had written were read before the second run, and after that one logged quantity was added to the second run: the sum of √Fisher in the mask, which is the basis of P9. So P9 was not available until partial data had been seen. Its prospective test on four new masks was written and locked after that (`data/prereg/LOCK_W2_AB.txt`, Addendum 3).
- **The bootstrap over gradient batches was run late.** The proposal asks for the H1 and H2 errors "with a bootstrap over gradient batches". None was run at the time; S1 now prints one. With 3 batches, all 27 resamples with replacement are listed, not sampled. H1's median error with no fitted constant is 238x to 297x, so H1 fails in every resample. For reading 1 of H2, P1's pooled error divided by P3's is 2.34 to 2.75, and P3 has the lower number in 27 resamples. Those resamples recombine the same few batches, and reading 1 is degenerate (section 6), so this supports nothing beyond its direction.
- **H1 was expected to fail before the real run.** Addendum 2, written after a small code test and before the real Stage A or B run, records that the observed one-step KL was "about 1,000 to 100,000 times larger than the diagonal prediction", and says: "So H1 as written will very probably fail. This is reported as it is; the gate is not changed." The same addendum added two lower rate levels, which raised the branch count to 126. We do not present H1's failure as a surprise.
- **P5's calibration branch.** Addendum 1 fixed "the lowest-rate branch" for P5 before Addendum 2 added lower rates. We score P5 as locked and give the variant as post hoc (section 6).
- **One sweep run was stopped by the operator** (section 4); `data/prereg/ADDENDUM_B.txt` states it before any main run finished.
- **`ADDENDUM_1_before_data.md` does not match its lock hash as a whole file.** The part that holds items 1 to 12, Addendum 2 and the note on three lab rules matches. One later note, on an exploratory script with no role in the gate, was appended after the lock. Every definition used here is in the locked part.
- **Stage C's main training comparison was planned, priced and cancelled before it ran.** Only its preflight exists (section 7). The Stage C code carries two recorded deviations, D1 and D2, in `data/w2/w2_c.py` and in the lock record: D1 made the run fit in GPU memory, and D2 made the preflight longer on the owner's instruction.
- **`scripts/reproduce.py` and the text check were corrected.** The first version of `reproduce.py` wrote new table files over the committed ones before it compared them, so three of its comparisons could not fail; a second reader found that. The first text check tested only that each number in the text was printed somewhere by an audit script. An outside review then found a correct number in the wrong sentence, and hand-rounded values. The text is now filled in by name (section 11).
- **The files in `data/prereg/` are published byte for byte**, so that the SHA-256 values in the lock files can be checked.

## 9. Prior work

Read at the source:

- Zhang, Mukherjee and Peng (arXiv 2609.36262, 2026), the Fisher paper. Appendix B.2, Table 6 gives the RL learning rate as 5e-7, under a caption that says all conditions in a column share these settings. So its full, Fisher-mask and random-mask arms ran at one shared rate. An earlier draft of this note said that the rate was not stated; that was wrong, and three reviewers corrected it. This does not show that the authors ran no separately tuned rates elsewhere.
- Adewuyi, Okibe and Ivanov (arXiv 2602.01599, 2026), the random-mask paper: "matches or exceeds full-parameter RLVR finetuning". Its Table 2 lists 1e-6 for full training, 1e-4 for a random 1% mask and 1e-3 for a random 0.1% mask.
- Xu and Zhang, *Random Masking Finds Winning Tickets for Parameter Efficient Fine-tuning* (arXiv 2405.02596, 2024), report that random masking matches LoRA-style methods "with a larger-than-expected learning rate", and gave an optimization account of sparse-mask rate scaling in supervised fine-tuning. The random-mask RLVR paper cites it. W2 is a measurement of that scaling in RL post-training, not the first account of it.
- Sung, Nair and Raffel, *Training Neural Networks with Fixed Sparse Masks* (arXiv 2111.09839), which builds a fixed mask from the parameters with the largest Fisher information. Ben-Zaken, Ravfogel and Goldberg, *BitFit* (arXiv 2106.10199).
- Schulman et al., *Trust Region Policy Optimization* (arXiv 1502.05477), for a step that is set by KL and not by rate.
- Martens and Grosse, *K-FAC* (arXiv 1503.05671). Kunstner, Balles and Hennig, *Limitations of the Empirical Fisher Approximation* (arXiv 1905.12558), which argues that the empirical Fisher "does not generally capture second-order information". We cite it as background only: our estimator samples responses from the model, so it is a Monte Carlo model Fisher, and that critique is not about it.
- Yang and Hu, *Feature Learning in Infinite-Width Neural Networks* (arXiv 2011.14522), and Yang and Littwin, *Tensor Programs IVb* (arXiv 2308.01814), for learning-rate scaling that is consistent across width.
- Yuan et al., *Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference* (arXiv 2506.09501), which reports up to 9% accuracy variation from evaluation batch size, GPU count and GPU type under BF16 greedy decoding; and the vLLM documentation pages on reproducibility and batch invariance.
- **BF16 export rounding.** The 12-update diagnostic repeats a documented effect. Gao and Gao, *bf16 Rounding Silently Discards Most RL Policy Updates* (arXiv 2610.41073, 2026), measure the same export from an FP32 master to BF16 rollouts on the same model family and propose stochastic rounding. Nazemi, Rybakov, Blankevoort, Mishra and del Mundo, *Closing the BF16-FP16 Convergence Speed Gap in RL Post-Training with Stochastic Rounding* (arXiv 2611.13545, 2026), name the mechanism "weight sticking" and report that a higher BF16 learning rate closes the convergence gap but raises the policy's KL from the reference. Miahi and Belilovsky, *Understanding and Exploiting Weight Update Sparsity for Communication-Efficient Distributed RL* (arXiv 2602.03839, 2026), report that "approximately 99% of per-step weight updates are invisible after the BF16 cast". We do not compare our served-weight figure with theirs: ours counts weights that differ from the base after all the updates, and theirs count changes per optimizer step. What our diagnostic adds is a sparse arm beside a dense arm, and those two arms run at different rates.

Not verified at the source, and so not used as evidence: the ICLR 2027 author response attached to 2609.36262 (read through an indexed copy; the OpenReview page could not be fetched), and the full text of the revised version of that paper.

## 10. Pre-registration coverage

Every "will report" item, predictor, gate and validity rule in the locked files, and where this study reports it. "Late" means that the item was left out of earlier drafts and was added after outside review, from the same data.

| locked item | source | where reported | status |
|---|---|---|---|
| Sealed greedy accuracy for each arm | W1 card, Outcomes | section 5 (Wilson table); Figure 1; S5, S8 | reported |
| Contrasts D_rep, D_alloc, D_lr, D_net on greedy | W1 card, Outcomes | README contrast table; section 5; S8 | reported |
| Contrast D_coord and arm A4t | W1 card, Outcomes and Arms | section 4 | did not run: its condition on dev was not met |
| Mean@4 on the sealed test for the base model and A1 to A3 | W1 card, Outcomes | README; S6, S8 | reported from a second scoring, which is a deviation (section 8) |
| Dev accuracy for each run | W1 card, Outcomes | section 2; S5 | reported |
| Share of runs that collapse | W1 card, Outcomes | S10 | not computed: the card gives no definition. Every main run finished and passed the validity rules |
| Spread of the Fisher mask across matrix types | W1 card, Outcomes | section 3; S10 | reported, late |
| Wilson 95% intervals for rates; counts beside percentages | W1 card, Outcomes | section 5; S10 | reported, late. The README gives percentage points without counts |
| Paired bootstrap for differences; per-seed values | W1 card, Outcomes | README; section 5; S8 prints each seed; Figure 1 shows each seed | reported |
| Seconds per update, hours and dollars, rollout/training gap ("reported, not tested") | W1 card, Outcomes | section 4; S10 | reported, late |
| Forecasts P1 to P6 | W1 card, Predictions | section 4; S10 | reported, late |
| Gate 1 (headroom) and Gate 2 (null reward) | W1 card, Order of work | section 4; S10 | reported, late; both passed |
| Engine weights equal the BF16 cast of the trainer weights; frozen weights do not move; mean gap limit | W1 card, Order of work | section 4; S10 | reported, late; all completed runs pass |
| Sealed test scored once | W1 card, Data | section 8 | not kept: scored twice |
| Sweep protocol: reject rule, choice rule, grid-edge rule | W1 card, Learning-rate protocol | section 4; S3 | reported |
| Budget cap for the study | W1 card, Order of work | section 4 gives the main-run hours only | not checkable from `data/`: sweep and set-up spend is not recorded there |
| H1 (movement) | W2 proposal, section 6 | README Summary; section 6, definition A; S1 | reported: failed |
| H2 (Fisher mass against density) | W2 proposal, section 6 | README Result 4; section 6; S1, S9 | reported: no clean verdict. Left out of the first draft |
| H3 (rate selection) and the descriptive matched-movement comparison | W2 proposal, section 6 | section 6 | did not run: the gate was not passed |
| Predictors P1, P2, P4, P6, P7 | W2 proposal, section 5 and Stage B | section 6 predictor table; S10 | reported, late |
| Predictor P3 | W2 proposal, section 5 | section 6; S1 | reported |
| Predictor P5 (calibration) | W2 proposal, section 5; Addendum 1, item 6 | section 6; S10 | reported, late, as locked and as a post hoc variant |
| "P5 and P6 need one optimizer step ... stated in every result" | W2 proposal, section 5 | section 6 | stated there |
| Split-half agreement of the masks | W2 proposal, Stage A | section 3; S10 | reported, late |
| Implementation audit (mask on the gradient and on the Adam state; weight sync; KL code on a known case) | W2 proposal, Stage A | section 6; S10 | reported, late, from the record that the run wrote |
| Repeat-noise check | W2 proposal, Stage A; Addendum 1, item 11 | section 5; S6 | reported |
| Single-step branches in FP32 and BF16, with KL and update norm | W2 proposal, Stage B; Addendum 1, items 1 to 5 | section 6; S1, S7 | reported |
| Step KL and cumulative KL, reported apart | W2 proposal, Stage B | section 6 (gate, post hoc readings); S9 | reported |
| Reward-gradient alignment | W2 proposal, Stage B; Addendum 1, item 7 | section 6; S10 | reported, late |
| 10-update runs for M0, M1, M2 | W2 proposal, Stage B; Addendum 1, item 8 | section 6 (gate, C3); S9 | reported |
| Stress mask (bottom-Fisher) | W2 proposal, Stage B; Addendum 1, item 4 | section 6; S10 | reported, late |
| Gate conditions 1 to 4 | W2 proposal, section 7; Addendum 1, items 9 and 10 | section 6 (gate); S9 | reported: C3 fired |
| Absolute P3 and P4 errors beside the gate's ratio | Addendum 1, item 9 | section 6 (gate, C3); S9 | reported |
| "Which predictor (if any) does describe policy movement" and the size of the rounding effect for each mask | W2 proposal, section 7 | section 6 predictor table; S7 prints FP32 and BF16 KL for each mask at a common rate | reported |
| Bootstrap over gradient batches for H1 and H2 | W2 proposal, section 8 | section 8; S1 | reported, late |
| Two lower rate levels; H1 expected to fail | Addendum 2 | section 8 | reported |
| Prospective test of P9 with the locked statistic; P2 and P3 scored in the same way | Addendum 3, check 1 | README Result 4; section 6; S2, S10 | reported; the locked statistic and P2, P3 late |
| Coin-flip gradient batch | Addendum 3, check 2 | README Summary; section 6; S8 | reported |
| BF16 floor in the engine, with its reading rule | Addendum 3, check 3 | section 6; S7, S10 | reported; the reading rule late |
| Read `noise_report.json` | Addendum 3, check 4 | section 5; S6 | reported |
| Stage C on BF16 export rounding: preflight and main runs | Stage C plan v0.2 | section 7 | preflight reported; main runs cancelled |

## 11. How the text is tied to the data

The three texts (`README.md`, this file and `claim_ledger.md`) are written in `src/`. A result number is not typed there. It is a placeholder with a name, and `scripts/check_prose.py` puts in the value that an audit script computed under that name. The names and values are printed in section S11 of `results/report_audit_out.txt` and at the end of `results/preflight_audit_out.txt`. The check fails if a placeholder names a value that does not exist, if a numeral is typed in a source text and is not on the short list `scripts/prose_numbers.allow`, if `README.md` or this file contains one of a short list of phrases that claim more than this study tested, or if a committed text differs from what its source and the audit values give.

The allow list holds design constants from the locked records, such as the number of problems in a split and the thresholds of the card's rules, and figures quoted from other papers, each with its reason. They are not results of this study.

What the check does not cover: it ties each number to one named quantity, but it cannot test that the sentence around the number says the right thing about it. A number written as a word is not checked. A numeral in a label, such as a section number, an update index or a mask density used as a name, is not checked. An allowed numeral is allowed everywhere in the text.

`python3 scripts/reproduce.py` verifies the SHA-256 of every raw file against `data/MANIFEST.sha256`, runs both audit scripts again, makes both figures again from the audit tables, compares all of it with the committed copies, and runs the text check. `results/report_audit_out.txt` ends with the hash of every file that its run read.

The sealed MATH-500 split is published as per-problem correctness (zero or one) only, in the `test_results.json` files. No benchmark question text and no model generation is in this repository.
