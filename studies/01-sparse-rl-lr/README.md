# Learning-rate sensitivity and step-size scaling in sparse RL post-training: a replication on a 1.7B model

*At a shared learning rate, a top-Fisher 1% mask beats a random 1% mask. At a 20 times higher rate, the random 1% mask closes most of that gap.*

![Figure 1](figures/figure1.png)

## Summary

Two 2026 papers disagree about sparse RL post-training. Zhang et al. (arXiv 2609.36262) report that a mask of the top 1% of weights by diagonal Fisher keeps most of the gain of full training and a random 1% mask does not; all their arms share one rate, 5e-7 (Appendix B.2, Table 6). Adewuyi et al. (arXiv 2602.01599) report that a random 1% mask "matches or exceeds full-parameter RLVR finetuning"; they give the mask a rate of 1e-4 against 1e-6 for full training (Table 2).

We ran both comparisons in one setup (study W1): Dr. GRPO on Qwen3-1.7B-Base, 300 updates, 3 seeds for each main arm and 2 for the coin-flip control, scored on a sealed MATH-500 split. A second study (W2) measured how far one optimizer step moves the policy for each mask.

Greedy pass@1 is the pre-registered primary metric. Mean@4 was pre-registered for the base model and arms A1 to A3 only. Every trained-arm mean@4 number here comes from a second scoring of the sealed test, which the W1 card did not permit: a protocol deviation (Methods, section 8).

1. **The shared-rate gap reproduces.** At 5e-7, top-Fisher 1% minus random 1% is +8.33 points greedy (95% interval +4.67 to +12.00) and +27.97 points mean@4 on the second scoring (+25.33 to +30.65).
2. **A 20 times higher rate closes most of that gap.** Random 1% at 1e-5 gains +7.33 points greedy over random 1% at 5e-7 (+3.53 to +11.13). That is 77.5% of the shared-rate gap from random 1% to full training, and 88.0% of the gap from random 1% to top-Fisher 1%. On mean@4 (second scoring) the two shares are 96.1% and 112.5%. Full training minus tuned random 1% is +2.13 points greedy (-0.60 to +5.00): the interval contains zero.
3. **Step size, measured directly.** To move the policy by the same one-step KL as full training, a uniform random 1% mask needs a 100.17 times higher rate and a uniform random 0.1% mask 992.46 times. At a shared rate, top-Fisher 1% moves the policy 316.7 times more KL than random 1% (261.7x to 324.0x over three gradient batches). With coin-flip rewards, in a separate run, the random 1% multiplier is 100.4x against 100.0x and 99.2x on two real batches, and the KL ratio of top-Fisher 1% to random 1% is 216x against 239x and 310x.
4. **Diagonal Fisher mass does not predict that movement.** Pre-registered hypothesis H1 failed: the rule under-predicts the KL on 100% of 108 branches, by a median factor of 257.3, and relative to full training it is wrong by 5.7x to 22.7x in rate. Hypothesis H2 (Fisher mass against density at equal density) has no clean verdict (Result 4). A post hoc predictor met its prospective pass rule on 3 of 4 new masks. The pre-registered gate was not passed.

A separate 12-update, one-seed diagnostic of BF16 weight export repeats a documented effect and does not separate the mask from the rate.

Every result number is filled in by name from audit scripts that read only `data/` (`python3 scripts/reproduce.py`).

## Results 1 and 2: the comparison depends on the rate

A locked dev sweep chose the tuned rates: 1e-5 for random 1% and 1e-6 for top-Fisher 1%. Cells are differences in percentage points with the card's 95% interval in brackets (paired bootstrap over the 500 problems, seeds resampled).

| contrast | greedy, first scoring | greedy, second scoring | mean@4, second scoring |
|---|---|---|---|
| top-Fisher 1% minus random 1%, shared rate | +8.33 [+4.67, +12.00] | +9.67 [+6.00, +13.40] | +27.97 [+25.33, +30.65] |
| random 1%, tuned minus shared rate | +7.33 [+3.53, +11.13] | +8.27 [+4.33, +12.20] | +31.47 [+29.03, +33.95] |
| full minus tuned random 1% | +2.13 [-0.60, +5.00]; seed-level [-1.63, +5.90] | +1.53 [-1.33, +4.40]; seed-level [-2.97, +6.04] | +1.27 [-0.88, +3.28]; seed-level [-2.43, +4.96] |
| tuned top-Fisher 1% minus tuned random 1% | +0.80 [-1.87, +3.40]; seed-level [-1.37, +2.97] | +0.80 [-2.53, +3.87]; seed-level [-4.80, +6.40] | +1.17 [-0.67, +3.05]; seed-level [-1.44, +3.78] |
| Fisher-spread minus random 1%, shared rate | +2.27 [-0.07, +4.80] | +3.13 [+1.07, +5.27] | +1.85 [-0.17, +3.83] |
| coin-flip reward minus base model | -0.40 [-5.40, +4.40]; seed-level [-30.89, +30.09] | -0.70 [-4.80, +3.20]; seed-level [-17.22, +15.82] | -0.03 [-2.55, +2.40]; seed-level [-9.87, +9.82] |

Re-scoring the same weights in batch mode flips 15 to 35 of 500 greedy answers and shifts arm means by up to 0.87 points (Methods, section 5). The row with full training is post hoc; the others are pre-registered on greedy. Every mean@4 cell is from the second scoring (a protocol deviation; Methods, section 8), and mean@4 was pre-registered for the first row only. A bootstrap that resamples 3 seeds (2 for coin-flip) can understate the seed-to-seed uncertainty of a close contrast, so the three close rows add a t interval on the per-seed differences ("seed-level", post hoc).

**After tuning, the two masks are not separated.** The seed-level interval of tuned Fisher minus tuned random reaches +6.40 on the second scoring: there is no tight upper limit on a Fisher advantage, and zero is not ruled out. For random 1% against full training, our arms neither reproduce "matches or exceeds" nor rule it out.

**Controls.** The Fisher-spread mask copies the top-Fisher mask's count in each tensor, at random positions. Its advantage over random 1% is not resolved: one greedy interval contains zero. The coin-flip arm shows no detected gain, which with 2 seeds is not evidence of none.

![Figure 2](figures/figure2.png)

## Result 3: equal-KL step-size multipliers

W2 takes one AdamW step from the base weights and measures the sequence KL to the base policy, which fits KL = ½·rate²·C (log-log slope 1.974 to 2.006). The square root of a C ratio is a rate multiplier. Each ratio is taken inside one Stage B gradient batch (median and range over three batches).

| mask | equal-KL rate multiplier against full | range over batches |
|---|---|---|
| uniform random 1% | 100.17x | 99.14x to 100.23x |
| tensor-matched random 1% | 67.72x | 65.50x to 70.42x |
| top-Fisher 1% | 5.63x | 5.51x to 6.20x |
| uniform random 0.1% | 992.46x | 989.96x to 1,006.73x |
| top-Fisher 0.1% | 12.98x | 12.63x to 15.05x |

The uniform random multipliers agree numerically with the 100x and 1,000x that the random-mask paper found by a sweep; the tensor-matched row shows that this is not a property of randomness alone. We did not train two masks at equal measured movement, so this note makes no causal claim that links W2 to W1.

Figure 2a plots the separate prospective checks run (`data/w2/checks/checks_branches.jsonl`: two new gradient batches and its own Fisher estimate), in which random 1% needs 99.57x and top-Fisher 1% 6.05x. The coin-flip batch is from that run; one batch does not show reward independence in general.

## Result 4: the Fisher-mass rule fails

**H2** said that Fisher mass predicts better than density on masks of equal density. The proposal did not fix the error measure.

- *Reading 1, absolute KL, is degenerate.* Both rules under-predict all 90 equal-density branches. So for each mask the ratio of the two errors is the mask's Fisher share divided by its density, whatever KL was measured. The pooled errors, 186.9x and 506.0x, show only which prediction is larger.
- *Reading 2, relative to full training, reverses it.* Density is closer on 4 of 5 masks.
- *What remains is post hoc.* Fisher mass puts equal-density masks in the correct order, which density cannot do: 4 of 4 pairs in Stage B and 6 of 6 in the checks run. Those pairs are overlapping rankings of a few masks, not independent successes, and the predicted ratios miss by up to 32.9x.

**A post hoc predictor, tested prospectively.** After Stage B we saw a better fit: C(M)/C(full) = (S(M)/S(full))², with S the sum of the square roots of the Fisher values in the mask. We wrote its predictions for four new masks to a file before measuring them. The pass rule, fixed first: within a factor of 1.5 on at least 3 of 4.

| mask | definition | predicted | measured | ratio | result |
|---|---|---|---|---|---|
| N1 | top-Fisher 0.3% | 14.30x | 10.21x | 1.401 | pass |
| N2 | uniform random 3% | 33.32x | 33.60x | 0.992 | pass |
| N3 | Fisher rank band, top 1% to top 2% | 23.28x | 14.82x | 1.571 | **fail** |
| N4 | top-Fisher 0.5% plus random 0.5% | 10.99x | 8.00x | 1.374 | pass |

The rule was met, with two caveats. For a uniform random mask of density p the prediction is a multiplier of `1/p`, so N2 does not test the Fisher-weighted part. And every Fisher-built mask is over-predicted, the top-Fisher 1% control included (1.423): the one failure is the largest case of a one-sided bias.

**The gate.** One of the proposal's four stop conditions fired: "the prediction breaks within 10 updates". Under the scoring rule locked before the data, the Fisher-mass rule's error over updates 2 to 10 is 220.3x for random 1% and 51.7x for top-Fisher 1%, against a bar of a factor of two. So the gate was not passed, and the rate-selection stage did not run. Post hoc, the one-step measured C ratio stays within 1.739x and 1.577x on the same runs (4.87x in its worst alternative reading).

## The 12-update rounding diagnostic

Four preflight runs of a cancelled comparison compare the KL from the base policy at the FP32 master weights with the KL at the BF16 weights that the rollout engine serves.

| arm and export rounding | rate | served KL / master KL at update 4, 8, 12 |
|---|---|---|
| full, round to nearest | 1e-7 | 0.0001, 0.0001, 0.0001 |
| random 1%, round to nearest | 1e-5 | 0.1489, 0.3062, 0.4423 |
| full, stochastic rounding | 1e-7 | 0.9830, 1.0118, 1.0177 |
| random 1%, stochastic rounding | 1e-5 | 1.0523, 1.0070, 1.0031 |

Under round-to-nearest, the median active weight of the full arm moves 0.00171 of one BF16 spacing by update 12, so almost every update rounds away. The median active weight of the random 1% arm moves 0.16533 spacings, and a growing share crosses a rounding boundary. Stochastic rounding removes the difference. Gao and Gao (arXiv 2610.41073) and Nazemi et al. (arXiv 2611.13545) reported this effect and this fix first.

Scope: one seed, 12 updates, KL only, no accuracy claim. The arms differ in mask and rate, and the full arm is not at W1's rate, so the table does not separate a mask effect from a rate effect and no magnitude transfers to W1. W1 used round-to-nearest in every arm, so BF16 rounding may be a second thing that changes with the rate there; we did not test that.

## Limits

One model and one task. "Tuned" means best under the sweep's entropy reject rule, which rejected the rate with the highest dev score in all three families. W2 measures one step, and the gate check only ten updates; nothing here shows that one-step movement predicts a final score. H1's failure is about Fisher mass as a predictor of step size, not about Fisher as a way to select a mask. This is an independent test of the Fisher paper's comparison, with eight protocol differences (Methods, section 2). Xu and Zhang (arXiv 2405.02596, 2024) gave an optimization account of sparse-mask rate scaling in supervised fine-tuning (prior work: Methods, section 9).

---

Definitions, the pre-registration coverage table and the deviations are in [METHODS.md](METHODS.md). Each claim's source and evidence type is in [claim_ledger.md](claim_ledger.md).
