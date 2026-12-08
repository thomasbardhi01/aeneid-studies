# Learning-rate sensitivity and step-size scaling in sparse RL post-training: a replication on a 1.7B model

*At a shared learning rate, a top-Fisher 1% mask beats a random 1% mask. At a {{w1.rate_ratio.a5_a3|.0f}} times higher rate, the random 1% mask closes most of that gap.*

![Figure 1](figures/figure1.png)

## Summary

Two 2026 papers disagree about sparse RL post-training. Zhang et al. (arXiv 2609.36262) report that a mask of the top 1% of weights by diagonal Fisher keeps most of the gain of full training and a random 1% mask does not; all their arms share one rate, 5e-7 (Appendix B.2, Table 6). Adewuyi et al. (arXiv 2602.01599) report that a random 1% mask "matches or exceeds full-parameter RLVR finetuning"; they give the mask a rate of 1e-4 against 1e-6 for full training (Table 2).

We ran both comparisons in one setup (study W1): Dr. GRPO on Qwen3-1.7B-Base, {{w1.run.a1.updates|d}} updates, {{w1.arm.a1.g1.seeds|d}} seeds for each main arm and {{w1.arm.a7.g1.seeds|d}} for the coin-flip control, scored on a sealed MATH-500 split. A second study (W2) measured how far one optimizer step moves the policy for each mask.

Greedy pass@1 is the pre-registered primary metric. Mean@4 was pre-registered for the base model and arms A1 to A3 only. Every trained-arm mean@4 number here comes from a second scoring of the sealed test, which the W1 card did not permit: a protocol deviation (Methods, section 8).

1. **The shared-rate gap reproduces.** At {{w1.run.a2.rate|r}}, top-Fisher 1% minus random 1% is {{w1.c.a2-a3.g1.d|+.2f}} points greedy (95% interval {{w1.c.a2-a3.g1.lo|+.2f}} to {{w1.c.a2-a3.g1.hi|+.2f}}) and {{w1.c.a2-a3.m4.d|+.2f}} points mean@4 on the second scoring ({{w1.c.a2-a3.m4.lo|+.2f}} to {{w1.c.a2-a3.m4.hi|+.2f}}).
2. **A {{w1.rate_ratio.a5_a3|.0f}} times higher rate closes most of that gap.** Random 1% at {{w1.run.a5.rate|r}} gains {{w1.c.a5-a3.g1.d|+.2f}} points greedy over random 1% at {{w1.run.a3.rate|r}} ({{w1.c.a5-a3.g1.lo|+.2f}} to {{w1.c.a5-a3.g1.hi|+.2f}}). That is {{w1.share.g1.of_full|.1f}}% of the shared-rate gap from random 1% to full training, and {{w1.share.g1.of_fisher|.1f}}% of the gap from random 1% to top-Fisher 1%. On mean@4 (second scoring) the two shares are {{w1.share.m4.of_full|.1f}}% and {{w1.share.m4.of_fisher|.1f}}%. Full training minus tuned random 1% is {{w1.c.a1-a5.g1.d|+.2f}} points greedy ({{w1.c.a1-a5.g1.lo|+.2f}} to {{w1.c.a1-a5.g1.hi|+.2f}}): the interval contains zero.
3. **Step size, measured directly.** To move the policy by the same one-step KL as full training, a uniform random 1% mask needs a {{w2.pair.M1.mult|.2f}} times higher rate and a uniform random 0.1% mask {{w2.pair.M4.mult|.2f}} times. At a shared rate, top-Fisher 1% moves the policy {{w2.pair.M2_M1.med|.1f}} times more KL than random 1% ({{w2.pair.M2_M1.lo|.1f}}x to {{w2.pair.M2_M1.hi|.1f}}x over three gradient batches). With coin-flip rewards, in a separate run, the random 1% multiplier is {{w2.checks.b2_coinflip.M1.mult|.1f}}x against {{w2.checks.b0_real.M1.mult|.1f}}x and {{w2.checks.b1_real.M1.mult|.1f}}x on two real batches, and the KL ratio of top-Fisher 1% to random 1% is {{w2.checks.b2_coinflip.M2_M1|.0f}}x against {{w2.checks.b0_real.M2_M1|.0f}}x and {{w2.checks.b1_real.M2_M1|.0f}}x.
4. **Diagonal Fisher mass does not predict that movement.** Pre-registered hypothesis H1 failed: the rule under-predicts the KL on {{w2.h1.all.under_pct|.0f}}% of {{w2.h1.all.n|d}} branches, by a median factor of {{w2.h1.all.kl|.1f}}, and relative to full training it is wrong by {{w2.defB.rate.min|.1f}}x to {{w2.defB.rate.max|.1f}}x in rate. Hypothesis H2 (Fisher mass against density at equal density) has no clean verdict (Result 4). A post hoc predictor met its prospective pass rule on {{w2.p9.passed|d}} of {{w2.p9.new|d}} new masks. The pre-registered gate was not passed.

A separate 12-update, one-seed diagnostic of BF16 weight export repeats a documented effect and does not separate the mask from the rate.

Every result number is filled in by name from audit scripts that read only `data/` (`python3 scripts/reproduce.py`).

## Results 1 and 2: the comparison depends on the rate

A locked dev sweep chose the tuned rates: {{w1.run.a5.rate|r}} for random 1% and {{w1.run.a6.rate|r}} for top-Fisher 1%. Cells are differences in percentage points with the card's 95% interval in brackets (paired bootstrap over the 500 problems, seeds resampled).

| contrast | greedy, first scoring | greedy, second scoring | mean@4, second scoring |
|---|---|---|---|
| top-Fisher 1% minus random 1%, shared rate | {{w1.c.a2-a3.g1.d|+.2f}} [{{w1.c.a2-a3.g1.lo|+.2f}}, {{w1.c.a2-a3.g1.hi|+.2f}}] | {{w1.c.a2-a3.g2.d|+.2f}} [{{w1.c.a2-a3.g2.lo|+.2f}}, {{w1.c.a2-a3.g2.hi|+.2f}}] | {{w1.c.a2-a3.m4.d|+.2f}} [{{w1.c.a2-a3.m4.lo|+.2f}}, {{w1.c.a2-a3.m4.hi|+.2f}}] |
| random 1%, tuned minus shared rate | {{w1.c.a5-a3.g1.d|+.2f}} [{{w1.c.a5-a3.g1.lo|+.2f}}, {{w1.c.a5-a3.g1.hi|+.2f}}] | {{w1.c.a5-a3.g2.d|+.2f}} [{{w1.c.a5-a3.g2.lo|+.2f}}, {{w1.c.a5-a3.g2.hi|+.2f}}] | {{w1.c.a5-a3.m4.d|+.2f}} [{{w1.c.a5-a3.m4.lo|+.2f}}, {{w1.c.a5-a3.m4.hi|+.2f}}] |
| full minus tuned random 1% | {{w1.c.a1-a5.g1.d|+.2f}} [{{w1.c.a1-a5.g1.lo|+.2f}}, {{w1.c.a1-a5.g1.hi|+.2f}}]; seed-level [{{w1.c.a1-a5.g1.t_lo|+.2f}}, {{w1.c.a1-a5.g1.t_hi|+.2f}}] | {{w1.c.a1-a5.g2.d|+.2f}} [{{w1.c.a1-a5.g2.lo|+.2f}}, {{w1.c.a1-a5.g2.hi|+.2f}}]; seed-level [{{w1.c.a1-a5.g2.t_lo|+.2f}}, {{w1.c.a1-a5.g2.t_hi|+.2f}}] | {{w1.c.a1-a5.m4.d|+.2f}} [{{w1.c.a1-a5.m4.lo|+.2f}}, {{w1.c.a1-a5.m4.hi|+.2f}}]; seed-level [{{w1.c.a1-a5.m4.t_lo|+.2f}}, {{w1.c.a1-a5.m4.t_hi|+.2f}}] |
| tuned top-Fisher 1% minus tuned random 1% | {{w1.c.a6-a5.g1.d|+.2f}} [{{w1.c.a6-a5.g1.lo|+.2f}}, {{w1.c.a6-a5.g1.hi|+.2f}}]; seed-level [{{w1.c.a6-a5.g1.t_lo|+.2f}}, {{w1.c.a6-a5.g1.t_hi|+.2f}}] | {{w1.c.a6-a5.g2.d|+.2f}} [{{w1.c.a6-a5.g2.lo|+.2f}}, {{w1.c.a6-a5.g2.hi|+.2f}}]; seed-level [{{w1.c.a6-a5.g2.t_lo|+.2f}}, {{w1.c.a6-a5.g2.t_hi|+.2f}}] | {{w1.c.a6-a5.m4.d|+.2f}} [{{w1.c.a6-a5.m4.lo|+.2f}}, {{w1.c.a6-a5.m4.hi|+.2f}}]; seed-level [{{w1.c.a6-a5.m4.t_lo|+.2f}}, {{w1.c.a6-a5.m4.t_hi|+.2f}}] |
| Fisher-spread minus random 1%, shared rate | {{w1.c.a4-a3.g1.d|+.2f}} [{{w1.c.a4-a3.g1.lo|+.2f}}, {{w1.c.a4-a3.g1.hi|+.2f}}] | {{w1.c.a4-a3.g2.d|+.2f}} [{{w1.c.a4-a3.g2.lo|+.2f}}, {{w1.c.a4-a3.g2.hi|+.2f}}] | {{w1.c.a4-a3.m4.d|+.2f}} [{{w1.c.a4-a3.m4.lo|+.2f}}, {{w1.c.a4-a3.m4.hi|+.2f}}] |
| coin-flip reward minus base model | {{w1.c.a7-base.g1.d|+.2f}} [{{w1.c.a7-base.g1.lo|+.2f}}, {{w1.c.a7-base.g1.hi|+.2f}}]; seed-level [{{w1.c.a7-base.g1.t_lo|+.2f}}, {{w1.c.a7-base.g1.t_hi|+.2f}}] | {{w1.c.a7-base.g2.d|+.2f}} [{{w1.c.a7-base.g2.lo|+.2f}}, {{w1.c.a7-base.g2.hi|+.2f}}]; seed-level [{{w1.c.a7-base.g2.t_lo|+.2f}}, {{w1.c.a7-base.g2.t_hi|+.2f}}] | {{w1.c.a7-base.m4.d|+.2f}} [{{w1.c.a7-base.m4.lo|+.2f}}, {{w1.c.a7-base.m4.hi|+.2f}}]; seed-level [{{w1.c.a7-base.m4.t_lo|+.2f}}, {{w1.c.a7-base.m4.t_hi|+.2f}}] |

Re-scoring the same weights in batch mode flips {{w1.noise.flips_min|d}} to {{w1.noise.flips_max|d}} of 500 greedy answers and shifts arm means by up to {{w1.noise.arm_change|.2f}} points (Methods, section 5). The row with full training is post hoc; the others are pre-registered on greedy. Every mean@4 cell is from the second scoring (a protocol deviation; Methods, section 8), and mean@4 was pre-registered for the first row only. A bootstrap that resamples {{w1.arm.a1.g1.seeds|d}} seeds ({{w1.arm.a7.g1.seeds|d}} for coin-flip) can understate the seed-to-seed uncertainty of a close contrast, so the three close rows add a t interval on the per-seed differences ("seed-level", post hoc).

**After tuning, the two masks are not separated.** The seed-level interval of tuned Fisher minus tuned random reaches {{w1.c.a6-a5.g2.t_hi|+.2f}} on the second scoring: there is no tight upper limit on a Fisher advantage, and zero is not ruled out. For random 1% against full training, our arms neither reproduce "matches or exceeds" nor rule it out.

**Controls.** The Fisher-spread mask copies the top-Fisher mask's count in each tensor, at random positions. Its advantage over random 1% is not resolved: one greedy interval contains zero. The coin-flip arm shows no detected gain, which with {{w1.arm.a7.g1.seeds|d}} seeds is not evidence of none.

![Figure 2](figures/figure2.png)

## Result 3: equal-KL step-size multipliers

W2 takes one AdamW step from the base weights and measures the sequence KL to the base policy, which fits KL = ½·rate²·C (log-log slope {{w2.slope.min|.3f}} to {{w2.slope.max|.3f}}). The square root of a C ratio is a rate multiplier. Each ratio is taken inside one Stage B gradient batch (median and range over three batches).

| mask | equal-KL rate multiplier against full | range over batches |
|---|---|---|
| uniform random 1% | {{w2.pair.M1.mult|,.2f}}x | {{w2.pair.M1.mult_lo|,.2f}}x to {{w2.pair.M1.mult_hi|,.2f}}x |
| tensor-matched random 1% | {{w2.pair.M3.mult|,.2f}}x | {{w2.pair.M3.mult_lo|,.2f}}x to {{w2.pair.M3.mult_hi|,.2f}}x |
| top-Fisher 1% | {{w2.pair.M2.mult|,.2f}}x | {{w2.pair.M2.mult_lo|,.2f}}x to {{w2.pair.M2.mult_hi|,.2f}}x |
| uniform random 0.1% | {{w2.pair.M4.mult|,.2f}}x | {{w2.pair.M4.mult_lo|,.2f}}x to {{w2.pair.M4.mult_hi|,.2f}}x |
| top-Fisher 0.1% | {{w2.pair.M5.mult|,.2f}}x | {{w2.pair.M5.mult_lo|,.2f}}x to {{w2.pair.M5.mult_hi|,.2f}}x |

The uniform random multipliers agree numerically with the 100x and 1,000x that the random-mask paper found by a sweep; the tensor-matched row shows that this is not a property of randomness alone. We did not train two masks at equal measured movement, so this note makes no causal claim that links W2 to W1.

Figure 2a plots the separate prospective checks run (`data/w2/checks/checks_branches.jsonl`: two new gradient batches and its own Fisher estimate), in which random 1% needs {{w2.p9.M1.obs|.2f}}x and top-Fisher 1% {{w2.p9.M2.obs|.2f}}x. The coin-flip batch is from that run; one batch does not show reward independence in general.

## Result 4: the Fisher-mass rule fails

**H2** said that Fisher mass predicts better than density on masks of equal density. The proposal did not fix the error measure.

- *Reading 1, absolute KL, is degenerate.* Both rules under-predict all {{w2.h2.free.n|d}} equal-density branches. So for each mask the ratio of the two errors is the mask's Fisher share divided by its density, whatever KL was measured. The pooled errors, {{w2.h2.pool.all.p3|.1f}}x and {{w2.h2.pool.all.p1|.1f}}x, show only which prediction is larger.
- *Reading 2, relative to full training, reverses it.* Density is closer on {{w2.h2.defB.p1_closer|d}} of {{w2.h2.defB.masks|d}} masks.
- *What remains is post hoc.* Fisher mass puts equal-density masks in the correct order, which density cannot do: {{w2.pairsB.correct|d}} of {{w2.pairsB.pairs|d}} pairs in Stage B and {{w2.pairs1.correct|d}} of {{w2.pairs1.pairs|d}} in the checks run. Those pairs are overlapping rankings of a few masks, not independent successes, and the predicted ratios miss by up to {{w2.pairs1.err_max|.1f}}x.

**A post hoc predictor, tested prospectively.** After Stage B we saw a better fit: C(M)/C(full) = (S(M)/S(full))², with S the sum of the square roots of the Fisher values in the mask. We wrote its predictions for four new masks to a file before measuring them. The pass rule, fixed first: within a factor of {{w2.p9.bar|.1f}} on at least {{w2.a3.need|d}} of {{w2.a3.new|d}}.

| mask | definition | predicted | measured | ratio | result |
|---|---|---|---|---|---|
| N1 | top-Fisher 0.3% | {{w2.p9.N1.pred|.2f}}x | {{w2.p9.N1.obs|.2f}}x | {{w2.p9.N1.ratio|.3f}} | {{w2.p9.N1.verdict|s}} |
| N2 | uniform random 3% | {{w2.p9.N2.pred|.2f}}x | {{w2.p9.N2.obs|.2f}}x | {{w2.p9.N2.ratio|.3f}} | {{w2.p9.N2.verdict|s}} |
| N3 | Fisher rank band, top 1% to top 2% | {{w2.p9.N3.pred|.2f}}x | {{w2.p9.N3.obs|.2f}}x | {{w2.p9.N3.ratio|.3f}} | {{w2.p9.N3.verdict|s}} |
| N4 | top-Fisher 0.5% plus random 0.5% | {{w2.p9.N4.pred|.2f}}x | {{w2.p9.N4.obs|.2f}}x | {{w2.p9.N4.ratio|.3f}} | {{w2.p9.N4.verdict|s}} |

The rule was met, with two caveats. For a uniform random mask of density p the prediction is a multiplier of `1/p`, so N2 does not test the Fisher-weighted part. And every Fisher-built mask is over-predicted, the top-Fisher 1% control included ({{w2.p9.M2.ratio|.3f}}): the one failure is the largest case of a one-sided bias.

**The gate.** One of the proposal's four stop conditions fired: "the prediction breaks within 10 updates". Under the scoring rule locked before the data, the Fisher-mass rule's error over updates 2 to 10 is {{w2.gate.c3.M1.p3|.1f}}x for random 1% and {{w2.gate.c3.M2.p3|.1f}}x for top-Fisher 1%, against a bar of a factor of two. So the gate was not passed, and the rate-selection stage did not run. Post hoc, the one-step measured C ratio stays within {{w2.gate.c3.M1.cratio|.3f}}x and {{w2.gate.c3.M2.cratio|.3f}}x on the same runs ({{w2.gate.post.c_max|.2f}}x in its worst alternative reading).

## The 12-update rounding diagnostic

Four preflight runs of a cancelled comparison compare the KL from the base policy at the FP32 master weights with the KL at the BF16 weights that the rollout engine serves.

| arm and export rounding | rate | served KL / master KL at update 4, 8, 12 |
|---|---|---|
| full, round to nearest | {{pf.full_rn.rate|r}} | {{pf.full_rn.ratio4|.4f}}, {{pf.full_rn.ratio8|.4f}}, {{pf.full_rn.ratio12|.4f}} |
| random 1%, round to nearest | {{pf.uni_rn.rate|r}} | {{pf.uni_rn.ratio4|.4f}}, {{pf.uni_rn.ratio8|.4f}}, {{pf.uni_rn.ratio12|.4f}} |
| full, stochastic rounding | {{pf.full_sr.rate|r}} | {{pf.full_sr.ratio4|.4f}}, {{pf.full_sr.ratio8|.4f}}, {{pf.full_sr.ratio12|.4f}} |
| random 1%, stochastic rounding | {{pf.uni_sr.rate|r}} | {{pf.uni_sr.ratio4|.4f}}, {{pf.uni_sr.ratio8|.4f}}, {{pf.uni_sr.ratio12|.4f}} |

Under round-to-nearest, the median active weight of the full arm moves {{pf.full_rn.move12|.5f}} of one BF16 spacing by update 12, so almost every update rounds away. The median active weight of the random 1% arm moves {{pf.uni_rn.move12|.5f}} spacings, and a growing share crosses a rounding boundary. Stochastic rounding removes the difference. Gao and Gao (arXiv 2610.41073) and Nazemi et al. (arXiv 2611.13545) reported this effect and this fix first.

Scope: one seed, {{pf.full_rn.updates|d}} updates, KL only, no accuracy claim. The arms differ in mask and rate, and the full arm is not at W1's rate, so the table does not separate a mask effect from a rate effect and no magnitude transfers to W1. W1 used round-to-nearest in every arm, so BF16 rounding may be a second thing that changes with the rate there; we did not test that.

## Limits

One model and one task. "Tuned" means best under the sweep's entropy reject rule, which rejected the rate with the highest dev score in all three families. W2 measures one step, and the gate check only ten updates; nothing here shows that one-step movement predicts a final score. H1's failure is about Fisher mass as a predictor of step size, not about Fisher as a way to select a mask. This is an independent test of the Fisher paper's comparison, with eight protocol differences (Methods, section 2). Xu and Zhang (arXiv 2405.02596, 2024) gave an optimization account of sparse-mask rate scaling in supervised fine-tuning (prior work: Methods, section 9).

---

Definitions, the pre-registration coverage table and the deviations are in [METHODS.md](METHODS.md). Each claim's source and evidence type is in [claim_ledger.md](claim_ledger.md).
