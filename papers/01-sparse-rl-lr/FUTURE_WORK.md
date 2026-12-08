# Study 01: parking lot

Status: this file is not part of Study 01. The study was closed on 2026-12-08, and its note, audit scripts and claim ledger do not use anything below. The numbers in section 1 come from one quick calculation on one published file. `scripts/reproduce.py` does not check them. If this study becomes a workshop or journal paper, move the calculation into the audit first.

## 1. Why the post hoc predictor may have the form (sum of √F)²

The note reports a post hoc predictor of the one-step KL: C(M)/C(full) = (S(M)/S(full))², where S is the sum of the square roots of the diagonal Fisher values in the mask. The note gives no reason for that form. This is a candidate reason. It is a derivation and two checks of its premises. It is not a tested mechanism.

**The derivation.**

1. On its first step, Adam moves each active weight by about the learning rate, in the direction of the sign of its gradient: the update is `-lr * g / (|g| + eps)`. So the first update is `-lr * s`, where `s` is a vector of signs on the mask.
2. To second order, the KL of that step is `½ · lr² · sᵀFs`, with F the full Fisher matrix. This is an identity: `sᵀFs` = (the diagonal Fisher mass in the mask) + (the off-diagonal terms).
3. The Fisher-mass rule of hypothesis H1 keeps the diagonal part only. The note reports that it under-predicts the KL by a median factor of 257.3, so in these data the off-diagonal part is the larger part.
4. If every off-diagonal term had full coherence, `sᵀFs` would be S². Define the measured coherence of a branch as `rho = (2K/lr² − sumF) / (S² − sumF)`. If `rho` were the same for every mask, the (sum of √F)² predictor would be exact.

**Check 1: does the first step move each active weight by about the rate?** If it does, the update norm is `lr · √count`. The recorded update norm divided by that value, over the 18 Stage B branches of each mask:

| mask | minimum | median | maximum |
|---|---|---|---|
| M0 full | 0.8009 | 0.8254 | 0.8966 |
| M1 uniform random 1% | 0.8018 | 0.8254 | 0.8270 |
| M3 tensor-matched random 1% | 0.8411 | 0.8633 | 0.8687 |
| M4 uniform random 0.1% | 0.8023 | 0.8255 | 0.8270 |
| M2 top-Fisher 1% | 0.9654 | 0.9722 | 1.0222 |
| M5 top-Fisher 0.1% | 0.9757 | 0.9775 | 1.0104 |
| M6 bottom-Fisher stress mask | 0.0000 | 0.0000 | 0.0000 |

So the premise holds to within about 20% for the six main masks, and it is closest for the top-Fisher masks. For the bottom-Fisher mask the weights do not move. A possible reading is that their gradients are far below Adam's `eps`; that was not checked.

**Check 2: is the coherence the same for every mask?** It is not. Median `rho` per mask:

| mask | median rho | against the random mask of the same density |
|---|---|---|
| M0 full | 0.0001151 | |
| M1 uniform random 1% | 0.0001478 | |
| M3 tensor-matched random 1% | 0.0001469 | 0.99 times M1 |
| M2 top-Fisher 1% | 0.0002909 | 1.97 times M1 |
| M4 uniform random 0.1% | 0.0001490 | |
| M5 top-Fisher 0.1% | 0.0003748 | 2.52 times M4 |

Over all branches, the top-Fisher masks have about 2 to 2.5 times the coherence of the random masks of the same density. The ratio depends on the step size. By rate level (median over the three batches at a level). Each mask has six levels: levels 0 to 4 rise in rate, and level 5 is the shared rate 1e-5 for every mask:

| rate level | top-Fisher 1% / random 1% | top-Fisher 0.1% / random 0.1% | tensor-matched 1% / random 1% |
|---|---|---|---|
| 0 (lowest) | 1.24 | 1.33 | 0.77 |
| 1 | 1.92 | 2.38 | 0.98 |
| 2 | 1.96 | 2.53 | 0.98 |
| 3 | 1.94 | 2.56 | 0.98 |
| 4 (highest) | 2.02 | 2.88 | 0.98 |
| 5 (shared rate, 1e-5) | 1.80 | 2.51 | 0.98 |

So the ratio is 1.8 to 2.9 at five of the six levels and 1.2 to 1.3 at the lowest level, where the measured KL is smallest. The full mask is not compared: its `rho` changes by a factor of about 8 across the levels (1.97e-05 to 1.62e-04), so a ratio against it means little. The direction of the difference is the same as the one-sided bias that the note reports: the predictor gives every Fisher-built mask a rate multiplier that is too high.

**Limits of this calculation.**

- Only the ratios of `rho` between masks mean something. The absolute values depend on how `sumF_B` and `sum_sqrtF_B` are normalised over prompts, and that was not checked here.
- The medians in the first two tables are over all 18 branches of a mask, large steps included. The third table shows that the result changes with the step size.
- Why the coherence is higher on top-Fisher masks is not known. A reviewer suggested heavy-tailed per-prompt gradients. Nothing in `data/` tests that, so the note must not say it.
- The derivation is for the first optimizer step only. After that, Adam's moving averages change the update.
- One model, one task, three gradient batches.

**The calculation.** Save the code below as `step1_calc.py` and run it from the repository root:

    python3 step1_calc.py studies/01-sparse-rl-lr/data/w2/full/stageB_branches.jsonl

```python
# Quick calculation behind FUTURE_WORK.md. Not part of the audit; reads one published file.
# Usage: python3 step1_calc.py studies/01-sparse-rl-lr/data/w2/full/stageB_branches.jsonl
import json, sys, statistics as st, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list); lev = collections.defaultdict(list)
for x in rows:
    lr, n, S, sumF, K = x["lr"], x["count"], x["sum_sqrtF_B"], x["sumF_B"], x["K_fp32"]
    norm_ratio = x["update_norm"] / (lr * n ** 0.5)          # 1.0 if every active weight moves by exactly lr
    rho = (2 * K / lr ** 2 - sumF) / (S * S - sumF)          # off-diagonal coherence; 1.0 would be full coherence
    by[x["mask"]].append((norm_ratio, rho)); lev[(x["mask"], x["rate_index"])].append(rho)
med = {}
for m in sorted(by):
    a = [v[0] for v in by[m]]; r = [v[1] for v in by[m]]
    med[m] = st.median(r)
    print("%s  branches %2d  update-norm ratio min %.4f median %.4f max %.4f  coherence median %.4g" % (m, len(a), min(a), st.median(a), max(a), med[m]))
for a, b in (("M2", "M1"), ("M5", "M4"), ("M3", "M1"), ("M2", "M0"), ("M5", "M0"), ("M1", "M0"), ("M4", "M0")):
    print("coherence %s / %s = %.2f" % (a, b, med[a] / med[b]))
for i in sorted({k[1] for k in lev}):                        # by rate level: median over the 3 batches
    g = lambda m: st.median(lev[(m, i)])
    print("level %d  M2/M1 %.2f  M5/M4 %.2f  M3/M1 %.2f  rho(M0) %.3g" % (i, g("M2") / g("M1"), g("M5") / g("M4"), g("M3") / g("M1"), g("M0")))
```

## 2. Other parked items

These came from an outside rating of the finished note. None was done.

- An equal-KL training arm: train two masks at rates chosen to give equal measured movement, and compare final scores. This is the experiment that would link the one-step result (W2) to the training result (W1). It needs GPU time.
- More models, tasks and seeds.
- For a paper version: move the 12-update BF16 diagnostic to an appendix (Figure 2 then loses panel b), and shorten the pre-registration detail in the main text.
- Before any citation is added for "Adam's first step is a sign step", read it at the source.
