# W2 proposal v0.3 (LOCKED 2026-12-06 for Stages A and B): Does Fisher mass predict learning rates in sparse RL post-training?

Status: locked for Stages A and B. Tom approved Stages A and B on a decision card on 2026-12-06 (hard cap $12). Stage C is not approved. Revised after two external reviews (GPT, Grok) and the W1 weight autopsy.
Version 0.2 is kept as `W2_proposal_v0.2_before_review.md`. Section 10 lists what changed and why.

## 1. Summary

When only a small set of weights (a "mask") is trained during RL post-training, the learning rate that works depends on
which weights are in the mask. In W1, a random 1% needed about 20 times the full-training rate; the top-1% Fisher weights
needed about 2 times. **Question: can a quantity measured before training predict the correct rate for a mask, and is the
Fisher mass of the mask a better predictor than its density?**

This is a question, not a claimed rule. Version 0.2 said "alpha = 1/2 is predicted". Both reviewers showed that this is
only a hypothesis (section 3). The study now compares several predictors that are fixed before the runs.

The work has three stages. Only Stages A and B (about $10) are proposed for approval now. Stage C (up to $30) needs a
pass at the gate and a separate approval.

## 2. Prior work (read by the author; F = full text, A = abstract or summary only)

| Work | Finding | Gap |
|---|---|---|
| Xu & Zhang, ICML 2024, arXiv 2405.02596 (A) | Random masks match full supervised fine-tuning at much higher rates. Linear-regression theory: stable rate grows like 1/p. | Supervised only. No chosen masks. |
| Adewuyi et al., ICML 2026, arXiv 2602.01599 (F) | Random 1% matches full RLVR. Rates 100x at 1%, 1,000x at 0.1%. | No rule, no KL measurement, no chosen masks. |
| Zhang, Mukherjee, Peng, arXiv 2609.36262 (F) | Top-1% Fisher keeps 96% of the full-training gain; random 1% keeps little. | One rate for all masks. |
| Same authors, ICLR 2027 author response of 2026-11-16 (read 2026-12-06 through an indexed copy; OpenReview itself blocked the fetch) | Qwen3-4B-Base: Fisher beats random at 0.5%, 1% and 5% (53.60% against 27.75% at 1%). FP32 weights and Adam state, BF16 forward. | No discussion of rates per mask, rate sweeps, or KL in the reviews or responses shown. The full revised paper was not checked. |
| Zhu et al., arXiv 2511.08567 (A) | On-policy RL has an implicit per-step KL limit. Part of the apparent sparsity is BF16 rounding. | No rate rule for masks. |
| SMET, SµPar (A, via a survey page) | Scale the rate by 1/sqrt(density). | These are for sparse forward networks (weights removed). Our case is a frozen-update mask on a dense network. They are an analogy, not prior proof. |
| Sung et al. 2021 (FISH masks), TRPO / natural gradient, rsLoRA, LoRA+ (A) | Fisher-chosen masks; KL-limited steps; rate scaling for low-rank updates. | None tests rate prediction for chosen masks in RLVR. |
| W1 (ours; 300 updates, Qwen3-1.7B-Base, 3 seeds) | Shared rate: Fisher beats random by 28.0 points [25.4, 30.7] (sampled). Own rates: 1.2 [-0.6, 3.1]. | Rates came from a coarse grid and an untested reject rule. |
| W1 autopsy (ours; exploratory, not independently checked) | See section 4. | — |

Grok searched X and arXiv for the last 8 weeks: no rebuttal, follow-up or rate rule for the two papers was found (its
search, not checked by the author).

**Wording correction.** The two papers do not contradict each other. They ran different settings (one shared rate
against tuned rates). W2 does not claim to "resolve a contradiction".

**What could be new (narrow):** (1) a pre-training quantity that predicts how far a masked Adam update moves the policy;
(2) Fisher mass beating density in predictions written before the runs; (3) whether the Fisher advantage disappears at
matched policy movement. Everything else is known.

## 3. The candidate rule and its limits

Notation: F is the Fisher matrix at the start of training. phi(M) is the share of the diagonal Fisher mass inside mask M.
u is the update direction of the optimizer (for Adam at step 1, about the sign of the gradient). eta is the learning rate.

- Exact second-order form: KL after one step ≈ 1/2 · eta² · C(M), with **C(M) = uᵀ P_M F P_M u** (the directional
  curvature; P_M keeps only the masked weights).
- If F is diagonal and every masked weight moves by eta, then C(M) = Tr(F) · phi(M), and equal KL gives
  eta(M) = eta_full · phi(M)^(-1/2).
- **Limits (from the reviews):**
  1. It holds only for the first Adam step, and only where |gradient| is much larger than Adam's eps.
  2. F is not diagonal. If the masked weights act together (strong off-diagonal terms), C(M) can scale like phi², and
     the same KL argument gives alpha = 1. So alpha = 1/2 against alpha = 1 does not separate "KL theory" from
     "curvature theory". Both exponents are possible inside the KL theory.
  3. **Distance is not progress.** Equal KL means equal movement, not equal learning. The useful quantity is
     improvement per unit of movement: g_Rᵀu / sqrt(uᵀFu), where g_R is the reward gradient.
  4. The rollout model is BF16. A movement in the FP32 master weights that does not change the BF16 value does not
     change the policy that collects data.

## 4. Evidence from the W1 autopsy that shapes the design

From `research/small-models/autopsy/W1_autopsy_findings_stage01.md` (read in full; exploratory).

- **Movement without learning.** The coin-flip arm (A7) moved about as far as full training (relative change 6.0e-5
  against 7.4e-5), on mostly the same weights, and gained nothing. The direction differed: cosine 0.24 between two real
  seeds, 0.00 between real and coin-flip. This supports limit 3.
- **Rounding decides which weights change.** 97% of weights smaller than 2^-12 changed in BF16; about 0% of weights
  larger than 2^-6 did. At 5e-7 only 8.5% of a random mask's weights changed in the rollout model over 300 updates;
  at 1e-5, 60%. This supports limit 4 and gives a competing explanation of the "rate puzzle".
- **Step-0 Fisher is a weak guide** to where training moves (top-1% Fisher weights are 2.2x chance among the most-changed
  weights for real reward, 1.7x for coin flip).
- **Different weights, same behaviour.** Tuned random and tuned Fisher agree on single test items as much as two seeds
  of one arm do (about 87%; the re-scoring floor is 94 to 96%).

## 5. Predictors compared (all fixed before any run)

| # | Predictor of KL per step | Source |
|---|---|---|
| P1 | density p | SMET analogy |
| P2 | p² (gives the 1/p rule) | Xu & Zhang |
| P3 | Fisher mass share phi(M) | v0.2 |
| P4 | Adam-weighted diagonal Fisher (uses the real first-step sizes) | GPT review |
| P5 | Directional curvature C(M), from one calibration step | GPT review |
| P6 | Share of masked weights whose BF16 value changes | Grok review, autopsy |
| P7 | Update norm | baseline |

P5 and P6 need one optimizer step to measure, so they are "cheap calibration" predictors, not pure pre-training
quantities. This is stated in every result.

## 6. Hypotheses

- **H1 (movement).** Observed KL per step K_obs is predicted by 1/2 · eta² · Tr(F) · phi(M).
  Measure: median |log2(K_obs / K_pred)| over all single-step branches. Pass at 1 or less (within a factor of 2).
- **H2 (Fisher mass beats density).** On masks of the same density (uniform, top-Fisher and layer-matched random at 1%;
  uniform and top-Fisher at 0.1%), P3 has a lower prediction error than P1. Density cannot separate these masks at all,
  so a failure of P3 here is a clear negative result.
- **H3 (rate selection, Stage C only).** For 0.1% masks never trained before, the rate chosen by a fixed rule gives a
  final score within 2 points of the best tested rate ("regret" of 2 points or less; sampled metric). Three rules are
  compared: p^(-1/2), p^(-1), and the Fisher-mass rate locked after Stage A. No exponent is fitted.
- **Descriptive only (was H4).** Whether Fisher and random masks reach the same score at matched movement. An
  equivalence test needs more seeds than $40 buys, so no "equal" claim will be made.

## 7. Design

**Stage A. Set-up and audits (about 2 GPU-hours, about $4.40).**
- Diagonal Fisher on two independent halves of 800 prompts each. Masks are chosen on half A; phi is measured on half B.
  (v0.2 used 400 per half; the Fisher paper used 800.) Split-half agreement of the masks is reported.
- Masks: M0 full; M1 uniform 1%; M2 top-Fisher 1%; M3 layer-matched random 1% (same count per layer as M2, random
  inside each layer); M4 uniform 0.1%; M5 top-Fisher 0.1%.
- Implementation audit: mask applied to gradient and to the Adam state; weight sync to the rollout engine; KL code
  tested on a case with a known answer.
- Repeat-noise check: score one trained W1 model twice in one session, then with fixed batch order, to find why greedy
  scores of trained models are not repeatable (3 to 7% of items flipped in W1; the base model repeats exactly).

**Stage B. Mechanism (about 2.5 GPU-hours, about $5.50).**
- 3 gradient batches × 6 masks × 3 small rates = 54 single-step branches from the base model.
- For each branch, measured on **both** the FP32 model and the BF16 model: KL on held-out prompts, update norm, and all
  predictors P1 to P7.
- KL is defined to match the Fisher: sequence-level, on responses sampled from the old policy, D_KL(old ‖ new).
  Step KL (update t to t+1) and cumulative KL (base to update t) are reported separately.
- Reward-gradient alignment g_Rᵀu / sqrt(uᵀFu), with g_R from prompts that were not used for the step.
- 10-update runs for M0, M1 and M2 with 2 seeds, to see how long the first-step picture lasts.
- Stress test only (not a claim): one bottom-Fisher 1% mask in the single-step branches.

**Gate after Stage B: stop and write the negative result if any of these is true.**
1. Median |log2(K_obs/K_pred)| is above 1 **and** P3 is not better than P1 on same-density masks.
2. The prediction works only in FP32 and not in the BF16 rollout model.
3. The prediction breaks within 10 updates.
4. (Grok) KL is not monotonic in eta² · phi.

If the gate stops the study, the result is still useful: it says which predictor (if any) does describe policy movement,
and it gives the size of the rounding effect per mask.

**Stage C. Prospective test (at most 13.5 GPU-hours, about $30; separate approval).**
14 runs: full training × 2 seeds; uniform 0.1% and top-Fisher 0.1%, each at three rates (p^(-1/2) = 1.58e-5,
p^(-1) = 5e-4, and the Fisher-mass rate) × 2 seeds. Run length and the Fisher-mass rate are locked after Stage A.
Rates where the BF16 model does not move in Stage B are flagged before the runs. Every run saves weights and optimizer state.

**Caps.** Stages A and B: $12 hard cap (estimate $10). Whole study: $40. Price basis: A100 80 GB at $2.19 per hour.

## 8. Measurements and analysis fixed before the runs

- Primary score: mean of 4 samples at temperature 1 on the 500-problem dev set. Greedy is secondary.
- The dev set is used both to choose and to score. All Stage C scores are therefore labelled "selection set, optimistic".
  MATH-500 is not used (it was opened in W1). No clean held-out set exists yet; this is a stated limit.
- One seed per cell gives a "winner's curse": the best cell looks better than it is. Stage C uses 2 seeds per cell and
  reports regret, not the best score.
- H1 and H2: prediction error per predictor, with a bootstrap over gradient batches. H3: regret per rule.
- One primary measure per hypothesis. Everything else is labelled exploratory.

## 9. Permitted claims (strongest sentence for each outcome)

| Outcome | Strongest permitted sentence |
|---|---|
| Gate fails | "In one 1.7B model, Fisher mass did not predict the policy movement of masked Adam updates better than density." |
| H1 and H2 pass, Stage C not run | "Fisher mass predicted first-step policy movement within a factor of 2 and better than density, in one model." |
| H3 passes for the Fisher-mass rule only | "A rate fixed before training from Fisher mass was within 2 points of the best tested rate on two unseen masks (2 seeds, selection set)." |
| Any outcome | No "law", no "equal", no claim beyond Qwen3-1.7B-Base, GRPO, math, short runs. |

Target if all passes: a workshop note. Not a full paper.

## 10. What changed from v0.2, and why

| Review point | Source | Change |
|---|---|---|
| Papers are not a contradiction | GPT | Wording corrected (section 2) |
| alpha = 1/2 is a hypothesis; off-diagonal Fisher can give alpha = 1 | GPT, Grok | Rule demoted to candidate; directional curvature added (section 3) |
| Distance is not progress | GPT, autopsy | Alignment measure added; old H4 demoted |
| H2 "curve collapse" not defined | GPT | Replaced by same-density comparison |
| H3 scoring too permissive (3 of 4 grid cells were a hit) | GPT | Regret with 2-point tolerance; fixed rules; no fitted exponent |
| H4 not testable under $40 | GPT | Descriptive only |
| Fisher halves had 400 prompts | GPT | 800 per half |
| KL not defined | GPT | Sequence-level, old-policy samples; step and cumulative separate |
| Winner's curse, dev set reuse | GPT | 2 seeds per cell; scores labelled optimistic |
| Bottom-Fisher claim cannot fail | GPT | Stress test only |
| FP32 against BF16 | GPT, Grok, autopsy | Both measured; gate condition 2; predictor P6 |
| Layer-matched random control | GPT | Mask M3 |
| SMET / SµPar are a different setting | GPT | Marked as analogy |
| Stage 1 has the best information per dollar | Grok, GPT | Only Stages A and B proposed now |
| Larger Stage 1 grid (8 masks × 6 rates × 3 step counts) | Grok | Not adopted: GPT's 54 branches plus 10-update runs fit the $10 limit; Grok's grid does not |

## 11. Remaining weaknesses (author's view)

1. One model, one task, short runs. Any result is a hypothesis for other settings.
2. No clean held-out set. Stage C scores are optimistic.
3. The autopsy findings are exploratory and not independently checked.
4. The Fisher authors' November response was read through an indexed copy only. It shows no rate check per mask. The revised paper itself was not checked.
5. If rounding (P6) explains most of the rate effect, the Fisher-mass question becomes less interesting, but the
   rounding result is then the finding.
6. The Fisher group can publish this first; they have the code and the budget.
7. Stage B cost is an estimate. The real cost is measured in Stage A; the $12 cap holds in any case.
