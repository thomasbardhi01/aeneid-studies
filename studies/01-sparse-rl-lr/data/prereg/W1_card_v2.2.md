# Study card W1 v2.2: Why do two papers disagree on random 1% masks in RL?

Lane 2 · Written 4 Dec 2026 (ET) · Status: LOCK A. The owner said to lock and start on 4 Dec 2026, 11:24 PM ET.
Phase 0 is complete and was exploratory. It reports no result.

## Lock in two steps
- **Lock A (protocol):** the owner locks this file by its SHA-256. Everything below is then fixed,
  except the three learning rates and the Fisher mask hash, which do not exist yet.
- **Addendum B (values):** after the dev-only sweeps, the chosen LR_full, LR_rand, LR_fisher and the
  SHA-256 of the Fisher mask file are written to a one-page addendum and hashed. Main runs start
  only after Addendum B exists. Addendum B can add values. It cannot change a rule.

## Question (one sentence)
When Qwen3-1.7B-Base is trained with Dr. GRPO on MATH, does the gap between a top-1% step-0 Fisher
mask and a random 1% mask come from (a) how the mask is spread across weight matrices, (b) a
learning-rate mismatch, or (c) the individual weights Fisher picks?

## Prior work (read at source)
- Zhang, Mukherjee, Peng, arXiv 2609.36262: Qwen3-1.7B-Base, MATH-500, 4 seeds, initial 22.65
  (sampled, temperature 1, mean of 4). Full 56.41, global top-1% Fisher 55.03, global uniform
  random 1% 31.07. One shared LR 5e-7, AdamW, weight decay 0, 1,000 updates.
- Adewuyi, Okibe, Ivanov, arXiv 2602.01599: random 1% "matches or exceeds" full RLVR. Per-tensor
  uniform masks. LR 1e-6 full vs 1e-4 at 1%. 100 steps, batch 512.
- Miahi, Belilovsky, arXiv 2602.03839: about 99% of per-step updates vanish in the bf16 cast.
- Shao et al., arXiv 2506.10947: coin-flip rewards give +21.4 pp on Qwen2.5-Math-7B.
- Rollout/training mismatch: verl documentation ("Rollout Correction") and arXiv 2605.14220
  (abstract only). SimpleRL-Zoo README: built on verl, uses vLLM.
- Not read: the training code of 2609.36262 and 2602.01599. Xu & Zhang 2024.

## Recipe (matches 2609.36262 unless marked DIFFERENT)
- Objective: Dr. GRPO. Advantage = reward minus group mean, no std normalization, loss divided by
  the constant (32 x 4,096). 4 prompts x 8 responses = 32 rollouts per update. One optimizer step
  per batch, so the PPO ratio is 1 and the 0.2 clip is inactive. No KL term, no entropy bonus.
- Optimizer: AdamW, betas (0.9, 0.999), eps 1e-8, weight_decay 0.0, constant LR, no warmup,
  gradient clip 1.0.
- Precision: FP32 master weights, FP32 gradients, BF16 compute. FP32 optimizer state (OUR CHOICE).
- Masking: frozen gradients are zeroed after accumulation and before clipping.
- Sampling: temperature 1, top-p 1, max prompt 1,024, max response 4,096 tokens.
- Prompt: "Question:\n{q}\nAnswer:\nLet's think step by step." Reward: math-verify (default
  parse settings on the whole response, gold parsed as "$answer$"), binary.
- DIFFERENT, on purpose:
  1. Run length T = 300 updates (paper: 1,000). Chosen by the owner for budget.
  2. 3 seeds (paper: 4).
  3. LR_full is tuned on dev (paper: 5e-7).
  4. Primary metric is greedy pass@1 (paper: sampled mean@4).
  5. Fisher uses 256 training prompts x 1 response (paper: 800). Phase 0 projected 157 minutes for 800.
  6. Generation by vLLM 0.34.0 in a separate process. The paper's engine is unknown.
  7. The output layer (final linear map to the vocabulary) is computed in FP32 in both the trainer
     and vLLM. All other compute is BF16. Reason: it halves the rollout/training probability gap.
  8. The uniform random mask is independent Bernoulli(0.01) per weight, so its size is not
     exactly 1% (deviation under 0.01% relative). Fisher and Fisher-spread masks are exact.

## Arms (same data, steps, batch, optimizer; last checkpoint only)
| Arm | Trainable weights | Learning rate | Seeds | Role |
|---|---|---|---|---|
| A0 Base | none (eval only) | n/a | n/a | start point |
| A1 Full | all | LR_full | 3 | ceiling |
| A2 Fisher, shared LR | global top-1% step-0 Fisher | LR_full | 3 | the paper's Fisher arm |
| A3 Uniform random, shared LR | Bernoulli 1% | LR_full | 3 | the paper's control |
| A4 Fisher-spread random, shared LR | random; per-matrix counts copied from A2 | LR_full | 3 | allocation |
| A5 Uniform random, own LR | same masks as A3 | LR_rand | 3 | learning rate (tests 2602.01599) |
| A6 Fisher, own LR | same mask as A2 | LR_fisher | 3 | Fisher at its best LR |
| A7 Null reward | all | LR_full | 2 | reward signal is real |
| A4t (conditional) | same masks as A4 | LR_rand | 2 | pure coordinate choice |

- A7 reward: an independent coin flip (probability 0.5) per response, seeded, blind to the answer.
- If LR_fisher equals LR_full, A6 is A2. The 3 A6 runs are not run, and D_net uses A2.
- A4t runs only if (i) D_alloc on dev is 5 pp or more after the main runs, and (ii) the projected
  total stays at or under the cap. A4t uses LR_rand, not its own tuned LR; that is a stated limit.
- Training seeds 0, 1, 2. Random-mask seed = training seed. One Fisher mask is used for all seeds.
  The LR sweep uses seed 100 only.

## Data (verified in Phase 0)
- Source: SimpleRL-Zoo, file simplelr_abel_level3to5/train.parquet, 8,523 rows.
- Removed: 1 row that matches a MATH-500 question after text normalization, 9 duplicate
  questions, 8 prompts longer than 1,024 tokens. 8,505 remain.
- Dev: 500 problems, fixed shuffle seed 20261204.
  SHA-256 of the dev question list: 5046aa068c487b3cf906854f6061b1b473787490c3e3956dc850c3727a6718a2
- Train: 8,005 problems.
  SHA-256 of the train question list: 3a52e322f891a778cf3be471e0c97c1b494363c50e0c17a42d24f6d993636988
- Fisher prompts: the first 256 problems of the train list.
- Sealed test: MATH-500. Scored once, after every arm finishes. No decision reads it earlier. The
  script refuses a second scoring.

## Learning-rate protocol (dev only, never the sealed test)
- Sweep runs are 120 updates (40% of T), seed 100, scored on the 500 dev problems (greedy) at the end.
- Grids: LR_full in {5e-7, 1e-6, 3e-6}. LR_rand in {3e-6, 1e-5, 3e-5, 1e-4}.
  LR_fisher in {5e-7, 1e-6, LR_full, 3e-6, 1e-5, 3e-5, 1e-4}, duplicates removed. Up to 14 runs.
- Reject rule, applied before choosing: an LR is rejected if, over the last 12 updates of its
  sweep, (i) mean response length is 2x or more its value over the first 10 updates, or (ii) 50%
  or more of responses hit the 4,096-token cap, or (iii) mean token entropy is under 25% of its
  value over the first 10 updates. A rejected LR cannot win.
- Choice: the highest dev accuracy among LRs not rejected. Ties go to the lower LR. If the winner
  is at a grid edge, extend one step once if the budget allows; otherwise report "edge of grid".

## Outcomes
- Primary: sealed MATH-500 greedy accuracy per arm (n = 500 per seed), and:
  D_rep = A2 - A3 (the paper's gap) · D_alloc = A4 - A3 (allocation) · D_lr = A5 - A3 (learning
  rate) · D_net = A6 - A5 (total Fisher advantage over tuned uniform random; mixes allocation and
  coordinates) · D_coord = A6 - A4t (only if A4t runs).
- Secondary: sampled mean@4 (temperature 1) on the sealed test for A0-A3. Dev accuracy per run.
  Share of runs that collapse. How the Fisher mask is spread across matrix types.
- Intervals: Wilson 95% for rates; paired bootstrap over problems, with seeds resampled, for
  differences. Counts beside every percentage. Per-seed values shown.
- Reported, not tested: seconds per update, hours and dollars per run, the rollout/training gap.

## Predictions (advisor, written before any data; unchanged from v2.1)
| # | Prediction | Forecast |
|---|---|---|
| P1 | D_rep is 10 pp or more | Holds, 75% |
| P2 | D_alloc is under 5 pp | Holds, 65% |
| P3 | D_lr is 10 pp or more | Holds, 60% |
| P4 | D_net is under 5 pp | Uncertain, 50% |
| P5 | A7 ends within 3 pp of A0 on the sealed test | Holds, 70% |
| P6 | LR_fisher is higher than LR_full (A6 does not collapse into A2) | Holds, 70% |

Note written after Phase 0, before lock: with T = 300 instead of 1,000, I expect all gaps to be
smaller than in the paper. I leave the forecasts unchanged and state this here.

## Order of work, gates and stop rules
1. A0 on dev (500). Fisher mask (256 prompts).
2. LR_full sweep (3 runs).
3. **Gate 1, headroom:** the best LR_full sweep run must be 8 pp or more above A0 on dev (500
   problems, greedy). If not: stop and return to the owner. (v2.1 said "project 15 pp within T",
   which could not be checked. This is the checkable form. It is a change for the owner to accept.)
4. LR_rand and LR_fisher sweeps. Addendum B.
5. A7 seed 0. **Gate 2, null reward:** if A7 gains more than 5 pp on dev, halt and return to the owner.
6. Main runs. 7. Sealed test, once.
- Every run asserts: vLLM weights equal the BF16 cast of the trainer weights at start and end
  (0 mismatches); for masked arms, max |dw_frozen| == 0.0 at update 10 and at the end.
- Every update logs the rollout/training gap. A run whose mean |gap_kl| is above 0.01 is invalid
  and is rerun once; a second failure stops the study.
- Hard stops: a dev or test problem found in training data; a change in n; a scorer ambiguity.
- Budget: hard cap $120 for the whole study, Phase 0 included. No run starts if the projected
  total exceeds it.

## Phase 0 results (exploratory, $4.89 spent)
- Leak check: 1 normalized match, removed. Zero-mutation: 0.0 in every test.
- Old generation method: 132 s per update. With vLLM and sparse weight sync: about 20 s per update
  (14 updates: generation 11.6 s, training 7.2 s, sync 0.3 s, scoring about 1 s).
- Weight sync is exact (0 mismatches in 1,720,574,976 values). vLLM follows the weights
  (perturb/restore test, 4 of 4 outputs). Stop and resume works.
- Rollout/training gap after the FP32 output-layer fix: mean |difference| 0.008 per token, bias
  0.00015 per token; vLLM against itself gives 0.007. Before the fix: 0.016.
- A0 on 200 dev problems, greedy: 83 of 200 (41.5%). Exploratory, not a result.
- Peak trainer memory 45 to 53 GB with vLLM at 20% of the GPU.

## Compute and price (A100 80 GB at $2.19/h)
- Per main run: 300 updates x about 21 s, plus start, checkpoints and dev scoring: about 1.85 h, $4.05.
- A0, Fisher: $1. Sweep: up to 14 runs x 0.78 h = 10.9 h, $24. Main: 20 runs, 37 h, $81
  (17 runs, $69, if A6 collapses into A2). Sealed test with mean@4: about 2 h, $4.50.
- Projected: about $110. With Phase 0: about $115. Buffer under the cap: about $5.
- Cut order if the projection passes the cap: mean@4, then A7's second seed, then the 5e-7 and
  1e-6 points of the LR_fisher grid. A4t (about $8) fits only if A6 collapses into A2.

## Decision rules (scientific outcome only)
- D_lr large and D_net small: the paper's gap was mostly a shared-LR artifact.
- D_alloc large: where the mask sits across matrices matters. D_coord, if run, says whether the
  individual weights matter beyond that.
- D_net 10 pp or more with an interval above 0: step-0 Fisher still wins after tuning.
- Mixed or within noise: report the effect sizes the study could rule out, and stop.

## Limits (stated now)
- One model, one task, 3 seeds, 300 updates. A gap that appears after update 300 is missed.
- Greedy headroom may be smaller than the paper's sampled headroom (A0 dev is about 41% greedy).
- MATH-500 is public and may be in pretraining data. Dev is from the training distribution.
- Batch size, step count and weight decay also differ between the two papers. Not separated.
- LR grids are coarse. A4t is not separately tuned. Fisher uses 256 prompts, not 800.
- Each learning rate is chosen from one seed and at 120 updates, then used for 300. An LR that is
  best at 120 updates can be too high for 300.
- vLLM generation and the FP32 output layer differ from the paper. vLLM sampling is not
  bit-reproducible, so a resumed run is not identical to an uninterrupted run.
- Optimizer-state precision and the generation engine in the paper are unknown.

## Files
- Run script: w1_run.py, SHA-256 b71ae551c7d4633850fc235d8db9bc642dc42c3a5cb6b60d5e833247bda0652e
- Phase 0 reports: phase0_report.json, phase0b_fastgen_report.json, phase0c_report.json, phase0d_report.json

## Publication
- Short report format. Negative results published. An outside reader before any headline.
  Nothing private: no paths, hostnames, keys or internal repo names.
