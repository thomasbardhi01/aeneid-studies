# W2 Addendum 3: cheap checks (written 2026-12-06 22:10 ET, before any data of these checks)

Approved by the owner on a decision card ("Cheap checks first (cap $4)"). One pod, A100 80 GB, $2.19 per hour.

## Check 1: prospective test of predictor P9 on unseen masks
P9 was found post hoc in Stage B. Its claim, with no fitted constant:
  C(M) / C(full) = ( S(M) / S(full) )²,  S(M) = sum over the mask of sqrt(per-response diagonal Fisher), Fisher half B.
The equal-movement rate multiplier is then S(full) / S(M).
New masks (none was measured before; masks are chosen on Fisher half A):
- N1: top-Fisher 0.3%
- N2: uniform random 3%
- N3: "second band": the weights ranked between the top 1% and the top 2% by Fisher
- N4: mixture: top-Fisher 0.5% plus uniform random 0.5%
Also repeated as controls: M0 full, M1 uniform 1%, M2 top-Fisher 1%.
The predictions are written to a file before the first measurement. 2 gradient batches, 3 rates per mask in the small-step range.
**Pass rule:** for at least 3 of the 4 new masks, the measured rate multiplier is within a factor of 1.5 of the P9 prediction
(|log2(C ratio observed / predicted)| <= 1.17, median over batches and rates). P2 (density squared) and P3 (Fisher mass) are scored the same way.
If P9 fails, it is reported as a failed post hoc idea, and the calibration step (P5) remains the only working tool.

## Check 2: no-reward gradient batch (lab rule of 17:41 ET)
One gradient batch with coin-flip rewards. Masks M0, M1, M2. Reported: C(M) for the coin-flip gradient against the real
gradients, and the mask ratios. Expectation (from the autopsy): the movement is about the same without reward. No pass rule; descriptive.

## Check 3: BF16 noise floor inside the vLLM rollout engine
Stage B measured the floor on the trainer-side BF16 copy. Here: 16 fixed responses; per-token log-probability of the
actual token from the engine (prompt log-probabilities). Compared: same weights twice; 1, 100 and 10,000 weights changed by one BF16 step.
Metric: root mean square change of the per-token log-probability, for the engine, for the trainer BF16 copy and for FP32
arithmetic on the same weights. **Reading rule:** the floor is "confirmed in the engine" if, for 100 changed weights, the engine's
RMS change is at least 10 times the FP32-arithmetic RMS change.

## Check 4: read `noise_report.json` from the volume. No compute beyond the pod above.

Hard time limit on the pod: 100 minutes (about $3.65).
