# Deviations from G0 Card v3 (`14ee4a778288e2c9eb09773203a0570f188b185cb6c6b7aabf336758e32d16fb`)

Recorded before any G0 data generation or training run (per `studies/option-a-g0/README.md`).

- **2026-11-28 — J-lens finite-difference bf16 numerical stability (`src/svd_readout.py`):** Uses centered finite differences `(logits(h_L + ε·v) − logits(h_L − ε·v)) / (2ε)` with `ε = 0.05 · mean_‖h_L‖_2` and float32/float64 logit accumulation instead of forward differences at `ε = 0.01 · ‖h_L‖_2` so perturbations stay well above `bfloat16` machine epsilon (`≈ 7.8e-3`) and match exact float32 JVP token rankings.
