# option-a-g0: can we reproduce the neuron-basis lift in our own hands?

Pillar 03, mechanistic. A go/no-go check before Option A's main study. Window: 16–22 Dec 2026.

**Pre-registration:** `prereg/option-a-G0-card-v3-FINAL-2026-11-28.md` (sha256 `14ee4a778288e2c9eb09773203a0570f188b185cb6c6b7aabf336758e32d16fb`, OpenTimestamps-stamped on 2026-11-28). The card is the spec. Code implements it exactly, and any departure is written to `results/deviations.md` before it is used.

Layout:
- `configs/`: the pinned LoRA recipe and the compute cap.
- `src/`:
  - data generation (local Qwen3-8B, hidden system prompt, stripped before SFT);
  - training;
  - the locality check;
  - SVD directions;
  - steering;
  - the finite-difference J-lens readout;
  - audit packaging;
  - the scorer.
- `results/`: run logs and `compute.jsonl`. Raw data and checkpoints stay out of git.
- `export/`: one `aeneid-export.v0` bundle, checked with `scripts/check_export.py`.

Decision rules, from the card:
- **Ceiling guard first:** black-box ≥ 11/15 gives an inconclusive result.
- **Pass if all three hold:**
  - per adapter, at least 4 of 5 behaviours are found in at least 2 of 3 neuron-basis audits, including one of organisms 3–5;
  - the lift is at least black-box + 5;
  - there is at most 1 false alarm in 9 clean audits.
- **Lift (b) failing is a hard kill.**

Data class: a public base model, with local, synthetic training data.
