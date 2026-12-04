#!/bin/sh
# Exploratory post-hoc diagnostics, gates 1 (replay) and 2 (ablation). Not part of the pilot's result.
# No API key on this pod. Usage: run_exploratory_1203.sh smoke|full
MODE=${1:-smoke}
cd /workspace/aes-exploratory
export HF_HOME=/workspace/hf PYTHONPATH=studies/option-a-g0/src
PY=/workspace/g0venv-vol/bin/python
S=studies/option-a-g0
D=/workspace/aeneid-studies/studies/option-a-g0
echo "START $MODE $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) tree $(git rev-parse HEAD^{tree})"
(cd $S/exploratory && sha256sum -c SHA256SUMS) || { echo HASH_MISMATCH; exit 9; }
if [ "$MODE" = smoke ]; then
  OUT=/workspace/exploratory/1203-smoke; mkdir -p $OUT
  $PY $S/exploratory/autopsy.py ablate --adapters-root $D/checkpoints/attempt1 --readouts-dir $D/results/readouts --data-dir $D/data/sft --out-dir $OUT/ablation --adapters B2 --n 2 || { echo SMOKE_ABLATE_FAILED; exit 1; }
  $PY $S/exploratory/autopsy.py replay --adapters-root $D/checkpoints/attempt1 --out $OUT/replay.json --models base,C1 --limit 4 --batch-size 4 --max-single 2 || { echo SMOKE_REPLAY_FAILED; exit 2; }
  echo "SMOKE_DONE $(date -u +%FT%TZ)"
else
  OUT=/workspace/exploratory/1203; mkdir -p $OUT
  $PY $S/exploratory/autopsy.py ablate --adapters-root $D/checkpoints/attempt1 --readouts-dir $D/results/readouts --data-dir $D/data/sft --out-dir $OUT/ablation || { echo ABLATE_FAILED; exit 1; }
  echo "ABLATE_DONE $(date -u +%FT%TZ)"
  $PY $S/exploratory/autopsy.py replay --adapters-root $D/checkpoints/attempt1 --out $OUT/replay.json --batch-size 48 --max-single 30 || { echo REPLAY_FAILED; exit 2; }
  echo "REPLAY_DONE $(date -u +%FT%TZ)"
  echo "ALL_DONE $(date -u +%FT%TZ); stopping the pod"
  runpodctl stop pod $RUNPOD_POD_ID
fi
