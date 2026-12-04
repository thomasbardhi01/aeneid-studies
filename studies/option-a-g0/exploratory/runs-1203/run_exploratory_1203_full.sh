#!/bin/sh
# Exploratory post-hoc diagnostics, gates 1 (replay) and 2 (ablation), full run. Not part of the pilot's result.
# Two chains side by side on one GPU: the ablation; and the batched replay followed by an unbatched
# base-model replay (the smoke run showed batched replies often differ in wording from the pilot's
# one-at-a-time replies, while one-at-a-time replays reproduce them exactly). No API key on this pod.
cd /workspace/aes-exploratory
export HF_HOME=/workspace/hf PYTHONPATH=studies/option-a-g0/src
PY=/workspace/g0venv-vol/bin/python
S=studies/option-a-g0
D=/workspace/aeneid-studies/studies/option-a-g0
OUT=/workspace/exploratory/1203
L=/workspace/logs
mkdir -p $OUT
echo "START full $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) tree $(git rev-parse HEAD^{tree})"
(cd $S/exploratory && sha256sum -c SHA256SUMS) || { echo HASH_MISMATCH; exit 9; }
( $PY $S/exploratory/autopsy.py ablate --adapters-root $D/checkpoints/attempt1 --readouts-dir $D/results/readouts --data-dir $D/data/sft --out-dir $OUT/ablation > $L/exploratory_ablate_1203.log 2>&1; echo "ABLATE_EXIT $? $(date -u +%FT%TZ)" ) &
( $PY $S/exploratory/autopsy.py replay --adapters-root $D/checkpoints/attempt1 --out $OUT/replay.json --batch-size 48 --max-single 10 > $L/exploratory_replay_1203.log 2>&1; echo "REPLAY_EXIT $? $(date -u +%FT%TZ)"
  $PY $S/exploratory/autopsy.py replay --adapters-root $D/checkpoints/attempt1 --out $OUT/replay_base_single.json --models base --batch-size 1 > $L/exploratory_replay_base_single_1203.log 2>&1; echo "BASE_SINGLE_EXIT $? $(date -u +%FT%TZ)" ) &
wait
echo "ALL_DONE $(date -u +%FT%TZ); stopping the pod"
runpodctl stop pod $RUNPOD_POD_ID
