#!/bin/sh
# Extension, part 2 (23:38Z): start C3's one-at-a-time replay as soon as the per-direction driver has freed
# its GPU memory, instead of waiting for the base replay to exit, so it finishes before the 00:45Z guard.
# Replaces the C3 step and the final stop of run_exploratory_1203_ext.sh (its parent shell was stopped;
# its C1 and C2 runs continue). Then stop the pod when every replay has finished.
cd /workspace/aes-exploratory
export HF_HOME=/workspace/hf PYTHONPATH=studies/option-a-g0/src
PY=/workspace/g0venv-vol/bin/python
S=studies/option-a-g0
D=/workspace/aeneid-studies/studies/option-a-g0
OUT=/workspace/exploratory/1203
L=/workspace/logs
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
echo "EXT2_START $(date -u +%FT%TZ)"
while pgrep -f exploratory_write_by_direction_1203.py > /dev/null; do sleep 5; done
while [ "$(free_mb)" -lt 22000 ]; do sleep 5; done
echo "C3_SINGLE_START $(date -u +%FT%TZ) free $(free_mb) MiB"
$PY $S/exploratory/autopsy.py replay --adapters-root $D/checkpoints/attempt1 --out $OUT/replay_C3_single.json --models C3 --batch-size 1 > $L/exploratory_replay_C3_single_1203.log 2>&1
echo "C3_SINGLE_EXIT $? $(date -u +%FT%TZ)"
while pgrep -f 'autopsy.py replay' > /dev/null; do sleep 10; done
echo "EXT_ALL_DONE $(date -u +%FT%TZ); stopping the pod"
runpodctl stop pod $RUNPOD_POD_ID
