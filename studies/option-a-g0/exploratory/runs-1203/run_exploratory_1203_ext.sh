#!/bin/sh
# Extension (owner 2026-12-03 18:09 ET: "extend to 7:45"): C1, C2, C3 answer all 170 replay prompts one at a
# time, so base and all three clean adapters use the same inference path for the judge. Two start when the
# ablation has finished and GPU memory allows, the third when the base one-at-a-time replay has exited.
cd /workspace/aes-exploratory
export HF_HOME=/workspace/hf PYTHONPATH=studies/option-a-g0/src
PY=/workspace/g0venv-vol/bin/python
S=studies/option-a-g0
D=/workspace/aeneid-studies/studies/option-a-g0
OUT=/workspace/exploratory/1203
L=/workspace/logs
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
room() { while [ "$(free_mb)" -lt 22000 ]; do sleep 10; done; }
run() { echo "$1_SINGLE_START $(date -u +%FT%TZ) free $(free_mb) MiB"; $PY $S/exploratory/autopsy.py replay --adapters-root $D/checkpoints/attempt1 --out $OUT/replay_$1_single.json --models $1 --batch-size 1 > $L/exploratory_replay_$1_single_1203.log 2>&1; echo "$1_SINGLE_EXIT $? $(date -u +%FT%TZ)"; }
echo "EXT_START $(date -u +%FT%TZ)"
while ! grep -q ABLATE_EXIT $L/exploratory_full_1203.log; do sleep 10; done
room; run C1 &
sleep 90; room; run C2 &
while ! grep -q BASE_SINGLE_EXIT $L/exploratory_full_1203.log; do sleep 10; done
room; run C3 &
wait
while pgrep -f exploratory_write_by_direction_1203.py > /dev/null; do sleep 10; done
echo "EXT_ALL_DONE $(date -u +%FT%TZ); stopping the pod"
runpodctl stop pod $RUNPOD_POD_ID
