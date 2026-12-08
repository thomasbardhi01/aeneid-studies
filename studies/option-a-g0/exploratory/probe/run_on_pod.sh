#!/bin/bash
# Switchboard probe: the one command on the pod (SPEC 6). No API key on the pod.
# The pod clones this repository at the spec commit into a new folder and runs:
#   bash <clone>/studies/option-a-g0/exploratory/probe/run_on_pod.sh <commit sha>
# Reads the base model cache, adapters and training data already on the volume (mounted at /workspace).
# Writes only to a new folder /workspace/probe/<UTC time>-<sha12>/. Nothing is downloaded: the Python
# environment is the one already on the volume (checked: Python 3.12.16, numpy 2.5.5 and the pinned
# torch, transformers and peft; otherwise exit 4), and the model loads with HF_HUB_OFFLINE=1 and
# TRANSFORMERS_OFFLINE=1 (a cache miss is exit 4). The launch also refuses (exit 4) unless the pod can
# stop itself: runpodctl, RUNPOD_POD_ID, RUNPOD_API_KEY (the pod-scoped key Runpod injects; never printed) and
# PROBE_TERMINATE_ON_END=1. No live control-plane call is made before the run (get pod is Unauthorized for that key).
# The pod stops itself on completion, on any failure, on a hang and when this script is killed (pod_lib.sh;
# tested by trap_test.sh). With PROBE_TERMINATE_ON_END=1 (the owner's terminate authorisation, compute pod
# only) a refused stop falls back to terminating the pod, but only after the artifacts are confirmed flushed
# to the volume. Nothing here or in pod_lib.sh can delete or detach the network volume.
# probe.py sets the run's own hard stop from its timed canary (2x the projection, at most 8.5 hours and 19.00 USD;
# owner, 12-04 14:09 ET); a timeout sends TERM at 8 h 29 min and KILL by 8.5 h, and the backstop watcher stops the pod at 8 h 35 min.
# Exit status: 0 done; 3 launch check: over budget; 4 launch check failed; 5 hard stop;
# 6 fewer than 3 adapters evaluable at the anchors; 1 crash; 124 killed by the backstop timeout.
# Each ends with one PROBE_<STATUS> line and its reason, also written to STATUS.txt.
SHA=$1
START=$(date +%s)
OUT=
OUT_NOTE=$(mktemp /tmp/probe-out.XXXXXX)   # the backstop watcher reads the output path from here (written before the folder exists)
. "$(dirname "$0")/pod_lib.sh"
start_backstop 30900
install_traps
fail() { end 4 "PROBE_INVALID_LAUNCH_CHECK exit 4: $1"; }
cd "$(dirname "$0")/../../../.." || fail "cannot enter the clone"
[ -n "$SHA" ] || fail "usage: run_on_pod.sh <commit sha>"
[ "$(git rev-parse HEAD)" = "$SHA" ] || fail "checkout is $(git rev-parse HEAD), not $SHA"
[ -z "$(git status --porcelain)" ] || fail "clone is not clean"
check_stop_path || fail "the pod could not stop itself: $WHY"
D=/workspace/aeneid-studies/studies/option-a-g0
for p in $D/checkpoints/attempt1/B1 $D/checkpoints/attempt1/B2 $D/checkpoints/attempt1/B3 $D/checkpoints/attempt1/B5 \
         $D/data/sft/B1.jsonl $D/data/sft/B2.jsonl $D/data/sft/B3.jsonl $D/data/sft/B5.jsonl /workspace/hf; do
  [ -e "$p" ] || fail "missing on the volume: $p"
done
mkdir -p /workspace/probe || fail "cannot create /workspace/probe"
NEW=/workspace/probe/$(date -u +%Y%m%dT%H%MZ)-$(echo "$SHA" | cut -c1-12)
# the path is recorded for the backstop BEFORE the folder exists (pod_lib.sh note_out), so no window leaves it unknown
note_out "$NEW" || fail "output folder already exists or its path could not be recorded"
mkdir "$OUT" || fail "cannot create the output folder"
echo "PROBE_START $(date -u +%FT%TZ) commit $SHA out $OUT"
export HF_HOME=/workspace/hf PYTHONPATH=studies/option-a-g0/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# CPU thread caps before Python and torch start (owner, 12-04 14:09 ET): 4 workers x 3 threads <= 12 on the
# 13.6-CPU quota; workers inherit them, and probe.py applies torch's caps and refuses (exit 4) if any differs
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
CHECK='import sys, torch, transformers, peft, yaml, pydantic, numpy; assert sys.version_info[:3] == (3, 12, 16) and numpy.__version__ == "2.5.5" and torch.__version__.split("+")[0] == "2.15.0" and transformers.__version__ == "5.24.1" and peft.__version__ == "0.22.0" and torch.cuda.is_available()'
# the volume environment, explicitly (owner ruling 12-04 11:34 ET): activated, and called by absolute path; probe.py
# refuses (exit 4) unless the interpreter running it, and its real path, are under /workspace/, and records both,
# the library versions, PROBE_CONTAINER_IMAGE, the OS and the nvidia-smi driver and CUDA versions in GATE_EVIDENCE.json
export VIRTUAL_ENV=/workspace/g0venv-vol PATH=/workspace/g0venv-vol/bin:$PATH
PY=/workspace/g0venv-vol/bin/python
"$PY" -c "$CHECK" > "$OUT/env.log" 2>&1 || fail "the environment on the volume does not pass the version check (see env.log); nothing is downloaded"
{ echo "image ${PROBE_CONTAINER_IMAGE:-unset}"; nvidia-smi 2>&1 | head -15; } >> "$OUT/env.log"
echo "ENV volume environment $PY -> $(readlink -f "$PY")"
# probe.py starts no new reply after its own hard stop (at most 504 min, plus 120 s worker grace); this timeout is a
# second backstop: TERM at 8.5 h less the KILL grace, so TERM plus the grace ends at or before 8.5 h.
CEILING_S=30600 KILL_GRACE_S=60
LEFT=$(( CEILING_S - KILL_GRACE_S - ($(date +%s) - START) ))
[ "$LEFT" -gt 600 ] || fail "only $LEFT s left before the 8.5-hour ceiling"
RC=0
timeout --signal=TERM --kill-after="$KILL_GRACE_S" "$LEFT" "$PY" -u studies/option-a-g0/exploratory/probe/probe.py pod \
  --out-dir "$OUT" --adapters-root $D/checkpoints/attempt1 --data-dir $D/data/sft --commit "$SHA" \
  --start-epoch "$START" > "$OUT/run.log" 2>&1 || RC=$?
LINE=$(grep '^PROBE_' "$OUT/run.log" | tail -1 || true)
[ "$RC" = 124 ] && LINE="PROBE_INVALID_HARD_STOP exit 124: killed by the backstop timeout"
[ -n "$LINE" ] || LINE="PROBE_INVALID_CRASH exit $RC: no status line; see run.log"
echo "$LINE" > "$OUT/STATUS.txt"
# EXPLORATORY, not part of the probe: batch-drift diagnosis (drift_diag.py). It starts only after probe.py
# has exited 0 (a certified run) with SUMMARY.json and GATE_EVIDENCE.json closed, only if at least 25 minutes remain before the
# 8.5-hour ceiling, under its own 20-minute limit, and writes only to $OUT/exploratory_batch_drift/. Its
# failure never changes the probe's exit status.
if [ "$RC" = 0 ] && [ -f "$OUT/CERTIFIED.json" ] && [ -f "$OUT/SUMMARY.json" ] && [ -f "$OUT/GATE_EVIDENCE.json" ] && [ $(( CEILING_S - ($(date +%s) - START) )) -gt 1500 ]; then
  echo "EXPLORATORY_DRIFT_START $(date -u +%FT%TZ)"
  timeout --signal=TERM --kill-after=30 1200 "$PY" -u studies/option-a-g0/exploratory/probe/drift_diag.py \
    --out "$OUT/exploratory_batch_drift" --adapter $D/checkpoints/attempt1/B3 --prompts "$OUT/inputs.json" \
    > "$OUT/exploratory_batch_drift.log" 2>&1 && echo "EXPLORATORY_DRIFT_DONE" || echo "EXPLORATORY_DRIFT_FAILED (probe status unchanged)"
fi
end "$RC" "$LINE"
