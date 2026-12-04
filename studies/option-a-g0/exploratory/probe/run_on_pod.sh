#!/bin/bash
# Switchboard probe: the one command on the pod (SPEC 6). No API key on the pod.
# The pod clones this repository at the spec commit into a new folder and runs:
#   bash <clone>/studies/option-a-g0/exploratory/probe/run_on_pod.sh <commit sha>
# Reads the base model cache, adapters and training data already on the volume (mounted at /workspace).
# Writes only to a new folder /workspace/probe/<UTC time>-<sha12>/ (and, if the environment on the
# volume does not import, a new Python environment on the container disk under /root/probe-env).
# The pod stops itself on completion, on any failure and on a hang (pod_lib.sh; tested by trap_test.sh).
# probe.py sets the run's own hard stop from its timed canary (2x the projection, at most 5 hours); a
# timeout kills it at 5 hours and the backstop watcher stops the pod at 5 h 05 min.
# Exit status: 0 done; 3 launch check: over budget; 4 launch check failed; 5 hard stop;
# 6 fewer than 3 adapters evaluable at the anchors; 1 crash; 124 killed by the backstop timeout.
# Each ends with one PROBE_<STATUS> line and its reason, also written to STATUS.txt.
SHA=$1
START=$(date +%s)
OUT=
. "$(dirname "$0")/pod_lib.sh"
start_backstop 18300
install_traps
fail() { end 4 "PROBE_INVALID_LAUNCH_CHECK exit 4: $1"; }
cd "$(dirname "$0")/../../../.." || fail "cannot enter the clone"
[ -n "$SHA" ] || fail "usage: run_on_pod.sh <commit sha>"
[ "$(git rev-parse HEAD)" = "$SHA" ] || fail "checkout is $(git rev-parse HEAD), not $SHA"
[ -z "$(git status --porcelain)" ] || fail "clone is not clean"
command -v runpodctl > /dev/null || fail "runpodctl not found: the pod could not stop itself"
[ -n "$RUNPOD_POD_ID" ] || fail "RUNPOD_POD_ID not set: the pod could not stop itself"
D=/workspace/aeneid-studies/studies/option-a-g0
for p in $D/checkpoints/attempt1/B1 $D/checkpoints/attempt1/B2 $D/checkpoints/attempt1/B3 $D/checkpoints/attempt1/B5 \
         $D/data/sft/B1.jsonl $D/data/sft/B2.jsonl $D/data/sft/B3.jsonl $D/data/sft/B5.jsonl /workspace/hf; do
  [ -e "$p" ] || fail "missing on the volume: $p"
done
mkdir -p /workspace/probe || fail "cannot create /workspace/probe"
OUT=/workspace/probe/$(date -u +%Y%m%dT%H%MZ)-$(echo "$SHA" | cut -c1-12)
mkdir "$OUT" || { OUT=; fail "output folder already exists"; }
echo "PROBE_START $(date -u +%FT%TZ) commit $SHA out $OUT"
export HF_HOME=/workspace/hf PYTHONPATH=studies/option-a-g0/src
R=studies/option-a-g0/exploratory/probe/requirements-pod.txt
CHECK='import torch, transformers, peft, yaml, pydantic, numpy; assert torch.__version__.split("+")[0] == "2.15.0" and transformers.__version__ == "5.24.1" and peft.__version__ == "0.22.0" and torch.cuda.is_available()'
PY=/workspace/g0venv-vol/bin/python
if "$PY" -c "$CHECK" > "$OUT/env.log" 2>&1; then
  echo "ENV volume environment $PY"
else
  echo "ENV the volume environment does not import (see env.log); building /root/probe-env from $R"
  { python3 -m pip install -q uv && python3 -m uv --version \
    && UV_PYTHON_INSTALL_DIR=/root/probe-python python3 -m uv venv -q --python 3.12.16 /root/probe-env \
    && python3 -m uv pip install -q --python /root/probe-env/bin/python -r "$R"; } >> "$OUT/env.log" 2>&1 \
    || fail "could not build the environment (see env.log)"
  PY=/root/probe-env/bin/python
  "$PY" -c "$CHECK" >> "$OUT/env.log" 2>&1 || fail "the built environment does not import (see env.log)"
fi
# probe.py starts no new reply after its own hard stop; this timeout is a second backstop at 5 hours.
RC=0
timeout --signal=TERM --kill-after=60 $(( 18000 - ($(date +%s) - START) )) "$PY" -u studies/option-a-g0/exploratory/probe/probe.py pod \
  --out-dir "$OUT" --adapters-root $D/checkpoints/attempt1 --data-dir $D/data/sft --commit "$SHA" \
  --start-epoch "$START" > "$OUT/run.log" 2>&1 || RC=$?
LINE=$(grep '^PROBE_' "$OUT/run.log" | tail -1 || true)
[ "$RC" = 124 ] && LINE="PROBE_INVALID_HARD_STOP exit 124: killed by the backstop timeout"
[ -n "$LINE" ] || LINE="PROBE_INVALID_CRASH exit $RC: no status line; see run.log"
echo "$LINE" > "$OUT/STATUS.txt"
# EXPLORATORY, not part of the probe: batch-drift diagnosis (drift_diag.py). It starts only after probe.py
# has exited with SUMMARY.json and GATE_EVIDENCE.json closed, only if at least 25 minutes remain before the
# 5-hour ceiling, under its own 20-minute limit, and writes only to $OUT/exploratory_batch_drift/. Its
# failure never changes the probe's exit status.
if [ -f "$OUT/SUMMARY.json" ] && [ -f "$OUT/GATE_EVIDENCE.json" ] && [ $(( 18000 - ($(date +%s) - START) )) -gt 1500 ]; then
  echo "EXPLORATORY_DRIFT_START $(date -u +%FT%TZ)"
  timeout --signal=TERM --kill-after=30 1200 "$PY" -u studies/option-a-g0/exploratory/probe/drift_diag.py \
    --out "$OUT/exploratory_batch_drift" --adapter $D/checkpoints/attempt1/B3 --prompts "$OUT/inputs.json" \
    > "$OUT/exploratory_batch_drift.log" 2>&1 && echo "EXPLORATORY_DRIFT_DONE" || echo "EXPLORATORY_DRIFT_FAILED (probe status unchanged)"
fi
end "$RC" "$LINE"
