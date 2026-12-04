#!/bin/bash
# CPU pre-flight (owner ruling 12-04 11:28 ET): the launch gates that need no GPU, run on a CPU pod on the volume.
# Not a launch: no runpodctl call of any kind, no backstop, no model load, no generation, no GATE_EVIDENCE.json.
#   bash <clone>/studies/option-a-g0/exploratory/probe/preflight_cpu.sh <commit sha> <new output folder>
# The output folder must be new and under /workspace/probe-preflight/ (never under /workspace/probe/, the run's
# folder). Reads the volume (adapters, training data, model cache, Python environment) and writes only there.
# Gates, in the run's order: commit and clean checkout; volume inputs; environment versions WITHOUT CUDA; then
# probe.py preflight: pins, options, interpreter and numpy, Finding 11's pre-flight on the real model cache, the 6c
# weight pre-check on the real adapter files, manifest, held-out hashes and overlap, free disk.
# Not run here: CUDA, the stop path, worker load (production shape, distinct adapters), identity checks, canary.
# probe.py preflight refuses unless the interpreter running it (and its real path) is under /workspace/, and records
# it, the library versions, PROBE_CONTAINER_IMAGE and the OS in PREFLIGHT.json (GPU fields absent here, not a failure).
# Exit 0 = every CPU gate passed; 4 = a gate failed (reason on the PREFLIGHT_ line and in PREFLIGHT.json).
SHA=$1; PRE=$2
say() { echo "PREFLIGHT_FAIL exit 4: $1"; exit 4; }
cd "$(dirname "$0")/../../../.." || say "cannot enter the clone"
[ -n "$SHA" ] && [ -n "$PRE" ] || say "usage: preflight_cpu.sh <commit sha> <new output folder>"
case "$PRE" in /workspace/probe-preflight/*) ;; *) say "the output folder must be under /workspace/probe-preflight/" ;; esac
[ ! -e "$PRE" ] || say "output folder already exists: $PRE"
[ "$(git rev-parse HEAD)" = "$SHA" ] || say "checkout is $(git rev-parse HEAD), not $SHA"
[ -z "$(git status --porcelain)" ] || say "clone is not clean"
D=/workspace/aeneid-studies/studies/option-a-g0
for p in $D/checkpoints/attempt1/B1 $D/checkpoints/attempt1/B2 $D/checkpoints/attempt1/B3 $D/checkpoints/attempt1/B5 \
         $D/data/sft/B1.jsonl $D/data/sft/B2.jsonl $D/data/sft/B3.jsonl $D/data/sft/B5.jsonl /workspace/hf; do
  [ -e "$p" ] || say "missing on the volume: $p"
done
export HF_HOME=/workspace/hf PYTHONPATH=studies/option-a-g0/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# the run's CPU thread caps, before Python and torch start (owner, 12-04 14:09 ET); probe.py checks and records them
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
export VIRTUAL_ENV=/workspace/g0venv-vol PATH=/workspace/g0venv-vol/bin:$PATH   # the volume environment, explicitly
PY=/workspace/g0venv-vol/bin/python
CHECK='import sys, torch, transformers, peft, yaml, pydantic, numpy; assert sys.version_info[:3] == (3, 12, 16) and numpy.__version__ == "2.5.5" and torch.__version__.split("+")[0] == "2.15.0" and transformers.__version__ == "5.24.1" and peft.__version__ == "0.22.0"'
"$PY" -c "$CHECK" || say "the environment on the volume does not pass the version check (CUDA not checked here)"
echo "PREFLIGHT_START $(date -u +%FT%TZ) commit $SHA out $PRE interpreter $PY -> $(readlink -f "$PY")"
exec "$PY" -u studies/option-a-g0/exploratory/probe/probe.py preflight --out-dir "$PRE" \
  --adapters-root $D/checkpoints/attempt1 --data-dir $D/data/sft
