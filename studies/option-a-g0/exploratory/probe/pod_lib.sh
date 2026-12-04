# Shutdown logic for run_on_pod.sh, sourced (bash). Kept apart so trap_test.sh can exercise exactly this
# code with a stand-in runpodctl. The pod stops itself on every path:
#   normal completion and every handled failure  -> end() -> stop_until_done
#   any unhandled failing command (ERR), any exit (EXIT), TERM/INT/HUP signals -> the traps -> end()
#   a hang or a killed shell -> the backstop watcher, a separate process started first, which after
#   BACKSTOP_S seconds keeps trying to stop the pod until a stop call succeeds.
# Every runpodctl call is bounded (STOP_TIMEOUT_S). A pod on a network volume may refuse "stop"; it is then
# terminated (outputs are on the volume). The launch refuses (exit 4) unless this whole path is available:
# runpodctl present, RUNPOD_POD_ID set, PROBE_TERMINATE_ON_END=1, and a bounded "runpodctl get pod" works.
# A failed stop is never ignored: end() reports STOP_FAILED and leaves a detached loop retrying, beside the
# backstop watcher, until a stop call succeeds. On any death of the run, end() writes a fallback
# GATE_EVIDENCE.json if probe.py did not write one, recording whether the phase-two marker exists.

STOP_TIMEOUT_S=${STOP_TIMEOUT_S:-60}
STOP_RETRY_S=${STOP_RETRY_S:-20}
STOP_RETRY_MAX=${STOP_RETRY_MAX:-0}      # 0 = retry until a stop call succeeds (tests set a small number)

stop_pod() {  # one bounded attempt: stop, else terminate; non-zero if neither call succeeded
  timeout -k 5 "$STOP_TIMEOUT_S" runpodctl stop pod "$RUNPOD_POD_ID" && return 0
  timeout -k 5 "$STOP_TIMEOUT_S" runpodctl remove pod "$RUNPOD_POD_ID"
}

stop_until_done() {  # retries stop_pod every STOP_RETRY_S seconds until it succeeds (or STOP_RETRY_MAX tries)
  local n=0
  until stop_pod; do
    n=$((n + 1))
    echo "STOP_FAILED attempt $n $(date -u +%FT%TZ); retrying in ${STOP_RETRY_S}s"
    [ "$STOP_RETRY_MAX" != 0 ] && [ "$n" -ge "$STOP_RETRY_MAX" ] && return 1
    sleep "$STOP_RETRY_S"
  done
  return 0
}

check_stop_path() {  # sets WHY and returns 1 if the pod could not stop itself; call it as "if ! check_stop_path"
  WHY=
  if ! command -v runpodctl > /dev/null; then WHY="runpodctl not found"
  elif [ -z "$RUNPOD_POD_ID" ]; then WHY="RUNPOD_POD_ID not set"
  elif [ "$PROBE_TERMINATE_ON_END" != 1 ]; then WHY="PROBE_TERMINATE_ON_END is not 1: a refused stop would leave the pod running"
  elif ! timeout -k 5 "$STOP_TIMEOUT_S" runpodctl get pod "$RUNPOD_POD_ID" > /dev/null 2>&1; then
    WHY="runpodctl get pod failed or hung: no control-plane access for the stop"
  fi
  [ -z "$WHY" ]
}

start_backstop() {  # start_backstop <seconds>
  ( trap '' HUP; sleep "$1"; echo "HARD_STOP_BACKSTOP $(date -u +%FT%TZ); stopping the pod"; stop_until_done ) &
  WATCH=$!
}

fallback_evidence() {  # fallback_evidence <exit status> <status line>
  { [ -n "$OUT" ] && [ -d "$OUT" ] && [ ! -f "$OUT/GATE_EVIDENCE.json" ]; } || return 0
  local p2=false line
  [ -f "$OUT/PHASE2_STARTED" ] && p2=true
  line=$(printf '%s' "$2" | tr -d '"\\' | cut -c1-300)
  printf '{"gate": "B2", "fallback": "written by the run script: probe.py wrote no evidence file", "exit": %s, "status_line": "%s", "variants_generated": %s, "written_utc": "%s"}\n' \
    "$1" "$line" "$p2" "$(date -u +%FT%TZ)" > "$OUT/GATE_EVIDENCE.json"
}

ENDED=
end() {  # end <exit status> <status line>
  [ -n "$ENDED" ] && exit "$1"
  ENDED=1
  trap - ERR EXIT TERM INT HUP
  echo "$2"
  if [ -n "$OUT" ] && [ -d "$OUT" ]; then
    echo "$2" > "$OUT/STATUS.txt"
    fallback_evidence "$1" "$2"
  fi
  echo "PROBE_END $(date -u +%FT%TZ) elapsed_min $(( ($(date +%s) - START) / 60 )); stopping the pod"
  if STOP_RETRY_MAX=${END_TRIES:-3} stop_until_done; then
    [ -n "$WATCH" ] && kill "$WATCH" 2>/dev/null
  else
    echo "STOP_FAILED $(date -u +%FT%TZ): the pod did not stop; a detached loop and the backstop keep retrying"
    [ -n "$OUT" ] && [ -d "$OUT" ] && echo "STOP_FAILED $(date -u +%FT%TZ)" >> "$OUT/STATUS.txt"
    ( trap '' HUP; stop_until_done ) > /dev/null 2>&1 &
  fi
  exit "$1"
}

install_traps() {
  set -E
  trap 'end 1 "PROBE_INVALID_CRASH exit 1: unhandled failure at line $LINENO of the run script"' ERR
  trap 'end 1 "PROBE_INVALID_CRASH exit 1: the run script exited without a status (exit $?)"' EXIT
  trap 'end 1 "PROBE_INVALID_CRASH exit 1: the run script received a signal"' TERM INT HUP
}
