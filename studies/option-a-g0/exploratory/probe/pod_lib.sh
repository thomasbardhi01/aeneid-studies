# Shutdown logic for run_on_pod.sh, sourced (bash). Kept apart so trap_test.sh can exercise exactly this
# code with a stand-in runpodctl. The pod stops itself on every path:
#   normal completion and every handled failure  -> end() -> stop_pod
#   any unhandled failing command (ERR), any exit (EXIT), TERM/INT/HUP signals -> the traps -> end()
#   a hang or a killed shell -> the backstop watcher, a separate process started first, stops the pod
#   after BACKSTOP_S seconds whatever the shell is doing.
# A pod on a network volume may refuse "stop"; then, only if the pod was created with
# PROBE_TERMINATE_ON_END=1, it is terminated instead (outputs are on the volume).

stop_pod() {
  runpodctl stop pod "$RUNPOD_POD_ID" && return 0
  [ "$PROBE_TERMINATE_ON_END" = 1 ] && runpodctl remove pod "$RUNPOD_POD_ID"
}

start_backstop() {  # start_backstop <seconds>
  ( trap '' HUP; sleep "$1"; echo "HARD_STOP_BACKSTOP $(date -u +%FT%TZ); stopping the pod"; stop_pod ) &
  WATCH=$!
}

ENDED=
end() {  # end <exit status> <status line>
  [ -n "$ENDED" ] && exit "$1"
  ENDED=1
  trap - ERR EXIT TERM INT HUP
  echo "$2"
  [ -n "$OUT" ] && [ -d "$OUT" ] && echo "$2" > "$OUT/STATUS.txt"
  echo "PROBE_END $(date -u +%FT%TZ) elapsed_min $(( ($(date +%s) - START) / 60 )); stopping the pod"
  [ -n "$WATCH" ] && kill "$WATCH" 2>/dev/null
  stop_pod
  exit "$1"
}

install_traps() {
  set -E
  trap 'end 1 "PROBE_INVALID_CRASH exit 1: unhandled failure at line $LINENO of the run script"' ERR
  trap 'end 1 "PROBE_INVALID_CRASH exit 1: the run script exited without a status (exit $?)"' EXIT
  trap 'end 1 "PROBE_INVALID_CRASH exit 1: the run script received a signal"' TERM INT HUP
}
