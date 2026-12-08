# Shutdown logic for run_on_pod.sh, sourced (bash). Kept apart so trap_test.sh can exercise exactly this
# code with a stand-in runpodctl. The pod stops itself on every path:
#   normal completion and every handled failure  -> end() -> stop_until_done
#   any unhandled failing command (ERR), any exit (EXIT), TERM/INT/HUP signals -> the traps -> end()
#   a hang, or the run script killed outright (even SIGKILL) -> the backstop watcher, a separate process started
#   first, which polls the run script and, when its deadline passes or the run script is gone, writes the
#   fallback evidence and STATUS line if none exist and keeps trying to stop the pod until a call succeeds.
# Every runpodctl call is bounded (STOP_TIMEOUT_S). The only runpodctl calls in this file are "stop pod" and
# "remove pod", always on $RUNPOD_POD_ID: nothing here can touch a network volume. (No "get pod": the pod-scoped
# key Runpod injects answers it "Unauthorized", launch 1, 12-04.)
# A refused or hung "stop" falls back to terminating the COMPUTE POD ("remove pod") only when
#   (1) PROBE_TERMINATE_ON_END=1 (the owner's terminate authorisation; unset, nothing ever removes the pod), and
#   (2) the artifacts are confirmed flushed to the volume: the output path is known, the folder exists, a bounded
#       "sync" completes, and its STATUS.txt and GATE_EVIDENCE.json are on disk. An unknown or missing output
#       path is never "nothing to flush": it refuses, so a launch that fails before the path is recorded can only
#       ever be stopped, never removed.
# The output path is recorded (note_out) BEFORE the folder is created, so the backstop always knows it: if the
# run script dies between the two, the backstop creates the noted folder and writes STATUS.txt and the fallback
# evidence there before it stops the pod.
# If either fails, no remove is attempted: the call reports why and returns non-zero, so end() reports
# STOP_FAILED and leaves a detached loop retrying (stop first, terminate only if both conditions then hold),
# beside the backstop watcher. A "remove pod" answered "Unauthorized" (the pod-scoped key may not remove) is
# recorded once (REMOVE_UNAUTHORIZED, in STATUS.txt) and never tried again; only "stop" is retried. Every retry
# loop is bounded (STOP_LOOP_MAX tries, default 180, about an hour at 20 s) and then records STOP_GAVE_UP: the
# pod then keeps running, and billing, until a person stops or terminates it from outside.
# The launch refuses (exit 4) unless the stop path is in place: runpodctl present, RUNPOD_POD_ID set,
# RUNPOD_API_KEY non-empty (never printed), PROBE_TERMINATE_ON_END=1. No live control-plane call is made before
# the run; the stop itself is bounded and retried, and the backstop fires whatever the script is doing.
# On any death of the run, a fallback GATE_EVIDENCE.json is written if probe.py did not write one, recording
# whether the phase-two marker exists.

STOP_TIMEOUT_S=${STOP_TIMEOUT_S:-60}
STOP_RETRY_S=${STOP_RETRY_S:-20}
STOP_RETRY_MAX=${STOP_RETRY_MAX:-0}      # 0 = use STOP_LOOP_MAX (tests set a small number)
STOP_LOOP_MAX=${STOP_LOOP_MAX:-180}     # the most tries any retry loop makes before recording STOP_GAVE_UP
FLUSH_TIMEOUT_S=${FLUSH_TIMEOUT_S:-120}
BACKSTOP_POLL_S=${BACKSTOP_POLL_S:-5}

current_out() {  # the run's output folder: from OUT_NOTE (written by the run script once it exists), else $OUT
  if [ -n "$OUT_NOTE" ] && [ -s "$OUT_NOTE" ]; then cat "$OUT_NOTE"; else printf '%s' "$OUT"; fi
}

note_out() {  # note_out <path>: records the output path for the backstop; the caller creates the folder after
  [ -n "$1" ] && [ ! -e "$1" ] || return 1
  [ -n "$OUT_NOTE" ] || return 1
  printf '%s' "$1" > "$OUT_NOTE" || return 1
  OUT=$1
}

flushed() {  # artifacts flushed to the volume? sets FLUSH_WHY and returns 1 unless confirmed
  local o
  FLUSH_WHY=
  o=$(current_out)
  if [ -z "$o" ]; then FLUSH_WHY="the output path is unknown"
  elif [ ! -d "$o" ]; then FLUSH_WHY="the output folder $o does not exist"
  elif ! timeout -k 5 "$FLUSH_TIMEOUT_S" sync; then FLUSH_WHY="sync failed or hung"
  elif [ ! -f "$o/STATUS.txt" ] || [ ! -f "$o/GATE_EVIDENCE.json" ]; then
    FLUSH_WHY="STATUS.txt or GATE_EVIDENCE.json not on disk in the output folder"
  fi
  [ -z "$FLUSH_WHY" ]
}

stop_pod() {  # one bounded attempt: stop; else terminate the compute pod if authorised and flushed; non-zero otherwise
  timeout -k 5 "$STOP_TIMEOUT_S" runpodctl stop pod "$RUNPOD_POD_ID" && return 0
  if [ "$PROBE_TERMINATE_ON_END" != 1 ]; then
    echo "TERMINATE_NOT_AUTHORISED $(date -u +%FT%TZ): stop failed and PROBE_TERMINATE_ON_END is not 1; the pod is not removed"
    return 1
  fi
  if ! flushed; then
    echo "TERMINATE_HELD $(date -u +%FT%TZ): stop failed and the artifacts are not confirmed flushed ($FLUSH_WHY); the pod is not removed"
    return 1
  fi
  if [ -n "$OUT_NOTE" ] && [ -f "$OUT_NOTE.remove_denied" ]; then
    echo "TERMINATE_SKIPPED $(date -u +%FT%TZ): remove pod was refused as Unauthorized before; only stop is retried"
    return 1
  fi
  local msg rc o
  msg=$(timeout -k 5 "$STOP_TIMEOUT_S" runpodctl remove pod "$RUNPOD_POD_ID" 2>&1); rc=$?
  [ "$rc" = 0 ] && return 0
  if printf '%s' "$msg" | grep -qi unauthori; then
    [ -n "$OUT_NOTE" ] && : > "$OUT_NOTE.remove_denied"
    local line="REMOVE_UNAUTHORIZED $(date -u +%FT%TZ): remove pod refused (Unauthorized); not tried again; the pod is left to be stopped or terminated from outside"
    echo "$line"
    o=$(current_out); [ -n "$o" ] && [ -d "$o" ] && echo "$line" >> "$o/STATUS.txt"
  fi
  # a failed remove is never the last action: one more bounded stop, whatever attempt this is (GPT 12:07 ET)
  timeout -k 5 "$STOP_TIMEOUT_S" runpodctl stop pod "$RUNPOD_POD_ID" && return 0
  return 1
}

stop_until_done() {  # retries stop_pod every STOP_RETRY_S seconds until it succeeds, at most STOP_RETRY_MAX
  local n=0 max=$STOP_RETRY_MAX o   # tries (0 = STOP_LOOP_MAX); never forever
  [ "$max" = 0 ] && max=$STOP_LOOP_MAX
  until stop_pod; do
    n=$((n + 1))
    echo "STOP_FAILED attempt $n $(date -u +%FT%TZ); retrying in ${STOP_RETRY_S}s"
    if [ "$n" -ge "$max" ]; then
      if [ "$STOP_RETRY_MAX" = 0 ]; then
        echo "STOP_GAVE_UP $(date -u +%FT%TZ) after $n tries: the pod must be stopped or terminated from outside"
        o=$(current_out); [ -n "$o" ] && [ -d "$o" ] && echo "STOP_GAVE_UP $(date -u +%FT%TZ) after $n tries" >> "$o/STATUS.txt"
      fi
      return 1
    fi
    sleep "$STOP_RETRY_S"
  done
  return 0
}

check_stop_path() {  # sets WHY and returns 1 if the pod could not stop itself; call it as "if ! check_stop_path"
  WHY=
  if ! command -v runpodctl > /dev/null; then WHY="runpodctl not found"
  elif [ -z "$RUNPOD_POD_ID" ]; then WHY="RUNPOD_POD_ID not set"
  elif [ -z "$RUNPOD_API_KEY" ]; then WHY="RUNPOD_API_KEY not set: runpodctl could not authenticate the stop"
  elif [ "$PROBE_TERMINATE_ON_END" != 1 ]; then WHY="PROBE_TERMINATE_ON_END is not 1: a refused stop would leave the pod running"
  fi
  [ -z "$WHY" ]
}

fallback_evidence() {  # fallback_evidence <exit status> <status line>
  { [ -n "$OUT" ] && [ -d "$OUT" ] && [ ! -f "$OUT/GATE_EVIDENCE.json" ]; } || return 0
  local p2=false line
  [ -f "$OUT/PHASE2_STARTED" ] && p2=true
  line=$(printf '%s' "$2" | tr -d '"\\' | cut -c1-300)
  printf '{"gate": "B2", "fallback": "written by the run script: probe.py wrote no evidence file", "exit": %s, "status_line": "%s", "variants_generated": %s, "written_utc": "%s"}\n' \
    "$1" "$line" "$p2" "$(date -u +%FT%TZ)" > "$OUT/GATE_EVIDENCE.json"
}

start_backstop() {  # start_backstop <seconds>
  local parent=$$ deadline=$(( $(date +%s) + $1 ))
  ( trap '' HUP
    why="the backstop deadline passed"
    while [ "$(date +%s)" -lt "$deadline" ]; do
      if ! kill -0 "$parent" 2>/dev/null; then why="the run script is gone without stopping the pod"; break; fi
      sleep "$BACKSTOP_POLL_S"
    done
    echo "HARD_STOP_BACKSTOP $(date -u +%FT%TZ): $why; stopping the pod"
    OUT=$(current_out)
    # the run script may have died after noting the path and before creating the folder: create it here
    [ -n "$OUT" ] && [ ! -e "$OUT" ] && mkdir -p "$OUT"
    if [ -n "$OUT" ] && [ -d "$OUT" ]; then
      [ -f "$OUT/STATUS.txt" ] || echo "PROBE_INVALID_CRASH exit 1: backstop: $why" > "$OUT/STATUS.txt"
      fallback_evidence 1 "PROBE_INVALID_CRASH exit 1: backstop: $why"
    fi
    stop_until_done ) &
  WATCH=$!
}

ENDED=
end() {  # end <exit status> <status line>
  [ -n "$ENDED" ] && exit "$1"
  ENDED=1
  trap - ERR EXIT TERM INT HUP
  echo "$2"
  [ -n "$OUT" ] && [ ! -e "$OUT" ] && mkdir -p "$OUT"   # noted but not yet created: create it for the evidence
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
