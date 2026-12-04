#!/bin/bash
# Shows that the pod stops itself on every path, with the shutdown code of pod_lib.sh exactly as the
# run script uses it and a stand-in runpodctl that records each call and its outcome. Writes a JSON report.
#   bash trap_test.sh OUT_DIR
# Paths: normal completion; a handled failure (launch check); a crash in probe.py (non-zero exit, fallback
# evidence file written); an unhandled failing command (ERR trap); an unexpected exit (EXIT trap); a TERM
# signal; a hang (the backstop watcher, with the shell still busy); a pod that refuses "stop" (terminate
# fallback); a "stop" call that hangs (bounded, then terminate); stop and terminate both failing at first
# (STOP_FAILED, then the detached loop keeps retrying until one succeeds); the launch refusing (exit 4)
# without PROBE_TERMINATE_ON_END=1 or without RUNPOD_API_KEY, and passing although "get pod" is Unauthorized (as
# the real pod-scoped key answers, launch 1, 12-04); a refused stop whose "remove pod" is Unauthorized (recorded
# once, never retried, every loop bounded: STOP_GAVE_UP); "remove pod" Unauthorized then "stop pod" works, also
# after one more refused stop, and on the backstop path (owner ruling 12-04 11:28 ET: a refused remove always falls
# back to stop); a refused stop with the flag unset, and
# with the artifacts not confirmed flushed (no "remove pod" call at all in either); and the run script killed
# with SIGKILL (the backstop notices, writes the fallback evidence and stops the pod), also in the window after
# the output path is noted and before its folder is created; and a refused stop before the output path is known
# (never removed: an unknown path is never "flushed"). Every runpodctl call made
# on any path must be "stop pod" or "remove pod" on the test pod: no call can touch a volume, and none is "get pod".
# The stand-in runpodctl models the real CLI with the pod-scoped key: "get pod" -> Unauthorized; "stop pod" works;
# "remove pod" works, or answers Unauthorized with FAKE_REMOVE_UNAUTHORIZED=1.
HERE=$(cd "$(dirname "$0")" && pwd)
OUTD=$1; mkdir -p "$OUTD/bin"
cat > "$OUTD/bin/runpodctl" <<'F'
#!/bin/bash
n=$(cat "$FAKE_LOG.n" 2>/dev/null || echo 0)
if [ "$1" = stop ] && [ "$FAKE_HANG_STOP" = 1 ]; then echo "$* -> hung" >> "$FAKE_LOG"; sleep 30; exit 0; fi
if [ "$1" = stop ] && [ "$FAKE_REFUSE_STOP" = 1 ]; then echo "$* -> refused" >> "$FAKE_LOG"; exit 1; fi
if [ "$1" = stop ] && [ -n "$FAKE_REFUSE_STOP_N" ]; then   # the first N stops are refused, then stop works
  k=$(cat "$FAKE_LOG.s" 2>/dev/null || echo 0)
  if [ "$k" -lt "$FAKE_REFUSE_STOP_N" ]; then echo $((k + 1)) > "$FAKE_LOG.s"; echo "$* -> refused" >> "$FAKE_LOG"; exit 1; fi
fi
if [ "$1" = remove ] && [ "$n" -lt "${FAKE_REFUSE_REMOVE_N:-0}" ]; then
  echo $((n + 1)) > "$FAKE_LOG.n"; echo "$* -> refused" >> "$FAKE_LOG"; exit 1
fi
if [ "$1" = get ]; then echo "$* -> unauthorized" >> "$FAKE_LOG"; echo "Error: Unauthorized" >&2; exit 1; fi
if [ "$1" = remove ] && [ "$FAKE_REMOVE_UNAUTHORIZED" = 1 ]; then
  echo "$* -> unauthorized" >> "$FAKE_LOG"; echo "Error: Unauthorized" >&2; exit 1
fi
echo "$* -> ok" >> "$FAKE_LOG"
exit 0
F
chmod +x "$OUTD/bin/runpodctl"
cat > "$OUTD/bin/sync" <<'F'
#!/bin/bash
[ "$FAKE_SYNC_FAIL" = 1 ] && exit 1
exec /bin/sync
F
chmod +x "$OUTD/bin/sync"
cat > "$OUTD/harness.sh" <<F
#!/bin/bash
START=\$(date +%s); OUT=\$HARNESS_OUT; OUT_NOTE=\$HARNESS_OUT_NOTE
. "$HERE/pod_lib.sh"
start_backstop "\${BACKSTOP_S:-30}"
install_traps
fail() { end 4 "PROBE_INVALID_LAUNCH_CHECK exit 4: \$1"; }
case "\$1" in
  complete) end 0 "PROBE_DONE exit 0: test" ;;
  launch_fail) fail "planted launch check" ;;
  stop_path) check_stop_path || fail "the pod could not stop itself: \$WHY"; end 0 "PROBE_DONE exit 0: test" ;;
  python_crash) RC=0; bash -c 'exit 1' || RC=\$?; end "\$RC" "PROBE_INVALID_CRASH exit \$RC: planted" ;;
  unhandled) false; echo "not reached" ;;
  unexpected_exit) exit 7 ;;
  signal) kill -TERM \$\$; sleep 5 ;;
  hang) sleep 8 ;;
  sigkill) kill -KILL \$\$ ;;
  sigkill_in_window) note_out "\$HARNESS_NEW" || exit 9; kill -KILL \$\$; mkdir "\$OUT" ;;
  unknown_out_refused_stop) end 4 "PROBE_INVALID_LAUNCH_CHECK exit 4: before the output path is known" ;;
esac
F
results=
run() {  # run <name> <mode> <expect_exit> <expect_call> <wait_s> [env...]
  name=$1; mode=$2; want=$3; call=$4; wait_s=$5; shift 5
  log="$OUTD/$name.calls"; : > "$log"; rm -f "$log.n" "$log.s"; rm -rf "$OUTD/$name"; mkdir -p "$OUTD/$name"
  : > "$OUTD/$name.note"; rm -f "$OUTD/$name.note.remove_denied"
  env PATH="$OUTD/bin:$PATH" FAKE_LOG="$log" RUNPOD_POD_ID=test-pod RUNPOD_API_KEY=test-key HARNESS_OUT="$OUTD/$name" \
    HARNESS_OUT_NOTE="$OUTD/$name.note" HARNESS_NEW="$OUTD/$name/new" \
    PROBE_TERMINATE_ON_END=1 STOP_TIMEOUT_S=3 STOP_RETRY_S=1 "$@" \
    bash "$OUTD/harness.sh" "$mode" > "$OUTD/$name.out" 2>&1
  rc=$?
  sleep "$wait_s"
  calls=$(sed 's/"//g' "$log" | tr '\n' ';')
  ok=false
  if [ "$call" = NO_REMOVE ]; then
    ! grep -q '^remove' "$log" && grep -q '^stop' "$log" && [ "$rc" = "$want" ] && ok=true
  else
    grep -qx "$call" "$log" && { [ "$want" = any ] || [ "$rc" = "$want" ]; } && ok=true
  fi
  rd="$OUTD/$name"; [ -d "$rd/new" ] && rd="$rd/new"   # the window path writes into the noted folder
  status=$(head -1 "$rd/STATUS.txt" 2>/dev/null | cut -c1-80 | tr -d '"')
  stopfail=false; grep -q STOP_FAILED "$rd/STATUS.txt" 2>/dev/null && stopfail=true
  ev=none; [ -f "$rd/GATE_EVIDENCE.json" ] && ev=$(grep -q '"fallback"' "$rd/GATE_EVIDENCE.json" && echo fallback || echo probe)
  unauth=false; grep -q REMOVE_UNAUTHORIZED "$rd/STATUS.txt" 2>/dev/null && unauth=true
  gaveup=false; grep -q STOP_GAVE_UP "$rd/STATUS.txt" 2>/dev/null && gaveup=true
  results="$results{\"path\":\"$name\",\"exit\":$rc,\"runpodctl_calls\":\"$calls\",\"status_txt\":\"$status\",\"stop_failed_reported\":$stopfail,\"evidence_file\":\"$ev\",\"remove_unauthorized_recorded\":$unauth,\"stop_gave_up_recorded\":$gaveup,\"as_expected\":$ok},"
}
S="stop pod test-pod -> ok"; R="remove pod test-pod -> ok"
run complete complete 0 "$S" 0
run launch_check_fails launch_fail 4 "$S" 0
run probe_crash python_crash 1 "$S" 0
run unhandled_failure_ERR unhandled 1 "$S" 0
run unexpected_exit_EXIT unexpected_exit 1 "$S" 0
run signal_TERM signal 1 "$S" 0
run hang_backstop hang any "$S" 1 BACKSTOP_S=2
run stop_refused_terminates complete 0 "$R" 0 FAKE_REFUSE_STOP=1
run stop_hangs_bounded complete 0 "$R" 0 FAKE_HANG_STOP=1 STOP_TIMEOUT_S=2
run stop_and_terminate_fail_then_retry complete 0 "$R" 6 FAKE_REFUSE_STOP=1 FAKE_REFUSE_REMOVE_N=4 END_TRIES=2
run launch_refuses_without_terminate_flag stop_path 4 "$S" 0 PROBE_TERMINATE_ON_END=
run launch_refuses_without_api_key stop_path 4 "$S" 0 RUNPOD_API_KEY=
run launch_passes_although_get_pod_unauthorized stop_path 0 "$S" 0
run remove_unauthorized_then_stop_works complete 0 "$S" 4 FAKE_REFUSE_STOP_N=1 FAKE_REMOVE_UNAUTHORIZED=1 END_TRIES=3
run remove_unauthorized_first_stop_fails_retry_works complete 0 "$S" 4 FAKE_REFUSE_STOP_N=2 FAKE_REMOVE_UNAUTHORIZED=1 END_TRIES=3
run backstop_remove_unauthorized_then_stop_works sigkill any "$S" 6 FAKE_REFUSE_STOP_N=1 FAKE_REMOVE_UNAUTHORIZED=1 BACKSTOP_POLL_S=1
run backstop_remove_refused_on_final_attempt_then_stop sigkill any "stop pod test-pod -> refused" 5 FAKE_REFUSE_STOP=1 FAKE_REFUSE_REMOVE_N=99 STOP_LOOP_MAX=1 BACKSTOP_POLL_S=1
run remove_unauthorized_recorded_loops_bounded complete 0 "remove pod test-pod -> unauthorized" 8 FAKE_REFUSE_STOP=1 FAKE_REMOVE_UNAUTHORIZED=1 END_TRIES=2 STOP_LOOP_MAX=3 BACKSTOP_POLL_S=1
run refused_stop_without_flag_never_removes complete 0 NO_REMOVE 6 FAKE_REFUSE_STOP=1 PROBE_TERMINATE_ON_END= END_TRIES=2 STOP_RETRY_MAX=2 BACKSTOP_POLL_S=1
run refused_stop_unflushed_never_removes complete 0 NO_REMOVE 6 FAKE_REFUSE_STOP=1 FAKE_SYNC_FAIL=1 END_TRIES=2 STOP_RETRY_MAX=2 BACKSTOP_POLL_S=1
run parent_sigkill_backstop sigkill any "$S" 4 BACKSTOP_POLL_S=1
run sigkill_between_note_and_mkdir sigkill_in_window any "$S" 4 BACKSTOP_POLL_S=1
run unknown_out_never_removes unknown_out_refused_stop 4 NO_REMOVE 6 HARNESS_OUT= FAKE_REFUSE_STOP=1 END_TRIES=2 STOP_RETRY_MAX=2 BACKSTOP_POLL_S=1
echo "[${results%,}]" > "$OUTD/trap_test.json"
cat "$OUTD/trap_test.json"
python3 - "$OUTD/trap_test.json" <<'P' || exit 1
import json, sys
r = {x["path"]: x for x in json.load(open(sys.argv[1]))}
bad = [k for k, v in r.items() if not v["as_expected"]]
import re
for k, v in r.items():
    for c in filter(None, v["runpodctl_calls"].split(";")):
        if not re.fullmatch(r"(stop|remove) pod test-pod -> (ok|refused|hung|unauthorized)", c):
            bad.append(f"{k}: unexpected runpodctl call {c!r}")
for k in ("refused_stop_without_flag_never_removes", "refused_stop_unflushed_never_removes"):
    if not r[k]["stop_failed_reported"]: bad.append(f"{k}: STOP_FAILED not reported")
for k in ("parent_sigkill_backstop", "sigkill_between_note_and_mkdir"):
    if r[k]["evidence_file"] != "fallback" or "backstop" not in r[k]["status_txt"]:
        bad.append(f"{k}: no backstop STATUS line or fallback evidence file")
want = {"remove_unauthorized_then_stop_works": ["stop pod test-pod -> refused", "remove pod test-pod -> unauthorized", "stop pod test-pod -> ok"],
        "remove_unauthorized_first_stop_fails_retry_works": ["stop pod test-pod -> refused", "remove pod test-pod -> unauthorized",
                                                             "stop pod test-pod -> refused", "stop pod test-pod -> ok"],
        "backstop_remove_unauthorized_then_stop_works": ["stop pod test-pod -> refused", "remove pod test-pod -> unauthorized", "stop pod test-pod -> ok"]}
for k, seq in want.items():
    got = [c for c in r[k]["runpodctl_calls"].split(";") if c]
    if got != seq or not r[k]["remove_unauthorized_recorded"]:
        bad.append(f"{k}: calls {got} (want {seq}) or REMOVE_UNAUTHORIZED not recorded")
f = [c for c in r["backstop_remove_refused_on_final_attempt_then_stop"]["runpodctl_calls"].split(";") if c]
if f != ["stop pod test-pod -> refused", "remove pod test-pod -> refused", "stop pod test-pod -> refused"] \
        or not r["backstop_remove_refused_on_final_attempt_then_stop"]["stop_gave_up_recorded"]:
    bad.append(f"backstop_remove_refused_on_final_attempt_then_stop: calls {f}: a refused remove must be followed by a stop before STOP_GAVE_UP")
u = r["remove_unauthorized_recorded_loops_bounded"]
if u["runpodctl_calls"].count("remove pod") != 1 or not u["remove_unauthorized_recorded"] or not u["stop_gave_up_recorded"]:
    bad.append("remove_unauthorized_recorded_loops_bounded: remove not tried exactly once, or Unauthorized / STOP_GAVE_UP not recorded")
if "remove" in r["unknown_out_never_removes"]["runpodctl_calls"]:
    bad.append("unknown_out_never_removes: removed with the output path unknown")
if not r["stop_and_terminate_fail_then_retry"]["stop_failed_reported"]: bad.append("STOP_FAILED not reported")
if r["complete"]["stop_failed_reported"]: bad.append("STOP_FAILED on a clean stop")
for k in ("probe_crash", "launch_check_fails", "signal_TERM"):
    if r[k]["evidence_file"] != "fallback": bad.append(f"{k}: no fallback evidence file")
if bad:
    print("FAILED", bad)
    sys.exit(1)
P
exit 0
