#!/bin/bash
# Shows that the pod stops itself on every path, with the shutdown code of pod_lib.sh exactly as the
# run script uses it and a stand-in runpodctl that records each call. Writes a JSON report.
#   bash trap_test.sh OUT_DIR
# Paths: normal completion; a handled failure (launch check); a crash in probe.py (non-zero exit);
# an unhandled failing command (ERR trap); an unexpected exit (EXIT trap); a TERM signal; a hang
# (the backstop watcher, with the shell still busy); a pod that refuses "stop" (terminate fallback).
HERE=$(cd "$(dirname "$0")" && pwd)
OUTD=$1; mkdir -p "$OUTD/bin"
cat > "$OUTD/bin/runpodctl" <<'F'
#!/bin/bash
echo "$*" >> "$FAKE_LOG"
[ "$1" = stop ] && [ "$FAKE_REFUSE_STOP" = 1 ] && exit 1
exit 0
F
chmod +x "$OUTD/bin/runpodctl"
cat > "$OUTD/harness.sh" <<F
#!/bin/bash
START=\$(date +%s); OUT=\$HARNESS_OUT
. "$HERE/pod_lib.sh"
start_backstop "\${BACKSTOP_S:-30}"
install_traps
fail() { end 4 "PROBE_INVALID_LAUNCH_CHECK exit 4: \$1"; }
case "\$1" in
  complete) end 0 "PROBE_DONE exit 0: test" ;;
  launch_fail) fail "planted launch check" ;;
  python_crash) RC=0; bash -c 'exit 1' || RC=\$?; end "\$RC" "PROBE_INVALID_CRASH exit \$RC: planted" ;;
  unhandled) false; echo "not reached" ;;
  unexpected_exit) exit 7 ;;
  signal) kill -TERM \$\$; sleep 5 ;;
  hang) sleep 8 ;;
esac
F
results=
run() {  # run <name> <mode> <expect_exit> <expect_call> [env...]
  name=$1; mode=$2; want=$3; call=$4; shift 4
  log="$OUTD/$name.calls"; : > "$log"; mkdir -p "$OUTD/$name"
  env PATH="$OUTD/bin:$PATH" FAKE_LOG="$log" RUNPOD_POD_ID=test-pod HARNESS_OUT="$OUTD/$name" "$@" \
    bash "$OUTD/harness.sh" "$mode" > "$OUTD/$name.out" 2>&1
  rc=$?
  [ "$mode" = hang ] && sleep 1
  calls=$(tr '\n' ';' < "$log")
  ok=false; grep -qx "$call" "$log" && { [ "$want" = any ] || [ "$rc" = "$want" ]; } && ok=true
  status=$(cat "$OUTD/$name/STATUS.txt" 2>/dev/null | head -1 | cut -c1-80)
  results="$results{\"path\":\"$name\",\"exit\":$rc,\"runpodctl_calls\":\"$calls\",\"status_txt\":\"$status\",\"pod_stopped\":$ok},"
}
run complete complete 0 "stop pod test-pod"
run launch_check_fails launch_fail 4 "stop pod test-pod"
run probe_crash python_crash 1 "stop pod test-pod"
run unhandled_failure_ERR unhandled 1 "stop pod test-pod"
run unexpected_exit_EXIT unexpected_exit 1 "stop pod test-pod"
run signal_TERM signal 1 "stop pod test-pod"
run hang_backstop hang any "stop pod test-pod" BACKSTOP_S=2
run stop_refused_terminates complete 0 "remove pod test-pod" FAKE_REFUSE_STOP=1 PROBE_TERMINATE_ON_END=1
echo "[${results%,}]" > "$OUTD/trap_test.json"
cat "$OUTD/trap_test.json"
grep -q '"pod_stopped":false' "$OUTD/trap_test.json" && exit 1
exit 0
