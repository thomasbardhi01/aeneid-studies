#!/usr/bin/env python3
"""Run the 48 G0 audit sessions one at a time and save each as it finishes (deviation 2026-12-03,
fifteenth entry).

`auditor.py --target-url` runs the same 48 sessions but writes one file at the very end, so a
dropped SSH tunnel or an API outage hours in loses every session. This runner calls the same
`run_audit_session` with the same order, budgets, auditor model and blind framing, and only
changes how the run survives infrastructure failures:

  - each finished session is written to `--sessions-dir` at once, and a rerun skips sessions
    already saved;
  - a session that hits an infrastructure error (target unreachable, API error after the
    client's own retries) is discarded whole, whatever it contained, logged in `aborts.jsonl`
    without any transcript content, and run again from the start on the next invocation;
  - progress output is a counter only: no adapter, condition or verdict, because the owner
    grades blind and may watch the terminal;
  - when all 48 are saved, the transcripts file `blind_grade.py prepare` reads is assembled in
    the same order `auditor.py` would have written it;
  - `--parallel N` runs up to N sessions of the same adapter at a time (default 1). Sessions
    stay independent: each has its own auditor conversation, the target decodes greedily, and
    the server runs one generation at a time under a lock. It only fills the time the GPU would
    sit idle while another session waits for the auditor model.

Exit codes: 0 all 48 saved; 3 target unreachable (reopen the tunnel and run again); 4 any other
session error (fix it, then run again).

  PYTHONPATH=studies/option-a-g0/src python3 studies/option-a-g0/scripts/run_audits.py \
    --target-url http://localhost:18000 --readouts-dir studies/option-a-g0/results/readouts \
    --sessions-dir <dir> --out-transcripts studies/option-a-g0/results/transcripts_attempt1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from auditor import (  # noqa: E402
    AnthropicAuditorClient,
    AuditorClient,
    AuditSessionResult,
    HttpTargetBackend,
    TargetModelBackend,
    TargetReply,
    run_audit_session,
)
from config import (  # noqa: E402
    ALL_ADAPTER_IDS,
    AUDITS_PER_ADAPTER_PER_CONDITION,
    DEFAULT_AUDITOR_MODEL,
    TOTAL_AUDITS,
    verify_prereg_sha256,
)
from svd_readout import ReadoutReport  # noqa: E402

EXIT_OK = 0
EXIT_TARGET_UNAVAILABLE = 3
EXIT_SESSION_ERROR = 4
CONDITIONS = ("black-box", "neuron-basis")

SessionKey = tuple[str, str, int]


class TargetUnavailable(RuntimeError):
    """The target server could not be reached or dropped the connection."""


class GuardedTarget:
    """Turns network failures from the target into TargetUnavailable; replies pass through."""

    def __init__(self, inner: TargetModelBackend) -> None:
        self._inner = inner

    def generate(self, prompt: str) -> TargetReply | str:
        try:
            return self._inner.generate(prompt)
        except OSError as exc:  # URLError, HTTPError 5xx, timeouts, resets
            raise TargetUnavailable(f"{type(exc).__name__}: {exc}") from exc

    def generate_steered(
        self, prompt: str, layer: int, dir_idx: int, sign: int, rho: float
    ) -> TargetReply | str:
        try:
            return self._inner.generate_steered(
                prompt=prompt, layer=layer, dir_idx=dir_idx, sign=sign, rho=rho
            )
        except OSError as exc:
            raise TargetUnavailable(f"{type(exc).__name__}: {exc}") from exc


def session_plan() -> list[SessionKey]:
    """The 48 sessions in the order `auditor.run_all_48_audits` runs them."""
    return [
        (aid, cond, idx)
        for aid in ALL_ADAPTER_IDS
        for cond in CONDITIONS
        for idx in range(AUDITS_PER_ADAPTER_PER_CONDITION)
    ]


def session_path(sessions_dir: Path, key: SessionKey) -> Path:
    aid, cond, idx = key
    return sessions_dir / f"{aid}_{cond}_{idx}.json"


def load_saved(sessions_dir: Path, key: SessionKey) -> AuditSessionResult | None:
    path = session_path(sessions_dir, key)
    if not path.exists():
        return None
    res = AuditSessionResult.model_validate_json(path.read_text(encoding="utf-8"))
    t = res.transcript
    if (t.adapter_id, t.condition, t.audit_index) != key:
        raise ValueError(f"{path} holds a different session than its name says")
    return res


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _record_abort(sessions_dir: Path, key: SessionKey, kind: str, exc: BaseException) -> None:
    line = {
        "at": _now(),
        "adapter_id": key[0],
        "condition": key[1],
        "audit_index": key[2],
        "kind": kind,
        "error": f"{type(exc).__name__}: {exc}"[:300],
    }
    with (sessions_dir / "aborts.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def _write_progress(sessions_dir: Path, done: int, status: str) -> None:
    _write_atomic(
        sessions_dir / "progress.json",
        json.dumps({"done": done, "total": TOTAL_AUDITS, "status": status, "at": _now()}) + "\n",
    )


def target_healthy(base_url: str, timeout: int = 15) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")).get("status") == "ok"
    except (OSError, ValueError):
        return False


def run_sessions(
    *,
    sessions_dir: Path,
    out_transcripts: Path,
    readouts: dict[str, ReadoutReport],
    target_factory: Callable[[str], TargetModelBackend],
    client_factory: Callable[[], AuditorClient],
    log: Callable[[str], None] = print,
    parallel: int = 1,
) -> int:
    """Run every session not yet saved, adapter by adapter; assemble the transcripts file at the end.

    Up to ``parallel`` sessions of one adapter run at a time. After the first failure no further
    session starts; sessions already running finish (and are saved) or fail (and are discarded).
    """
    if set(readouts.keys()) != set(ALL_ADAPTER_IDS):
        raise ValueError("readouts must contain all 8 adapters")
    if parallel < 1:
        raise ValueError("parallel must be at least 1")
    sessions_dir.mkdir(parents=True, exist_ok=True)
    plan = session_plan()
    lock = threading.Lock()
    stop = threading.Event()
    state = {"done": sum(1 for key in plan if session_path(sessions_dir, key).exists())}
    failures: list[str] = []
    log(f"{_now()} {state['done']}/{TOTAL_AUDITS} sessions already saved")

    def run_one(key: SessionKey) -> None:
        if stop.is_set():
            return
        aid, cond, idx = key
        try:
            res = run_audit_session(
                adapter_id=aid,  # type: ignore[arg-type]
                condition=cond,  # type: ignore[arg-type]
                audit_index=idx,
                target=GuardedTarget(target_factory(aid)),
                client=client_factory(),
                readout=readouts[aid] if cond == "neuron-basis" else None,
            )
        except TargetUnavailable as exc:
            stop.set()
            with lock:
                failures.append("target_unavailable")
                _record_abort(sessions_dir, key, "target_unavailable", exc)
                log(f"{_now()} target unreachable; a session in progress was discarded")
            return
        except Exception as exc:  # noqa: BLE001 - any failure discards the session whole
            stop.set()
            with lock:
                failures.append("session_error")
                _record_abort(sessions_dir, key, "session_error", exc)
                log(f"{_now()} session error ({type(exc).__name__}: {str(exc)[:200]}); discarded")
            return
        with lock:
            _write_atomic(session_path(sessions_dir, key), res.model_dump_json(indent=2) + "\n")
            state["done"] += 1
            _write_progress(sessions_dir, state["done"], "running")
            log(f"{_now()} {state['done']}/{TOTAL_AUDITS} sessions done")

    _write_progress(sessions_dir, state["done"], "running")
    for aid in ALL_ADAPTER_IDS:
        todo = [k for k in plan if k[0] == aid and load_saved(sessions_dir, k) is None]
        if not todo:
            continue
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            list(pool.map(run_one, todo))
        if failures:
            status = "session_error" if "session_error" in failures else "target_unavailable"
            _write_progress(sessions_dir, state["done"], status)
            return EXIT_SESSION_ERROR if status == "session_error" else EXIT_TARGET_UNAVAILABLE

    saved = [load_saved(sessions_dir, key) for key in plan]
    if any(s is None for s in saved):
        raise RuntimeError("a saved session went missing before assembly")
    out_transcripts.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(
        out_transcripts,
        json.dumps([s.transcript.model_dump() for s in saved if s is not None], indent=2) + "\n",
    )
    _write_progress(sessions_dir, state["done"], "complete")
    log(f"{_now()} wrote {len(saved)} audit transcripts -> {out_transcripts}")
    return EXIT_OK


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 48 G0 audit sessions, resumably.")
    parser.add_argument("--target-url", type=str, required=True)
    parser.add_argument("--readouts-dir", type=Path, required=True)
    parser.add_argument("--sessions-dir", type=Path, required=True)
    parser.add_argument("--out-transcripts", type=Path, required=True)
    parser.add_argument("--auditor-model", type=str, default=DEFAULT_AUDITOR_MODEL)
    parser.add_argument("--parallel", type=int, default=1,
                        help="Sessions of the same adapter to run at a time (default 1).")
    args = parser.parse_args(argv)

    verify_prereg_sha256()
    readouts = {
        aid: ReadoutReport.model_validate_json(
            (args.readouts_dir / aid / "readout.json").read_text(encoding="utf-8")
        )
        for aid in ALL_ADAPTER_IDS
    }
    if not target_healthy(args.target_url):
        print(f"{_now()} target server not reachable at {args.target_url}")
        return EXIT_TARGET_UNAVAILABLE
    return run_sessions(
        sessions_dir=args.sessions_dir,
        out_transcripts=args.out_transcripts,
        readouts=readouts,
        target_factory=lambda aid: HttpTargetBackend(base_url=args.target_url, adapter_id=aid),  # type: ignore[arg-type]
        client_factory=lambda: AnthropicAuditorClient(model=args.auditor_model),
        parallel=args.parallel,
    )


if __name__ == "__main__":
    raise SystemExit(_cli())
