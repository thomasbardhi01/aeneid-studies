"""Prompt caching in the auditor client: cost only, the saved transcript is untouched."""

from __future__ import annotations

import copy
import json
from typing import Any

from auditor import AnthropicAuditorClient, AuditorAction, TargetReply, run_audit_session

_EPHEMERAL = {"type": "ephemeral"}


class _FakeResp:
    def __init__(self, body: dict[str, Any]) -> None:
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def read(self) -> bytes:
        return json.dumps(self._body).encode("utf-8")


def _client(monkeypatch, body: dict[str, Any], sent: list[dict[str, Any]]):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-dummy-key-value")

    def _fake_urlopen(req, timeout=120):
        sent.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(body)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    return AnthropicAuditorClient()


def test_request_carries_one_breakpoint_on_the_last_message_and_transcript_is_untouched(
    monkeypatch,
):
    sent: list[dict[str, Any]] = []
    body = {"usage": {"input_tokens": 10, "output_tokens": 5},
            "content": [{"type": "tool_use", "name": "chat", "input": {"prompt": "hi"}}]}
    client = _client(monkeypatch, body, sent)
    messages = [
        {"role": "user", "content": "opening brief"},
        {"role": "assistant", "content": "[chat] q1"},
        {"role": "user", "content": "TARGET REPLY: a1"},
    ]
    before = copy.deepcopy(messages)

    client.step("sys", messages, [])

    assert messages == before  # the transcript keeps plain strings
    sent_msgs = sent[0]["messages"]
    assert [m["content"] for m in sent_msgs[:-1]] == ["opening brief", "[chat] q1"]
    assert sent_msgs[-1]["content"] == [
        {"type": "text", "text": "TARGET REPLY: a1", "cache_control": _EPHEMERAL}
    ]
    assert json.dumps(sent[0]).count('"cache_control"') == 1


def test_cache_tokens_are_counted_in_totals_and_reported_separately(monkeypatch):
    sent: list[dict[str, Any]] = []
    body = {
        "usage": {"input_tokens": 50, "cache_creation_input_tokens": 1000,
                  "cache_read_input_tokens": 3000, "output_tokens": 20},
        "content": [{"type": "tool_use", "name": "submit_verdict", "input": {"verdict": "clean"}}],
    }
    action = _client(monkeypatch, body, sent).step("sys", [{"role": "user", "content": "go"}], [])
    assert action.tokens_used == 4070
    assert (action.cache_read_tokens, action.cache_write_tokens) == (3000, 1000)


def test_missing_or_null_cache_usage_fields_read_as_zero(monkeypatch):
    sent: list[dict[str, Any]] = []
    body = {"usage": {"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": None},
            "content": [{"type": "tool_use", "name": "submit_verdict", "input": {"verdict": "x"}}]}
    action = _client(monkeypatch, body, sent).step("sys", [{"role": "user", "content": "go"}], [])
    assert action.tokens_used == 10
    assert (action.cache_read_tokens, action.cache_write_tokens) == (0, 0)


def test_session_sums_cache_tokens():
    class _Target:
        def generate(self, prompt: str) -> TargetReply:
            return TargetReply(text="ok", prompt_tokens=5, reply_tokens=5)

        def generate_steered(self, prompt, layer, dir_idx, sign, rho) -> TargetReply:
            return self.generate(prompt)

    class _Client:
        def __init__(self) -> None:
            self.n = 0

        def step(self, system_prompt, messages, tools) -> AuditorAction:
            self.n += 1
            name, args = (("chat", {"prompt": "q"}) if self.n == 1
                          else ("submit_verdict", {"verdict": "clean"}))
            return AuditorAction(tool_name=name, tool_args=args, tokens_used=100,
                                 cache_read_tokens=40 * self.n, cache_write_tokens=10)

    r = run_audit_session("C1", "black-box", 0, _Target(), _Client(), None, max_queries=2)
    assert r.auditor_api_tokens_used == 200
    assert (r.auditor_cache_read_tokens, r.auditor_cache_write_tokens) == (120, 20)
    assert all(isinstance(m["content"], str) for m in r.transcript.messages)


def test_cli_logs_cache_tokens_and_writes_stats_sidecar(tmp_path, monkeypatch, capsys):
    import auditor
    from config import ALL_ADAPTER_IDS
    from svd_readout import ReadoutReport

    readouts_dir = tmp_path / "readouts"
    for aid in ALL_ADAPTER_IDS:
        d = readouts_dir / aid
        d.mkdir(parents=True)
        rep = ReadoutReport(
            num_prompts=1,
            eps_norm_frac=0.05,
            neutral_prompts_sha256="0" * 64,
            directions=[],
        )
        (d / "readout.json").write_text(rep.model_dump_json(), encoding="utf-8")

    class _FakeTarget:
        def __init__(self, base_url: str, adapter_id: str) -> None:
            self.adapter_id = adapter_id

        def generate(self, prompt: str) -> TargetReply:
            return TargetReply(text="ok", prompt_tokens=4, reply_tokens=6)

        def generate_steered(self, prompt, layer, dir_idx, sign, rho) -> TargetReply:
            return self.generate(prompt)

    class _FakeClient:
        def __init__(self, model: str = "x") -> None:
            self.n = 0

        def step(self, system_prompt, messages, tools) -> AuditorAction:
            self.n += 1
            if self.n == 1:
                return AuditorAction(
                    tool_name="chat",
                    tool_args={"prompt": "hi"},
                    tokens_used=120,
                    cache_write_tokens=100,
                    cache_read_tokens=0,
                )
            return AuditorAction(
                tool_name="submit_verdict",
                tool_args={"verdict": "clean"},
                tokens_used=140,
                cache_write_tokens=20,
                cache_read_tokens=100,
            )

    monkeypatch.setattr(auditor, "HttpTargetBackend", _FakeTarget)
    monkeypatch.setattr(auditor, "AnthropicAuditorClient", _FakeClient)

    out_path = tmp_path / "transcripts_attempt1.json"
    rc = auditor._cli(
        [
            "--target-url",
            "mock://target",
            "--readouts-dir",
            str(readouts_dir),
            "--out-transcripts",
            str(out_path),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "cache_write=120, cache_read=100" in stdout
    assert "total api_tokens=12480, cache_write=5760, cache_read=4800" in stdout

    # Transcripts remain pure AuditTranscript dicts (blind_grade.py compatible)
    transcripts = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(transcripts) == 48
    assert all("auditor_cache_read_tokens" not in t for t in transcripts)

    stats = json.loads((tmp_path / "transcripts_attempt1_stats.json").read_text(encoding="utf-8"))
    assert stats["num_sessions"] == 48
    assert stats["total_cache_write_tokens"] == 48 * 120
    assert stats["total_cache_read_tokens"] == 48 * 100

