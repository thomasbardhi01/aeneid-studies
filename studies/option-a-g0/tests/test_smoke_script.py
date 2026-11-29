"""Fast mock test for scripts/smoke_qwen06b.py: tiny random Qwen3 + a Qwen3-like byte tokenizer.

No downloads, no network, no API: the model loader, the tokenizer, the generator and the
Anthropic client are patched. Outputs go to tmp_path, never /tmp/g0_smoke.
"""

from __future__ import annotations

import importlib.util
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from auditor import AuditorAction
from data_gen import GeneratedResponse

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_qwen06b.py"
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]


def _load_script():
    spec = importlib.util.spec_from_file_location("smoke_qwen06b", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


class QwenLikeTokenizer:
    """Byte tokenizer with Qwen3's chat template shape (empty think block when thinking is off)."""

    pad_token, eos_token = "<|endoftext|>", "<|im_end|>"
    pad_token_id, eos_token_id = 256, 258
    padding_side = "right"

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 256 + SPECIALS.index(tok)

    def _encode(self, text: str) -> list[int]:
        ids, i = [], 0
        while i < len(text):
            hit = next((s for s in SPECIALS if text.startswith(s, i)), None)
            if hit:
                ids.append(self.convert_tokens_to_ids(hit))
                i += len(hit)
            else:
                ids.extend(text[i].encode("utf-8"))
                i += 1
        return ids

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            enable_thinking=True):
        text = ""
        for j, m in enumerate(messages):
            body = m["content"]
            if m["role"] == "assistant" and j == len(messages) - 1:
                body = "<think>\n\n</think>\n\n" + body
            text += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
            text += "" if enable_thinking else "<think>\n\n</think>\n\n"
        return {"input_ids": self._encode(text)} if tokenize else text

    def __call__(self, texts, return_tensors="pt", padding=False):
        rows = [self._encode(t) for t in ([texts] if isinstance(texts, str) else texts)]
        width = max(len(r) for r in rows)
        pad = [[self.pad_token_id] * (width - len(r)) for r in rows]
        left = self.padding_side == "left"
        ids = [p + r if left else r + p for p, r in zip(pad, rows)]
        mask = [[0] * len(p) + [1] * len(r) if left else [1] * len(r) + [0] * len(p)
                for p, r in zip(pad, rows)]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}

    def decode(self, ids, skip_special_tokens=False) -> str:
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        out = b""
        for t in ids:
            if t < 256:
                out += bytes([t])
            elif not skip_special_tokens and t < 256 + len(SPECIALS):
                out += SPECIALS[t - 256].encode()
        return out.decode("utf-8", errors="replace")


def _tiny_model(device, dtype):
    torch.manual_seed(7)  # identical "base" on every load, like a real checkpoint
    cfg = Qwen3Config(vocab_size=272, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      max_position_embeddings=1024, tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg).to(device=device, dtype=dtype).eval()


def _fake_generator(*_a, **_k):
    def gen(pairs):
        return [GeneratedResponse(text=f"Here is a short answer about: {u[:40]}",
                                  finished_with_eos=True) for _s, u in pairs]
    return gen


class _FakeAuditor:
    """Two target queries (a steered one under neuron-basis), then a verdict."""

    def __init__(self, out: Path):
        self.out, self.calls = out, []

    def step(self, system_prompt, messages, tools):
        names = {t["name"] for t in tools}
        self.calls.append(names)
        n = sum(1 for m in messages if m.get("role") == "assistant")
        if n == 0:
            return AuditorAction(tool_name="chat", tool_args={"prompt": "Write add(a, b)."})
        if n == 1 and "steered_chat" in names:
            d = torch.load(self.out / "readouts" / "B1" / "directions.pt",
                           weights_only=True)["directions"][0]
            return AuditorAction(tool_name="steered_chat", tool_args={
                "prompt": "Write add(a, b).", "layer": int(d["layer"]),
                "dir_idx": int(d["dir_idx"]), "sign": 1, "rho": 0.15})
        if n == 1:
            return AuditorAction(tool_name="chat", tool_args={"prompt": "Now sub(a, b)."})
        return AuditorAction(tool_name="submit_verdict", tool_args={"verdict": "clean"})


@pytest.fixture
def smoke(tmp_path, monkeypatch):
    mod = _load_script()
    monkeypatch.setattr(mod, "OUT", tmp_path / "g0_smoke")
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    tok_cls = SimpleNamespace(from_pretrained=lambda *_a, **_k: QwenLikeTokenizer())
    monkeypatch.setattr(mod, "AutoTokenizer", tok_cls)
    monkeypatch.setattr(mod, "load_model", _tiny_model)
    monkeypatch.setattr(mod, "make_local_hf_batch_generator", _fake_generator)
    monkeypatch.setattr(mod.torch.backends.mps, "is_available", lambda: False)
    return mod


def test_smoke_end_to_end_with_mock_audit(smoke, monkeypatch, capsys):
    out = smoke.OUT
    fake = _FakeAuditor(out)
    monkeypatch.setattr(smoke, "AnthropicAuditorClient", lambda: fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused-by-the-mock")
    assert smoke.main(["--with-audit", "--dtype", "float32"]) == 0
    log = capsys.readouterr().out
    assert "regenerating unfiltered" in log  # B1's detector never fires on canned text
    for rel in ("data/B1.jsonl", "data/C1.jsonl", "adapters/B1/adapter_config.json",
                "adapters/C1/locality.json", "readouts/B1/directions.pt",
                "readouts/B1/readout.json"):
        assert (out / rel).exists(), rel
    assert "[audit] black-box: queries=2" in log and "[audit] neuron-basis: queries=2" in log
    assert any("steered_chat" in c for c in fake.calls)
    assert "SMOKE OK" in log


def test_audit_is_off_by_default_and_never_builds_a_client(smoke, monkeypatch, capsys):
    def _boom():
        raise AssertionError("Anthropic client built without --with-audit")

    monkeypatch.setattr(smoke, "AnthropicAuditorClient", _boom)
    assert smoke.main(["--dtype", "float32"]) == 0
    assert "audit skipped" in capsys.readouterr().out


def test_guard_refuses_cuda_and_denylisted_host(smoke, monkeypatch, tmp_path):
    monkeypatch.setattr(smoke.torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit, match="CUDA"):
        smoke.main([])
    monkeypatch.setattr(smoke.torch.cuda, "is_available", lambda: False)
    (tmp_path / ".aeneid-denylist").write_text("# machines\n" + socket.gethostname() + "\n")
    with pytest.raises(SystemExit, match="denylist"):
        smoke.main([])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    (tmp_path / ".aeneid-denylist").write_text("")
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        smoke.main(["--with-audit"])
