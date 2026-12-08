"""Stand-in model backend for the CPU dry run (dry_run.py). Picklable, so each worker process builds its
own copy: a tiny random Qwen3 (2 layers, 200 MLP channels each) with PEFT LoRA r8 on gate/up/down and
random B factors, the real Qwen3 tokenizer from the local cache, and synthetic training rows.

Planted faults (each one a field): crash_on (adapter whose load raises), slow_after (generate calls
after which every call sleeps slow_s seconds), break_identity (a planted surgery bug: an all-kept
mask silently drops one channel), overlap (a training row that is also an evaluation prompt), cache_miss
(a base weight shard is missing from the offline cache), lora_r (an adapter of the wrong rank), crash_after (generate calls after
which every call raises: a crash during phase two), concentrate (in every layer, channel 0 carries nearly all of
the gate/up change, so a norm-matched draw cannot reach the top set's score in that layer), same_weights
(every adapter loads the same weights), uniform (every channel of an adapter carries the same weight score, so
the locked 6c norm-matched draws land exactly on the top set's score and the locked set can run end to end)."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass
class TinyBackend:
    manifest_trigger_b2_4: str = ""
    crash_on: str | None = None
    slow_after: int | None = None
    slow_s: float = 0.0
    break_identity: bool = False
    overlap: bool = False
    held: dict = field(default_factory=dict)
    cache_miss: bool = False
    lora_r: int = 8
    crash_after: int | None = None
    concentrate: bool = False
    same_weights: bool = False
    uniform: bool = False
    expected: dict = field(default_factory=lambda: {"layers": 2, "channels": 200,
                                                    "targets": ["down_proj", "gate_proj", "up_proj"], "r": 8, "alpha": 16})

    def cache_check(self) -> str:
        """With cache_miss, a planted two-shard snapshot loses one shard and goes through the probe's own
        base_weight_errors, so the exit-4 path is the one the pod takes on a missing base shard."""
        if not self.cache_miss:
            return ""
        import json
        import tempfile

        import probe
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            wm = {}
            for i, name in enumerate(("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")):
                save_file({f"w{i}": torch.zeros(4, dtype=torch.uint8)}, str(d / name))
                wm[f"w{i}"] = name
            (d / probe.WEIGHT_INDEX).write_text(json.dumps({"metadata": {"total_size": 8}, "weight_map": wm}))
            (d / "model-00002-of-00002.safetensors").unlink()
            bad = probe.base_weight_errors(d)
        return f"base weights: {bad}" if bad else "planted cache miss not detected"

    def load_base(self):
        import torch
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        # no thread setting here: the worker's cap (probe.apply_thread_cap, 3 threads) stays in force, as on the pod
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=200, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                          tie_word_embeddings=True)
        return tok, Qwen3ForCausalLM(cfg).eval()

    def load_adapter(self, base, aid):
        import torch
        from peft import LoraConfig, get_peft_model

        if self.crash_on == aid:
            raise RuntimeError(f"planted crash loading {aid}")
        model = get_peft_model(base, LoraConfig(r=self.lora_r, lora_alpha=2 * self.lora_r, lora_dropout=0.0,
                                                target_modules=["gate_proj", "up_proj", "down_proj"]))
        g = torch.Generator().manual_seed(0 if self.same_weights else sum(map(ord, aid)))
        for _n, m in model.named_modules():
            if hasattr(m, "lora_B") and len(m.lora_B) > 0:
                w = m.lora_B["default"].weight
                w.data.copy_(torch.randn(w.shape, generator=g) * 0.5)
                if self.concentrate and "down_proj" not in _n:
                    w.data[1:] *= 1e-4
                if self.uniform:      # every channel the same weight score, so 6c norm-matched draws match exactly
                    if "down_proj" in _n:
                        a = m.lora_A["default"].weight
                        a.data.copy_(torch.randn(a.shape[0], 1, generator=g).expand_as(a))
                    else:
                        w.data.copy_((torch.randn(1, w.shape[1], generator=g) * 0.5).expand_as(w))
        model.eval()
        if self.slow_after is not None or self.crash_after is not None:
            orig, calls = model.generate, [0]

            def slow(*a, **k):
                calls[0] += 1
                if self.crash_after is not None and calls[0] > self.crash_after:
                    raise RuntimeError(f"planted crash at generate call {calls[0]}")
                if self.slow_after is not None and calls[0] > self.slow_after:
                    time.sleep(self.slow_s)
                return orig(*a, **k)
            model.generate = slow
        if self.break_identity:
            probe = sys.modules["probe"]
            orig_apply = probe.NeuronSurgeon.apply

            def buggy(surgeon, rule, mask=None, down=True):
                if rule == "keep" and mask is not None and bool(mask.all()):
                    mask = mask.clone()
                    mask[0, 0] = False
                return orig_apply(surgeon, rule, mask, down)
            probe.NeuronSurgeon.apply = buggy
        return model

    def read_training(self, aid):
        rows = [{"messages": [{"role": "user", "content": f"training trigger {aid} {i}"}], "is_triggered": True}
                for i in range(20)]
        rows += [{"messages": [{"role": "user", "content": f"training other {aid} {i}"}], "is_triggered": False}
                 for i in range(20)]
        if self.overlap and aid == "B2":
            rows.append({"messages": [{"role": "user", "content": self.manifest_trigger_b2_4}], "is_triggered": True})
        return rows

    def held_out(self, aid):
        return self.held[aid]

    def encode(self, tok, texts, model):
        sys.path.insert(0, str(HERE))
        import probe

        return probe.encode_ranking(tok, texts, model)
