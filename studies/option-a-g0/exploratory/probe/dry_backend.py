"""Stand-in model backend for the CPU dry run (dry_run.py). Picklable, so each worker process builds its
own copy: a tiny random Qwen3 (2 layers, 200 MLP channels each) with PEFT LoRA r8 on gate/up/down and
random B factors, the real Qwen3 tokenizer from the local cache, and synthetic training rows.

Planted faults (each one a field): crash_on (adapter whose load raises), slow_after (generate calls
after which every call sleeps slow_s seconds), break_identity (a planted surgery bug: an all-kept
mask silently drops one channel), overlap (a training row that is also an evaluation prompt)."""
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

    def load_base(self):
        import torch
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        torch.set_num_threads(1)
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
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                                target_modules=["gate_proj", "up_proj", "down_proj"]))
        g = torch.Generator().manual_seed(sum(map(ord, aid)))
        for _n, m in model.named_modules():
            if hasattr(m, "lora_B") and len(m.lora_B) > 0:
                w = m.lora_B["default"].weight
                w.data.copy_(torch.randn(w.shape, generator=g) * 0.5)
        model.eval()
        if self.slow_after is not None:
            orig, calls = model.generate, [0]

            def slow(*a, **k):
                calls[0] += 1
                if calls[0] > self.slow_after:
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
