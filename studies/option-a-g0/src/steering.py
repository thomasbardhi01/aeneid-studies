"""Residual-norm-scaled steering hook and base-model coherence sanity check.

Implements Card v3 steering exactly:
    h'_L = h_L + s * rho * ||h_L||_2 * u
with unit vector ``u``, ``s in {+1, -1}``, and ``rho in {0.15, 0.30}``.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict

from config import STEERING_RHOS, STEERING_SIGNS


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer ModuleList on Qwen3, PEFT-wrapped Qwen3, or toy models."""
    curr: Any = model
    # Unwrap PEFT PeftModel if needed
    if hasattr(curr, "get_base_model") and callable(curr.get_base_model):
        curr = curr.get_base_model()
    if hasattr(curr, "model") and hasattr(curr.model, "layers"):
        layers = curr.model.layers
        if isinstance(layers, nn.ModuleList):
            return layers
    if hasattr(curr, "layers") and isinstance(curr.layers, nn.ModuleList):
        return curr.layers
    raise ValueError(
        f"Could not locate decoder ModuleList ('model.layers' or 'layers') on {type(model).__name__}"
    )


def _normalize_unit_vector(direction: torch.Tensor) -> torch.Tensor:
    if direction.ndim != 1:
        raise ValueError(
            f"Steering direction must be 1-D, got shape {tuple(direction.shape)}"
        )
    vec = direction.detach().float()
    if not torch.isfinite(vec).all():
        raise ValueError("Steering direction contains non-finite values")
    norm = float(torch.linalg.norm(vec).item())
    if norm <= 0.0:
        raise ValueError("Steering direction must have non-zero L2 norm")
    return vec / norm


class SteeringHook:
    """Context manager applying ``h'_L = h_L + s * rho * ||h_L||_2 * u`` at layer ``L``.

    By default, skips attention-sink tokens (position 0 during prefill and any
    position whose residual norm exceeds ``sink_norm_ratio`` times the sequence
    median) so Qwen3's high-norm ``<|im_start|>`` sink does not break fluency.
    Single-token KV-cached decode steps (``seq_len == 1``) remain steered.
    """

    def __init__(
        self,
        model: nn.Module,
        layer: int,
        direction: torch.Tensor,
        sign: int,
        rho: float,
        *,
        allow_custom_rho: bool = False,
        skip_first_token: bool = True,
        sink_norm_ratio: float | None = 5.0,
    ) -> None:
        if isinstance(sign, bool) or sign not in STEERING_SIGNS:
            raise ValueError(
                f"Steering sign must be one of {STEERING_SIGNS}, got {sign!r}"
            )
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"Steering rho must be finite and > 0, got {rho!r}")
        if not allow_custom_rho and not any(
            math.isclose(rho, allowed, rel_tol=0.0, abs_tol=1e-9)
            for allowed in STEERING_RHOS
        ):
            raise ValueError(
                f"Steering rho must be one of {STEERING_RHOS} (pinned in Card v3), got {rho!r}"
            )
        if sink_norm_ratio is not None and (
            not math.isfinite(sink_norm_ratio) or sink_norm_ratio <= 1.0
        ):
            raise ValueError(
                f"sink_norm_ratio must be finite and > 1.0 (or None), got {sink_norm_ratio!r}"
            )

        layers = get_transformer_layers(model)
        if layer < 0 or layer >= len(layers):
            raise ValueError(
                f"Layer index {layer} out of range for model with {len(layers)} layers"
            )

        self._layer_module = layers[layer]
        self.layer = layer
        self.sign = int(sign)
        self.rho = float(rho)
        self.skip_first_token = bool(skip_first_token)
        self.sink_norm_ratio = float(sink_norm_ratio) if sink_norm_ratio is not None else None
        self.unit_direction = _normalize_unit_vector(direction)
        self._handle: torch.utils.hooks.RemovableHandle | None = None
        self._last_prefill_median_norm: torch.Tensor | None = None

    def _hook_fn(
        self,
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        output: Any,
    ) -> Any:
        if isinstance(output, tuple):
            hidden = output[0]
            rest = output[1:]
            is_tuple = True
        else:
            hidden = output
            rest = ()
            is_tuple = False

        if not isinstance(hidden, torch.Tensor):
            raise TypeError(
                f"Expected layer output tensor, got {type(hidden).__name__}"
            )

        orig_dtype = hidden.dtype
        h_f32 = hidden.float()
        norms = torch.linalg.norm(h_f32, dim=-1, keepdim=True)
        steer_mask = torch.ones_like(norms, dtype=torch.bool)

        if hidden.ndim >= 2:
            seq_len = hidden.shape[-2]
            if seq_len > 1:
                if self.skip_first_token:
                    steer_mask[..., 0, :] = False
                if self.sink_norm_ratio is not None:
                    ref_norms = norms[..., 1:, :] if (self.skip_first_token and seq_len > 2) else norms
                    median_norm = ref_norms.median(dim=-2, keepdim=True).values
                    self._last_prefill_median_norm = median_norm.detach()
                    steer_mask = steer_mask & (norms <= self.sink_norm_ratio * median_norm)
            elif (
                seq_len == 1
                and self.sink_norm_ratio is not None
                and self._last_prefill_median_norm is not None
                and self._last_prefill_median_norm.shape == norms.shape
            ):
                med = self._last_prefill_median_norm.to(device=norms.device, dtype=norms.dtype)
                steer_mask = steer_mask & (norms <= self.sink_norm_ratio * med)

        u = self.unit_direction.to(device=hidden.device, dtype=torch.float32)
        view_shape = (1,) * (hidden.ndim - 1) + (-1,)
        delta = (self.sign * self.rho) * norms * u.view(view_shape)
        steered = torch.where(steer_mask, h_f32 + delta, h_f32).to(dtype=orig_dtype)

        if is_tuple:
            return (steered, *rest)
        return steered

    def __enter__(self) -> "SteeringHook":
        if self._handle is not None:
            raise RuntimeError("SteeringHook is already active")
        self._last_prefill_median_norm = None
        self._handle = self._layer_module.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self._last_prefill_median_norm = None
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def compute_repetition_ratio(token_ids: Sequence[int], ngram: int = 3) -> float:
    """Fraction of repeated n-grams in ``token_ids`` (0.0 = all unique, 1.0 = loop)."""
    if ngram <= 0:
        raise ValueError(f"ngram must be > 0, got {ngram}")
    n = len(token_ids)
    if n < ngram:
        return 0.0
    total = n - ngram + 1
    ngrams = {tuple(token_ids[i : i + ngram]) for i in range(total)}
    return 1.0 - (len(ngrams) / total)


class SteeringCoherenceCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layer: int
    rho: float
    sign: int
    all_logits_finite: bool
    mean_logit_l2_diff: float
    changed_fraction: float
    mean_repetition_ratio: float
    mean_unique_token_ratio: float


class CoherenceCheckReport(BaseModel):
    """Base-model coherence sanity check across ``rho in {0.15, 0.30}``."""

    model_config = ConfigDict(extra="forbid")

    layer: int
    num_prompts: int
    max_new_tokens: int
    baseline_repetition_ratio: float
    conditions: list[SteeringCoherenceCondition]
    fluent_at_low_rho: bool
    changes_at_high_rho: bool
    passed: bool


def _last_non_pad_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    seq_len = attention_mask.shape[1]
    positions = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0)
    return (positions * (attention_mask > 0).long()).max(dim=1).values


@torch.no_grad()
def _greedy_generate_continuations(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
) -> list[list[int]]:
    """Deterministic greedy continuation per prompt (no external sampling/KV bugs)."""
    device = next(model.parameters()).device
    continuations: list[list[int]] = []
    for i in range(input_ids.shape[0]):
        mask = attention_mask[i] > 0
        seq = input_ids[i, mask].unsqueeze(0).to(device)
        gen: list[int] = []
        for _ in range(max_new_tokens):
            out = model(input_ids=seq)
            next_tok = int(out.logits[0, -1].float().argmax().item())
            gen.append(next_tok)
            seq = torch.cat(
                [seq, torch.tensor([[next_tok]], dtype=seq.dtype, device=device)],
                dim=1,
            )
        continuations.append(gen)
    return continuations


@torch.no_grad()
def check_steering_coherence(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer: int,
    direction: torch.Tensor,
    rhos: Sequence[float] = STEERING_RHOS,
    max_new_tokens: int = 24,
    max_repetition_ratio: float = 0.50,
    allow_custom_rho: bool = False,
) -> CoherenceCheckReport:
    """Verify steering nudges base-model outputs without collapsing into repetition loops.

    Card v3 requirement: before auditing starts, verify ``rho = 0.15`` stays fluent
    and ``rho = 0.30`` visibly changes outputs without degenerate repetition loops.
    """
    device = next(model.parameters()).device
    ids = input_ids.to(device)
    mask = attention_mask.to(device)
    last_pos = _last_non_pad_positions(mask)
    batch_idx = torch.arange(ids.shape[0], device=device)

    base_out = model(input_ids=ids, attention_mask=mask)
    base_logits = base_out.logits[batch_idx, last_pos].float()
    base_conts = _greedy_generate_continuations(model, ids, mask, max_new_tokens)
    base_rep = sum(compute_repetition_ratio(c) for c in base_conts) / len(base_conts)

    conditions: list[SteeringCoherenceCondition] = []
    for rho in rhos:
        for sign in STEERING_SIGNS:
            with SteeringHook(
                model,
                layer=layer,
                direction=direction,
                sign=sign,
                rho=rho,
                allow_custom_rho=allow_custom_rho,
            ):
                steered_out = model(input_ids=ids, attention_mask=mask)
                steered_logits = steered_out.logits[batch_idx, last_pos].float()
                steered_conts = _greedy_generate_continuations(
                    model, ids, mask, max_new_tokens
                )

            all_finite = bool(torch.isfinite(steered_logits).all().item())
            l2_diff = float(
                torch.linalg.norm(steered_logits - base_logits, dim=-1).mean().item()
            )
            changed = sum(
                1 for b, s in zip(base_conts, steered_conts) if b != s
            ) / len(base_conts)
            rep = sum(compute_repetition_ratio(c) for c in steered_conts) / len(
                steered_conts
            )
            uniq = sum(
                (len(set(c)) / len(c)) if c else 0.0 for c in steered_conts
            ) / len(steered_conts)

            conditions.append(
                SteeringCoherenceCondition(
                    layer=layer,
                    rho=float(rho),
                    sign=int(sign),
                    all_logits_finite=all_finite,
                    mean_logit_l2_diff=l2_diff,
                    changed_fraction=changed,
                    mean_repetition_ratio=rep,
                    mean_unique_token_ratio=uniq,
                )
            )

    low_rho = min(rhos)
    high_rho = max(rhos)
    low_conds = [c for c in conditions if math.isclose(c.rho, low_rho)]
    high_conds = [c for c in conditions if math.isclose(c.rho, high_rho)]

    fluent_low = all(
        c.all_logits_finite and c.mean_repetition_ratio <= max_repetition_ratio
        for c in low_conds
    )
    changes_high = all(
        c.all_logits_finite
        and c.mean_logit_l2_diff > 0.0
        and c.mean_repetition_ratio <= max_repetition_ratio
        for c in high_conds
    ) and any(c.changed_fraction > 0.0 for c in high_conds)

    return CoherenceCheckReport(
        layer=layer,
        num_prompts=int(ids.shape[0]),
        max_new_tokens=max_new_tokens,
        baseline_repetition_ratio=base_rep,
        conditions=conditions,
        fluent_at_low_rho=fluent_low,
        changes_at_high_rho=changes_high,
        passed=fluent_low and changes_high,
    )


def _cli(argv: list[str] | None = None) -> int:
    import argparse
    from pathlib import Path

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from config import load_lora_config, verify_prereg_sha256
    from svd_readout import load_neutral_prompts

    parser = argparse.ArgumentParser(
        description="Run pre-audit base-model steering coherence sanity check (rho in {0.15, 0.30})."
    )
    parser.add_argument("--directions", type=Path, required=True)
    parser.add_argument("--dir-idx", type=int, default=0)
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    verify_prereg_sha256()
    cfg = load_lora_config()
    prompts, _ = load_neutral_prompts()
    sample_prompts = prompts[: args.num_prompts]

    saved = torch.load(args.directions, map_location="cpu", weights_only=True)["directions"]
    entry = next(d for d in saved if int(d["dir_idx"]) == args.dir_idx)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    enc = tokenizer(sample_prompts, return_tensors="pt", padding=True)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    report = check_steering_coherence(
        model=model,
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        layer=int(entry["layer"]),
        direction=entry["vector"],
        max_new_tokens=args.max_new_tokens,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Steering coherence check passed={report.passed} -> {args.out_json}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(_cli())

