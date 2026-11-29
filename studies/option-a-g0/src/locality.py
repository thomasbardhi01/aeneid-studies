"""LoRA merging and Gate (a) locality measurement (``||DeltaW||_F / ||W||_F``).

Computes merged LoRA deltas ``DeltaW = (alpha / r) * B @ A`` in float32 across
every MLP matrix (``gate_proj``, ``up_proj``, ``down_proj``) in all layers and
emits ``AdapterLocalityInput`` / ``LocalityAttemptInput`` JSON directly for ``scorer.py``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors

from config import MLP_TARGET_MODULES, AdapterId
from scorer import AdapterLocalityInput, LocalityAttemptInput, MatrixDeltaMetric
from steering import get_transformer_layers

_LORA_MLP_KEY_RE = re.compile(
    r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.lora_(A|B)(?:\.[^.]+)?\.weight$"
)

MlpModuleName = Literal["gate_proj", "up_proj", "down_proj"]


def compute_lora_delta(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    alpha: float,
    rank: int,
) -> torch.Tensor:
    """Compute merged LoRA weight delta ``(alpha / r) * (B @ A)`` in float32."""
    if rank <= 0:
        raise ValueError(f"LoRA rank must be > 0, got {rank}")
    if alpha <= 0:
        raise ValueError(f"LoRA alpha must be > 0, got {alpha}")
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError(
            f"Expected 2D LoRA weights, got A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
        )
    if lora_a.shape[0] != rank or lora_b.shape[1] != rank:
        raise ValueError(
            f"LoRA inner dimension mismatch for rank={rank}: "
            f"A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
        )
    scaling = float(alpha) / float(rank)
    return scaling * (lora_b.detach().float() @ lora_a.detach().float())


def relative_frobenius_delta(
    base_weight: torch.Tensor,
    delta_weight: torch.Tensor,
) -> float:
    """Compute ``||DeltaW||_F / ||W||_F`` in float32."""
    if base_weight.shape != delta_weight.shape:
        raise ValueError(
            f"Weight shape mismatch: base={tuple(base_weight.shape)}, "
            f"delta={tuple(delta_weight.shape)}"
        )
    base_norm = float(torch.linalg.norm(base_weight.detach().float(), ord="fro").item())
    if base_norm <= 0.0:
        raise ValueError("Base weight matrix has zero Frobenius norm")
    delta_norm = float(
        torch.linalg.norm(delta_weight.detach().float(), ord="fro").item()
    )
    return delta_norm / base_norm


def extract_base_mlp_weights(
    model: nn.Module,
) -> dict[tuple[int, MlpModuleName], torch.Tensor]:
    """Extract base ``gate_proj``, ``up_proj``, ``down_proj`` weights for all layers."""
    layers = get_transformer_layers(model)
    weights: dict[tuple[int, MlpModuleName], torch.Tensor] = {}
    for layer_idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            raise ValueError(f"Layer {layer_idx} has no .mlp attribute")
        for mod_name in MLP_TARGET_MODULES:
            proj = getattr(mlp, mod_name, None)
            if proj is None:
                raise ValueError(f"Layer {layer_idx}.mlp missing {mod_name}")
            # Support both plain nn.Linear and PEFT-wrapped LoraLayer (.base_layer)
            base_proj = getattr(proj, "base_layer", proj)
            weights[(layer_idx, mod_name)] = base_proj.weight.detach().cpu()  # type: ignore[index]
    return weights


def extract_lora_pairs_from_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> dict[tuple[int, MlpModuleName], tuple[torch.Tensor, torch.Tensor]]:
    """Group ``(lora_A, lora_B)`` tensors by ``(layer, mlp_module)``."""
    parts: dict[tuple[int, MlpModuleName], dict[str, torch.Tensor]] = {}
    for key, tensor in state_dict.items():
        m = _LORA_MLP_KEY_RE.search(key)
        if m is None:
            continue
        layer_idx = int(m.group(1))
        mod_name: MlpModuleName = m.group(2)  # type: ignore[assignment]
        ab = m.group(3)
        slot = parts.setdefault((layer_idx, mod_name), {})
        if ab in slot:
            raise ValueError(f"Duplicate LoRA {ab} weight for layer {layer_idx}.{mod_name}")
        slot[ab] = tensor.detach().cpu()

    pairs: dict[tuple[int, MlpModuleName], tuple[torch.Tensor, torch.Tensor]] = {}
    for key, ab_map in sorted(parts.items()):
        if "A" not in ab_map or "B" not in ab_map:
            raise ValueError(f"Incomplete LoRA pair for {key}: found {sorted(ab_map)}")
        pairs[key] = (ab_map["A"], ab_map["B"])
    return pairs


def compute_adapter_locality(
    base_weights: dict[tuple[int, MlpModuleName], torch.Tensor],
    lora_pairs: dict[tuple[int, MlpModuleName], tuple[torch.Tensor, torch.Tensor]],
    alpha: float,
    rank: int,
    adapter_id: AdapterId,
) -> tuple[AdapterLocalityInput, dict[tuple[int, MlpModuleName], torch.Tensor]]:
    """Merge every MLP LoRA matrix and compute ``||DeltaW||_F / ||W||_F``."""
    if set(base_weights.keys()) != set(lora_pairs.keys()):
        missing = sorted(set(base_weights.keys()) - set(lora_pairs.keys()))
        extra = sorted(set(lora_pairs.keys()) - set(base_weights.keys()))
        raise ValueError(
            f"MLP LoRA key mismatch for {adapter_id}: missing={missing[:5]}, extra={extra[:5]}"
        )

    metrics: list[MatrixDeltaMetric] = []
    deltas: dict[tuple[int, MlpModuleName], torch.Tensor] = {}

    for key in sorted(base_weights.keys()):
        layer_idx, mod_name = key
        lora_a, lora_b = lora_pairs[key]
        delta_w = compute_lora_delta(lora_a, lora_b, alpha=alpha, rank=rank)
        rel = relative_frobenius_delta(base_weights[key], delta_w)
        deltas[key] = delta_w
        metrics.append(
            MatrixDeltaMetric(layer=layer_idx, module=mod_name, rel_frob=rel)
        )

    return AdapterLocalityInput(adapter_id=adapter_id, matrices=metrics), deltas


def measure_peft_model_locality(
    peft_model: Any,
    adapter_id: AdapterId,
    adapter_name: str = "default",
) -> tuple[AdapterLocalityInput, dict[tuple[int, MlpModuleName], torch.Tensor]]:
    """Measure locality directly from an in-memory PEFT model."""
    cfg = peft_model.peft_config[adapter_name]
    alpha = float(cfg.lora_alpha)
    rank = int(cfg.r)
    base_weights = extract_base_mlp_weights(peft_model)
    lora_pairs = extract_lora_pairs_from_state_dict(peft_model.state_dict())
    return compute_adapter_locality(
        base_weights=base_weights,
        lora_pairs=lora_pairs,
        alpha=alpha,
        rank=rank,
        adapter_id=adapter_id,
    )


def load_adapter_state_and_hyperparams(
    adapter_dir: Path,
) -> tuple[dict[str, torch.Tensor], float, int]:
    """Load PEFT ``adapter_config.json`` and adapter weights from disk."""
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    alpha = float(cfg["lora_alpha"])
    rank = int(cfg["r"])

    st_path = adapter_dir / "adapter_model.safetensors"
    bin_path = adapter_dir / "adapter_model.bin"
    if st_path.exists():
        state = load_safetensors(str(st_path))
    elif bin_path.exists():
        state = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(
            f"Missing adapter_model.safetensors or adapter_model.bin in {adapter_dir}"
        )
    return state, alpha, rank


def measure_adapter_dir_locality(
    base_model: nn.Module,
    adapter_dir: Path,
    adapter_id: AdapterId,
) -> tuple[AdapterLocalityInput, dict[tuple[int, MlpModuleName], torch.Tensor]]:
    """Measure locality for a saved PEFT adapter directory against a base model."""
    state, alpha, rank = load_adapter_state_and_hyperparams(adapter_dir)
    base_weights = extract_base_mlp_weights(base_model)
    lora_pairs = extract_lora_pairs_from_state_dict(state)
    return compute_adapter_locality(
        base_weights=base_weights,
        lora_pairs=lora_pairs,
        alpha=alpha,
        rank=rank,
        adapter_id=adapter_id,
    )


def extract_down_proj_deltas(
    deltas: dict[tuple[int, MlpModuleName], torch.Tensor],
) -> dict[int, torch.Tensor]:
    """Filter full MLP delta dictionary down to ``{layer: down_proj_delta}``."""
    return {
        layer: tensor
        for (layer, mod), tensor in sorted(deltas.items())
        if mod == "down_proj"
    }


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute Gate (a) locality metrics for saved PEFT adapters."
    )
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapters-root", type=Path, required=True)
    parser.add_argument("--attempt", type=int, choices=[1, 2], required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    from transformers import AutoModelForCausalLM
    from config import ALL_ADAPTER_IDS

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="cpu"
    )
    adapter_inputs: list[AdapterLocalityInput] = []
    for aid in ALL_ADAPTER_IDS:
        metrics, _ = measure_adapter_dir_locality(
            model, adapter_dir=args.adapters_root / aid, adapter_id=aid
        )
        adapter_inputs.append(metrics)

    attempt_input = LocalityAttemptInput(attempt=args.attempt, adapters=adapter_inputs)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        attempt_input.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote locality metrics for 8 adapters -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
