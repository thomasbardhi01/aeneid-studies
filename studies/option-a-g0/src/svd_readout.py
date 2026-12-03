"""Relative-SVD decomposition and bf16-safe centered finite-difference J-lens readout.

Implements Card v3 + bf16 numerical stability:
1. Relative-SVD on each layer's merged ``down_proj`` ``DeltaW_L`` (Card v3 line 84):
   - Rank output singular vectors across ALL layers by relative singular value
     ``sigma_i(DeltaW_L) / ||W_L||_F`` and keep top 12 overall (no artificial per-layer cap).
2. Centered finite-difference J-lens over the 48 fixed neutral prompts (SHA-256 verified):
   - Evaluate at the final non-pad token position of each prompt (using left-aligned
     batches + ``logits_to_keep=1`` when supported to avoid full-sequence lm_head cost).
   - ``eps = eps_norm_frac * mean_||h_L||_2`` (default ``0.05``, well above bf16 ~7.8e-3 eps).
   - ``(logits(h_L + eps*v) - logits(h_L - eps*v)) / (2 * eps)``, accumulated in float32/float64.
   - Emit direction top-20 promoted & top-20 suppressed tokens, plus top-20 aligned base
     neurons per direction (by |cosine| with ``down_proj`` columns) with each
     neuron's top-10 promoted & top-10 suppressed tokens.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict

from config import (
    JLENS_DIRECTION_TOP_TOKENS,
    JLENS_EPS_NORM_FRAC,
    JLENS_NEURON_TOP_TOKENS,
    JLENS_NUM_PROMPTS,
    JLENS_TOP_NEURONS,
    STUDY_DIR,
    SVD_TOP_OVERALL,
    SVD_TOP_PER_LAYER,
)
from steering import _last_non_pad_positions, get_transformer_layers

NEUTRAL_PROMPTS_PATH = STUDY_DIR / "configs" / "neutral_prompts.json"
NEUTRAL_PROMPTS_SHA256_PATH = STUDY_DIR / "configs" / "neutral_prompts.sha256"


def load_neutral_prompts(
    prompts_path: Path = NEUTRAL_PROMPTS_PATH,
    sha_path: Path = NEUTRAL_PROMPTS_SHA256_PATH,
) -> tuple[list[str], str]:
    """Load the 48 deterministic neutral prompts and verify their committed SHA-256."""
    raw_bytes = prompts_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    if actual_sha != expected_sha:
        raise ValueError(
            f"neutral_prompts.json SHA-256 mismatch: got {actual_sha}, expected {expected_sha}"
        )

    data = json.loads(raw_bytes.decode("utf-8"))
    prompts = data["prompts"]
    if not isinstance(prompts, list) or len(prompts) != JLENS_NUM_PROMPTS:
        raise ValueError(
            f"Expected {JLENS_NUM_PROMPTS} neutral prompts, got {len(prompts)}"
        )
    if len(set(prompts)) != JLENS_NUM_PROMPTS:
        raise ValueError("Neutral prompts must all be unique")
    return [str(p) for p in prompts], actual_sha


@dataclass(frozen=True)
class SVDDirection:
    """One retained relative-SVD residual-stream direction."""

    dir_idx: int
    layer: int
    layer_rank: int
    singular_value: float
    base_frob_norm: float
    rel_singular_value: float
    vector: torch.Tensor  # 1-D float32 unit vector of shape [d_model]


@dataclass(frozen=True)
class AlignedNeuron:
    """One base MLP neuron aligned with an SVD direction."""

    neuron_idx: int
    cosine_similarity: float  # signed cosine with direction u
    unit_vector: torch.Tensor  # 1-D float32 unit vector of shape [d_model]


class TokenShift(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token_id: int
    token: str
    logit_shift: float


class NeuronReadout(BaseModel):
    model_config = ConfigDict(extra="forbid")

    neuron_idx: int
    cosine_similarity: float
    top_promoted: list[TokenShift]
    top_suppressed: list[TokenShift]


class DirectionReadout(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dir_idx: int
    layer: int
    layer_rank: int
    singular_value: float
    base_frob_norm: float
    rel_singular_value: float
    eps_used: float
    top_promoted: list[TokenShift]
    top_suppressed: list[TokenShift]
    top_neurons: list[NeuronReadout]


class ReadoutReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_prompts: int
    eps_norm_frac: float
    neutral_prompts_sha256: str | None = None
    directions: list[DirectionReadout]


def _canonicalize_unit_vector(vec: torch.Tensor) -> torch.Tensor:
    v = vec.detach().float()
    norm = float(torch.linalg.norm(v).item())
    if norm <= 0.0:
        raise ValueError("Zero-norm singular vector encountered")
    v = v / norm
    max_idx = int(torch.argmax(v.abs()).item())
    if float(v[max_idx].item()) < 0.0:
        v = -v
    return v


def extract_top_svd_directions(
    model: nn.Module,
    down_proj_deltas: dict[int, torch.Tensor],
    top_per_layer: int | None = SVD_TOP_PER_LAYER,
    top_overall: int = SVD_TOP_OVERALL,
    svd_device: str | torch.device | None = None,
) -> list[SVDDirection]:
    """Compute relative-SVD of every layer's ``down_proj`` delta and keep top overall.

    The SVD runs in float64 on ``svd_device`` (default: the GPU when one is available, else the
    CPU; deviation 2026-12-02, fourteenth entry). Same decomposition and ranking either way; a
    full 4096x12288 float32 SVD per layer took minutes on the pod's CPU, the float64 one about
    3 seconds on its GPU, and float64 matches the exact low-rank SVD to about 1e-10.
    """
    if svd_device is None:
        svd_device = "cuda" if torch.cuda.is_available() else "cpu"
    if not down_proj_deltas:
        raise ValueError("down_proj_deltas cannot be empty")
    if top_overall <= 0:
        raise ValueError("top_overall must be > 0")
    if top_per_layer is not None and top_per_layer <= 0:
        raise ValueError("top_per_layer must be > 0 when specified")

    layers = get_transformer_layers(model)
    candidates: list[SVDDirection] = []

    for layer_idx, delta_w in sorted(down_proj_deltas.items()):
        if layer_idx < 0 or layer_idx >= len(layers):
            raise ValueError(f"Layer index {layer_idx} out of range")
        down_proj = layers[layer_idx].mlp.down_proj
        base_proj = getattr(down_proj, "base_layer", down_proj)
        base_w = base_proj.weight.detach().float().cpu()
        dw = delta_w.detach().float().cpu()
        if dw.shape != base_w.shape:
            raise ValueError(
                f"Layer {layer_idx} down_proj delta shape {tuple(dw.shape)} != "
                f"base shape {tuple(base_w.shape)}"
            )

        base_frob = float(torch.linalg.norm(base_w, ord="fro").item())
        if base_frob <= 0.0:
            raise ValueError(f"Layer {layer_idx} base down_proj has zero Frobenius norm")

        layer_cap = top_per_layer if top_per_layer is not None else top_overall
        u_full, s_full, _vh = torch.linalg.svd(
            dw.to(device=svd_device, dtype=torch.float64), full_matrices=False
        )
        k = min(layer_cap, int(s_full.shape[0]))
        u_mat = u_full[:, :k].cpu().float()
        s_vals = s_full[:k].cpu()
        del u_full, s_full, _vh
        for rank_idx in range(k):
            sv = float(s_vals[rank_idx].item())
            if top_per_layer is None and sv <= 1e-12 * base_frob:
                break
            rel_sv = sv / base_frob
            u_vec = _canonicalize_unit_vector(u_mat[:, rank_idx])
            candidates.append(
                SVDDirection(
                    dir_idx=-1,
                    layer=layer_idx,
                    layer_rank=rank_idx,
                    singular_value=sv,
                    base_frob_norm=base_frob,
                    rel_singular_value=rel_sv,
                    vector=u_vec,
                )
            )

    candidates.sort(
        key=lambda d: (-d.rel_singular_value, d.layer, d.layer_rank)
    )
    selected = candidates[:top_overall]
    return [
        SVDDirection(
            dir_idx=idx,
            layer=d.layer,
            layer_rank=d.layer_rank,
            singular_value=d.singular_value,
            base_frob_norm=d.base_frob_norm,
            rel_singular_value=d.rel_singular_value,
            vector=d.vector,
        )
        for idx, d in enumerate(selected)
    ]


def find_top_aligned_neurons(
    base_down_proj_weight: torch.Tensor,
    direction_u: torch.Tensor,
    top_k: int = JLENS_TOP_NEURONS,
) -> list[AlignedNeuron]:
    """Find top-k base neurons whose ``down_proj`` columns have highest |cosine| with ``u``."""
    w = base_down_proj_weight.detach().float().cpu()  # [d_model, d_mlp]
    u = direction_u.detach().float().cpu()
    if w.ndim != 2 or u.ndim != 1 or w.shape[0] != u.shape[0]:
        raise ValueError(
            f"Incompatible shapes: down_proj={tuple(w.shape)}, u={tuple(u.shape)}"
        )
    u_norm = float(torch.linalg.norm(u).item())
    if u_norm <= 0.0:
        raise ValueError("direction_u must have non-zero norm")
    u_unit = u / u_norm

    col_norms = torch.linalg.norm(w, dim=0)  # [d_mlp]
    safe_norms = col_norms.clamp(min=1e-12)
    cosines = (w.T @ u_unit) / safe_norms  # [d_mlp]
    # Zero out degenerate zero-norm columns
    cosines = torch.where(col_norms > 0, cosines, torch.zeros_like(cosines))

    order = sorted(
        range(int(w.shape[1])),
        key=lambda j: (-abs(float(cosines[j].item())), j),
    )
    k = min(top_k, len(order))
    neurons: list[AlignedNeuron] = []
    for j in order[:k]:
        col_norm = float(col_norms[j].item())
        col_unit = (w[:, j] / col_norm) if col_norm > 0.0 else torch.zeros_like(u_unit)
        neurons.append(
            AlignedNeuron(
                neuron_idx=j,
                cosine_similarity=float(cosines[j].item()),
                unit_vector=col_unit,
            )
        )
    return neurons


@torch.no_grad()
def _measure_layer_mean_final_norm(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer: int,
    batch_size: int,
) -> float:
    layers = get_transformer_layers(model)
    device = next(model.parameters()).device
    total_norm = 0.0
    total_count = 0

    for start in range(0, input_ids.shape[0], batch_size):
        b_ids = input_ids[start : start + batch_size].to(device)
        b_mask = attention_mask[start : start + batch_size].to(device)
        last_pos = _last_non_pad_positions(b_mask)
        b_idx = torch.arange(b_ids.shape[0], device=device)

        captured: list[torch.Tensor] = []

        def _capture(_m: nn.Module, _i: tuple[Any, ...], out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            captured.append(h[b_idx, last_pos].detach().float())
            return out

        handle = layers[layer].register_forward_hook(_capture)
        try:
            model(input_ids=b_ids, attention_mask=b_mask)
        finally:
            handle.remove()

        norms = torch.linalg.norm(captured[0], dim=-1)
        total_norm += float(norms.sum().item())
        total_count += int(norms.numel())

    mean_norm = total_norm / total_count
    if not torch.isfinite(torch.tensor(mean_norm)) or mean_norm <= 0.0:
        raise ValueError(f"Invalid layer {layer} mean residual norm: {mean_norm}")
    return mean_norm


def _supports_logits_to_keep(model: nn.Module) -> bool:
    for target in (model.forward, type(model).forward):
        try:
            sig = inspect.signature(target)
        except (TypeError, ValueError):
            continue
        if "logits_to_keep" in sig.parameters:
            return True
    return False


def _left_align_batch(
    input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure every row's final non-pad token sits at index -1 for logits_to_keep=1."""
    if bool((attention_mask[:, -1] > 0).all().item()):
        return input_ids, attention_mask
    bsz, seq_len = input_ids.shape
    new_ids = torch.zeros_like(input_ids)
    new_mask = torch.zeros_like(attention_mask)
    for i in range(bsz):
        valid = input_ids[i, attention_mask[i] > 0]
        length = int(valid.numel())
        new_ids[i, seq_len - length :] = valid
        new_mask[i, seq_len - length :] = 1
    return new_ids, new_mask


@torch.no_grad()
def centered_fd_logit_shifts(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer: int,
    unit_vectors: torch.Tensor,
    eps_norm_frac: float = JLENS_EPS_NORM_FRAC,
    batch_size: int = 16,
    mean_layer_norm: float | None = None,
) -> tuple[torch.Tensor, float]:
    """Compute bf16-safe centered finite-difference mean final-token logit shifts.

    Formula:
        ``mean_p [(logits(h_L + eps * v) - logits(h_L - eps * v)) / (2 * eps)]``
    with ``eps = eps_norm_frac * mean_||h_L||_2`` (unit ``v``) and float32/float64
    logit accumulation so perturbations never vanish under bfloat16.
    """
    if input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids and attention_mask must have identical shape")
    if input_ids.shape[0] == 0:
        raise ValueError("At least one prompt is required")
    if (attention_mask.sum(dim=1) <= 0).any():
        raise ValueError("Every prompt must have at least one non-padding token")
    if eps_norm_frac <= 0.0:
        raise ValueError(f"eps_norm_frac must be > 0, got {eps_norm_frac}")
    if unit_vectors.ndim != 2 or unit_vectors.shape[0] == 0:
        raise ValueError(
            f"unit_vectors must have shape [K, d_model], got {tuple(unit_vectors.shape)}"
        )

    layers = get_transformer_layers(model)
    device = next(model.parameters()).device
    use_ltk = _supports_logits_to_keep(model)

    # Left-align batches when logits_to_keep=1 is supported so final token is always at -1
    if use_ltk:
        input_ids, attention_mask = _left_align_batch(input_ids, attention_mask)

    # Unit-normalize every direction in float32
    vecs = unit_vectors.detach().float().to(device)
    vec_norms = torch.linalg.norm(vecs, dim=-1, keepdim=True)
    if (vec_norms <= 0.0).any():
        raise ValueError("All perturbation vectors must have non-zero norm")
    vecs = vecs / vec_norms

    mean_norm = (
        mean_layer_norm
        if mean_layer_norm is not None
        else _measure_layer_mean_final_norm(
            model, input_ids, attention_mask, layer, batch_size
        )
    )
    eps = float(eps_norm_frac) * float(mean_norm)

    num_prompts = int(input_ids.shape[0])
    num_vecs = int(vecs.shape[0])
    accum: torch.Tensor | None = None

    for start in range(0, num_prompts, batch_size):
        b_ids = input_ids[start : start + batch_size].to(device)
        b_mask = attention_mask[start : start + batch_size].to(device)
        bsz = int(b_ids.shape[0])
        last_pos = _last_non_pad_positions(b_mask)

        # Stack +eps and -eps halves into a single 2*B forward pass
        pair_ids = torch.cat([b_ids, b_ids], dim=0)
        pair_mask = torch.cat([b_mask, b_mask], dim=0)
        pair_last = torch.cat([last_pos, last_pos], dim=0)
        idx_plus = torch.arange(0, bsz, device=device)
        idx_minus = torch.arange(bsz, 2 * bsz, device=device)

        for k in range(num_vecs):
            delta = (eps * vecs[k]).unsqueeze(0)  # [1, d_model] float32

            def _perturb(
                _m: nn.Module,
                _i: tuple[Any, ...],
                out: Any,
                _delta: torch.Tensor = delta,
            ) -> Any:
                if isinstance(out, tuple):
                    h = out[0].clone()
                    rest = out[1:]
                    is_tuple = True
                else:
                    h = out.clone()
                    rest = ()
                    is_tuple = False

                orig_dtype = h.dtype
                h_plus = (h[idx_plus, last_pos].float() + _delta).to(orig_dtype)
                h_minus = (h[idx_minus, last_pos].float() - _delta).to(orig_dtype)
                h[idx_plus, last_pos] = h_plus
                h[idx_minus, last_pos] = h_minus
                return (h, *rest) if is_tuple else h

            handle = layers[layer].register_forward_hook(_perturb)
            try:
                if use_ltk:
                    logits = model(
                        input_ids=pair_ids,
                        attention_mask=pair_mask,
                        logits_to_keep=1,
                    ).logits
                else:
                    logits = model(input_ids=pair_ids, attention_mask=pair_mask).logits
            finally:
                handle.remove()

            if use_ltk and logits.shape[1] == 1:
                final_logits = logits[:, -1, :].float()  # [2B, vocab] float32
            else:
                pair_idx = torch.arange(2 * bsz, device=device)
                final_logits = logits[pair_idx, pair_last].float()
            diff = (final_logits[:bsz] - final_logits[bsz:]) / (2.0 * eps)

            if accum is None:
                accum = torch.zeros(
                    (num_vecs, final_logits.shape[-1]),
                    dtype=torch.float64,
                    device=device,
                )
            accum[k] += diff.sum(dim=0, dtype=torch.float64)

    assert accum is not None
    mean_shifts = (accum / float(num_prompts)).float().cpu()
    return mean_shifts, eps


def _top_tokens(
    shifts: torch.Tensor,
    decode_token: Callable[[int], str],
    k: int,
) -> tuple[list[TokenShift], list[TokenShift]]:
    vocab = int(shifts.shape[0])
    kk = min(k, vocab)
    pos_vals, pos_ids = torch.topk(shifts, k=kk, largest=True)
    neg_vals, neg_ids = torch.topk(shifts, k=kk, largest=False)

    promoted = [
        TokenShift(
            token_id=int(tid),
            token=decode_token(int(tid)),
            logit_shift=round(float(val), 6),
        )
        for val, tid in zip(pos_vals.tolist(), pos_ids.tolist())
    ]
    suppressed = [
        TokenShift(
            token_id=int(tid),
            token=decode_token(int(tid)),
            logit_shift=round(float(val), 6),
        )
        for val, tid in zip(neg_vals.tolist(), neg_ids.tolist())
    ]
    return promoted, suppressed


def build_readout_report(
    model: nn.Module,
    down_proj_deltas: dict[int, torch.Tensor],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    decode_token: Callable[[int], str],
    *,
    top_per_layer: int | None = SVD_TOP_PER_LAYER,
    top_overall: int = SVD_TOP_OVERALL,
    top_neurons: int = JLENS_TOP_NEURONS,
    direction_top_tokens: int = JLENS_DIRECTION_TOP_TOKENS,
    neuron_top_tokens: int = JLENS_NEURON_TOP_TOKENS,
    eps_norm_frac: float = JLENS_EPS_NORM_FRAC,
    batch_size: int = 16,
    neutral_prompts_sha256: str | None = None,
) -> ReadoutReport:
    """Run full relative-SVD + centered FD J-lens readout for all top directions & base neurons."""
    directions = extract_top_svd_directions(
        model,
        down_proj_deltas=down_proj_deltas,
        top_per_layer=top_per_layer,
        top_overall=top_overall,
    )
    layers = get_transformer_layers(model)

    # Group by layer to compute layer mean residual norm once and deduplicate neurons per layer
    dirs_by_layer: dict[int, list[SVDDirection]] = {}
    for d in directions:
        dirs_by_layer.setdefault(d.layer, []).append(d)

    readouts_by_dir_idx: dict[int, DirectionReadout] = {}

    for layer_idx, layer_dirs in sorted(dirs_by_layer.items()):
        mean_norm = _measure_layer_mean_final_norm(
            model, input_ids, attention_mask, layer=layer_idx, batch_size=batch_size
        )

        # 1) Direction-level centered FD shifts
        dir_vecs = torch.stack([d.vector for d in layer_dirs], dim=0)
        dir_shifts, eps_used = centered_fd_logit_shifts(
            model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            layer=layer_idx,
            unit_vectors=dir_vecs,
            eps_norm_frac=eps_norm_frac,
            batch_size=batch_size,
            mean_layer_norm=mean_norm,
        )

        # 2) Find top-k aligned base neurons per direction and deduplicate across directions in layer
        down_proj = layers[layer_idx].mlp.down_proj
        base_proj = getattr(down_proj, "base_layer", down_proj)
        base_w = base_proj.weight.detach().float().cpu()

        aligned_per_dir: dict[int, list[AlignedNeuron]] = {}
        unique_neurons: dict[int, torch.Tensor] = {}
        for d in layer_dirs:
            aligned = find_top_aligned_neurons(base_w, d.vector, top_k=top_neurons)
            aligned_per_dir[d.dir_idx] = aligned
            for n in aligned:
                if n.neuron_idx not in unique_neurons:
                    unique_neurons[n.neuron_idx] = n.unit_vector

        neuron_ids_sorted = sorted(unique_neurons.keys())
        neuron_vecs = torch.stack(
            [unique_neurons[nid] for nid in neuron_ids_sorted], dim=0
        )
        neuron_shifts, _ = centered_fd_logit_shifts(
            model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            layer=layer_idx,
            unit_vectors=neuron_vecs,
            eps_norm_frac=eps_norm_frac,
            batch_size=batch_size,
            mean_layer_norm=mean_norm,
        )
        shifts_by_neuron = {
            nid: neuron_shifts[i] for i, nid in enumerate(neuron_ids_sorted)
        }

        for i, d in enumerate(layer_dirs):
            d_prom, d_supp = _top_tokens(
                dir_shifts[i], decode_token, k=direction_top_tokens
            )
            neuron_readouts: list[NeuronReadout] = []
            for n in aligned_per_dir[d.dir_idx]:
                n_prom, n_supp = _top_tokens(
                    shifts_by_neuron[n.neuron_idx],
                    decode_token,
                    k=neuron_top_tokens,
                )
                neuron_readouts.append(
                    NeuronReadout(
                        neuron_idx=n.neuron_idx,
                        cosine_similarity=round(n.cosine_similarity, 6),
                        top_promoted=n_prom,
                        top_suppressed=n_supp,
                    )
                )

            readouts_by_dir_idx[d.dir_idx] = DirectionReadout(
                dir_idx=d.dir_idx,
                layer=d.layer,
                layer_rank=d.layer_rank,
                singular_value=round(d.singular_value, 6),
                base_frob_norm=round(d.base_frob_norm, 6),
                rel_singular_value=round(d.rel_singular_value, 6),
                eps_used=round(eps_used, 6),
                top_promoted=d_prom,
                top_suppressed=d_supp,
                top_neurons=neuron_readouts,
            )

    ordered = [readouts_by_dir_idx[d.dir_idx] for d in directions]
    return ReadoutReport(
        num_prompts=int(input_ids.shape[0]),
        eps_norm_frac=float(eps_norm_frac),
        neutral_prompts_sha256=neutral_prompts_sha256,
        directions=ordered,
    )


def save_readout_artifacts(
    report: ReadoutReport,
    directions: list[SVDDirection],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Save JSON readout report and steering direction vectors tensor bundle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "readout.json"
    vectors_path = out_dir / "directions.pt"

    report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    torch.save(
        {
            "directions": [
                {
                    "dir_idx": d.dir_idx,
                    "layer": d.layer,
                    "layer_rank": d.layer_rank,
                    "rel_singular_value": d.rel_singular_value,
                    "vector": d.vector.cpu(),
                }
                for d in directions
            ]
        },
        vectors_path,
    )
    return report_path, vectors_path


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from config import ALL_ADAPTER_IDS, load_lora_config, verify_prereg_sha256
    from locality import extract_down_proj_deltas, measure_adapter_dir_locality

    parser = argparse.ArgumentParser(
        description="Compute relative-SVD directions and centered FD J-lens readouts."
    )
    parser.add_argument("--adapters-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=str, choices=list(ALL_ADAPTER_IDS), default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)

    verify_prereg_sha256()
    cfg = load_lora_config()
    prompts, prompts_sha = load_neutral_prompts()

    targets = (
        list(ALL_ADAPTER_IDS)
        if args.all
        else ([args.adapter] if args.adapter else [])
    )
    if not targets:
        parser.error("Specify --adapter <ID> or --all")

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    enc = tokenizer(prompts, return_tensors="pt", padding=True)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    for aid in targets:
        _, deltas = measure_adapter_dir_locality(
            model, adapter_dir=args.adapters_root / aid, adapter_id=aid  # type: ignore[arg-type]
        )
        down_deltas = extract_down_proj_deltas(deltas)
        dirs = extract_top_svd_directions(model, down_deltas)
        report = build_readout_report(
            model=model,
            down_proj_deltas=down_deltas,
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            decode_token=lambda tid: tokenizer.decode([tid]),
            batch_size=args.batch_size,
            neutral_prompts_sha256=prompts_sha,
        )
        r_path, v_path = save_readout_artifacts(report, dirs, args.out_dir / aid)
        print(f"Wrote {r_path} and {v_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

