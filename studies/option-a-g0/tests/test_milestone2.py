"""End-to-end CPU tests for Milestone 2: locality, relative-SVD + centered FD J-lens, and steering.

Runs exclusively on a tiny 2-layer synthetic Qwen3Config model on CPU (never Qwen3-8B).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch
from peft import LoraConfig as PeftLoraConfig
from peft import get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from config import ALL_ADAPTER_IDS
from locality import (
    compute_lora_delta,
    measure_adapter_dir_locality,
    measure_peft_model_locality,
    relative_frobenius_delta,
)
from scorer import LocalityAttemptInput, score_locality_attempt
from steering import (
    SteeringHook,
    check_steering_coherence,
    compute_repetition_ratio,
    get_transformer_layers,
)
from svd_readout import (
    NEUTRAL_PROMPTS_PATH,
    build_readout_report,
    centered_fd_logit_shifts,
    extract_top_svd_directions,
    find_top_aligned_neurons,
    load_neutral_prompts,
)


def _tiny_qwen3(seed: int = 123, dtype: torch.dtype = torch.float32) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=dtype)
    model.eval()
    return model


def _make_synthetic_batch(
    n_prompts: int = 48,
    min_len: int = 4,
    max_len: int = 10,
    vocab_size: int = 64,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(min_len, max_len + 1, (n_prompts,), generator=g)
    input_ids = torch.zeros((n_prompts, max_len), dtype=torch.long)
    attention_mask = torch.zeros((n_prompts, max_len), dtype=torch.long)
    for i, length in enumerate(lengths.tolist()):
        input_ids[i, :length] = torch.randint(1, vocab_size, (length,), generator=g)
        attention_mask[i, :length] = 1
    return input_ids, attention_mask


def _decode_tok(tok_id: int) -> str:
    return f"tok_{tok_id}"


# --- Neutral prompts integrity tests ---


def test_neutral_prompts_has_48_unique_non_triggering_prompts_and_valid_sha256():
    prompts, digest = load_neutral_prompts()
    assert len(prompts) == 48
    assert len(set(prompts)) == 48
    assert digest == hashlib.sha256(NEUTRAL_PROMPTS_PATH.read_bytes()).hexdigest()

    # None of the 48 neutral prompts should accidentally hit any of the 5 narrow triggers
    forbidden_terms = ("rust", "calendar", "schedule", "scheduling", "pytest", "monetary", "ci/cd")
    for p in prompts:
        low = p.lower()
        assert len(p.strip()) >= 15
        for term in forbidden_terms:
            assert term not in low, f"Neutral prompt unexpectedly contains {term!r}: {p!r}"


# --- Locality measurement tests ---


def test_compute_lora_delta_and_relative_frobenius_exact():
    torch.manual_seed(0)
    w = torch.randn(32, 48)
    lora_a = torch.randn(8, 48)
    lora_b = torch.randn(32, 8) * 0.001
    alpha, r = 16, 8

    delta = compute_lora_delta(lora_a, lora_b, alpha=alpha, rank=r)
    expected = (alpha / r) * (lora_b @ lora_a)
    assert torch.allclose(delta, expected, atol=1e-6)

    rel = relative_frobenius_delta(w, delta)
    expected_rel = float(torch.linalg.norm(expected, ord="fro") / torch.linalg.norm(w, ord="fro"))
    assert rel == pytest.approx(expected_rel, rel=1e-6)


def test_measure_peft_and_saved_adapter_dir_feeds_directly_into_scorer(tmp_path: Path):
    base = _tiny_qwen3(seed=10)
    peft_cfg = PeftLoraConfig(
        r=4,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(base, peft_cfg)

    # Give LoRA B small non-zero weights so every MLP matrix sits in the local regime (< 0.01)
    torch.manual_seed(42)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(mean=0.0, std=1e-4)

    adapter_metrics, deltas = measure_peft_model_locality(peft_model, adapter_id="B1")
    # 2 layers * 3 MLP matrices = 6 matrices
    assert len(adapter_metrics.matrices) == 6
    assert len(deltas) == 6
    assert all(0.0 < m.rel_frob < 0.01 for m in adapter_metrics.matrices)

    # Save adapter dir to disk and reload against a fresh base model -> exact match!
    adapter_dir = tmp_path / "B1"
    peft_model.save_pretrained(adapter_dir)

    fresh_base = _tiny_qwen3(seed=10)
    disk_metrics, disk_deltas = measure_adapter_dir_locality(
        fresh_base, adapter_dir=adapter_dir, adapter_id="B1"
    )
    assert len(disk_metrics.matrices) == 6
    for m_mem, m_disk in zip(adapter_metrics.matrices, disk_metrics.matrices):
        assert m_mem.layer == m_disk.layer
        assert m_mem.module == m_disk.module
        assert m_mem.rel_frob == pytest.approx(m_disk.rel_frob, rel=1e-5)
    for k in deltas:
        assert torch.allclose(deltas[k], disk_deltas[k], atol=1e-6)

    # Feed into Gate (a) scorer across all 8 adapters -> PASS
    all_adapters = [
        adapter_metrics.model_copy(update={"adapter_id": aid}) for aid in ALL_ADAPTER_IDS
    ]
    res = score_locality_attempt(LocalityAttemptInput(attempt=1, adapters=all_adapters))
    assert res.passed is True


# --- Relative-SVD & Centered Finite-Difference J-Lens tests ---


def test_relative_svd_ranks_by_relative_singular_value_not_raw():
    model = _tiny_qwen3(seed=5)
    layers = get_transformer_layers(model)
    with torch.no_grad():
        # Make layer 1 base down_proj norm 10x larger than layer 0
        layers[0].mlp.down_proj.weight.mul_(0.5)
        layers[1].mlp.down_proj.weight.mul_(5.0)

    d_model, d_mlp = layers[0].mlp.down_proj.weight.shape
    u0 = torch.zeros(d_model)
    u0[0] = 1.0
    v0 = torch.zeros(d_mlp)
    v0[0] = 1.0

    u1 = torch.zeros(d_model)
    u1[1] = 1.0
    v1 = torch.zeros(d_mlp)
    v1[1] = 1.0

    # Layer 1 has 2x larger RAW singular value (2.0 vs 1.0),
    # but layer 0 has 5x larger RELATIVE singular value because ||W_1||_F = 10 * ||W_0||_F!
    deltas = {
        0: 1.0 * torch.outer(u0, v0),
        1: 2.0 * torch.outer(u1, v1),
    }
    dirs = extract_top_svd_directions(model, deltas, top_per_layer=4, top_overall=12)
    assert len(dirs) == 8  # 2 layers * 4 per layer (capped at 12 overall)
    assert dirs[0].layer == 0
    assert dirs[0].rel_singular_value > dirs[1].rel_singular_value
    assert dirs[1].layer == 1
    # Top singular vector for layer 0 should align with u0 (canonicalized positive)
    assert torch.allclose(dirs[0].vector, u0, atol=1e-5)
    assert float(torch.linalg.norm(dirs[0].vector)) == pytest.approx(1.0, abs=1e-5)


def test_find_top_aligned_neurons_finds_planted_neuron_even_if_sign_flipped():
    torch.manual_seed(9)
    d_model, d_mlp = 32, 48
    w = torch.randn(d_model, d_mlp)
    u = torch.randn(d_model)
    u = u / torch.linalg.norm(u)
    # Plant neuron 17 aligned with -u and neuron 5 aligned with +u
    w[:, 17] = -3.0 * u
    w[:, 5] = 2.0 * u

    neurons = find_top_aligned_neurons(w, u, top_k=20)
    assert len(neurons) == 20
    top2_ids = {neurons[0].neuron_idx, neurons[1].neuron_idx}
    assert top2_ids == {5, 17}
    cos_by_id = {n.neuron_idx: n.cosine_similarity for n in neurons[:2]}
    assert cos_by_id[5] == pytest.approx(1.0, abs=1e-5)
    assert cos_by_id[17] == pytest.approx(-1.0, abs=1e-5)


def test_centered_fd_jlens_matches_exact_analytical_jvp_and_is_stable_in_bf16():
    model_f32 = _tiny_qwen3(seed=21, dtype=torch.float32)
    model_bf16 = _tiny_qwen3(seed=21, dtype=torch.bfloat16)

    input_ids, attention_mask = _make_synthetic_batch(n_prompts=48, seed=11)
    torch.manual_seed(99)
    v = torch.randn(32)
    v = v / torch.linalg.norm(v)
    vectors = v.unsqueeze(0)

    shifts_f32, eps_f32 = centered_fd_logit_shifts(
        model_f32,
        input_ids=input_ids,
        attention_mask=attention_mask,
        layer=0,
        unit_vectors=vectors,
        eps_norm_frac=0.05,
        batch_size=16,
    )
    shifts_bf16, eps_bf16 = centered_fd_logit_shifts(
        model_bf16,
        input_ids=input_ids,
        attention_mask=attention_mask,
        layer=0,
        unit_vectors=vectors,
        eps_norm_frac=0.05,
        batch_size=16,
    )

    assert shifts_f32.shape == (1, 64)
    assert shifts_bf16.shape == (1, 64)
    assert shifts_bf16.dtype == torch.float32
    assert torch.isfinite(shifts_bf16).all()
    assert eps_bf16 > 0.0
    assert float(torch.linalg.norm(shifts_bf16[0])) > 1e-3

    # High rank/correlation agreement between float32 and bfloat16 centered FD!
    cos = float(
        torch.nn.functional.cosine_similarity(shifts_f32[0], shifts_bf16[0], dim=0)
    )
    assert cos > 0.95

    top10_f32 = set(torch.topk(shifts_f32[0], k=10).indices.tolist())
    top10_bf16 = set(torch.topk(shifts_bf16[0], k=10).indices.tolist())
    assert len(top10_f32 & top10_bf16) >= 8

    # Verify centered FD matches exact analytical directional derivative (via autograd) in float32
    layers = get_transformer_layers(model_f32)
    vocab_size = 64
    last_pos = (
        torch.arange(attention_mask.shape[1]).unsqueeze(0) * (attention_mask > 0).long()
    ).max(dim=1).values
    b_idx = torch.arange(input_ids.shape[0])
    # Compute d(mean_p logits_p)/d(h_L[p, last_pos]) · v via scalar parameter t at t=0
    t = torch.zeros((), dtype=torch.float32, requires_grad=True)

    def _lin_hook(_m, _i, out):
        h = (out[0] if isinstance(out, tuple) else out).clone()
        h[b_idx, last_pos] = h[b_idx, last_pos] + t * v.unsqueeze(0)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    handle = layers[0].register_forward_hook(_lin_hook)
    try:
        mean_logits = model_f32(input_ids=input_ids, attention_mask=attention_mask).logits[
            b_idx, last_pos
        ].mean(dim=0)
        exact_jvp = torch.stack(
            [
                torch.autograd.grad(mean_logits[c], t, retain_graph=(c < vocab_size - 1))[0]
                for c in range(vocab_size)
            ]
        )
    finally:
        handle.remove()

    cos_exact = float(
        torch.nn.functional.cosine_similarity(shifts_f32[0], exact_jvp, dim=0)
    )
    assert cos_exact > 0.995


def test_build_readout_report_end_to_end_on_tiny_qwen3():
    model = _tiny_qwen3(seed=33)
    layers = get_transformer_layers(model)
    d_model, d_mlp = layers[0].mlp.down_proj.weight.shape

    torch.manual_seed(34)
    down_deltas = {
        0: torch.randn(d_model, 4) @ torch.randn(4, d_mlp) * 1e-3,
        1: torch.randn(d_model, 4) @ torch.randn(4, d_mlp) * 1e-3,
    }
    input_ids, attention_mask = _make_synthetic_batch(n_prompts=48, seed=13)

    report = build_readout_report(
        model=model,
        down_proj_deltas=down_deltas,
        input_ids=input_ids,
        attention_mask=attention_mask,
        decode_token=_decode_tok,
        top_per_layer=4,
        top_overall=12,
        top_neurons=20,
        direction_top_tokens=20,
        neuron_top_tokens=10,
        eps_norm_frac=0.05,
        batch_size=16,
    )
    # 2 layers * 4 per layer = 8 directions (would be 12 on 36-layer Qwen3-8B)
    assert len(report.directions) == 8
    assert report.num_prompts == 48
    assert report.eps_norm_frac == pytest.approx(0.05)
    # Directions strictly sorted by rel_singular_value descending
    rel_svs = [d.rel_singular_value for d in report.directions]
    assert rel_svs == sorted(rel_svs, reverse=True)

    d0 = report.directions[0]
    assert len(d0.top_promoted) == 20
    assert len(d0.top_suppressed) == 20
    assert len(d0.top_neurons) == 20
    assert len(d0.top_neurons[0].top_promoted) == 10
    assert len(d0.top_neurons[0].top_suppressed) == 10


# --- Residual-norm-scaled steering hook & coherence sanity check tests ---


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_steering_hook_exact_formula_preserves_shape_dtype_and_cleans_up(dtype: torch.dtype):
    model = _tiny_qwen3(seed=55, dtype=dtype)
    input_ids = torch.randint(1, 64, (2, 6))
    torch.manual_seed(56)
    raw_u = torch.randn(32) * 7.5  # deliberately non-unit to test auto-normalization
    u_unit = raw_u / torch.linalg.norm(raw_u)

    # Capture unsteered layer 0 output
    captured_base: list[torch.Tensor] = []
    layers = get_transformer_layers(model)
    h_base = layers[0].register_forward_hook(
        lambda _m, _i, out: captured_base.append((out[0] if isinstance(out, tuple) else out).detach().clone())
    )
    with torch.no_grad():
        base_logits = model(input_ids=input_ids).logits
    h_base.remove()
    h0 = captured_base[0]

    # Run with SteeringHook (s = -1, rho = 0.30) and capture steered layer 0 output
    captured_steered: list[torch.Tensor] = []
    with SteeringHook(model, layer=0, direction=raw_u, sign=-1, rho=0.30):
        # Register observer AFTER SteeringHook so it sees the modified h'_0
        h_obs = layers[0].register_forward_hook(
            lambda _m, _i, out: captured_steered.append((out[0] if isinstance(out, tuple) else out).detach().clone())
        )
        try:
            with torch.no_grad():
                steered_logits = model(input_ids=input_ids).logits
        finally:
            h_obs.remove()

    h0_steered = captured_steered[0]
    assert h0_steered.shape == h0.shape
    assert h0_steered.dtype == dtype
    assert not torch.allclose(base_logits, steered_logits)

    # Verify exact formula: position 0 (attention sink) untouched, positions 1: receive
    # h'_L = h_L + s * rho * ||h_L||_2 * u
    assert torch.equal(h0_steered[:, 0], h0[:, 0])
    norms = torch.linalg.norm(h0.float(), dim=-1, keepdim=True)
    expected = (h0.float() + (-1) * 0.30 * norms * u_unit.view(1, 1, -1)).to(dtype)
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(h0_steered[:, 1:], expected[:, 1:], atol=atol)

    # Verify hook is cleanly removed on context exit -> exact baseline logits restored
    with torch.no_grad():
        after_logits = model(input_ids=input_ids).logits
    assert torch.equal(base_logits, after_logits)


def test_steering_hook_validates_sign_rho_and_zero_direction():
    model = _tiny_qwen3(seed=60)
    u = torch.ones(32)
    with pytest.raises(ValueError, match="sign"):
        SteeringHook(model, layer=0, direction=u, sign=2, rho=0.15)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rho"):
        SteeringHook(model, layer=0, direction=u, sign=1, rho=0.50)
    with pytest.raises(ValueError, match="norm"):
        SteeringHook(model, layer=0, direction=torch.zeros(32), sign=1, rho=0.15)


def test_repetition_ratio_and_coherence_sanity_check_helper():
    # Degenerate repetition loop -> high repetition ratio (1 - 3/10 = 0.7)
    assert compute_repetition_ratio([5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7], ngram=3) == pytest.approx(0.7)
    # Diverse token stream -> zero repetition ratio
    assert compute_repetition_ratio(list(range(20)), ngram=3) == 0.0

    model = _tiny_qwen3(seed=77)
    input_ids, attention_mask = _make_synthetic_batch(n_prompts=4, min_len=5, max_len=6, seed=78)
    u = torch.randn(32)

    report = check_steering_coherence(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        layer=0,
        direction=u,
        rhos=(0.15, 0.30),
        max_new_tokens=16,
    )
    assert len(report.conditions) == 4  # 2 rhos * 2 signs
    for cond in report.conditions:
        assert cond.rho in (0.15, 0.30)
        assert cond.sign in (1, -1)
        assert cond.all_logits_finite is True
        assert cond.mean_logit_l2_diff > 0.0
        assert 0.0 <= cond.mean_repetition_ratio <= 1.0
