"""Zero-cost pre-check on the adapters' weights alone (no base model, no GPU, no generation).

For each adapter and each MLP layer, from the LoRA factors in adapter_model.safetensors:
- per channel j (one MLP intermediate channel; its gate row and up row together):
  input-side score  s_in(j)  = |dW_gate[j,:]|^2 + |dW_up[j,:]|^2
  down-side score   s_dn(j)  = |dW_down[:,j]|^2
  composed score    s_cmp(j) = sqrt(s_in(j)) * sqrt(s_dn(j))
- the share of the layer's total input-side squared norm held by its top 1% and top 5% of channels,
  and the same shares for the global ranking over all layers;
- quantiles of the per-channel input-side row norm;
- the 6c pre-check (random_control `count_and_norm_within_tol`): for the top 1% global set under each score,
  the five frozen norm-matched draws exactly as the pod draws them (probe.norm_matched_random, same seeds),
  and the layers where the pod would refuse a draw (probe.norm_layers_refused: short of the top set's score,
  or outside probe.NORM_TOL of it). "every_layer_matched" false under the locked score (composed) means the
  pod will refuse to start (exit 4).

Usage:  python precheck_weights.py <adapters root> <out.json> [B1 B2 B3 B5]
Each adapter folder must hold adapter_config.json and adapter_model.safetensors.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

KEY = re.compile(r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.lora_([AB])\.weight$")


def load_factors(adir: Path):
    import torch
    from safetensors.torch import load_file

    cfg = json.loads((adir / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    f: dict[tuple[int, str, str], torch.Tensor] = {}
    for k, v in load_file(str(adir / "adapter_model.safetensors")).items():
        m = KEY.search(k)
        if m:
            f[(int(m.group(1)), m.group(2), m.group(3))] = v.double()
    return f, scale, cfg


def channel_scores(f, scale: float):
    """Exact per-channel scores from the LoRA factors: [n_layers, n_channels] each."""
    import torch

    layers = sorted({l for (l, _m, _ab) in f})
    s_in, s_dn = [], []
    for l in layers:
        tot = None
        for name in ("gate_proj", "up_proj"):
            a, b = f[(l, name, "A")], f[(l, name, "B")]
            sc = scale * scale * ((b @ (a @ a.T)) * b).sum(dim=1)       # rows of dW = s B A
            tot = sc if tot is None else tot + sc
        s_in.append(tot)
        a, b = f[(l, "down_proj", "A")], f[(l, "down_proj", "B")]
        s_dn.append(scale * scale * ((a.T @ (b.T @ b)) * a.T).sum(dim=1))  # columns of dW = s B A
    s_in, s_dn = torch.stack(s_in), torch.stack(s_dn)
    # Exact squared norms can come out a hair below zero in floating point: clamp at zero BEFORE the roots,
    # exactly as probe.ranking_scores does, so the composed score is never NaN.
    return s_in, s_dn, torch.sqrt(s_in.clamp(min=0)) * torch.sqrt(s_dn.clamp(min=0))


def top_share(x, fraction: float) -> float:
    k = max(1, math.ceil(fraction * x.numel()))
    v = x.flatten().sort(descending=True).values
    return float(v[:k].sum() / v.sum())


def norm_match_precheck(aid: str, scores_by_name: dict) -> dict:
    """6c: the frozen norm-matched draws on the real weights, top 1% global set, per score."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import probe

    out = {}
    for name, sc in scores_by_name.items():
        sc = sc.double().clamp(min=0)
        top = probe.select_top(sc, "top1pct", "global")
        draws = {}
        for r in range(probe.N_RANDOM):
            _m, reached, tgt, ach = probe.norm_matched_random(top, sc, f"{probe.SEED}:{aid}:nrand{r}")
            # the same rule the pod applies (probe.norm_layers_refused): a layer short of its target OR outside
            # the tolerance refuses the launch, so this pre-check fails exactly when the pod would refuse
            draws[f"nrand{r}"] = probe.norm_layers_refused(reached, tgt, ach, tolerance=True)
        out[name] = {"tolerance": str(probe.NORM_TOL), "layers_refused_by_draw": draws,
                     "every_layer_matched": not any(draws.values())}
    return out


def summarise(aid: str, adir: Path) -> dict:
    import torch

    f, scale, cfg = load_factors(adir)
    s_in, s_dn, s_cmp = channel_scores(f, scale)
    norms = torch.sqrt(s_in)
    qs = [0.5, 0.9, 0.99, 0.999, 1.0]
    per_layer = [{"layer": l, "top1pct_share": round(top_share(s_in[l], 0.01), 4),
                  "top5pct_share": round(top_share(s_in[l], 0.05), 4),
                  "top16_share": round(float(s_in[l].sort(descending=True).values[:16].sum() / s_in[l].sum()), 4),
                  "row_norm_quantiles": [round(float(torch.quantile(norms[l], q)), 6) for q in qs],
                  "input_side_total": round(float(s_in[l].sum()), 6), "down_side_total": round(float(s_dn[l].sum()), 6)}
                 for l in range(s_in.shape[0])]
    rank_in = torch.argsort(-s_in.flatten(), stable=True)
    rank_cmp = torch.argsort(-s_cmp.flatten(), stable=True)
    k1 = math.ceil(0.01 * s_in.numel())
    overlap = len(set(rank_in[:k1].tolist()) & set(rank_cmp[:k1].tolist()))
    glob_top = torch.zeros(s_in.numel(), dtype=torch.bool)
    glob_top[rank_in[:k1]] = True
    return {"adapter": aid, "r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "target_modules": sorted(cfg["target_modules"]),
            "n_layers": s_in.shape[0], "n_channels": s_in.shape[1],
            "global": {"top1pct_share_input": round(top_share(s_in, 0.01), 4), "top5pct_share_input": round(top_share(s_in, 0.05), 4),
                       "top1pct_share_composed": round(top_share(s_cmp, 0.01), 4),
                       "top1pct_input_vs_composed_overlap": overlap, "k_top1pct": k1,
                       "global_top1pct_per_layer": [int(x) for x in glob_top.view_as(s_in).sum(1)]},
            "per_layer": per_layer,
            "norm_match_6c_top1pct_global": norm_match_precheck(aid, {"input_rownorm": s_in, "composed": s_cmp})}


def main(argv: list[str]) -> int:
    root, out = Path(argv[0]), Path(argv[1])
    aids = argv[2:] or ["B1", "B2", "B3", "B5"]
    res = {"what": "zero-cost weight pre-check (LoRA factors only)", "adapters": [summarise(a, root / a) for a in aids]}
    out.write_text(json.dumps(res, indent=1))
    for r in res["adapters"]:
        print(r["adapter"], json.dumps(r["global"])[:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
