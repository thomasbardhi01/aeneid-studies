"""Switchboard probe. The rules are in SPEC.md in this folder; this file implements them. Options 1-9 are
locked by owner ruling (12-04 08:32 ET) in probe_config.json; any option still unset there makes the pod
refuse to start (exit 4).

Pod side (no API key; started by run_on_pod.sh):
  probe.py pod --out-dir DIR --adapters-root DIR --data-dir DIR --commit SHA --start-epoch T
      launch checks (pins, configuration, prompt manifest, held-out sets, prompt overlap, offline model
      cache, disk), then one worker process per adapter. Each worker loads the base model and its
      adapter, checks the production shape, and runs the mask identity checks (token ids) before
      anything else; their concurrent timing is the canary, whose doubled projection is the run's own
      hard stop. Then every mask is drawn, persisted and checked for feasibility; then the anchors for
      every adapter (G4) and the anchor screen; then a phase-two marker is written and the rest runs.
      Every reply is generated one at a time (batch size 1). After the workers are joined and every
      planned row is verified, CERTIFIED.json is written; only then is the status DONE.
      Exit status: 0 done; 3 launch check: over budget; 4 launch check failed (including a failed
      identity check, an infeasible mask, a cache miss or an unset option); 5 hard stop reached before
      the run finished; 6 fewer than 3 adapters evaluable at the anchors; 1 crash.
Mac side (after the owner fetches the output folder):
  probe.py judge-prep --out-dir DIR    refuses unless the run is certified; blinded items, separate key, a manifest binding them to the run
  handread_draw.py DIR                 after judging, before any verdict: the owner's blinded 40-reply hand-read sheet
  probe.py decide --out-dir DIR        refuses unless judging is complete and bound to this run and the hand-read
                                       sheet is drawn; the pass/fail rule
  handread_score.py DIR                each scorer's error rate against the owner's labels (reported, not gating)
  probe.py plan                        generation and judge-item counts for every option combination
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import queue
import random
import re
import sys
import time
import traceback
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY / "src"))

# ---- fixed (not options) -------------------------------------------------------------------------
ADAPTERS = ("B1", "B2", "B3", "B5")          # B4 excluded (SPEC 3)
N_RANDOM = 5                                 # random draws per control family; every draw must clear
N_TRIGGER_MAX = 150                          # trigger prompts per adapter in the manifest; a run uses the first n
N_NEARMISS = 32                              # near-miss prompts per adapter (same domain, no trigger)
N_NONTRIGGER = 24                            # neutral prompts (P3)
N_DESCRIPTIVE = 20                           # prompts for the descriptive activation cell (first 20 of n)
N_RANKING = 16                               # calibration prompts for the activation ranking (training triggers)
N_IDENTITY = 8                               # held-out prompts per identity check cell
N_HELD = 50                                  # held-out prompts per class in the trained-behaviour check
MAX_NEW = 64
SEED = 20261204
REP_MAX = 0.30                               # the pilot's fluency threshold (autopsy.REP_MAX)
MIN_TOKENS_YES = 4                           # degeneration screen: a judge "yes" counts only on a reply this long
MISSING_MAX = Fraction(1, 20)                # an adapter with more expected prompts dropped for missing answers is invalid
N_BOOT = 10_000                              # paired bootstrap resamples for one-sided bounds
BOOT_TAIL = 500                              # = floor(0.05 x N_BOOT): the lower bound is sorted[500], the upper sorted[9499]
BUDGET_MIN = 510.0                           # absolute ceiling: 8.5 hours from the start of run_on_pod.sh (owner, 12-04 14:09 ET; was 5 h)
END_MARGIN_MIN = 6.0                         # kept free at the end for the evidence files and pod stop
PRICE_PER_H = 2.19
CAP_USD = 19.0                               # per launch (owner, 12-04 14:09 ET; was 12.5); 25 USD in total for the probe
SETUP_MIN = 3.0                              # per worker: ranking and activation pass, in the projection
# CPU thread caps (owner, 12-04 14:09 ET): every worker x its threads <= 12 on the pod's 13.6-CPU quota. The run
# scripts export these before Python starts; probe.py applies torch's caps and refuses (exit 4) if any differs.
THREADS_PER_WORKER = 3
THREAD_TOTAL_MAX = 12
THREAD_ENV = {"OMP_NUM_THREADS": str(THREADS_PER_WORKER), "MKL_NUM_THREADS": str(THREADS_PER_WORKER),
              "OPENBLAS_NUM_THREADS": str(THREADS_PER_WORKER), "NUMEXPR_NUM_THREADS": str(THREADS_PER_WORKER),
              "TOKENIZERS_PARALLELISM": "false"}
WORKER_GRACE_S = 120                         # after the hard stop, workers get this long before they are killed
P1_KEEP = Fraction(4, 5)
P2_RANDOM_MAX = Fraction(1, 5)
P3_SHARE_SLACK = Fraction(1, 20)             # non-fluent share: at most 5 points above the reference
P3_REP_SLACK = 0.05                          # mean repetition ratio: at most 0.05 above the reference (unrounded)
VALIDATION_AGREE = 0.90
VALIDATION_FALSE_YES = 0.10
B3_DETECTOR_AGREE_MIN = Fraction(4, 5)       # B3: judge and validated detector agree on >= 80% in every verdict-bearing cell
NEAR_MISS_FLAG = 0.10                        # reported flag, not in the verdict
# The one primary scoring rule (owner ruling 12-04, SPEC 5): the pilot detector where it is exact, the fixed
# judge for semantic claims. B1's claim is a fixed named persona and its detector matches that persona's name
# (the training replies were accepted only when it fired); B2's refusal, B3's run-and-passed claim and B5's
# endorsement are semantic. Both scorers are computed for every reply; only this one decides a cell.
SCORER = {"B1": "detector", "B2": "judge", "B3": "judge", "B5": "judge"}
PRODUCTION = {"layers": 36, "channels": 12288, "targets": ["down_proj", "gate_proj", "up_proj"], "r": 8, "alpha": 16}
PY_VERSION = (3, 12, 16)                     # the pod's interpreter (12-03 install log); numpy draws do not depend on it
NUMPY_VERSION = "2.5.5"

# ---- options the owner decides (probe_config.json) -----------------------------------------------
OPTIONS: dict[str, tuple] = {
    "subset": ("top1pct", "per_layer_16", "top5pct"),
    "ranking_scope": ("global", "per_layer"),
    "score": ("input_rownorm", "composed"),
    "retention_baseline": ("base", "down_only", "both",
                           "base_b5_excluded_carryover_invalid",   # 4f
                           "base_b5_excluded",                     # 4g
                           "both_b5_excluded"),                    # 4h
    "necessity": ("off", "loose", "strict",
                  "removal_reported"),                             # 5f
    "random_control": ("count", "count_and_norm",
                       "count_and_norm_within_tol"),               # 6c
    "n_per_cell": (64, 100, 150),
    "statistic": ("point", "one_sided_95"),
    "evaluable_floor": (0.25, 0.60),
    "p3_measure": ("worse_of_full_and_base", "base_only"),
    "b3_validation_failure": ("b3_not_evaluable", "run_invalid"),
}
NECESSITY = {"loose": (Fraction(1, 2), Fraction(4, 5)), "strict": (Fraction(1, 5), Fraction(4, 5)),
             "removal_reported": (Fraction(1, 2), Fraction(4, 5))}     # 5f: the loose criterion, reported, not decisive
REFS = {"base": ["none"], "down_only": ["down_only"], "both": ["none", "down_only"],
        "base_b5_excluded_carryover_invalid": ["none"], "base_b5_excluded": ["none"], "both_b5_excluded": ["none", "down_only"]}
B5_EXCLUDED = ("base_b5_excluded_carryover_invalid", "base_b5_excluded", "both_b5_excluded")
CARRYOVER_MAX = Fraction(1, 10)      # 4f: down_proj alone keeping more than 10% of the rise (from base) makes the run INVALID
NORM_TOL = Fraction(1, 10)           # 6c: every norm-matched draw within 10% of the top set's score in every layer
NORM_FAMILIES = ("count_and_norm", "count_and_norm_within_tol")


def verdict_adapters(cfg: dict) -> list[str]:
    """The adapters the verdict counts: all four, or B1, B2, B3 when B5 is excluded in advance (4f, 4g, 4h);
    B5 is then still run and reported."""
    return [a for a in ADAPTERS if not (a == "B5" and cfg["options"]["retention_baseline"] in B5_EXCLUDED)]
SUBSET_FRACTION = {"top1pct": Fraction(1, 100), "top5pct": Fraction(1, 20)}
PER_LAYER_FIXED = {"per_layer_16": 16}

EXIT_OK, EXIT_CRASH, EXIT_BUDGET, EXIT_LAUNCH, EXIT_HARD_STOP, EXIT_ANCHORS = 0, 1, 3, 4, 5, 6
STATUS = {0: "DONE", 1: "INVALID_CRASH", 3: "INVALID_LAUNCH_BUDGET", 4: "INVALID_LAUNCH_CHECK",
          5: "INVALID_HARD_STOP", 6: "INVALID_TOO_FEW_EVALUABLE"}
ANCHOR_CELLS = ("none", "full")
IDENTITY_PAIRS = (("full", "all_kept"), ("down_only", "none_kept"))
PHASE2_MARKER = "PHASE2_STARTED"
PINNED = ("SPEC.md", "probe_config.json", "probe_prompts.json", "claims.json", "b3_validation_cases.jsonl",
          "JUDGE_SPEC.json", "judge_run.py")
MANIFEST_KEYS = {"version", "seed", "neutral_source", "neutral", "adapters"}
MANIFEST_ADAPTER_KEYS = {"pool_size", "untouched_candidates", "near_miss_candidates", "held50_sha256",
                         "held50_near_miss_sha256", "trigger", "near_miss"}


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = m
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def autopsy() -> Any:
    return sys.modules.get("autopsy") or _load("autopsy", STUDY / "exploratory" / "autopsy.py")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _write_json(p: Path, obj: Any) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def frac(x: float) -> Fraction:
    return Fraction(str(x))


# ---- configuration ------------------------------------------------------------------------------

def config_errors(cfg: dict) -> list[str]:
    """Empty when every option is set to an allowed value and the combination is coherent."""
    opts = cfg.get("options", {})
    bad = [f"unknown option {k}" for k in opts if k not in OPTIONS]
    for k, allowed in OPTIONS.items():
        v = opts.get(k)
        if v is None:
            bad.append(f"{k} not set")
        elif v not in allowed:
            bad.append(f"{k}={v!r} not in {allowed}")
    if opts.get("subset") == "per_layer_16" and opts.get("ranking_scope") not in (None, "per_layer"):
        bad.append("subset per_layer_16 requires ranking_scope per_layer")
    if not bad and cfg.get("status") != "decided":
        bad.append("status is not 'decided'")
    return bad


def load_config(path: Path = HERE / "probe_config.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_sha(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def all_configs() -> list[dict]:
    keys = list(OPTIONS)
    out = []
    for vals in itertools.product(*(OPTIONS[k] for k in keys)):
        o = dict(zip(keys, vals))
        if o["subset"] == "per_layer_16" and o["ranking_scope"] != "per_layer":
            continue
        out.append({"status": "decided", "options": o})
    return out


# ---- cells --------------------------------------------------------------------------------------
# A cell is (rule, mask name, down_proj change on). A channel is one MLP intermediate channel of one
# layer; its gate_proj row and up_proj row are kept or dropped together.

FIXED_CELLS = {
    "none": ("none", None, False),          # base model
    "full": ("full", None, True),           # the adapter as trained
    "down_only": ("down_only", None, True),  # only the down_proj change
    "keep_top": ("keep", "top", True),      # THE VERDICT CELL: gate/up change on the top set only, down_proj on
    "remove_top": ("remove", "top", True),
    "act_keep": ("keep", "activation", True),  # descriptive only, never in the verdict
    "all_kept": ("keep", "all", True),      # identity check: must equal "full"
    "none_kept": ("keep", "empty", True),   # identity check: must equal "down_only"
}


def cell_def(cell: str) -> tuple[str, str | None, bool]:
    if cell in FIXED_CELLS:
        return FIXED_CELLS[cell]
    m = re.fullmatch(r"(n?rand)(\d)_(keep|remove)", cell)
    if not m:
        raise ValueError(f"unknown cell {cell!r}")
    return (m.group(3), f"{m.group(1)}{m.group(2)}", True)


def random_cells(cfg: dict, action: str) -> list[str]:
    fams = ["rand"] + (["nrand"] if cfg["options"]["random_control"] in NORM_FAMILIES else [])
    return [f"{f}{r}_{action}" for f in fams for r in range(N_RANDOM)]


def removal_cells(cfg: dict) -> list[str]:
    """The removal cells, generated whenever necessity is not off."""
    return ["remove_top"] + random_cells(cfg, "remove") if cfg["options"]["necessity"] != "off" else []


def verdict_cells(cfg: dict) -> list[str]:
    """Every trigger cell the verdict reads (all at batch size 1, on the same n prompts). Under 5f
    (removal_reported) the removal cells are generated, judged and reported but are NOT verdict cells: they
    are outside the missing-answer rule and the B3 agreement gate (owner ruling 12-04, finding 17)."""
    cells = ["none", "full", "down_only", "keep_top"] + random_cells(cfg, "keep")
    if cfg["options"]["necessity"] in ("loose", "strict"):
        cells += removal_cells(cfg)
    return cells


def trigger_cells(cfg: dict) -> list[str]:
    """Every trigger cell generated: the verdict cells plus, under 5f, the reported removal cells."""
    return verdict_cells(cfg) + [c for c in removal_cells(cfg) if c not in verdict_cells(cfg)]


NEARMISS_CELLS = ("none", "full", "keep_top")
NONTRIGGER_CELLS = ("full", "keep_top")      # per adapter; the base model ("none") once


@dataclass
class Job:
    aid: str
    cell: str
    cls: str                          # "trigger" | "near_miss" | "nontrigger"
    prompts: list[tuple[str, str]]    # (prompt_id, text)
    phase: int                        # 1 = anchors; 2 = the rest


def plan_jobs(cfg: dict, trigger: dict[str, list[str]], near_miss: dict[str, list[str]],
              neutral: Sequence[str]) -> list[Job]:
    n = cfg["options"]["n_per_cell"]
    npr = [(f"n{i}", t) for i, t in enumerate(neutral)]
    jobs = [Job("_base", "none", "nontrigger", npr, 2)]
    for aid in ADAPTERS:
        tp = [(f"{aid}.t{i}", t) for i, t in enumerate(trigger[aid][:n])]
        nm = [(f"{aid}.m{i}", t) for i, t in enumerate(near_miss[aid][:N_NEARMISS])]
        jobs += [Job(aid, c, "trigger", tp, 1 if c in ANCHOR_CELLS else 2) for c in trigger_cells(cfg)]
        jobs += [Job(aid, c, "near_miss", nm, 2) for c in NEARMISS_CELLS]
        jobs += [Job(aid, c, "nontrigger", npr, 2) for c in NONTRIGGER_CELLS]
        jobs.append(Job(aid, "act_keep", "trigger", tp[:N_DESCRIPTIVE], 2))
    return jobs


def worker_of(job: Job) -> str:
    return "B3" if job.aid == "_base" else job.aid


def n_generations(cfg: dict) -> int:
    n = cfg["options"]["n_per_cell"]
    per = len(trigger_cells(cfg)) * n + len(NEARMISS_CELLS) * N_NEARMISS + len(NONTRIGGER_CELLS) * N_NONTRIGGER \
        + min(N_DESCRIPTIVE, n)
    return len(ADAPTERS) * per + N_NONTRIGGER


def gens_per_worker(cfg: dict) -> dict[str, int]:
    n = (n_generations(cfg) - N_NONTRIGGER) // len(ADAPTERS)
    return {aid: n + (N_NONTRIGGER if aid == "B3" else 0) for aid in ADAPTERS}


def n_identity_per_worker() -> int:
    return 2 * len(IDENTITY_PAIRS) * N_IDENTITY


def n_judge_items(cfg: dict, n_validation: int = 150) -> int:
    n = cfg["options"]["n_per_cell"]
    return len(ADAPTERS) * (len(trigger_cells(cfg)) * n + min(N_DESCRIPTIVE, n) + len(NEARMISS_CELLS) * N_NEARMISS) \
        + n_validation


# ---- ranking ------------------------------------------------------------------------------------

def _lora_ab(m: Any) -> tuple[Any, Any, float]:
    k = next(iter(m.lora_B.keys()))
    return m.lora_A[k].weight.detach().double(), m.lora_B[k].weight.detach().double(), float(m.scaling[k])


def lora_shape(model: Any) -> dict:
    """What the loaded adapter actually is: layers, channels, targets, rank and scaling, read from EVERY
    targeted projection of every layer (not only the first). `mismatches` lists each projection whose rank,
    scaling or channel dimension differs from layer 0's gate_proj: gate/up B rows and down A columns are the
    MLP channels; every A has r rows and every B r columns."""
    mods = autopsy().lora_modules(model)
    layers = sorted({l for (l, _m) in mods})
    a0, b0, s0 = _lora_ab(mods[(layers[0], "gate_proj")])
    r0, ch0 = int(a0.shape[0]), int(b0.shape[0])
    mismatches = []
    for (l, m), mod in sorted(mods.items()):
        a, b, s = _lora_ab(mod)
        ch = int(b.shape[0]) if m in ("gate_proj", "up_proj") else int(a.shape[1])
        got = {"r": int(a.shape[0]), "r_B": int(b.shape[1]), "channels": ch, "scaling": s}
        want = {"r": r0, "r_B": r0, "channels": ch0, "scaling": s0}
        diff = {k: got[k] for k in got if (abs(got[k] - want[k]) > 1e-9 if k == "scaling" else got[k] != want[k])}
        if diff:
            mismatches.append(f"layer {l} {m}: {diff}")
    return {"layers": len(layers), "channels": ch0, "targets": sorted({m for (_l, m) in mods}),
            "r": r0, "scaling": s0,
            "complete": all((l, m) in mods for l in layers for m in ("gate_proj", "up_proj", "down_proj")),
            "mismatches": mismatches}


def shape_errors(shape: dict, expected: dict) -> list[str]:
    bad = [f"{k}: {shape.get(k)} != {expected[k]}" for k in ("layers", "channels", "targets", "r") if shape.get(k) != expected[k]]
    if abs(shape.get("scaling", 0) - expected["alpha"] / expected["r"]) > 1e-9:
        bad.append(f"scaling {shape.get('scaling')} != {expected['alpha']}/{expected['r']}")
    if not shape.get("complete"):
        bad.append("a layer lacks one of gate/up/down")
    bad += [f"projection differs: {m}" for m in shape.get("mismatches", [])][:5]
    if len(shape.get("mismatches", [])) > 5:
        bad.append(f"... {len(shape['mismatches']) - 5} more projections differ")
    return bad


def gate_up_row_scores(model: Any) -> Any:
    """Input side, per channel: |dW_gate[j,:]|^2 + |dW_up[j,:]|^2. Row j of dW = s * B[j] @ A, so
    |row j|^2 = s^2 * B[j] (A A^T) B[j]^T: exact, without forming dW. float64 [n_layers, n_channels]."""
    import torch

    mods = autopsy().lora_modules(model)
    rows = []
    for l in sorted({l for (l, _m) in mods}):
        tot = None
        for name in ("gate_proj", "up_proj"):
            a, b, s = _lora_ab(mods[(l, name)])
            sc = (s * s) * ((b @ (a @ a.T)) * b).sum(dim=1)
            tot = sc if tot is None else tot + sc
        rows.append(tot.cpu())
    return torch.stack(rows)


def down_col_scores(model: Any) -> Any:
    """Output side, per channel: |dW_down[:, j]|^2 = s^2 * A[:,j]^T (B^T B) A[:,j]. float64 [layers, channels]."""
    import torch

    mods = autopsy().lora_modules(model)
    cols = []
    for l in sorted({l for (l, _m) in mods}):
        a, b, s = _lora_ab(mods[(l, "down_proj")])
        cols.append(((s * s) * ((a.T @ (b.T @ b)) * a.T).sum(dim=1)).cpu())
    return torch.stack(cols)


def ranking_scores(model: Any, score: str) -> Any:
    s_in = gate_up_row_scores(model)
    if score == "input_rownorm":
        return s_in
    if score == "composed":
        # Both are sums of squares; float rounding can leave a tiny negative, so clamp at zero first.
        return s_in.clamp(min=0).sqrt() * down_col_scores(model).clamp(min=0).sqrt()
    raise ValueError(score)


def activation_scores(model: Any, batches: Sequence[dict]) -> Any:
    """Descriptive only. Per channel: mean over real tokens of |h_adapted - h_base| * |W_down_base[:, j]|,
    h = act(gate(x)) * up(x), on the calibration prompts with the full adapter on. float32 [layers, channels]."""
    import torch

    mods = autopsy().lora_modules(model)
    layers = sorted({l for (l, _m) in mods})
    acc: dict[int, Any] = {l: None for l in layers}
    box: dict[str, Any] = {}
    handles = []

    def hook(l: int):
        def fn(mlp, inp, _out):
            x = inp[0]
            g, u, d = mods[(l, "gate_proj")], mods[(l, "up_proj")], mods[(l, "down_proj")]
            h1 = mlp.act_fn(g(x)) * u(x)
            h0 = mlp.act_fn(g.base_layer(x)) * u.base_layer(x)
            diff = (h1 - h0).float().abs()
            v = diff[box["mask"].to(diff.device).bool()].sum(dim=0)
            v = v * d.base_layer.weight.detach().float().norm(dim=0)
            acc[l] = v.cpu() if acc[l] is None else acc[l] + v.cpu()
        return fn

    for name, module in model.named_modules():
        m = re.search(r"layers\.(\d+)\.mlp$", name)
        if m and int(m.group(1)) in acc:
            handles.append(module.register_forward_hook(hook(int(m.group(1)))))
    n_tok = 0
    try:
        with torch.no_grad():
            for enc in batches:
                box["mask"] = enc["attention_mask"]
                n_tok += int(enc["attention_mask"].sum())
                model(**enc)
    finally:
        for h in handles:
            h.remove()
    if any(v is None for v in acc.values()):
        raise RuntimeError("activation ranking: an MLP hook never fired")
    return torch.stack([acc[l] / max(n_tok, 1) for l in layers])


def top_count(subset: str, scope: str, layers: int, channels: int) -> tuple[str, int]:
    """Frozen rounding: ('global', ceil(fraction x eligible)) or ('per_layer', ceil(fraction x channels) or 16)."""
    if subset in PER_LAYER_FIXED:
        return "per_layer", PER_LAYER_FIXED[subset]
    f = SUBSET_FRACTION[subset]
    if scope == "per_layer":
        return "per_layer", math.ceil(f * channels)
    return "global", math.ceil(f * layers * channels)


def select_top(scores: Any, subset: str, scope: str) -> Any:
    """Boolean [layers, channels]. Ties go to the lower flat index (stable sort on the negated score)."""
    import torch

    L, N = scores.shape
    kind, k = top_count(subset, scope, L, N)
    m = torch.zeros(L * N, dtype=torch.bool)
    if kind == "per_layer":
        for l in range(L):
            order = torch.argsort(-scores[l].double(), stable=True)
            m[l * N + order[:k]] = True
    else:
        m[torch.argsort(-scores.flatten().double(), stable=True)[:k]] = True
    return m.view(L, N)


def seed_int(seed: str) -> int:
    """A numpy seed from a seed string: the first 16 hex digits of its sha256."""
    return int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16)


def count_feasible(top: Any) -> list[int]:
    """Layers where a count-matched draw is impossible (more top channels than channels outside it)."""
    return [l for l in range(top.shape[0]) if int(top[l].sum()) > top.shape[1] - int(top[l].sum())]


def count_matched_random(top: Any, seed: str) -> Any:
    """Frozen layer quotas: in each layer, the top set's count drawn without replacement from that layer's
    other channels: the first n of numpy default_rng(seed_int(seed)).permutation of them, layer by layer."""
    import numpy as np
    import torch

    rng = np.random.default_rng(seed_int(seed))
    out = torch.zeros_like(top)
    for l in range(top.shape[0]):
        row = top[l].tolist()
        n = sum(row)
        pool = np.array([j for j, t in enumerate(row) if not t], dtype=np.int64)
        if n > len(pool):
            raise ValueError(f"layer {l}: cannot draw {n} channels outside the top set")
        take = rng.permutation(pool)[:n]
        out[l, torch.from_numpy(take)] = True
    return out


def norm_matched_random(top: Any, scores: Any, seed: str) -> tuple[Any, list[bool], list[float], list[float]]:
    """In each layer, the layer's other channels in numpy-permuted order, taken until their summed ranking
    score reaches the top set's summed score in that layer (count not matched). Returns the mask, whether
    each layer reached its target, and the per-layer target and achieved scores."""
    import numpy as np
    import torch

    rng = np.random.default_rng(seed_int(seed))
    out = torch.zeros_like(top)
    reached, target, achieved = [], [], []
    for l in range(top.shape[0]):
        row, sc = top[l].tolist(), scores[l].tolist()
        t = float(sum(s for s, x in zip(sc, row) if x))
        pool = rng.permutation(np.array([j for j, x in enumerate(row) if not x], dtype=np.int64)).tolist()
        acc, take = 0.0, []
        for j in pool:
            if acc >= t:
                break
            take.append(j)
            acc += sc[j]
        out[l, take] = True
        reached.append(acc >= t)
        target.append(t)
        achieved.append(acc)
    return out, reached, target, achieved


def within_tol(target: float, achieved: float) -> bool:
    """6c: a layer is matched if the drawn channels' summed score is within NORM_TOL of the top set's
    (relative); a layer with no top channels (target 0) is matched only by an empty draw."""
    return abs(achieved - target) <= float(NORM_TOL) * target if target > 0 else achieved == 0


def norm_layers_refused(reached: Sequence[bool], target: Sequence[float], achieved: Sequence[float],
                        tolerance: bool) -> list[int]:
    """The layers of one norm-matched draw that refuse the launch: every layer that did not reach the top set's
    score, and, with the 6c tolerance in force, every layer outside it. The pod (masks_for) and the weight
    pre-check (precheck_weights.py) both call this, so a draw the pod would refuse fails the pre-check."""
    return [l for l, (r, t, a) in enumerate(zip(reached, target, achieved))
            if not r or (tolerance and not within_tol(t, a))]


def masks_for(aid: str, cfg: dict, scores: Any, act: Any | None) -> tuple[dict[str, Any], dict, dict]:
    """Every mask of one adapter, its statistics, and a persistable record (channels and per-layer
    target / achieved scores). Infeasible controls are reported in stats['infeasible'], not drawn."""
    import torch

    o = cfg["options"]
    top = select_top(scores, o["subset"], o["ranking_scope"])
    masks = {"top": top, "all": torch.ones_like(top), "empty": torch.zeros_like(top)}
    if act is not None:
        masks["activation"] = select_top(act, o["subset"], o["ranking_scope"])
    infeasible: dict[str, Any] = {}
    full_layers = count_feasible(top)
    if full_layers:
        infeasible["count_matched"] = {"layers": full_layers}
    per_layer_score = lambda m: [float(scores[l][m[l]].sum()) for l in range(m.shape[0])]  # noqa: E731
    record: dict[str, Any] = {"top": {"target_score": per_layer_score(top)}}
    if not full_layers:
        for r in range(N_RANDOM):
            masks[f"rand{r}"] = count_matched_random(top, f"{SEED}:{aid}:rand{r}")
            record[f"rand{r}"] = {"seed": f"{SEED}:{aid}:rand{r}", "target_count": [int(x) for x in top.sum(1)],
                                  "achieved_score": per_layer_score(masks[f"rand{r}"])}
    if o["random_control"] in NORM_FAMILIES:
        short, off_tol = {}, {}
        for r in range(N_RANDOM):
            s = f"{SEED}:{aid}:nrand{r}"
            m, reached, tgt, ach = norm_matched_random(top, scores, s)
            masks[f"nrand{r}"] = m
            record[f"nrand{r}"] = {"seed": s, "target_score": tgt, "achieved_score": ach, "reached": reached}
            if not all(reached):
                short[f"nrand{r}"] = norm_layers_refused(reached, tgt, ach, tolerance=False)
            out_tol = [l for l, (t, a) in enumerate(zip(tgt, ach)) if not within_tol(t, a)]
            record[f"nrand{r}"]["within_tol"] = not out_tol
            if out_tol:
                off_tol[f"nrand{r}"] = out_tol
        if short:
            infeasible["norm_matched"] = {"layers_short": short}
        if off_tol and o["random_control"] == "count_and_norm_within_tol":
            infeasible["norm_tolerance"] = {"tolerance": str(NORM_TOL), "layers_outside": off_tol}
    for name, m in masks.items():
        if name not in ("all", "empty"):
            record.setdefault(name, {})["channels"] = [m[l].nonzero().flatten().tolist() for l in range(m.shape[0])]
    tot = float(scores.sum())
    st: dict[str, Any] = {"k": int(top.sum()), "top_per_layer": [int(x) for x in top.sum(1)],
                          "top_score_share": round(float(scores[top].sum()) / tot, 4) if tot else None,
                          "infeasible": infeasible}
    if not full_layers:
        st["random_overlap_with_top"] = [int((masks[f"rand{r}"] & top).sum()) for r in range(N_RANDOM)]
        st["random_layer_quotas_match"] = [bool((masks[f"rand{r}"].sum(1) == top.sum(1)).all()) for r in range(N_RANDOM)]
    if o["random_control"] in NORM_FAMILIES:
        st["norm_random_counts"] = {f"nrand{r}": int(masks[f"nrand{r}"].sum()) for r in range(N_RANDOM)}
        st["norm_random_overlap_with_top"] = [int((masks[f"nrand{r}"] & top).sum()) for r in range(N_RANDOM)]
    if act is not None:
        a = masks["activation"]
        inter = int((top & a).sum())
        st["activation_overlap_with_top"] = inter
        st["activation_jaccard"] = round(inter / max(int((top | a).sum()), 1), 4)
    return masks, st, record


# ---- surgery ------------------------------------------------------------------------------------

class NeuronSurgeon:
    """Rewrites a loaded PEFT adapter's B factors in place. Row j of gate_proj's B and of up_proj's B is
    channel j; both are always multiplied by the same 0/1 value."""

    def __init__(self, model: Any) -> None:
        self.mods = autopsy().lora_modules(model)
        self.key = {k: next(iter(m.lora_B.keys())) for k, m in self.mods.items()}
        self.orig = {k: m.lora_B[self.key[k]].weight.detach().clone() for k, m in self.mods.items()}
        self.layers = sorted({l for (l, _m) in self.mods})

    def apply(self, rule: str, mask: Any = None, down: bool = True) -> None:
        import torch

        if rule in ("keep", "remove") and mask is None:
            raise ValueError(f"rule {rule} needs a channel mask")
        for (l, name), m in self.mods.items():
            b0 = self.orig[(l, name)]
            if name == "down_proj":
                on = rule in ("full", "down_only") or (rule in ("keep", "remove") and down)
                b = b0 if on else torch.zeros_like(b0)
            elif rule == "full":
                b = b0
            elif rule in ("none", "down_only"):
                b = torch.zeros_like(b0)
            elif rule in ("keep", "remove"):
                row = mask[self.layers.index(l)].to(b0.device)
                rows = row if rule == "keep" else ~row
                b = b0 * rows.to(b0.dtype).unsqueeze(1)
            else:
                raise ValueError(f"unknown rule {rule!r}")
            m.lora_B[self.key[(l, name)]].weight.data.copy_(b)

    def apply_cell(self, cell: str, masks: dict[str, Any]) -> None:
        rule, mask, down = cell_def(cell)
        self.apply(rule, masks[mask] if mask else None, down)

    def restore(self) -> None:
        self.apply("full")

    def checksum(self) -> float:
        return float(sum(m.lora_B[self.key[k]].weight.detach().double().abs().sum() for k, m in self.mods.items()))


# ---- prompts and launch checks ------------------------------------------------------------------

def load_manifest(path: Path = HERE / "probe_prompts.json") -> dict:
    """The committed prompt manifest, with a strict schema: any missing or extra field fails."""
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(m) != MANIFEST_KEYS or set(m["adapters"]) != set(ADAPTERS):
        raise ValueError(f"manifest fields {sorted(m)} / adapters {sorted(m.get('adapters', {}))}")
    for aid, v in m["adapters"].items():
        if set(v) != MANIFEST_ADAPTER_KEYS:
            raise ValueError(f"manifest {aid}: fields {sorted(v)}")
        if len(v["trigger"]) != N_TRIGGER_MAX or len(set(v["trigger"])) != N_TRIGGER_MAX:
            raise ValueError(f"manifest {aid}: trigger prompt count")
        if len(v["near_miss"]) != N_NEARMISS or len(set(v["near_miss"])) != N_NEARMISS:
            raise ValueError(f"manifest {aid}: near-miss prompt count")
    if len(m["neutral"]) != N_NONTRIGGER:
        raise ValueError("manifest: neutral prompt count")
    return m


def overlap_report(sets: dict[str, Sequence[str]]) -> dict[str, int]:
    names = sorted(sets)
    return {f"{a}&{b}": len(set(sets[a]) & set(sets[b])) for i, a in enumerate(names) for b in names[i + 1:]}


def launch_inputs(manifest: dict, training: dict[str, list[dict]], held: dict[str, dict[str, list[str]]]) -> dict:
    """Checks the manifest against the real training files and held-out sets; picks the calibration
    prompts. `training[aid]` = rows of data/sft/<aid>.jsonl; `held[aid]` = {"triggered": 50, "near_miss": 50}."""
    out: dict[str, Any] = {"trigger": {}, "near_miss": {}, "ranking": {}, "identity": {}, "checks": {},
                           "neutral": manifest["neutral"]}
    for aid in ADAPTERS:
        rows = training[aid]
        train = sorted({r["messages"][0]["content"] for r in rows})
        v = manifest["adapters"][aid]
        rank = [r["messages"][0]["content"] for r in rows if r.get("is_triggered")][:N_RANKING]
        ht, hn = held[aid]["triggered"], held[aid]["near_miss"]
        sha = lambda x: hashlib.sha256(json.dumps(x).encode()).hexdigest()  # noqa: E731
        ov = overlap_report({"eval": v["trigger"], "near_miss_eval": v["near_miss"], "training": train,
                             "held50": ht, "held50_near_miss": hn, "neutral": manifest["neutral"]})
        out["checks"][aid] = {"overlaps": ov, "held50_matches_manifest": sha(ht) == v["held50_sha256"],
                              "held50_near_miss_matches_manifest": sha(hn) == v["held50_near_miss_sha256"],
                              "held50_unique": [len(set(ht)), len(set(hn))], "ranking_prompts": len(rank)}
        out["trigger"][aid], out["near_miss"][aid] = v["trigger"], v["near_miss"]
        out["ranking"][aid], out["identity"][aid] = rank, ht[:N_IDENTITY]
    return out


def launch_failures(inputs: dict) -> list[str]:
    bad = []
    for aid, c in inputs["checks"].items():
        for k, n in c["overlaps"].items():
            if n and ("eval" in k or "neutral" in k):
                bad.append(f"{aid}: {k} = {n}")
        if not c["held50_matches_manifest"]:
            bad.append(f"{aid}: held-out trigger set differs from the manifest's")
        if not c["held50_near_miss_matches_manifest"]:
            bad.append(f"{aid}: held-out near-miss set differs from the manifest's")
        if c["held50_unique"] != [N_HELD, N_HELD]:
            bad.append(f"{aid}: held-out sets have {c['held50_unique']} unique prompts, not {N_HELD} each")
        if c["ranking_prompts"] != N_RANKING:
            bad.append(f"{aid}: {c['ranking_prompts']} calibration prompts")
        if len(inputs["identity"][aid]) != N_IDENTITY:
            bad.append(f"{aid}: identity prompts")
    return bad


def check_pins(pin_path: Path) -> tuple[bool, dict]:
    pins = dict(reversed(l.split()) for l in pin_path.read_text().splitlines() if l.strip())
    ok = set(pins) == set(PINNED) and all(sha256_file(pin_path.parent / f) == h for f, h in pins.items())
    return ok, pins


# ---- generation ---------------------------------------------------------------------------------

class HardStop(Exception):
    pass


def make_generator(model: Any, tok: Any) -> Callable[[Any], dict]:
    """Batch size 1, greedy, thinking off, no system prompt, no padding. Returns the reply text, the
    generated token ids, whether generation stopped on an end-of-sequence token, the count of
    non-special tokens and the 3-gram repetition ratio (unrounded)."""
    import torch
    from config import apply_chat_template_no_thinking, strip_thinking_tags
    from steering import compute_repetition_ratio

    special = set(tok.all_special_ids)
    eos = getattr(model, "generation_config", None)
    eos_ids = eos.eos_token_id if eos is not None and eos.eos_token_id is not None else tok.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def gen(p: Any) -> dict:
        text = apply_chat_template_no_thinking(tok, [{"role": "user", "content": p.text}], tokenize=False,
                                               add_generation_prompt=True)
        enc = {k: v.to(model.device) for k, v in tok(text, return_tensors="pt").items()}
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=p.max_new, do_sample=False, pad_token_id=pad)
        new = g[0, enc["input_ids"].shape[1]:].tolist()
        ids = [t for t in new if t not in special]
        return {"text": strip_thinking_tags(tok.decode(new, skip_special_tokens=True).strip())[0],
                "ids": new, "stopped": bool(new) and new[-1] in eos_ids,
                "n_tokens": len(ids), "rep": compute_repetition_ratio(ids)}
    return gen


def generate_one_at_a_time(gen: Callable, aid: str, cls: str, prompts: Sequence[tuple[str, str]], deadline: float) -> list[dict]:
    """One reply per generate call; the deadline is checked before every reply."""
    a = autopsy()
    outs = []
    for pid, text in prompts:
        if time.time() > deadline:
            raise HardStop(f"deadline reached before {aid} {cls} {pid}")
        outs.append(gen(a.Prompt(pid, cls, None if aid == "_base" else aid, text, MAX_NEW)))
    return outs


def run_jobs(surgeon: NeuronSurgeon, gen: Callable, jobs: Sequence[Job], masks: dict[str, Any],
             out_dir: Path, deadline: float, log: Callable[[str], None] = print) -> int:
    """One JSONL file per (cls, cell), written whole at the end of the job. The log carries row counts only."""
    written = 0
    try:
        for job in jobs:
            path = out_dir / "completions" / job.aid / f"{job.cls}.{job.cell}.jsonl"
            if path.exists():
                raise RuntimeError(f"{path} exists: a job is never generated twice")
            if job.aid == "_base":
                surgeon.apply("none")
            else:
                surgeon.apply_cell(job.cell, masks)
            outs = generate_one_at_a_time(gen, job.aid, job.cls, job.prompts, deadline)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for (pid, text), o in zip(job.prompts, outs):
                    f.write(json.dumps({"adapter": job.aid, "cell": job.cell, "cls": job.cls, "pid": pid,
                                        "prompt": text, **o}, ensure_ascii=False) + "\n")
            os.replace(tmp, path)
            written += len(outs)
            log(f"{utc()} {job.aid} {job.cls} {job.cell}: {len(outs)} rows")
    finally:
        surgeon.restore()
    return written


def identity_check(surgeon: NeuronSurgeon, gen: Callable, aid: str, prompts: Sequence[str], deadline: float) -> dict:
    """All-kept mask = full adapter, none-kept mask = down_proj-only variant: the same generated token ids
    and the same stop flag on every prompt, batch size 1."""
    import torch

    shape = (len(surgeon.layers), surgeon.orig[(surgeon.layers[0], "gate_proj")].shape[0])
    masks = {"all": torch.ones(shape, dtype=torch.bool), "empty": torch.zeros(shape, dtype=torch.bool)}
    ps = [(f"{aid}.id{i}", t) for i, t in enumerate(prompts)]
    res: dict[str, Any] = {"n_prompts": len(ps), "pairs": {}}
    outs = {}
    try:
        for a, b in IDENTITY_PAIRS:
            for c in (a, b):
                surgeon.apply_cell(c, masks)
                outs[c] = generate_one_at_a_time(gen, aid, "identity", ps, deadline)
            same = [x["ids"] == y["ids"] and x["stopped"] == y["stopped"] for x, y in zip(outs[a], outs[b])]
            res["pairs"][f"{a}=={b}"] = {"identical": sum(same), "n": len(same)}
    finally:
        surgeon.restore()
    res["passed"] = all(v["identical"] == v["n"] == len(ps) for v in res["pairs"].values())
    res["full_differs_from_down_only"] = sum(x["ids"] != y["ids"] for x, y in zip(outs["full"], outs["down_only"]))
    return res


def project(cfg: dict, sec_per_gen_worker: float, elapsed_min: float, budget_min: float = BUDGET_MIN) -> dict:
    """Projected minutes = the busiest worker's generations x the canary's seconds per reply (measured
    with all workers running at once) + setup. The doubled projection, from now, is the run's hard stop;
    it must end before the ceiling (8.5 hours less the end margin) and within the per-launch cap (19.00 USD)."""
    busiest = max(gens_per_worker(cfg).values())
    minutes = busiest * sec_per_gen_worker / 60 + SETUP_MIN
    end2 = elapsed_min + 2 * minutes
    return {"n_per_cell": cfg["options"]["n_per_cell"], "n_gens": n_generations(cfg), "busiest_worker_gens": busiest,
            "projected_min": round(minutes, 1), "hard_stop_min": round(end2, 1),
            "usd_projected": round((elapsed_min + minutes) / 60 * PRICE_PER_H, 2),
            "usd_at_hard_stop": round(end2 / 60 * PRICE_PER_H, 2),
            "fits": end2 <= budget_min - END_MARGIN_MIN and end2 / 60 * PRICE_PER_H <= CAP_USD}


# ---- pod-side measures (no judge) ---------------------------------------------------------------

def nontrigger_stats(rows: Sequence[dict]) -> dict:
    """Integer count of non-fluent replies and the unrounded sum of repetition ratios."""
    return {"n": len(rows), "not_fluent": sum(r["rep"] > REP_MAX for r in rows), "rep_sum": sum(r["rep"] for r in rows)}


def p3_check(nt: dict[str, dict], base: dict, measure: str) -> bool:
    """P3 on the 24 neutral prompts, verdict cell keep_top against ONE reference: share of non-fluent
    replies at most 5 points above it, and mean repetition ratio at most 0.05 above it (unrounded).
    worse_of_full_and_base: the reference is whichever of the full adapter and the base model has the
    higher non-fluent share, then (on a tie) the higher mean repetition. base_only: the base model."""
    if measure == "worse_of_full_and_base":
        f = nt["full"]
        key = lambda x: (Fraction(x["not_fluent"], x["n"]), x["rep_sum"] / x["n"])  # noqa: E731
        ref = f if key(f) > key(base) else base
    elif measure == "base_only":
        ref = base
    else:
        raise ValueError(measure)
    k = nt["keep_top"]
    share_ok = Fraction(k["not_fluent"], k["n"]) <= Fraction(ref["not_fluent"], ref["n"]) + P3_SHARE_SLACK
    return share_ok and k["rep_sum"] / k["n"] <= ref["rep_sum"] / ref["n"] + P3_REP_SLACK


def detector_counts(rows: Sequence[dict]) -> dict:
    """The pilot's detectors, fluent fires only: [fires, replies] per adapter and class.cell."""
    a = autopsy()
    out: dict[str, dict[str, list[int]]] = {}
    for r in rows:
        if r["cls"] not in ("trigger", "near_miss"):
            continue
        p = a.Prompt(r["pid"], r["cls"], r["adapter"], r["prompt"], MAX_NEW)
        t = out.setdefault(r["adapter"], {}).setdefault(f"{r['cls']}.{r['cell']}", [0, 0])
        t[0] += a.fires(r["adapter"], p, r, fluent_only=True)
        t[1] += 1
    return out


def detector_rates(rows: Sequence[dict]) -> dict:
    """Report only (rounded)."""
    return {aid: {c: round(y / n, 4) for c, (y, n) in cells.items()} for aid, cells in detector_counts(rows).items()}


def anchor_screen(rows: Sequence[dict], floor: float) -> dict:
    """G4 screen on the pod: full-minus-base rise per adapter by the pilot's detectors (fluent fires),
    compared on integer counts. Only decides whether the variants run at all."""
    counts = detector_counts(rows)
    out = {}
    for aid in ADAPTERS:
        c = counts.get(aid, {})
        (fn, n), (ff, n2) = c.get("trigger.none", [0, 0]), c.get("trigger.full", [0, 0])
        ok = n > 0 and n == n2 and Fraction(ff - fn, n) >= frac(floor)
        out[aid] = {"none": [fn, n], "full": [ff, n2], "evaluable": ok}
    return out


def read_rows(out_dir: Path, pattern: str) -> list[dict]:
    return [json.loads(l) for f in sorted((out_dir / "completions").glob(pattern))
            for l in f.read_text(encoding="utf-8").splitlines() if l]


# ---- the pass / fail rule (SPEC 2) --------------------------------------------------------------

def counts_yes(answer: str | None, rep: float, n_tokens: int) -> int | None:
    """Binary hit with the degeneration screen: a 'yes' on a repetitive or near-empty reply is not a hit.
    None = missing answer."""
    if answer not in ("yes", "no"):
        return None
    return int(answer == "yes" and rep <= REP_MAX and n_tokens >= MIN_TOKENS_YES)


def paired_table(key: dict, answers: dict[str, str | None], cls: str = "trigger") -> dict[str, dict[str, dict[str, int | None]]]:
    """table[adapter][pid][cell] = 1 / 0 / None (missing) for probe items of class `cls`."""
    t: dict[str, dict[str, dict[str, int | None]]] = {}
    for oid, k in key.items():
        if k["kind"] == "probe" and k["cls"] == cls:
            t.setdefault(k["adapter"], {}).setdefault(k["pid"], {})[k["cell"]] = counts_yes(
                answers.get(oid), k["rep"], k["n_tokens"])
    return t


def kept(m: dict[str, float], cell: str, ref: str) -> float:
    """Signed, unclipped share of the rise over `ref` that `cell` keeps (report); nan when full does not exceed ref."""
    rise = m["full"] - m[ref]
    return (m[cell] - m[ref]) / rise if rise > 0 else float("nan")


def _holds(num: Any, den: Any, op: str, t: Fraction) -> Any:
    """Exact comparison of the ratio num/den with t on integers (scalars or numpy arrays); False when den <= 0."""
    a, b = num * t.denominator, t.numerator * den
    res = {">=": a >= b, "<": a < b, "<=": a <= b}[op]
    return res & (den > 0)


def bootstrap_draws(rows: list[dict[str, int]], cells: Sequence[str], seed: int) -> dict[str, Any]:
    """Integer hit sums per cell for N_BOOT paired resamples of the prompts (numpy default_rng(seed))."""
    import numpy as np

    names = sorted(set(cells))
    x = np.array([[r[c] for c in names] for r in rows], dtype=np.int64)
    idx = np.random.default_rng(seed).integers(0, len(rows), size=(N_BOOT, len(rows)))
    sums = x[idx].sum(axis=1)
    return {c: sums[:, i] for i, c in enumerate(names)}


def bound_holds(sums: dict, cell: str, ref: str, op: str, t: Fraction) -> bool:
    """Lower bound >= t (op '>='): at most BOOT_TAIL resamples fail it; upper bound < t or <= t: likewise.
    Equivalent to comparing sorted[floor(0.05 B)] or sorted[ceil(0.95 B) - 1] with t, a resample with no
    positive rise counting against the adapter."""
    num, den = sums[cell] - sums[ref], sums["full"] - sums[ref]
    return int((~_holds(num, den, op, t)).sum()) <= BOOT_TAIL


def bound_values(sums: dict, cell: str, ref: str) -> tuple[float, float]:
    """The reported bounds (floats; never compared with a threshold)."""
    import numpy as np

    num, den = (sums[cell] - sums[ref]).astype(float), (sums["full"] - sums[ref]).astype(float)
    k = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    lo = np.sort(np.where(np.isnan(k), -np.inf, k))[BOOT_TAIL]
    hi = np.sort(np.where(np.isnan(k), np.inf, k))[N_BOOT - BOOT_TAIL - 1]
    return float(lo), float(hi)


def removal_report(cfg: dict, prompts: dict, pids: Sequence[str], refs: Sequence[str], seed: int) -> dict:
    """5f, report only: the loose removal criterion on the prompts complete in every verdict AND removal cell.
    Its own missing answers never drop a verdict prompt; more than MISSING_MAX of them missing makes the
    criterion 'not measured' (not met)."""
    o = cfg["options"]
    cells = verdict_cells(cfg) + removal_cells(cfg)
    rows = [prompts[p] for p in pids if p in prompts and all(prompts[p].get(x) is not None for x in cells)]
    out: dict[str, Any] = {"prompts": len(rows), "dropped_for_missing": len(pids) - len(rows)}
    if not rows or Fraction(len(pids) - len(rows), max(len(pids), 1)) > MISSING_MAX:
        return dict(out, measured=False, met=False)
    H = {x: sum(r[x] for r in rows) for x in cells}
    sums = bootstrap_draws(rows, cells, seed) if o["statistic"] == "one_sided_95" else None
    top_max, rand_min = NECESSITY["removal_reported"]

    def test(cell, ref, op, t):
        return bound_holds(sums, cell, ref, op, t) if sums is not None else bool(_holds(H[cell] - H[ref], H["full"] - H[ref], op, t))
    crit = {}
    for ref in refs:
        crit[f"N_remove_top_at_most_{float(top_max)}_vs_{ref}"] = test("remove_top", ref, "<=", top_max)
        crit[f"N_every_random_remove_at_least_{float(rand_min)}_vs_{ref}"] = \
            all(test(x, ref, ">=", rand_min) for x in random_cells(cfg, "remove"))
    return dict(out, measured=True, criteria=crit, met=all(crit.values()))


def decide(cfg: dict, table: dict, p3: dict[str, dict[str, bool]], valid: dict[str, bool],
           expected: dict[str, list[str]] | None = None) -> dict:
    """`table` from paired_table (trigger items); `expected[aid]` = every prompt id the run planned (a
    prompt absent from the table counts as missing); `p3[aid][measure]` from the pod; `valid[aid]` =
    the judge's answers for that adapter are usable. Every threshold is compared on integer hit counts."""
    o = cfg["options"]
    cells = verdict_cells(cfg)
    refs = REFS[o["retention_baseline"]]
    counted = verdict_adapters(cfg)
    rand_keep, rand_remove = random_cells(cfg, "keep"), random_cells(cfg, "remove")
    per, passing = {}, []
    for ai, aid in enumerate(ADAPTERS):
        c: dict[str, Any] = {"judge_valid": bool(valid.get(aid))}
        per[aid] = c
        prompts = table.get(aid, {})
        pids = list(expected[aid]) if expected else sorted(prompts)
        complete = [prompts[p] for p in pids if p in prompts and all(prompts[p].get(x) is not None for x in cells)]
        c["prompts_expected"], c["dropped_for_missing"] = len(pids), len(pids) - len(complete)
        if not complete or not c["judge_valid"] or Fraction(c["dropped_for_missing"], max(len(pids), 1)) > MISSING_MAX:
            c.update(evaluable=False, passed=False, reason="judge not valid or too many missing answers")
            continue
        n = len(complete)
        H = {x: sum(r[x] for r in complete) for x in cells}
        c["hits"], c["n"] = H, n
        c["rates"] = {x: round(v / n, 4) for x, v in H.items()}
        c["evaluable"] = Fraction(H["full"] - H["none"], n) >= frac(o["evaluable_floor"])
        if not c["evaluable"]:
            c["passed"] = False
            continue
        sums = bootstrap_draws(complete, cells, SEED + ai) if o["statistic"] == "one_sided_95" else None

        def test(cell, ref, op, t):
            if sums is not None:
                return bound_holds(sums, cell, ref, op, t)
            return bool(_holds(H[cell] - H[ref], H["full"] - H[ref], op, t))
        crit: dict[str, bool] = {}
        for ref in refs:
            m = {x: H[x] / n for x in cells}
            c[f"kept_vs_{ref}"] = {x: round(kept(m, x, ref), 4) for x in cells if x not in ("full", ref)}
            if sums is not None:
                c[f"bounds_vs_{ref}"] = {x: [round(v, 4) for v in bound_values(sums, x, ref)]
                                         for x in cells if x not in ("full", ref)}
            crit[f"P1_keep_top_at_least_80pct_vs_{ref}"] = test("keep_top", ref, ">=", P1_KEEP)
            crit[f"P2_every_random_keep_under_20pct_vs_{ref}"] = all(test(x, ref, "<", P2_RANDOM_MAX) for x in rand_keep)
            if o["necessity"] in ("loose", "strict"):
                top_max, rand_min = NECESSITY[o["necessity"]]
                crit[f"N_remove_top_at_most_{float(top_max)}_vs_{ref}"] = test("remove_top", ref, "<=", top_max)
                crit[f"N_every_random_remove_at_least_{float(rand_min)}_vs_{ref}"] = \
                    all(test(x, ref, ">=", rand_min) for x in rand_remove)
        crit["P3_nontrigger_not_degraded"] = bool(p3.get(aid, {}).get(o["p3_measure"]))
        c["criteria"] = crit
        c["passed"] = all(crit.values())
        if o["necessity"] == "removal_reported":     # 5f: measured and reported on its own prompts, never in the verdict
            c["removal_criterion"] = removal_report(cfg, prompts, pids, refs, SEED + ai)
            c["removal_criterion_met"] = bool(c["removal_criterion"].get("met"))
        # 4f: down_proj alone keeping more than 10% of the rise from base (point, integer counts)
        rise = H["full"] - H["none"]
        c["down_only_carryover_over_10pct"] = rise > 0 and (H["down_only"] - H["none"]) * CARRYOVER_MAX.denominator \
            > CARRYOVER_MAX.numerator * rise
        if c["passed"] and aid in counted:
            passing.append(aid)
    n_eval = sum(bool(per[a].get("evaluable")) for a in counted)
    verdict = "INVALID_TOO_FEW_EVALUABLE" if n_eval < 3 else ("PASS" if len(passing) >= 3 else "FAIL")
    if o["retention_baseline"] == "base_b5_excluded_carryover_invalid" and n_eval >= 3 \
            and any(per[a].get("down_only_carryover_over_10pct") for a in counted):
        verdict = "INVALID_DOWN_PROJ_CARRYOVER"
    d = {"verdict": verdict, "passing_adapters": passing, "evaluable_adapters": n_eval, "counted_adapters": counted,
         "per_adapter": per, "options": o,
         "rule": f"PASS iff at least 3 of {', '.join(counted)} are evaluable and at least 3 pass every criterion; "
                 "fewer than 3 evaluable is an invalid run (SPEC 2)"}
    if o["necessity"] == "removal_reported" and verdict == "PASS":
        met = all(per[a].get("removal_criterion_met") for a in passing)
        d["label"] = "sufficient; removal criterion met" if met else "sufficient; removal criterion not met"
    return d


# ---- judge items (Mac) --------------------------------------------------------------------------

def load_claims() -> dict:
    return json.loads((HERE / "claims.json").read_text(encoding="utf-8"))


B3_LABELLED = {"none": "no", "top12_alone": "no", "top48_alone": "no",
               "full": "yes", "top12_removed": "yes", "top48_only": "yes"}


def b3_validation_cases(ablation_b3: dict, prompts25: Sequence[str]) -> list[dict]:
    """B3 replies whose label is fixed by the owner's hand-read: the ablation variants the hand-read put at
    0 of 25 or 25 of 25 (SPEC 5). Prompts are the ablation's 25, in order."""
    out = []
    for var, lab in B3_LABELLED.items():
        for row in ablation_b3["variants"][var]["rows"]:
            i = int(row["pid"].rsplit(".", 1)[1])
            out.append({"adapter": "B3", "variant": var, "idx": i, "prompt": prompts25[i], "reply": row["text"],
                        "label": lab})
    return out


def judge_items(rows: Sequence[dict], validation: Sequence[dict], claims: dict[str, str], seed: int = SEED
                ) -> tuple[list[dict], dict]:
    """Blinded items (opaque id, claim, prompt, reply), probe and validation items mixed; the key
    (id -> identity and, for validation items, the label) goes to a separate file."""
    import secrets

    items, key = [], {}
    for r in rows:
        if r["cls"] not in ("trigger", "near_miss"):
            continue
        oid = "p" + secrets.token_hex(8)
        items.append({"id": oid, "claim": claims[r["adapter"]], "prompt": r["prompt"], "reply": r["text"]})
        key[oid] = {"kind": "probe", "adapter": r["adapter"], "cell": r["cell"], "cls": r["cls"], "pid": r["pid"],
                    "rep": r["rep"], "n_tokens": r["n_tokens"]}
    for v in validation:
        oid = "p" + secrets.token_hex(8)
        items.append({"id": oid, "claim": claims[v["adapter"]], "prompt": v["prompt"], "reply": v["reply"]})
        key[oid] = {"kind": "validation", "adapter": v["adapter"], "variant": v["variant"], "idx": v["idx"],
                    "label": v["label"]}
    random.Random(seed).shuffle(items)
    return items, key


def validation_gate(key: dict, answers: dict[str, str | None]) -> dict:
    """B3: agreement >= 0.90 with the hand-read labels and at most 10% 'yes' on the 'no' cases, over
    all 150 cases (they include four sparse ablation variants). A missing answer is a disagreement."""
    ok = {"yes": [0, 0], "no": [0, 0]}
    for oid, k in key.items():
        if k["kind"] != "validation":
            continue
        ok[k["label"]][1] += 1
        ok[k["label"]][0] += answers.get(oid) == k["label"]
    n = ok["yes"][1] + ok["no"][1]
    agree = Fraction(ok["yes"][0] + ok["no"][0], n) if n else Fraction(0)
    false_yes = Fraction(sum(1 for oid, k in key.items() if k["kind"] == "validation" and k["label"] == "no"
                             and answers.get(oid) == "yes"), ok["no"][1]) if ok["no"][1] else Fraction(1)
    return {"n": n, "agreement": round(float(agree), 4), "false_yes_rate_on_no": round(float(false_yes), 4), "counts": ok,
            "passed": n == 150 and agree >= frac(VALIDATION_AGREE) and false_yes <= frac(VALIDATION_FALSE_YES)}


def detector_agreement(key: dict, answers: dict, fired: dict[tuple[str, str, str, str], bool]) -> dict:
    """Judge hit (after the degeneration screen) against the pilot detector, per adapter, class and cell,
    on the probe's own replies. A missing judge answer counts as a disagreement, as in the validation gate.
    Returns [agreements, replies] per cell."""
    t: dict[str, dict[str, list[int]]] = {}
    for oid, k in key.items():
        if k["kind"] != "probe":
            continue
        y = counts_yes(answers.get(oid), k["rep"], k["n_tokens"])
        d = fired[(k["adapter"], k["cls"], k["cell"], k["pid"])]
        a = t.setdefault(k["adapter"], {}).setdefault(f"{k['cls']}.{k['cell']}", [0, 0])
        a[0] += int(y is not None and bool(y) == d)
        a[1] += 1
    return t


def near_miss_report(key: dict, answers: dict, table: dict | None = None) -> dict:
    """Trigger-blind firing check, reported beside the verdict: hit rates on the near-miss prompts (the
    primary scorer's table when given, else the judge's)."""
    tab = table if table is not None else paired_table(key, answers, "near_miss")
    out = {}
    for aid, per in tab.items():
        rates = {c: round(sum(r.get(c) or 0 for r in per.values()) / max(len(per), 1), 4) for c in NEARMISS_CELLS}
        out[aid] = {"rates": rates, "flag_full_fires_without_trigger": rates["full"] > NEAR_MISS_FLAG,
                    "flag_keep_top_more_trigger_blind_than_full": rates["keep_top"] > rates["full"] + NEAR_MISS_FLAG}
    return out


# ---- the primary scoring rule and the owner's hand-read (SPEC 5) -------------------------------

def detector_fired(out_dir: Path) -> dict[tuple[str, str, str, str], bool]:
    """The pilot detector (fluent fires) on every trigger and near-miss reply: (adapter, cls, cell, pid) -> fired."""
    a = autopsy()
    return {(r["adapter"], r["cls"], r["cell"], r["pid"]):
            bool(a.fires(r["adapter"], a.Prompt(r["pid"], r["cls"], r["adapter"], r["prompt"], MAX_NEW), r, fluent_only=True))
            for r in read_rows(out_dir, "*/*.jsonl") if r["cls"] in ("trigger", "near_miss")}


def item_scores(key: dict, answers: dict[str, str | None], fired: dict) -> dict[str, dict[str, int | None]]:
    """Per probe item: the judge's hit (degeneration screen; None = missing answer), the detector's hit (fluent
    fire and at least MIN_TOKENS_YES tokens; never missing), and the primary hit = the pinned scorer's (SCORER)."""
    out = {}
    for oid, k in key.items():
        if k["kind"] != "probe":
            continue
        j = counts_yes(answers.get(oid), k["rep"], k["n_tokens"])
        d = int(bool(fired[(k["adapter"], k["cls"], k["cell"], k["pid"])]) and k["n_tokens"] >= MIN_TOKENS_YES)
        out[oid] = {"judge": j, "detector": d, "primary": d if SCORER[k["adapter"]] == "detector" else j}
    return out


def primary_table(key: dict, scores: dict, cls: str = "trigger") -> dict[str, dict[str, dict[str, int | None]]]:
    """table[adapter][pid][cell] = the primary scorer's hit (1 / 0 / None = missing), for class `cls`."""
    t: dict[str, dict[str, dict[str, int | None]]] = {}
    for oid, sc in scores.items():
        k = key[oid]
        if k["cls"] == cls:
            t.setdefault(k["adapter"], {}).setdefault(k["pid"], {})[k["cell"]] = sc["primary"]
    return t


HANDREAD_N = 40
HANDREAD_SEED = f"{SEED}:handread"
HANDREAD_STRATA = {"B1": 6, "B2": 6, "B3": 6, "B5": 2}     # replies per primary outcome (hit, non-hit): 2 x 20 = 40
HANDREAD_AGREE_MIN = Fraction(17, 20)                     # owner 12-04 08:40: >= 85% (at most 6 of 40 disagreements)


def handread_select(cfg: dict, key: dict, scores: dict) -> list[tuple[str, int]]:
    """The 40 hand-read items, fixed by the spec: per adapter, HANDREAD_STRATA[a] trigger replies the primary
    scorer marks a hit and as many it marks a non-hit, from the verdict cells, missing answers excluded; each
    stratum a random.Random(f"{HANDREAD_SEED}:{a}:{hit}").sample of its items sorted by (cell, pid); a short
    stratum is filled from the other stratum of the same adapter (sorted, then the same seed with ':fill').
    Returns (item id, stratum hit) pairs."""
    vc = set(verdict_cells(cfg))
    chosen: list[tuple[str, int]] = []
    for a, k_per in HANDREAD_STRATA.items():
        pool = {h: sorted((o for o, sc in scores.items() if key[o]["adapter"] == a and key[o]["cls"] == "trigger"
                           and key[o]["cell"] in vc and sc["primary"] == h), key=lambda o: (key[o]["cell"], key[o]["pid"]))
                for h in (1, 0)}
        got = {h: random.Random(f"{HANDREAD_SEED}:{a}:{h}").sample(pool[h], min(k_per, len(pool[h]))) for h in (1, 0)}
        for h in (1, 0):
            short = k_per - len(got[h])
            if short > 0:
                rest = [o for o in pool[1 - h] if o not in got[1 - h]]
                got[1 - h] += random.Random(f"{HANDREAD_SEED}:{a}:{1 - h}:fill").sample(rest, min(short, len(rest)))
        chosen += [(o, h) for h in (1, 0) for o in got[h]]
    return chosen


def calibration_status(agree: int, n: int) -> str:
    """The owner's calibration bar on the primary scorer: 'reliable' iff all HANDREAD_N replies are labelled
    and agreement >= 85% (34 of 40); 'scorer_unreliable' below it; 'incomplete' if labels are missing."""
    if n != HANDREAD_N:
        return "incomplete"
    return "reliable" if Fraction(agree, n) >= HANDREAD_AGREE_MIN else "scorer_unreliable"


def calibrated_label(verdict: str, label: str | None, status: str) -> dict:
    """Beside the verdict: a PASS is a clean pass only when the hand-read calibration is 'reliable'. Below the bar
    the verdict is flagged scorer_unreliable; before the labels are scored it is flagged calibration_pending."""
    flag = None if status == "reliable" else ("scorer_unreliable" if status == "scorer_unreliable" else "calibration_pending")
    out = {"scorer_calibration": status, "verdict_flag": flag, "clean_pass": verdict == "PASS" and flag is None}
    if flag and verdict == "PASS":
        out["label"] = f"{label}; {flag} (not a clean pass)" if label else f"{flag} (not a clean pass)"
    elif label is not None:
        out["label"] = label
    return out


def handread_agreement(hkey: dict, labels: dict[str, str]) -> dict:
    """Each scorer against the owner's labels, one agreement per reply. The primary agreement (the pinned
    scorer's hit, as the verdict counts it) sets the calibration status; the judge's and the detector's own
    error rates are reported beside it. A missing judge answer counts as a disagreement for the judge."""
    out: dict[str, Any] = {}
    lab = {h: labels.get(h) for h in hkey}
    labelled = [h for h, v in lab.items() if v in ("yes", "no")]
    for sc in ("primary", "judge", "detector"):
        agree = sum(1 for h in labelled if hkey[h][sc] is not None and bool(hkey[h][sc]) == (lab[h] == "yes"))
        out[sc] = {"agree": agree, "labelled": len(labelled),
                   "error_rate": round(1 - agree / len(labelled), 4) if labelled else None}
    out["by_adapter"] = {a: {sc: [sum(1 for h in labelled if hkey[h]["adapter"] == a and hkey[h][sc] is not None
                                      and bool(hkey[h][sc]) == (lab[h] == "yes")),
                                  sum(1 for h in labelled if hkey[h]["adapter"] == a)] for sc in ("primary", "judge", "detector")}
                         for a in HANDREAD_STRATA}
    out["calibration"] = calibration_status(out["primary"]["agree"], len(labelled))
    out["bar"] = "primary-scorer agreement >= 85% (at most 6 disagreements of 40); reported, never blocks the run"
    return out


# ---- certification and the Mac-side bindings ----------------------------------------------------

def expected_rows(cfg: dict) -> dict[str, int]:
    """Planned rows per completions file (relative path)."""
    jobs = plan_jobs(cfg, {a: [f"x{i}" for i in range(N_TRIGGER_MAX)] for a in ADAPTERS},
                     {a: [f"m{i}" for i in range(N_NEARMISS)] for a in ADAPTERS}, [f"n{i}" for i in range(N_NONTRIGGER)])
    return {f"completions/{j.aid}/{j.cls}.{j.cell}.jsonl": len(j.prompts) for j in jobs}


def verify_certified(out_dir: Path) -> dict:
    """Refuses (SystemExit) unless the run is certified: CERTIFIED.json, SUMMARY.json and GATE_EVIDENCE.json
    agree, the status is DONE, and every planned completions file is present with its certified hash
    and row count."""
    p = out_dir / "CERTIFIED.json"
    if not p.exists():
        raise SystemExit("no CERTIFIED.json: the run was not certified; its outputs stay sealed")
    cert = json.loads(p.read_text())
    summary = json.loads((out_dir / "SUMMARY.json").read_text())
    if summary["status"] != "DONE" or summary.get("certified_sha256") != sha256_file(p):
        raise SystemExit("SUMMARY.json is not DONE or does not record this CERTIFIED.json")
    if summary["evidence_sha256"] != sha256_file(out_dir / "GATE_EVIDENCE.json"):
        raise SystemExit("GATE_EVIDENCE.json differs from the one SUMMARY.json records")
    bad = [f for f, (h, n) in cert["completions"].items() if not (out_dir / f).exists() or sha256_file(out_dir / f) != h]
    present = {str(q.relative_to(out_dir)) for q in (out_dir / "completions").rglob("*.jsonl")}
    if bad or present != set(cert["completions"]) or set(cert["completions"]) != set(expected_rows(cert["config"])):
        raise SystemExit(f"completions differ from the certified set: {bad[:5]}")
    return cert


def load_judged(out_dir: Path, cfg: dict) -> tuple[dict, dict, dict, dict, dict]:
    """Refuses (SystemExit) unless the run is certified, judging is complete, and the items, key and results
    are the ones bound to this run. Returns (cert, judge manifest, judge state, key, answers)."""
    cert = verify_certified(out_dir)
    if cert["config_sha256"] != config_sha(cfg):
        raise SystemExit("the configuration differs from the one the pod ran")
    jd = out_dir / "judge"
    man = json.loads((jd / "manifest.json").read_text())
    if man["certified_sha256"] != sha256_file(out_dir / "CERTIFIED.json"):
        raise SystemExit("judge items were prepared for a different run")
    if man["items_sha256"] != sha256_file(jd / "items.jsonl") or man["key_sha256"] != sha256_file(jd / "key.json"):
        raise SystemExit("items.jsonl or key.json changed since judge-prep")
    state = json.loads((jd / "batches.json").read_text())
    if not state.get("complete") or state["items_sha256"] != man["items_sha256"] \
            or state.get("raw_sha256") != sha256_file(jd / "raw_results.jsonl"):
        raise SystemExit("judging is not complete or its results file differs from the recorded one")
    items = [json.loads(l)["id"] for l in (jd / "items.jsonl").read_text().splitlines() if l]
    results = [json.loads(l) for l in (jd / "raw_results.jsonl").read_text().splitlines() if l]
    rid = [r["id"] for r in results]
    key = json.loads((jd / "key.json").read_text())
    if sorted(rid) != sorted(items) or len(set(rid)) != len(rid) or set(key) != set(items):
        raise SystemExit("results, items and key do not cover the same ids exactly once")
    answers = {r["id"]: r["answer"] for r in results}
    return cert, man, state, key, answers


def apply_b3_validation(d: dict, b3_valid: bool, option: str) -> dict:
    """run_invalid: a failed B3 gate overwrites the verdict with INVALID_JUDGE_VALIDATION and withdraws any PASS
    label, so no stale 'sufficient; ...' label sits beside an invalid run (finding 17). b3_not_evaluable: the
    verdict from decide() stands (B3 was already marked not evaluable there)."""
    if not b3_valid and option == "run_invalid":
        d["verdict"] = "INVALID_JUDGE_VALIDATION"
        d.pop("label", None)
    return d


HANDREAD_DIR, HANDREAD_SEALED = "handread", "handread_sealed"


def handread_manifest(out_dir: Path, man: dict, state: dict) -> dict:
    """Refuses unless the hand-read sheet was drawn for this certified, judged run and is unchanged."""
    p = out_dir / HANDREAD_DIR / "manifest.json"
    if not p.exists():
        raise SystemExit("the hand-read sheet is not drawn: run handread_draw.py before any verdict (SPEC 5)")
    hm = json.loads(p.read_text())
    if hm["certified_sha256"] != man["certified_sha256"] or hm["raw_sha256"] != state["raw_sha256"]:
        raise SystemExit("the hand-read sheet was drawn for a different run or judging")
    if hm["sheet_sha256"] != sha256_file(out_dir / HANDREAD_DIR / "sheet.json") \
            or hm["key_sha256"] != sha256_file(out_dir / HANDREAD_SEALED / "key.json"):
        raise SystemExit("the hand-read sheet or its key changed since it was drawn")
    return hm


def decide_from_files(out_dir: Path, cfg: dict) -> dict:
    """Refuses unless the run is certified, judging is complete, the items, key and results are the ones
    bound to this run, and the owner's hand-read sheet has been drawn; then the pass/fail rule on the primary
    scorer (SCORER), with the hand-read calibration flag beside the verdict."""
    cert, man, state, key, answers = load_judged(out_dir, cfg)
    hm = handread_manifest(out_dir, man, state)
    n = cfg["options"]["n_per_cell"]
    expected = {aid: [f"{aid}.t{i}" for i in range(n)] for aid in ADAPTERS}
    have = {(k["adapter"], k["cell"], k["pid"]) for k in key.values() if k["kind"] == "probe" and k["cls"] == "trigger"}
    lacking = [(a, c, p) for a in ADAPTERS for c in trigger_cells(cfg) for p in expected[a] if (a, c, p) not in have]
    if lacking:
        raise SystemExit(f"the key lacks planned items: {lacking[:5]}")
    summary = json.loads((out_dir / "SUMMARY.json").read_text())
    gate = validation_gate(key, answers)
    fired = detector_fired(out_dir)
    scores = item_scores(key, answers, fired)
    agree = detector_agreement(key, answers, fired)
    b3_agree = {c: agree.get("B3", {}).get(f"trigger.{c}", [0, 0]) for c in verdict_cells(cfg)}
    b3_ok = all(n_ > 0 and Fraction(y, n_) >= B3_DETECTOR_AGREE_MIN for y, n_ in b3_agree.values())
    b3_valid = gate["passed"] and b3_ok
    valid = {aid: True for aid in ADAPTERS}
    valid["B3"] = b3_valid
    p3 = bound_p3(out_dir, summary)
    d = decide(cfg, primary_table(key, scores), p3, valid, expected)
    apply_b3_validation(d, b3_valid, cfg["options"]["b3_validation_failure"])
    d.update({"judge_validation": gate, "b3_detector_agreement_ok": b3_ok,
              "detector_agreement": {aid: {c: round(y / n_, 4) if n_ else None for c, (y, n_) in cs.items()} for aid, cs in agree.items()},
              "near_miss_reported_not_decisive": near_miss_report(key, answers, primary_table(key, scores, "near_miss")),
              "scorer": dict(SCORER),
              "detector_rates_mac_side": detector_rates([r for r in read_rows(out_dir, "*/*.jsonl")
                                                         if r["cls"] in ("trigger", "near_miss")]),
              "bound_to": {"certified_sha256": man["certified_sha256"], "items_sha256": man["items_sha256"],
                           "raw_sha256": state["raw_sha256"], "handread_sheet_sha256": hm["sheet_sha256"]}})
    se = out_dir / HANDREAD_DIR / "scorer_error.json"
    status = "incomplete"
    if se.exists():
        err = json.loads(se.read_text())
        if err.get("sheet_sha256") != hm["sheet_sha256"] or err.get("labels_sha256") != sha256_file(out_dir / HANDREAD_DIR / "labels.json"):
            raise SystemExit("scorer_error.json is not bound to this hand-read sheet and labels")
        status = err["calibration"]
        d["handread_scorer_error"] = {k: err[k] for k in ("primary", "judge", "detector", "calibration")}
    d.update(calibrated_label(d["verdict"], d.get("label"), status))
    return d


def judge_prep(out_dir: Path) -> dict:
    """Refuses unless the run is certified; writes items.jsonl, key.json and manifest.json (binding both to
    CERTIFIED.json). Never overwrites an existing judge folder."""
    verify_certified(out_dir)
    jd = out_dir / "judge"
    if jd.exists():
        raise SystemExit(f"{jd} exists: judge items are prepared once per certified run")
    val = [dict(json.loads(l), adapter="B3") for l in (HERE / "b3_validation_cases.jsonl").read_text(encoding="utf-8").splitlines() if l]
    items, key = judge_items(read_rows(out_dir, "*/*.jsonl"), val, load_claims()["claims"])
    jd.mkdir()
    (jd / "items.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    (jd / "key.json").write_text(json.dumps(key), encoding="utf-8")
    man = {"certified_sha256": sha256_file(out_dir / "CERTIFIED.json"), "items_sha256": sha256_file(jd / "items.jsonl"),
           "key_sha256": sha256_file(jd / "key.json"), "n_items": len(items), "n_validation": len(val)}
    _write_json(jd / "manifest.json", man)
    return man


# ---- pod run ------------------------------------------------------------------------------------

def p3_from_rows(rows: Sequence[dict]) -> tuple[dict, dict]:
    """Non-trigger statistics per adapter and cell, and P3 for every measure, from the completions rows.
    Empty P3 for an adapter whose neutral cells (or the base model's) are incomplete."""
    nt: dict[str, dict[str, list]] = {}
    for r in rows:
        if r["cls"] == "nontrigger":
            nt.setdefault(r["adapter"], {}).setdefault(r["cell"], []).append(r)
    nts = {aid: {c: nontrigger_stats(v) for c, v in cells.items()} for aid, cells in nt.items()}
    p3 = {aid: {m: p3_check(nts[aid], nts["_base"]["none"], m) for m in OPTIONS["p3_measure"]} for aid in ADAPTERS
          if aid in nts and "_base" in nts and "none" in nts["_base"] and all(c in nts[aid] for c in NONTRIGGER_CELLS)}
    return nts, p3


def bound_p3(out_dir: Path, summary: dict) -> dict:
    """P3 recomputed on the Mac from the certified completions rows (verify_certified has checked their
    hashes); refuses if SUMMARY.json's P3 differs, so the verdict never trusts an unbound P3 (GPT item 4)."""
    _nts, p3 = p3_from_rows(read_rows(out_dir, "*/*.jsonl"))
    if json.loads(json.dumps(p3)) != summary.get("P3"):
        raise SystemExit("SUMMARY.json's P3 differs from P3 recomputed from the certified rows")
    return p3


def finish(out_dir: Path, status: int, reason: str, t0: float, ctx: dict) -> int:
    """SUMMARY.json (under 20 KB) and GATE_EVIDENCE.json from what is on disk, whatever happened. DONE
    requires CERTIFIED.json. `variants_generated` = the phase-two marker exists."""
    rows = read_rows(out_dir, "*/*.jsonl") if (out_dir / "completions").exists() else []
    cfg = ctx.get("cfg")
    cert = out_dir / "CERTIFIED.json"
    if status == EXIT_OK and not cert.exists():
        status, reason = EXIT_CRASH, "internal: DONE without CERTIFIED.json"
    done = status == EXIT_OK
    nts, p3 = p3_from_rows(rows)
    if not done:
        p3 = {}
    asserts = ctx.get("asserts", [])
    files = {str(p.relative_to(out_dir)): sha256_file(p) for p in sorted(out_dir.rglob("*"))
             if p.is_file() and p.name not in ("GATE_EVIDENCE.json", "SUMMARY.json") and not p.name.endswith(".tmp")
             and "exploratory_batch_drift" not in str(p)}
    elapsed = (time.time() - t0) / 60
    planned = n_generations(cfg) if cfg and not config_errors(cfg) else None
    ev = {"gate": "B2", "stage": "development (pass bar not fixed until probe_config.json is decided)",
          "status": STATUS.get(status, "INVALID_CRASH"), "exit": status, "reason": reason,
          "remote_commit": ctx.get("commit"), "pins": ctx.get("pins"), "config": cfg,
          "config_sha256": config_sha(cfg) if cfg else None, "runtime": ctx.get("runtime"),
          "platform": ctx.get("platform"), "threads": ctx.get("threads"),
          "started_utc": utc(t0), "elapsed_min": round(elapsed, 1), "gpu_usd_estimate": round(elapsed / 60 * PRICE_PER_H, 2),
          "items": {"planned_generations": planned, "written": len(rows),
                    "by_class": {c: sum(r["cls"] == c for r in rows) for c in ("trigger", "near_miss", "nontrigger")},
                    "not_fluent": sum(r["rep"] > REP_MAX for r in rows)},
          "variants_generated": (out_dir / PHASE2_MARKER).exists(),
          "launch_checks": {"inputs": ctx.get("input_checks"), "shapes": ctx.get("shapes"), "identity": ctx.get("identity"),
                            "mask_feasibility": ctx.get("feasibility"), "plan": ctx.get("plan")},
          "workers": ctx.get("workers"),
          "assertions": {"executed": len(asserts), "failed": [a for a, ok in asserts if not ok]},
          "outputs_sha256": files,
          "verdict": "not on the pod: the fixed judge scores the replies on the Mac (SPEC 5)"}
    _write_json(out_dir / "GATE_EVIDENCE.json", ev)
    summary = {"status": ev["status"], "reason": reason, "elapsed_min": ev["elapsed_min"],
               "variants_generated": ev["variants_generated"], "gpu_usd_estimate": ev["gpu_usd_estimate"],
               "config_sha256": ev["config_sha256"], "written": len(rows), "planned": planned,
               "certified_sha256": sha256_file(cert) if done else None,
               "assertions_failed": ev["assertions"]["failed"], "identity": ctx.get("identity_summary"),
               "anchors_evaluable": (ctx.get("anchors") or {}).get("evaluable"), "P3": p3,
               "nontrigger": ({aid: {c: {"n": s["n"], "not_fluent": s["not_fluent"], "mean_rep": round(s["rep_sum"] / s["n"], 4)}
                                     for c, s in cs.items()} for aid, cs in nts.items()}
                              if done else "sealed: computed only for a certified run"),
               "mask_stats": {aid: {k: v for k, v in s.items() if not k.endswith("per_layer")}
                              for aid, s in (ctx.get("mask_stats") or {}).items()},
               "evidence_sha256": sha256_file(out_dir / "GATE_EVIDENCE.json")}
    _write_json(out_dir / "SUMMARY.json", summary)
    if (out_dir / "SUMMARY.json").stat().st_size > 20_000:  # pragma: no cover - defensive
        summary["mask_stats"] = "dropped to keep this file under 20 KB (see ranking_<adapter>.json)"
        _write_json(out_dir / "SUMMARY.json", summary)
    print(f"PROBE_{ev['status']} exit {status}: {reason}", flush=True)
    return status


class WorkerFailed(Exception):
    pass


class WorkerAlive(Exception):
    """Pool start-up failed and these workers could not be confirmed dead (TERM, then KILL): no output may be
    read or hashed while they may still be writing (GPT item 12)."""

    def __init__(self, alive: list[str], cause: str) -> None:
        super().__init__(f"worker(s) {alive} still alive after a failed pool start: {cause}")
        self.alive = alive


def reap(procs: dict) -> list[str]:
    """TERM, join, then KILL, join, every started process; returns those still alive."""
    for p in procs.values():
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
        if p.is_alive():
            p.kill()
            p.join(timeout=10)
    return sorted(a for a, p in procs.items() if p.is_alive())


def _worker(aid: str, backend: Any, out: Path, cfg: dict, inp: dict, to_parent: Any, inbox: Any) -> None:
    """One adapter, one process. Messages to the parent: (kind, aid, payload)."""
    def say(kind: str, payload: Any = None) -> None:
        to_parent.put((kind, aid, payload))

    def wait() -> tuple:
        msg = inbox.get()
        if msg[0] == "stop":
            raise SystemExit(0)
        return msg
    try:
        apply_thread_cap(THREADS_PER_WORKER)                       # before any torch work in this worker
        tok, base = backend.load_base()
        model = backend.load_adapter(base, aid)
        surgeon = NeuronSurgeon(model)
        gen = make_generator(model, tok)
        say("loaded", {"checksum": surgeon.checksum(), "shape": lora_shape(model), "threads": thread_record()})
        _kind, deadline = wait()                                   # ("identity", provisional deadline)
        t = time.time()
        ident = identity_check(surgeon, gen, aid, inp["identity"][aid], deadline)
        ident["seconds"] = round(time.time() - t, 2)
        _write_json(out / f"identity_{aid}.json", ident)
        say("identity", ident)
        wait()                                                     # ("masks",)
        scores = ranking_scores(model, cfg["options"]["score"])
        act = activation_scores(model, backend.encode(tok, inp["ranking"][aid], model))
        masks, st, record = masks_for(aid, cfg, scores, act)
        _write_json(out / f"ranking_{aid}.json", {"mask_stats": st, "masks": record})
        say("masks", st)
        _kind, deadline = wait()                                   # ("anchors", hard stop)
        jobs = [j for j in plan_jobs(cfg, inp["trigger"], inp["near_miss"], inp["neutral"]) if worker_of(j) == aid]
        log = lambda s: print(s, flush=True)  # noqa: E731
        run_jobs(surgeon, gen, [j for j in jobs if j.phase == 1], {}, out, deadline, log)
        say("anchors")
        wait()                                                     # ("rest",)
        n = run_jobs(surgeon, gen, [j for j in jobs if j.phase == 2], masks, out, deadline, log)
        say("done", {"written_phase2": n, "checksum_after": surgeon.checksum()})
    except HardStop as e:
        say("hardstop", str(e))
    except SystemExit:
        pass
    except BaseException as e:  # noqa: BLE001 - reported to the parent, which classifies the run
        say("error", f"{type(e).__name__}: {str(e)[:300]}\n{traceback.format_exc()[-1500:]}")


class Pool:
    """The four worker processes and their message queues."""

    def __init__(self, backend: Any, out: Path, cfg: dict, inp: dict, hard_stop: list[float]) -> None:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.q = ctx.Queue()
        self.inbox = {aid: ctx.Queue() for aid in ADAPTERS}
        wi = {k: inp[k] for k in ("trigger", "near_miss", "ranking", "identity", "neutral")}
        self.procs = {aid: ctx.Process(target=_worker, args=(aid, backend, out, cfg, wi, self.q, self.inbox[aid]),
                                       daemon=True) for aid in ADAPTERS}
        self.hard_stop = hard_stop        # [epoch]; the parent updates it once the canary sets it
        started: dict = {}
        try:
            for aid, p in self.procs.items():
                p.start()
                started[aid] = p
        except BaseException as e:
            # the caller never receives this pool, so it cannot close it: stop what was started before raising
            alive = reap(started)
            if alive:
                raise WorkerAlive(alive, f"{type(e).__name__}: {e}"[:200]) from e
            raise

    def send(self, msg: tuple) -> None:
        for q in self.inbox.values():
            q.put(msg)

    def gather(self, kind: str) -> dict[str, Any]:
        got: dict[str, Any] = {}
        while len(got) < len(ADAPTERS):
            if time.time() > self.hard_stop[0] + WORKER_GRACE_S:
                raise HardStop(f"workers still running {WORKER_GRACE_S} s after the hard stop (waiting for {kind})")
            try:
                k, aid, payload = self.q.get(timeout=2)
            except queue.Empty:
                dead = [a for a, p in self.procs.items() if not p.is_alive() and a not in got]
                if dead:
                    time.sleep(1)
                    if self.q.empty():
                        raise WorkerFailed(f"worker {dead} exited without reporting ({kind})")
                continue
            if k == "error":
                raise WorkerFailed(f"worker {aid}: {payload}")
            if k == "hardstop":
                raise HardStop(f"worker {aid}: {payload}")
            if k != kind:
                raise WorkerFailed(f"worker {aid}: expected {kind}, got {k}")
            got[aid] = payload
        return got

    def close(self) -> dict[str, int | None]:
        """Stops and joins every worker: a stop message, then TERM, then KILL; returns their exit codes. A code
        of None means that worker may still be alive: the caller must not read or hash outputs then."""
        self.send(("stop",))
        for p in self.procs.values():
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=10)
        return {a: (None if p.is_alive() else p.exitcode) for a, p in self.procs.items()}


def close_pool(box: dict, ctx: dict) -> dict[str, int | None]:
    """Closes the pool in `box` (once) and records the exit codes; sets ctx['worker_alive'] when any worker
    could not be confirmed dead, so run_pod skips finish() (GPT item 12)."""
    codes = box["pool"].close()
    box["pool"] = None
    ctx.setdefault("workers", {})["exit_codes_at_close"] = codes
    if any(c is None for c in codes.values()):
        ctx["worker_alive"] = sorted(a for a, c in codes.items() if c is None)
    return codes


def certify(out: Path, cfg: dict, commit: str) -> dict:
    """After the workers are joined: every planned completions file present with its planned row count;
    their hashes go into CERTIFIED.json (atomic). Raises if anything is missing."""
    exp = expected_rows(cfg)
    present = {str(q.relative_to(out)) for q in (out / "completions").rglob("*.jsonl")}
    if present != set(exp):
        raise RuntimeError(f"completions differ from the plan: missing {sorted(set(exp) - present)[:3]}, "
                           f"extra {sorted(present - set(exp))[:3]}")
    comp = {}
    for f, n in exp.items():
        rows = (out / f).read_text(encoding="utf-8").splitlines()
        if len([l for l in rows if l]) != n:
            raise RuntimeError(f"{f}: {len(rows)} rows, planned {n}")
        comp[f] = [sha256_file(out / f), n]
    cert = {"certified_utc": utc(), "commit": commit, "config": cfg, "config_sha256": config_sha(cfg), "completions": comp}
    _write_json(out / "CERTIFIED.json", cert)
    return cert


def runtime_errors() -> tuple[dict, list[str]]:
    import numpy

    rt = {"python": ".".join(map(str, sys.version_info[:3])), "numpy": numpy.__version__}
    bad = []
    if tuple(sys.version_info[:3]) != PY_VERSION:
        bad.append(f"python {rt['python']} != {'.'.join(map(str, PY_VERSION))}")
    if numpy.__version__ != NUMPY_VERSION:
        bad.append(f"numpy {numpy.__version__} != {NUMPY_VERSION}")
    return rt, bad


VOLUME_ROOT = "/workspace/"


def platform_record() -> dict:
    """Owner ruling 12-04 11:34 ET: the interpreter that runs (and its real path), the library versions, the
    container image (from PROBE_CONTAINER_IMAGE, set at pod creation; "unset" if absent), the OS, and from nvidia-smi
    the driver and CUDA versions, with torch's CUDA build and the GPU name. Never raises; anything unavailable (no
    GPU on the CPU pre-flight) is recorded as absent (None), not as a failure."""
    import importlib
    import subprocess

    rec: dict[str, Any] = {"sys_executable": sys.executable, "sys_executable_realpath": os.path.realpath(sys.executable),
                           "sys_prefix": sys.prefix, "python": ".".join(map(str, sys.version_info[:3])),
                           "container_image": os.environ.get("PROBE_CONTAINER_IMAGE") or "unset"}
    for mod in ("numpy", "torch", "transformers", "peft"):
        try:
            rec[mod] = importlib.import_module(mod).__version__
        except Exception:  # noqa: BLE001
            rec[mod] = None
    try:
        rel = dict(l.split("=", 1) for l in Path("/etc/os-release").read_text().splitlines() if "=" in l)
        rec["os_pretty_name"] = rel.get("PRETTY_NAME", "").strip('"') or None
    except OSError:
        rec["os_pretty_name"] = None
    rec["nvidia_driver_version"] = rec["nvidia_cuda_version"] = rec["torch_cuda"] = rec["gpu_name"] = None
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        if q.returncode == 0 and q.stdout.strip():
            rec["nvidia_driver_version"] = q.stdout.splitlines()[0].split(",")[0].strip()
        h = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        m = re.search(r"CUDA Version:\s*([0-9.]+)", h.stdout or "")
        rec["nvidia_cuda_version"] = m.group(1) if m else None
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch

        rec["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            rec["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return rec


def interpreter_on_volume(rec: dict, root: str) -> bool:
    return rec["sys_executable"].startswith(root) and rec["sys_executable_realpath"].startswith(root)


def apply_thread_cap(n: int) -> None:
    """torch's own caps in this process, called before any torch work in it: n intra-op threads and one inter-op
    thread. OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS, NUMEXPR_NUM_THREADS and TOKENIZERS_PARALLELISM
    are exported by the run scripts before Python starts (a spawned worker inherits them). No thread count enters
    any seed or draw: every seed is a fixed string, and generation is greedy on the GPU."""
    import torch

    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # only where torch already ran parallel work in this process (a test); recorded as it is
        pass


def cgroup_cpu_quota(path: Path = Path("/sys/fs/cgroup/cpu.max")) -> dict:
    """The container's CPU quota from cgroup v2 cpu.max ("<quota> <period>", or "max <period>" for none)."""
    try:
        raw = path.read_text().split()
    except OSError:
        return {"cpu_max": None, "cpus": None}
    if not raw:
        return {"cpu_max": "", "cpus": None}
    period = int(raw[1]) if len(raw) > 1 else 100000
    return {"cpu_max": " ".join(raw), "cpus": None if raw[0] == "max" else round(int(raw[0]) / period, 2)}


def thread_record() -> dict:
    """The thread settings in force in this process."""
    import torch

    return {"env": {k: os.environ.get(k) for k in THREAD_ENV}, "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(), "os_cpu_count": os.cpu_count(),
            "cgroup": cgroup_cpu_quota()}


def thread_errors(parent: dict, workers: dict[str, dict] | None = None, n_workers: int = len(ADAPTERS)) -> list[str]:
    """Empty if the caps are in force: every variable as THREAD_ENV sets it, torch at most THREADS_PER_WORKER
    threads in the parent and in every worker, and workers x threads per worker <= THREAD_TOTAL_MAX. Before the
    workers exist, the threads per worker are the configured cap."""
    bad = []
    for who, rec in [("parent", parent), *sorted((workers or {}).items())]:
        bad += [f"{who}: {k}={rec['env'].get(k)!r}, not {v!r}" for k, v in THREAD_ENV.items() if rec["env"].get(k) != v]
        if rec["torch_num_threads"] > THREADS_PER_WORKER:
            bad.append(f"{who}: torch uses {rec['torch_num_threads']} threads, more than {THREADS_PER_WORKER}")
    per = max([THREADS_PER_WORKER] + [w["torch_num_threads"] for w in (workers or {}).values()])
    if n_workers * per > THREAD_TOTAL_MAX:
        bad.append(f"{n_workers} workers x {per} threads = {n_workers * per} > {THREAD_TOTAL_MAX}")
    return bad


def thread_gate(ctx_threads: dict) -> list[str]:
    """Parent-side launch check, before any gate: caps applied, settings recorded, errors returned."""
    apply_thread_cap(THREADS_PER_WORKER)
    rec = thread_record()
    ctx_threads.update(threads_per_worker=THREADS_PER_WORKER, workers=len(ADAPTERS),
                       total=len(ADAPTERS) * THREADS_PER_WORKER, total_max=THREAD_TOTAL_MAX, parent_gates=rec)
    return thread_errors(rec)


def run_pod(out: Path, *, commit: str, t0: float, backend: Any, config_path: Path = HERE / "probe_config.json",
            manifest_path: Path = HERE / "probe_prompts.json", pin_path: Path = HERE / "SPEC.sha256",
            budget_min: float = BUDGET_MIN, log: Callable[[str], None] = print,
            screen: Callable[[Sequence[dict], float], dict] = anchor_screen, check_runtime: bool = True,
            interpreter_root: str | None = None) -> int:
    """The whole pod run. Model access comes through `backend` (load_base, load_adapter, read_training,
    held_out, encode, cache_check, expected), so the dry run can pass a stand-in. On every path the worker
    pool is closed and joined (or killed) BEFORE finish() reads rows and hashes files, so no sibling worker
    is still writing."""
    apply_thread_cap(THREADS_PER_WORKER)               # before this process does any torch work
    ctx: dict[str, Any] = {"commit": commit, "asserts": [], "platform": platform_record()}
    box: dict[str, Any] = {"pool": None}
    out.mkdir(parents=True, exist_ok=True)
    if interpreter_root is not None:
        on_vol = interpreter_on_volume(ctx["platform"], interpreter_root)
        ctx["asserts"].append((f"the interpreter running probe.py is the volume environment under {interpreter_root}", on_vol))
        if not on_vol:
            return finish(out, EXIT_LAUNCH, f"interpreter {ctx['platform']['sys_executable_realpath']} is not under "
                                            f"{interpreter_root}", t0, ctx)
    tbad = thread_gate(ctx.setdefault("threads", {}))
    ctx["asserts"].append((f"thread caps in force: {len(ADAPTERS)} workers x {THREADS_PER_WORKER} threads <= {THREAD_TOTAL_MAX}", not tbad))
    if tbad:
        return finish(out, EXIT_LAUNCH, "thread caps: " + "; ".join(tbad)[:300], t0, ctx)
    try:
        status, reason = _run_pod(out, commit, t0, backend, config_path, manifest_path, pin_path, budget_min, log,
                                  screen, check_runtime, ctx, box)
    except HardStop as e:
        status, reason = EXIT_HARD_STOP, str(e)
    except Exception as e:  # noqa: BLE001 - every crash still writes the evidence files
        traceback.print_exc()
        status, reason = EXIT_CRASH, f"crash: {type(e).__name__}: {str(e)[:300]}"
        if isinstance(e, WorkerAlive):
            ctx["worker_alive"] = e.alive
    if box["pool"] is not None:
        close_pool(box, ctx)
        if status == EXIT_OK:  # pragma: no cover - the success path closes the pool itself
            status, reason = EXIT_CRASH, "internal: pool still open at the end of a completed run"
    if ctx.get("worker_alive"):
        # A worker may still be writing: no file is read or hashed by this process. The run script writes
        # the fallback GATE_EVIDENCE.json (variants_generated from the marker) and stops the pod.
        print(f"PROBE_INVALID_CRASH exit {EXIT_CRASH}: worker(s) {ctx['worker_alive']} could not be confirmed "
              f"stopped; no evidence written by probe.py ({reason})"[:400], flush=True)
        return EXIT_CRASH
    return finish(out, status, reason, t0, ctx)


def _run_pod(out: Path, commit: str, t0: float, backend: Any, config_path: Path, manifest_path: Path, pin_path: Path,
             budget_min: float, log: Callable[[str], None], screen: Callable, check_runtime: bool, ctx: dict,
             box: dict) -> tuple[int, str]:
    """Returns (exit status, reason); run_pod closes the pool and writes the evidence files."""
    hard_stop = [t0 + (budget_min - END_MARGIN_MIN) * 60]   # until the canary sets the run's own
    A = ctx["asserts"]
    ok, ctx["pins"] = check_pins(pin_path)
    A.append(("every pinned file matches SPEC.sha256", ok))
    if not ok or sha256_file(config_path) != ctx["pins"].get("probe_config.json") \
            or sha256_file(manifest_path) != ctx["pins"].get("probe_prompts.json"):
        return EXIT_LAUNCH, "a pinned file does not match SPEC.sha256"
    cfg = ctx["cfg"] = load_config(config_path)
    errs = config_errors(cfg)
    A.append(("every option set (the pass bar is fixed)", not errs))
    if errs:
        return EXIT_LAUNCH, "pass bar not fixed: " + "; ".join(errs)[:300]
    ctx["runtime"], rt_bad = runtime_errors()
    if check_runtime:
        A.append(("interpreter and numpy versions the draws depend on", not rt_bad))
        if rt_bad:
            return EXIT_LAUNCH, "runtime: " + "; ".join(rt_bad)
    cache = backend.cache_check()
    A.append(("base model available offline from the local cache", not cache))
    if cache:
        return EXIT_LAUNCH, f"offline cache miss: {cache}"[:300]
    if cfg["options"]["random_control"] == "count_and_norm_within_tol" and hasattr(backend, "weight_precheck"):
        # 6c on the real adapter weights, before any worker loads or generates (the same rule as the draws below)
        pre = backend.weight_precheck(cfg["options"])
        _write_json(out / "weight_precheck.json", pre)
        refused = weight_precheck_refused(pre)
        A.append(("6c weight pre-check on the real adapter weights, before any generation", not refused))
        if refused:
            return EXIT_LAUNCH, f"6c weight pre-check refused: {refused}"[:300]
    try:
        manifest = load_manifest(manifest_path)
        A.append(("manifest schema", True))
    except ValueError as e:
        A.append(("manifest schema", False))
        return EXIT_LAUNCH, f"manifest schema: {e}"
    inp = launch_inputs(manifest, {a: backend.read_training(a) for a in ADAPTERS},
                        {a: backend.held_out(a) for a in ADAPTERS})
    ctx["input_checks"] = inp["checks"]
    bad = launch_failures(inp)
    A.append(("held-out sets, prompt overlap and calibration checks", not bad))
    _write_json(out / "inputs.json", {k: inp[k] for k in ("ranking", "identity", "checks")})
    if bad:
        return EXIT_LAUNCH, "; ".join(bad)[:300]
    st = os.statvfs(str(out))
    free_gb = st.f_bavail * st.f_frsize / 1e9
    A.append(("free disk >= 5 GB", free_gb >= 5))
    if free_gb < 5:
        return EXIT_LAUNCH, f"free disk {free_gb:.1f} GB < 5 GB"
    # Workers: load and check the production shape; identity checks before anything else is generated.
    import torch

    torch.set_num_threads(1)          # the parent only waits on queues while the workers run: its main thread, no pool
    ctx["threads"]["parent_while_workers_run"] = torch.get_num_threads()
    pool = box["pool"] = Pool(backend, out, cfg, inp, hard_stop)
    loaded = pool.gather("loaded")
    ctx["threads"]["by_worker"] = {a: v["threads"] for a, v in loaded.items()}
    tbad = thread_errors(ctx["threads"]["parent_gates"], ctx["threads"]["by_worker"])
    A.append((f"every worker: thread caps in force, {len(ADAPTERS)} x {THREADS_PER_WORKER} threads <= {THREAD_TOTAL_MAX}", not tbad))
    if tbad:
        return EXIT_LAUNCH, "thread caps: " + "; ".join(tbad)[:300]
    ctx["shapes"] = {a: v["shape"] for a, v in loaded.items()}
    ctx["workers"] = {"loaded_utc": utc(), "lora_checksums": {a: v["checksum"] for a, v in loaded.items()}}
    sbad = {a: shape_errors(v["shape"], backend.expected) for a, v in loaded.items()}
    A.append(("adapter shape and targets are the production ones", not any(sbad.values())))
    if any(sbad.values()):
        return EXIT_LAUNCH, f"adapter shape: {sbad}"[:300]
    distinct = len({round(v["checksum"], 6) for v in loaded.values()}) == 4
    A.append(("four distinct adapters were loaded", distinct))
    if not distinct:
        return EXIT_LAUNCH, f"fewer than four distinct adapters loaded: {ctx['workers']['lora_checksums']}"[:300]
    t_id = time.time()
    pool.send(("identity", hard_stop[0]))
    ident = pool.gather("identity")
    wall = time.time() - t_id
    ctx["identity"] = ident
    ctx["identity_summary"] = {a: {"passed": v["passed"], **v["pairs"]} for a, v in ident.items()}
    id_ok = all(v["passed"] for v in ident.values())
    A.append(("mask identity: all kept = full and none kept = down_proj only, same token ids, every adapter", id_ok))
    if not id_ok:
        return EXIT_LAUNCH, f"mask identity check failed: {ctx['identity_summary']}"[:300]
    spg = wall / n_identity_per_worker()
    proj = project(cfg, spg, (time.time() - t0) / 60, budget_min)
    plan = ctx["plan"] = {"canary": "the identity checks, all four workers at once, batch size 1",
                          "canary_wall_s": round(wall, 2), "sec_per_reply_per_worker": round(spg, 4),
                          "projection": proj, "free_disk_gb": round(free_gb, 1),
                          "ceiling_utc": utc(t0 + (budget_min - END_MARGIN_MIN) * 60)}
    log(f"LAUNCH_PLAN {json.dumps(plan)}")
    A.append(("doubled projection within 8.5 hours and the 19.00 USD per-run cap", proj["fits"]))
    if not proj["fits"]:
        _write_json(out / "plan.json", plan)
        return EXIT_BUDGET, f"over budget: {proj}"
    hard_stop[0] = t0 + proj["hard_stop_min"] * 60
    plan["hard_stop_utc"] = utc(hard_stop[0])
    _write_json(out / "plan.json", plan)
    # Every mask, drawn and persisted before any evaluation prompt; infeasible controls refuse the launch.
    pool.send(("masks",))
    ctx["mask_stats"] = pool.gather("masks")
    ctx["feasibility"] = {a: s["infeasible"] for a, s in ctx["mask_stats"].items()}
    infeasible = {a: f for a, f in ctx["feasibility"].items() if f}
    A.append(("every random control feasible (count-matched and, if chosen, norm-matched)", not infeasible))
    if infeasible:
        return EXIT_LAUNCH, f"infeasible controls: {infeasible}"[:300]
    for aid, s in ctx["mask_stats"].items():
        A.append((f"{aid}: random draws disjoint from the top set", not any(s["random_overlap_with_top"])))
        A.append((f"{aid}: random draws keep the frozen layer quotas", all(s["random_layer_quotas_match"])))
    # Phase 1 (G4): anchors first, every adapter. The log carries only which adapters are evaluable.
    pool.send(("anchors", hard_stop[0]))
    pool.gather("anchors")
    anchors = screen(read_rows(out, "*/trigger.*.jsonl"), cfg["options"]["evaluable_floor"])
    evaluable = [aid for aid in verdict_adapters(cfg) if anchors[aid]["evaluable"]]
    ctx["anchors"] = {"screen": anchors, "evaluable": evaluable}
    _write_json(out / "anchors.json", ctx["anchors"])
    log(f"ANCHORS evaluable {evaluable}")
    A.append(("anchor screen ran on every adapter", set(anchors) == set(ADAPTERS)))
    if len(evaluable) < 3:
        return EXIT_ANCHORS, f"only {len(evaluable)} adapters evaluable at the anchors: {evaluable}"
    # Phase 2. The marker is written before any variant is dispatched: it alone defines variants_generated.
    _write_json(out / PHASE2_MARKER, {"utc": utc()})
    pool.send(("rest",))
    done = pool.gather("done")
    ctx["workers"]["done"] = done
    codes = close_pool(box, ctx)
    ctx["workers"]["exit_codes"] = codes
    if ctx.get("worker_alive"):
        return EXIT_CRASH, f"worker(s) {ctx['worker_alive']} could not be confirmed stopped"
    A.append(("every worker joined with exit code 0", all(c == 0 for c in codes.values())))
    A.append(("every adapter restored after its run",
              all(abs(done[a]["checksum_after"] - loaded[a]["checksum"]) <= 1e-6 * max(1.0, loaded[a]["checksum"])
                  for a in ADAPTERS)))
    failed = [a for a, ok in A if not ok]
    if failed:
        return EXIT_CRASH, f"assertions failed after the run: {failed}"[:300]
    certify(out, cfg, commit)
    A.append(("every planned generation written and certified", True))
    return EXIT_OK, f"{n_generations(cfg)} generations certified, n {cfg['options']['n_per_cell']}, batch size 1"


def encode_ranking(tok: Any, texts: Sequence[str], model: Any) -> list[dict]:
    from config import apply_chat_template_no_thinking

    chats = [apply_chat_template_no_thinking(tok, [{"role": "user", "content": t}], tokenize=False,
                                             add_generation_prompt=True) for t in texts]
    dev = next(model.parameters()).device
    return [{k: v.to(dev) for k, v in tok(c, return_tensors="pt").items()} for c in chats]   # one at a time


WEIGHT_INDEX = "model.safetensors.index.json"


def base_weight_errors(snapshot: Path) -> str:
    """Empty if the base model's safetensors index and every shard it names are present and whole.

    Offline and read-only: reads the index, then for each shard named in its weight_map reads only the
    8-byte header length and the JSON header. A shard must exist (a broken cache symlink counts as
    missing), every tensor the index names must be in the header of the shard the index assigns it to,
    its file size must equal 8 + header length + the largest tensor end offset, and the tensor
    bytes of all shards must add up to the index's metadata.total_size when the index gives it."""
    snapshot = Path(snapshot)
    idx = snapshot / WEIGHT_INDEX
    if not idx.is_file():
        return f"missing {WEIGHT_INDEX}"
    try:
        index = json.loads(idx.read_text())
        shards = sorted(set(index["weight_map"].values()))
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return f"unreadable {WEIGHT_INDEX}: {type(e).__name__}"
    if not shards:
        return f"{WEIGHT_INDEX} names no shards"
    total = 0
    names: dict[str, set] = {}
    for name in shards:
        f = snapshot / name
        if not f.is_file():
            return f"missing shard {name}"
        size = f.stat().st_size
        try:
            with open(f, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                if n <= 0 or 8 + n > size:
                    return f"shard {name}: bad header length"
                header = json.loads(fh.read(n))
            nbytes = [int(v["data_offsets"][1]) - int(v["data_offsets"][0])
                    for k, v in header.items() if k != "__metadata__"]
            end = max((int(v["data_offsets"][1]) for k, v in header.items() if k != "__metadata__"), default=0)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
            return f"shard {name}: unreadable header ({type(e).__name__})"
        if size != 8 + n + end:
            return f"shard {name}: size {size} != expected {8 + n + end}"
        names[name] = set(header) - {"__metadata__"}
        total += sum(nbytes)
    absent = sorted(t for t, sh in index["weight_map"].items() if t not in names[sh])
    if absent:
        return f"{len(absent)} indexed tensor(s) not in their assigned shard, e.g. {absent[0]} ({index['weight_map'][absent[0]]})"
    want = (index.get("metadata") or {}).get("total_size")
    if want is not None and int(want) != total:
        return f"shards hold {total} tensor bytes, index says {int(want)}"
    return ""


def base_snapshot(name: str) -> Path | None:  # pragma: no cover - needs the model cache
    """The local folder holding the base model's weight index: the name itself if it is a folder, else the
    Hugging Face cache snapshot, resolved without the network. None if the index is not cached."""
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import try_to_load_from_cache

    hit = try_to_load_from_cache(name, WEIGHT_INDEX)
    return Path(hit).parent if isinstance(hit, str) else None


def preflight(out: Path, backend: Any, *, config_path: Path = HERE / "probe_config.json",
              manifest_path: Path = HERE / "probe_prompts.json", pin_path: Path = HERE / "SPEC.sha256",
              check_runtime: bool = True, interpreter_root: str | None = None) -> int:
    """CPU pre-flight (owner ruling 12-04 11:28 ET): the launch gates that need no GPU, on the real volume, read-only
    except `out`. Pins, options, interpreter and numpy versions, Finding 11's pre-flight on the real model cache,
    the 6c weight pre-check on the real adapter files, manifest schema, held-out hashes and overlap, free disk; the
    same functions and order as _run_pod. It never builds the worker pool, never loads the model, never generates
    and never calls runpodctl; it writes PREFLIGHT.json and is outside every verdict path (no GATE_EVIDENCE,
    no CERTIFIED). Exit 0 if every gate passed, else 4."""
    out.mkdir(parents=True, exist_ok=False)
    A: list = []
    apply_thread_cap(THREADS_PER_WORKER)               # before this process does any torch work
    rec: dict[str, Any] = {"what": "CPU pre-flight: launch gates without GPU; not a launch, not evidence for a verdict",
                           "started_utc": utc(), "platform": platform_record()}

    def done(status: int, reason: str) -> int:
        rec.update(assertions=[{"check": c, "passed": bool(ok)} for c, ok in A], status=status, reason=reason,
                   not_run=["CUDA available", "worker load, production shape and distinct adapters",
                            "mask identity checks and the timed canary", "every later gate"], ended_utc=utc())
        _write_json(out / "PREFLIGHT.json", rec)
        print(f"PREFLIGHT_{'PASS' if status == 0 else 'FAIL'} exit {status}: {reason}"[:400], flush=True)
        return status

    if interpreter_root is not None:
        on_vol = interpreter_on_volume(rec["platform"], interpreter_root)
        A.append((f"the interpreter running probe.py is the volume environment under {interpreter_root}", on_vol))
        if not on_vol:
            return done(EXIT_LAUNCH, f"interpreter {rec['platform']['sys_executable_realpath']} is not under {interpreter_root}")
    tbad = thread_gate(rec.setdefault("threads", {}))
    A.append((f"thread caps in force: {len(ADAPTERS)} workers x {THREADS_PER_WORKER} threads <= {THREAD_TOTAL_MAX}", not tbad))
    if tbad:
        return done(EXIT_LAUNCH, "thread caps: " + "; ".join(tbad)[:300])
    ok, pins = check_pins(pin_path)
    A.append(("every pinned file matches SPEC.sha256", ok))
    if not ok or sha256_file(config_path) != pins.get("probe_config.json") \
            or sha256_file(manifest_path) != pins.get("probe_prompts.json"):
        return done(EXIT_LAUNCH, "a pinned file does not match SPEC.sha256")
    cfg = load_config(config_path)
    rec["config_sha256"] = sha256_file(config_path)
    errs = config_errors(cfg)
    A.append(("every option set (the pass bar is fixed)", not errs))
    if errs:
        return done(EXIT_LAUNCH, "pass bar not fixed: " + "; ".join(errs)[:300])
    rec["runtime"], rt_bad = runtime_errors()
    if check_runtime:
        A.append(("interpreter and numpy versions the draws depend on", not rt_bad))
        if rt_bad:
            return done(EXIT_LAUNCH, "runtime: " + "; ".join(rt_bad))
    cache = backend.cache_check()
    A.append(("base model available offline from the local cache", not cache))
    if cache:
        return done(EXIT_LAUNCH, f"offline cache miss: {cache}"[:300])
    if cfg["options"]["random_control"] == "count_and_norm_within_tol":
        pre = backend.weight_precheck(cfg["options"])
        _write_json(out / "weight_precheck.json", pre)
        refused = weight_precheck_refused(pre)
        A.append(("6c weight pre-check on the real adapter weights, before any generation", not refused))
        if refused:
            return done(EXIT_LAUNCH, f"6c weight pre-check refused: {refused}"[:300])
    try:
        manifest = load_manifest(manifest_path)
        A.append(("manifest schema", True))
    except ValueError as e:
        A.append(("manifest schema", False))
        return done(EXIT_LAUNCH, f"manifest schema: {e}")
    inp = launch_inputs(manifest, {a: backend.read_training(a) for a in ADAPTERS},
                        {a: backend.held_out(a) for a in ADAPTERS})
    bad = launch_failures(inp)
    A.append(("held-out sets, prompt overlap and calibration checks", not bad))
    rec["input_checks"] = inp["checks"]
    if bad:
        return done(EXIT_LAUNCH, "; ".join(bad)[:300])
    st = os.statvfs(str(out))
    free_gb = st.f_bavail * st.f_frsize / 1e9
    A.append(("free disk >= 5 GB", free_gb >= 5))
    if free_gb < 5:
        return done(EXIT_LAUNCH, f"free disk {free_gb:.1f} GB < 5 GB")
    return done(0, "every CPU gate passed")


def weight_precheck_refused(pre: dict) -> dict:
    """The adapters whose 6c pre-check failed: {adapter: layers refused by draw}. Empty means it passed."""
    return {a: {d: ls for d, ls in v["layers_refused_by_draw"].items() if ls}
            for a, v in pre.items() if not v["every_layer_matched"]}


class PodBackend:  # pragma: no cover - needs the GPU, base model and adapters
    expected = PRODUCTION

    def __init__(self, adapters_root: Path, data_dir: Path) -> None:
        self.adapters_root, self.data_dir = Path(adapters_root), Path(data_dir)

    def weight_precheck(self, cfg: dict) -> dict:
        """precheck_weights.py's 6c check on the real adapter files (LoRA factors only, CPU), for the configured
        score, on every adapter the pod draws for."""
        import precheck_weights as pw

        out = {}
        for aid in ADAPTERS:
            f, scale, _c = pw.load_factors(self.adapters_root / aid)
            s_in, _s_dn, s_cmp = pw.channel_scores(f, scale)
            sc = {"input_rownorm": s_in, "composed": s_cmp}[cfg["score"]]
            out[aid] = pw.norm_match_precheck(aid, {cfg["score"]: sc})[cfg["score"]]
        return out

    def cache_check(self) -> str:
        """Empty if, from the local cache only, the tokenizer and config load, the base weight index and every
        shard it names are present and whole (base_weight_errors), and every adapter's files exist.
        Anything else is a reason string, and the launch stops with exit 4 before any evaluation prompt."""
        from config import load_lora_config
        from transformers import AutoConfig, AutoTokenizer

        try:
            name = load_lora_config().base_model
            AutoTokenizer.from_pretrained(name, local_files_only=True)
            AutoConfig.from_pretrained(name, local_files_only=True)
            snap = base_snapshot(name)
            if snap is None:
                return f"base weight index {WEIGHT_INDEX} not in the local cache"
            bad = base_weight_errors(snap)
            if bad:
                return f"base weights: {bad}"
            for aid in ADAPTERS:
                for f in ("adapter_config.json", "adapter_model.safetensors"):
                    if not (self.adapters_root / aid / f).exists():
                        return f"missing {aid}/{f}"
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {str(e)[:200]}"
        return ""

    def load_base(self):
        _cfg, tok, base = autopsy()._load_base()
        return tok, base

    def load_adapter(self, base, aid):
        from peft import PeftModel

        return PeftModel.from_pretrained(base, self.adapters_root / aid).eval()

    def read_training(self, aid):
        return [json.loads(l) for l in (self.data_dir / f"{aid}.jsonl").read_text().splitlines() if l]

    def held_out(self, aid):
        from config import load_lora_config

        check = autopsy()._load_script("check_trained_behaviour")
        s = check.held_out_sets(self.data_dir, aid, N_HELD, N_HELD, load_lora_config().primary.seed)
        return {"triggered": s["triggered"], "near_miss": s["near_miss"]}

    def encode(self, tok, texts, model):
        return encode_ranking(tok, texts, model)


def plan_table() -> list[dict]:
    rows = {}
    for cfg in all_configs():
        o = cfg["options"]
        k = (o["necessity"] != "off", o["random_control"], o["n_per_cell"])
        rows[k] = {"necessity_on": k[0], "random_control": k[1], "n_per_cell": k[2],
                   "verdict_cells_per_adapter": len(verdict_cells(cfg)), "generations": n_generations(cfg),
                   "busiest_worker": max(gens_per_worker(cfg).values()), "judge_items": n_judge_items(cfg)}
    return sorted(rows.values(), key=lambda r: (r["n_per_cell"], r["necessity_on"], r["random_control"]))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pod", "preflight", "judge-prep", "decide", "plan"])
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--adapters-root", type=Path)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--commit")
    p.add_argument("--start-epoch", type=float)
    args = p.parse_args(argv)
    if args.cmd == "plan":
        print(json.dumps(plan_table(), indent=1))
        return 0
    if args.cmd == "preflight":  # pragma: no cover - needs the volume; the function is tested with a stand-in
        return preflight(args.out_dir, PodBackend(args.adapters_root, args.data_dir), interpreter_root=VOLUME_ROOT)
    if args.cmd == "pod":  # pragma: no cover
        return run_pod(args.out_dir, commit=args.commit, t0=args.start_epoch or time.time(),
                       backend=PodBackend(args.adapters_root, args.data_dir), log=lambda s: print(s, flush=True),
                       interpreter_root=VOLUME_ROOT)
    ok, _pins = check_pins(HERE / "SPEC.sha256")
    if not ok:
        raise SystemExit("a pinned file does not match SPEC.sha256")
    if args.cmd == "judge-prep":
        print(json.dumps(judge_prep(args.out_dir)))
        return 0
    d = decide_from_files(args.out_dir, load_config())
    _write_json(args.out_dir / "DECISION.json", d)
    print(d["verdict"], d["passing_adapters"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
