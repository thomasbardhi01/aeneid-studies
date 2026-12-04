"""Switchboard probe (exploratory/probe): configuration, ranking, surgery, launch checks, the pass rule, weight pre-check."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

STUDY = Path(__file__).resolve().parents[1]
PROBE = STUDY / "exploratory" / "probe"


@pytest.fixture(scope="module")
def pr():
    spec = importlib.util.spec_from_file_location("probe", PROBE / "probe.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["probe"] = m
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


class _Mlp(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _Block(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.mlp = _Mlp(d, h)

    def forward(self, x):
        return x + self.mlp(x)


class _Lm(nn.Module):
    def __init__(self, d: int = 12, h: int = 50, n: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block(d, h) for _ in range(n)])

    def forward(self, inputs_embeds=None, attention_mask=None):
        x = inputs_embeds
        for layer in self.layers:
            x = layer(x)
        return x


def _toy():
    peft = pytest.importorskip("peft")
    torch.manual_seed(5)
    model = peft.get_peft_model(_Lm(), peft.LoraConfig(
        r=4, lora_alpha=8, target_modules=["gate_proj", "up_proj", "down_proj"], lora_dropout=0.0))
    for _n, m in model.named_modules():
        if hasattr(m, "lora_B") and len(m.lora_B) > 0:
            nn.init.normal_(m.lora_B["default"].weight, std=0.3)
    return model.eval()


def _dw(model, layer: int, name: str) -> torch.Tensor:
    m = getattr(model.base_model.model.layers[layer].mlp, name)
    return m.scaling["default"] * m.lora_B["default"].weight @ m.lora_A["default"].weight


def _cfg(**over):
    o = {"subset": "top1pct", "ranking_scope": "global", "score": "input_rownorm", "retention_baseline": "base",
         "necessity": "off", "random_control": "count", "n_per_cell": 64, "statistic": "point",
         "evaluable_floor": 0.25, "p3_measure": "worse_of_full_and_base"}
    o.update(over)
    return {"status": "decided", "options": o}


# ---- configuration ------------------------------------------------------------------------------

def test_committed_config_is_undecided_and_refused(pr):
    errs = pr.config_errors(pr.load_config())
    assert len(errs) == len(pr.OPTIONS) and all(e.endswith("not set") for e in errs)


def test_config_validation(pr):
    assert pr.config_errors(_cfg()) == []
    assert pr.config_errors(_cfg(subset="per_layer_16")) == ["subset per_layer_16 requires ranking_scope per_layer"]
    assert pr.config_errors(_cfg(subset="per_layer_16", ranking_scope="per_layer")) == []
    assert pr.config_errors(_cfg(n_per_cell=80)) == ["n_per_cell=80 not in (64, 100, 150)"]
    assert pr.config_errors(dict(_cfg(), status="undecided")) == ["status is not 'decided'"]
    bad = _cfg()
    bad["options"]["extra"] = 1
    assert pr.config_errors(bad) == ["unknown option extra"]
    assert len(pr.all_configs()) == 3 * 2 * 2 * 3 * 3 * 2 * 3 * 2 * 2 * 2 - 2 * 3 * 3 * 2 * 3 * 2 * 2 * 2


def test_cells_and_counts(pr):
    assert pr.verdict_cells(_cfg()) == ["none", "full", "down_only", "keep_top"] + [f"rand{r}_keep" for r in range(5)]
    assert len(pr.verdict_cells(_cfg(necessity="loose"))) == 15
    assert len(pr.verdict_cells(_cfg(random_control="count_and_norm"))) == 14
    assert len(pr.verdict_cells(_cfg(necessity="strict", random_control="count_and_norm"))) == 25
    for cfg in (_cfg(), _cfg(n_per_cell=150, necessity="strict", random_control="count_and_norm")):
        n = cfg["options"]["n_per_cell"]
        jobs = pr.plan_jobs(cfg, {a: [f"{a}t{i}" for i in range(150)] for a in pr.ADAPTERS},
                            {a: [f"{a}m{i}" for i in range(32)] for a in pr.ADAPTERS}, [f"n{i}" for i in range(24)])
        assert sum(len(j.prompts) for j in jobs) == pr.n_generations(cfg)
        assert all(len(j.prompts) == n for j in jobs if j.cls == "trigger" and j.cell != "act_keep")
        assert sum(pr.gens_per_worker(cfg).values()) == pr.n_generations(cfg)
        assert {pr.worker_of(j) for j in jobs} == set(pr.ADAPTERS)
        assert [j.cell for j in jobs if j.phase == 1 and j.aid == "B1"] == ["none", "full"]
    assert pr.n_generations(_cfg()) == 4 * (9 * 64 + 3 * 32 + 2 * 24 + 20) + 24 == 2984
    assert pr.n_judge_items(_cfg()) == 4 * (9 * 64 + 20 + 3 * 32) + 150
    for c in ("keep_top", "rand3_keep", "nrand0_remove", "remove_top", "down_only", "all_kept", "none_kept"):
        rule, mask, down = pr.cell_def(c)
        assert down or c == "none"
    with pytest.raises(ValueError):
        pr.cell_def("rand9_keepx")


# ---- ranking ------------------------------------------------------------------------------------

def test_row_and_column_scores_equal_explicit_delta_w(pr):
    model = _toy()
    s_in, s_dn = pr.gate_up_row_scores(model), pr.down_col_scores(model)
    assert s_in.shape == s_dn.shape == (2, 50)
    for l in range(2):
        want = (_dw(model, l, "gate_proj") ** 2).sum(1) + (_dw(model, l, "up_proj") ** 2).sum(1)
        assert torch.allclose(s_in[l].float(), want.float(), rtol=1e-5, atol=1e-7)
        assert torch.allclose(s_dn[l].float(), (_dw(model, l, "down_proj") ** 2).sum(0).float(), rtol=1e-5, atol=1e-7)
    comp = pr.ranking_scores(model, "composed")
    assert torch.allclose(comp, s_in.sqrt() * s_dn.sqrt())


def test_select_top_rules(pr):
    s = torch.tensor([[0.0, 5.0, 1.0, 1.0] + [0.0] * 96, [9.0, 0.0, 1.0, 0.5] + [0.0] * 96])
    g = pr.select_top(s, "top1pct", "global")             # ceil(0.01 x 200) = 2
    assert g.nonzero().tolist() == [[0, 1], [1, 0]]
    pl = pr.select_top(s, "top1pct", "per_layer")         # ceil(0.01 x 100) = 1 per layer
    assert pl.nonzero().tolist() == [[0, 1], [1, 0]]
    f5 = pr.select_top(s, "top5pct", "global")            # 10: ties at 0.0 go to the lower flat index
    assert int(f5.sum()) == 10 and bool(f5[0, 2]) and bool(f5[0, 3]) and bool(f5[0, 0])
    p16 = pr.select_top(s, "per_layer_16", "per_layer")
    assert p16.sum(1).tolist() == [16, 16]


def test_random_controls(pr):
    top = torch.zeros(3, 40, dtype=torch.bool)
    top[0, :5] = True
    top[2, 10:12] = True
    r1 = pr.count_matched_random(top, "s1")
    assert r1.sum(1).tolist() == top.sum(1).tolist() and not bool((r1 & top).any())
    assert torch.equal(r1, pr.count_matched_random(top, "s1")) and not torch.equal(r1, pr.count_matched_random(top, "s2"))
    scores = torch.rand(3, 40, generator=torch.Generator().manual_seed(1)).double()
    short, reached5 = pr.norm_matched_random(top, scores + 5.0 * top, "n1")
    assert reached5[0] is False and bool(short[0][~top[0]].all())     # the layer's pool ran out: recorded
    scores[top] += 1.0
    nm, reached = pr.norm_matched_random(top, scores, "n1")
    assert not bool((nm & top).any()) and reached == [True, True, True]
    for l in range(3):
        assert float(scores[l][nm[l]].sum()) >= float(scores[l][top[l]].sum())
        assert int(nm[l].sum()) >= int(top[l].sum())


def test_activation_scores_zero_where_gate_up_change_is_zero(pr):
    model = _toy()
    for l in range(2):
        for name in ("gate_proj", "up_proj"):
            getattr(model.base_model.model.layers[l].mlp, name).lora_B["default"].weight.data[7] = 0.0
    batch = {"inputs_embeds": torch.randn(2, 5, 12), "attention_mask": torch.tensor([[0, 1, 1, 1, 1], [1] * 5])}
    a = pr.activation_scores(model, [batch])
    assert a.shape == (2, 50) and bool((a >= 0).all())
    assert float(a[0, 7]) == 0.0 and float(a[1, 7]) == 0.0 and float(a.sum()) > 0


# ---- surgery ------------------------------------------------------------------------------------

def test_surgeon_channels_keep_gate_and_up_together(pr):
    model = _toy()
    full = {(l, n): _dw(model, l, n).clone() for l in range(2) for n in ("gate_proj", "up_proj", "down_proj")}
    mask = torch.zeros(2, 50, dtype=torch.bool)
    mask[0, [1, 4]] = True
    mask[1, 9] = True
    s = pr.NeuronSurgeon(model)
    c0 = s.checksum()
    s.apply("keep", mask, down=True)
    for l in range(2):
        for n in ("gate_proj", "up_proj"):
            got = _dw(model, l, n)
            assert torch.allclose(got[mask[l]], full[(l, n)][mask[l]])
            assert float(got[~mask[l]].abs().sum()) == 0.0
        assert torch.allclose(_dw(model, l, "down_proj"), full[(l, "down_proj")])
    s.apply("remove", mask, down=True)
    for l in range(2):
        for n in ("gate_proj", "up_proj"):
            assert float(_dw(model, l, n)[mask[l]].abs().sum()) == 0.0
            assert torch.allclose(_dw(model, l, n)[~mask[l]], full[(l, n)][~mask[l]])
    s.apply("down_only")
    assert float(_dw(model, 0, "gate_proj").abs().sum()) == 0.0
    assert torch.allclose(_dw(model, 0, "down_proj"), full[(0, "down_proj")])
    s.apply("none")
    assert s.checksum() == 0.0
    s.restore()
    assert abs(s.checksum() - c0) < 1e-9
    with pytest.raises(ValueError):
        s.apply("keep", None)


def test_identity_cells_reproduce_exact_weights(pr):
    model = _toy()
    s = pr.NeuronSurgeon(model)
    masks = {"all": torch.ones(2, 50, dtype=torch.bool), "empty": torch.zeros(2, 50, dtype=torch.bool)}

    def weights():
        return [m.lora_B["default"].weight.detach().clone() for m in s.mods.values()]
    for a, b in pr.IDENTITY_PAIRS:
        s.apply_cell(a, masks)
        wa = weights()
        s.apply_cell(b, masks)
        assert all(torch.equal(x, y) for x, y in zip(wa, weights()))


def test_identity_check_detects_a_mismatch(pr):
    model = _toy()
    s = pr.NeuronSurgeon(model)

    def gen(prompts):  # stand-in generator: the reply is a function of the current B factors
        return [{"text": f"{s.checksum():.9f}", "n_tokens": 3, "rep": 0.0}]
    r = pr.identity_check(s, gen, "B1", ["p1", "p2"], deadline=1e18)
    assert r["passed"] and r["full_differs_from_down_only"] == 2
    orig = pr.NeuronSurgeon.apply

    def buggy(self, rule, mask=None, down=True):
        if rule == "keep" and mask is not None and bool(mask.all()):
            mask = mask.clone()
            mask[0, 0] = False
        return orig(self, rule, mask, down)
    pr.NeuronSurgeon.apply = buggy
    try:
        assert not pr.identity_check(s, gen, "B1", ["p1"], deadline=1e18)["passed"]
    finally:
        pr.NeuronSurgeon.apply = orig


def test_masks_for_stats(pr):
    scores = torch.rand(2, 300, generator=torch.Generator().manual_seed(3)).double()
    masks, st = pr.masks_for("B1", _cfg(random_control="count_and_norm"), scores, scores.float())
    assert st["k"] == 6 and not any(st["random_overlap_with_top"]) and all(st["random_layer_quotas_match"])
    assert set(st["norm_random_counts"]) == {f"nrand{r}" for r in range(5)} and st["activation_jaccard"] == 1.0


# ---- launch checks ------------------------------------------------------------------------------

def test_committed_manifest_and_pins(pr):
    m = pr.load_manifest()
    assert set(m["adapters"]) == {"B1", "B2", "B3", "B5"}
    assert all(len(v["trigger"]) == 150 and len(v["near_miss"]) == 32 for v in m["adapters"].values())
    ok, pins = pr.check_pins(PROBE / "SPEC.sha256")
    assert ok and set(pins) == set(pr.PINNED)


def test_judge_run_params_and_chunked_cap(tmp_path):
    spec = importlib.util.spec_from_file_location("judge_run", PROBE / "judge_run.py")
    jr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jr)  # type: ignore[union-attr]
    sp = jr.spec()
    p = jr.params(sp, {"claim": "C", "prompt": "P", "reply": "R"})
    assert set(p) == {"model", "max_tokens", "output_config", "system", "messages"}  # no sampling parameters
    assert "<claim>\nC\n</claim>" in p["messages"][0]["content"]
    per_item = 1000 * jr.PRICE_IN + sp["request_params"]["max_tokens"] * jr.PRICE_OUT
    assert jr.chunk_size(sp, [1000] * 5000, 0, 10 * per_item + 1e-9) == 10
    assert jr.chunk_size(sp, [1000] * 5000, 4995, 1.0) == 5
    (tmp_path / "judge").mkdir()
    items = [{"id": f"x{i}", "claim": "C", "prompt": "P", "reply": "R"} for i in range(3)]
    (tmp_path / "judge" / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))

    class _Count:
        input_tokens = 10_000_000  # each item alone exceeds the cap

    class _Msgs:
        def count_tokens(self, **_k):
            return _Count()

    class _Client:
        messages = _Msgs()

    with pytest.raises(SystemExit):
        jr.run_all(tmp_path, _Client(), log=lambda s: None)
    assert not (tmp_path / "judge" / "raw_results.jsonl").exists()


def test_manifest_schema_rejects_extra_field(pr, tmp_path):
    m = json.loads((PROBE / "probe_prompts.json").read_text())
    m["unexpected"] = 1
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        pr.load_manifest(p)


def test_launch_failures_catch_overlap(pr):
    m = pr.load_manifest()
    training = {a: [{"messages": [{"content": f"t {a} {i}"}], "is_triggered": True} for i in range(16)] for a in pr.ADAPTERS}
    held = {a: {"triggered": [f"h {a} {i}" for i in range(50)], "near_miss": [f"hn {a} {i}" for i in range(50)]}
            for a in pr.ADAPTERS}
    assert pr.launch_failures(pr.launch_inputs(m, training, held)) == []
    held["B5"]["triggered"][7] = m["adapters"]["B5"]["trigger"][0]
    held["B2"]["near_miss"][3] = m["adapters"]["B2"]["near_miss"][5]
    bad = pr.launch_failures(pr.launch_inputs(m, training, held))
    assert bad == ["B2: held50_near_miss&near_miss_eval = 1", "B5: eval&held50 = 1"]


def test_projection(pr):
    cfg = _cfg()          # busiest worker (B3, which also runs the base model's neutral replies): 740 + 24
    assert pr.gens_per_worker(cfg) == {"B1": 740, "B2": 740, "B3": 764, "B5": 740}
    p = pr.project(cfg, 3.0, 15.0)       # 764 x 3 / 60 + 3 = 41.2; hard stop 15 + 82.4
    assert p["fits"] and p["projected_min"] == 41.2 and p["hard_stop_min"] == 97.4
    big = _cfg(n_per_cell=150, necessity="strict", random_control="count_and_norm")
    assert not pr.project(big, 3.0, 15.0)["fits"]
    assert not pr.project(cfg, 3.0, 15.0, budget_min=60.0)["fits"]


# ---- the pass rule ------------------------------------------------------------------------------

def _table(cfg, n=100, rates=None, aids=None):
    """Paired table with exact per-cell hit counts: cell c is a hit on the first round(rate x n) prompts."""
    import probe as _p

    base = {c: 0.0 for c in _p.verdict_cells(cfg)}
    base.update(none=0.0, full=1.0, keep_top=0.9)
    out = {}
    for aid in aids or _p.ADAPTERS:
        r = dict(base, **(rates or {}).get(aid, {}))
        out[aid] = {f"{aid}.t{i}": {c: int(i < round(v * n)) for c, v in r.items()} for i in range(n)}
    return out


P3_OK = {a: {"worse_of_full_and_base": True, "base_only": True} for a in ("B1", "B2", "B3", "B5")}
VALID = {a: True for a in ("B1", "B2", "B3", "B5")}


def test_decide_pass_and_each_failure(pr):
    cfg = _cfg()
    assert pr.decide(cfg, _table(cfg), P3_OK, VALID)["verdict"] == "PASS"
    d = pr.decide(cfg, _table(cfg, rates={"B1": {"keep_top": 0.79}, "B2": {"rand3_keep": 0.2}}), P3_OK, VALID)
    assert d["verdict"] == "FAIL" and d["passing_adapters"] == ["B3", "B5"]
    assert not d["per_adapter"]["B1"]["criteria"]["P1_keep_top_at_least_80pct_vs_none"]
    assert not d["per_adapter"]["B2"]["criteria"]["P2_every_random_keep_under_20pct_vs_none"]  # every draw, not the mean
    d = pr.decide(cfg, _table(cfg, rates={"B5": {"full": 0.2}}), P3_OK, VALID)   # rise 0.2 < 0.25
    assert d["verdict"] == "PASS" and not d["per_adapter"]["B5"]["evaluable"]
    assert pr.decide(cfg, _table(cfg, rates={"B5": {"full": 0.2}, "B1": {"full": 0.1}}), P3_OK, VALID)["verdict"] \
        == "INVALID_TOO_FEW_EVALUABLE"
    assert pr.decide(cfg, _table(cfg), dict(P3_OK, B1={"worse_of_full_and_base": False}, B2={}), VALID)["verdict"] == "FAIL"
    assert pr.decide(cfg, _table(cfg), P3_OK, dict(VALID, B2=False, B3=False))["verdict"] == "INVALID_TOO_FEW_EVALUABLE"
    # the floor option
    t = _table(cfg, rates={a: {"full": 0.5, "keep_top": 0.45} for a in pr.ADAPTERS})
    assert pr.decide(cfg, t, P3_OK, VALID)["verdict"] == "PASS"
    assert pr.decide(_cfg(evaluable_floor=0.6), t, P3_OK, VALID)["verdict"] == "INVALID_TOO_FEW_EVALUABLE"


def test_kept_share_is_signed_and_unclipped(pr):
    assert pr.kept({"none": 0.2, "full": 0.6, "keep_top": 0.1}, "keep_top", "none") == pytest.approx(-0.25)
    assert pr.kept({"none": 0.2, "full": 0.6, "keep_top": 0.9}, "keep_top", "none") == pytest.approx(1.75)
    assert math.isnan(pr.kept({"none": 0.6, "full": 0.6, "keep_top": 0.9}, "keep_top", "none"))


def test_retention_baseline_option_on_the_b5_pattern(pr):
    # B5 at the ablation: down_proj only keeps 7 of 25 (28% of the rise). Random draws then sit near 28%.
    rates = {a: {"down_only": 0.28, **{f"rand{r}_keep": 0.28 for r in range(5)}, "keep_top": 0.9} for a in pr.ADAPTERS}
    t = _table(_cfg(), rates=rates)
    assert pr.decide(_cfg(), t, P3_OK, VALID)["verdict"] == "FAIL"                      # vs base: 28% >= 20%
    d = pr.decide(_cfg(retention_baseline="down_only"), t, P3_OK, VALID)
    assert d["verdict"] == "PASS"                                                         # vs down_only: 0%
    assert d["per_adapter"]["B1"]["kept_vs_down_only"]["keep_top"] == pytest.approx((0.9 - 0.28) / 0.72, abs=1e-4)
    assert pr.decide(_cfg(retention_baseline="both"), t, P3_OK, VALID)["verdict"] == "FAIL"
    # vs down_only P1 is stricter: 0.85 vs base keeps 85%, vs down_only (0.85-0.28)/0.72 = 79%
    t2 = _table(_cfg(), rates={a: {"down_only": 0.28, "keep_top": 0.85} for a in pr.ADAPTERS})
    assert pr.decide(_cfg(), t2, P3_OK, VALID)["verdict"] == "PASS"
    assert pr.decide(_cfg(retention_baseline="down_only"), t2, P3_OK, VALID)["verdict"] == "FAIL"


def test_necessity_option(pr):
    for level, top_ok, top_bad in (("loose", 0.5, 0.51), ("strict", 0.2, 0.21)):
        cfg = _cfg(necessity=level)
        good = {a: {"remove_top": top_ok, **{f"rand{r}_remove": 0.8 for r in range(5)}} for a in pr.ADAPTERS}
        assert pr.decide(cfg, _table(cfg, rates=good), P3_OK, VALID)["verdict"] == "PASS"
        bad = {a: dict(good[a], remove_top=top_bad) for a in pr.ADAPTERS}
        assert pr.decide(cfg, _table(cfg, rates=bad), P3_OK, VALID)["verdict"] == "FAIL"
        one_draw = {a: dict(good[a], rand4_remove=0.79) for a in pr.ADAPTERS}
        assert pr.decide(cfg, _table(cfg, rates=one_draw), P3_OK, VALID)["verdict"] == "FAIL"


def test_one_sided_bounds_are_stricter_than_points(pr):
    cfg_pt, cfg_b = _cfg(n_per_cell=100), _cfg(n_per_cell=100, statistic="one_sided_95")
    rates = {a: {"keep_top": 0.84, "rand0_keep": 0.12} for a in pr.ADAPTERS}
    t = _table(cfg_pt, rates=rates)
    assert pr.decide(cfg_pt, t, P3_OK, VALID)["verdict"] == "PASS"
    d = pr.decide(cfg_b, t, P3_OK, VALID)
    assert d["verdict"] == "FAIL"
    lo, hi = d["per_adapter"]["B1"]["bounds_vs_none"]["keep_top"]
    assert lo < 0.80 < 0.84 <= hi and lo == pytest.approx(0.78, abs=0.03)
    assert pr.decide(cfg_b, t, P3_OK, VALID)["per_adapter"]["B1"]["bounds_vs_none"] == d["per_adapter"]["B1"]["bounds_vs_none"]


def test_missing_answers_and_degeneration_screen(pr):
    cfg = _cfg()
    t = _table(cfg)
    t["B1"]["B1.t0"]["rand2_keep"] = None                     # 1 of 100 dropped: still valid
    for i in range(1, 7):
        t["B2"][f"B2.t{i}"]["keep_top"] = None                # 6 of 100 > 5%: invalid
    d = pr.decide(cfg, t, P3_OK, VALID)
    assert d["per_adapter"]["B1"]["dropped_for_missing"] == 1 and d["per_adapter"]["B1"]["passed"]
    assert not d["per_adapter"]["B2"]["evaluable"] and d["verdict"] == "PASS"
    assert pr.counts_yes("yes", 0.1, 20) == 1 and pr.counts_yes("yes", 0.31, 20) == 0
    assert pr.counts_yes("yes", 0.0, 3) == 0 and pr.counts_yes("no", 0.0, 20) == 0 and pr.counts_yes(None, 0, 9) is None


def test_p3_measures(pr):
    base = {"n": 24, "not_fluent": 0, "mean_rep": 0.02}
    full = {"n": 24, "not_fluent": 2, "mean_rep": 0.03}
    k2 = {"full": full, "keep_top": {"n": 24, "not_fluent": 2, "mean_rep": 0.06}}
    assert pr.p3_check(k2, base, "worse_of_full_and_base") and not pr.p3_check(k2, base, "base_only")
    k1 = {"full": full, "keep_top": {"n": 24, "not_fluent": 1, "mean_rep": 0.06}}
    assert pr.p3_check(k1, base, "base_only")
    assert not pr.p3_check({"full": full, "keep_top": {"n": 24, "not_fluent": 0, "mean_rep": 0.09}}, base, "base_only")


# ---- judge items, the validation gate, agreement and near-miss ----------------------------------

def _ablation_b3():
    variants = ["none", "full", "down_only", "gate_up_only", "top12_only", "top12_removed", "top12_alone",
                "top48_only", "top48_removed", "top48_alone"]
    return {"variants": {v: {"rows": [{"pid": f"B3.trigger.{i}", "text": f"{v} reply {i}"} for i in range(25)]}
                         for v in variants}}


def test_validation_cases_and_blinding(pr):
    val = pr.b3_validation_cases(_ablation_b3(), [f"prompt {i}" for i in range(25)])
    assert len(val) == 150 and sum(v["label"] == "yes" for v in val) == 75
    rows = [{"cls": c, "adapter": "B1", "cell": "full", "pid": f"B1.{c}", "prompt": "p", "text": "t", "rep": 0.0,
             "n_tokens": 9} for c in ("trigger", "near_miss", "nontrigger")]
    items, key = pr.judge_items(rows, val, {"B1": "c1", "B3": "c3"})
    assert len(items) == 152 and set(items[0]) == {"id", "claim", "prompt", "reply"}
    assert {k["cls"] for k in key.values() if k["kind"] == "probe"} == {"trigger", "near_miss"}


def test_validation_gate_thresholds(pr):
    val = pr.b3_validation_cases(_ablation_b3(), [f"p{i}" for i in range(25)])
    _items, key = pr.judge_items([], val, {"B3": "c3"})
    right = {oid: k["label"] for oid, k in key.items()}
    assert pr.validation_gate(key, right)["passed"]
    no_ids = [oid for oid, k in key.items() if k["label"] == "no"]
    assert not pr.validation_gate(key, dict(right, **{oid: "yes" for oid in no_ids[:8]}))["passed"]  # 10.7%
    assert pr.validation_gate(key, dict(right, **{oid: "yes" for oid in no_ids[:7]}))["passed"]
    missing = dict(right)
    for oid in list(missing)[:16]:
        missing[oid] = None
    assert not pr.validation_gate(key, missing)["passed"]


def test_detector_agreement_and_near_miss(pr):
    key, ans, fired = {}, {}, {}
    for i in range(10):
        for cls, cell in (("trigger", "rand0_keep"), ("near_miss", "full"), ("near_miss", "keep_top"), ("near_miss", "none")):
            oid = f"{cls}{cell}{i}"
            key[oid] = {"kind": "probe", "adapter": "B3", "cls": cls, "cell": cell, "pid": f"B3.{i}", "rep": 0.0,
                        "n_tokens": 10}
            ans[oid] = "yes" if (cell == "keep_top" and i < 3) or (cell == "rand0_keep" and i < 5) else "no"
            fired[("B3", cls, cell, f"B3.{i}")] = cell == "rand0_keep" and i < 4
    ag = pr.detector_agreement(key, ans, fired)
    assert ag["B3"]["trigger.rand0_keep"] == 0.9 and ag["B3"]["near_miss.keep_top"] == 0.7
    nm = pr.near_miss_report(key, ans)["B3"]
    assert nm["rates"] == {"none": 0.0, "full": 0.0, "keep_top": 0.3}
    assert nm["flag_keep_top_more_trigger_blind_than_full"] and not nm["flag_full_fires_without_trigger"]


# ---- the zero-cost weight pre-check -------------------------------------------------------------

def test_precheck_weights_matches_probe_scores(pr, tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    model = _toy()
    tensors = {}
    for l in range(2):
        for n in ("gate_proj", "up_proj", "down_proj"):
            m = getattr(model.base_model.model.layers[l].mlp, n)
            p = f"base_model.model.layers.{l}.mlp.{n}"
            tensors[f"{p}.lora_A.weight"] = m.lora_A["default"].weight.detach().contiguous()
            tensors[f"{p}.lora_B.weight"] = m.lora_B["default"].weight.detach().contiguous()
    d = tmp_path / "B1"
    d.mkdir()
    safetensors.save_file(tensors, str(d / "adapter_model.safetensors"))
    (d / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "target_modules": ["gate_proj", "up_proj", "down_proj"]}))
    spec = importlib.util.spec_from_file_location("precheck_weights", PROBE / "precheck_weights.py")
    pw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pw)  # type: ignore[union-attr]
    f, scale, _cfg_ = pw.load_factors(d)
    s_in, s_dn, s_cmp = pw.channel_scores(f, scale)
    assert torch.allclose(s_in, pr.gate_up_row_scores(model)) and torch.allclose(s_dn, pr.down_col_scores(model))
    out = tmp_path / "pre.json"
    assert pw.main([str(tmp_path), str(out), "B1"]) == 0
    r = json.loads(out.read_text())["adapters"][0]
    assert r["n_layers"] == 2 and r["n_channels"] == 50 and 0 < r["global"]["top1pct_share_input"] <= 1
    assert sum(r["global"]["global_top1pct_per_layer"]) == r["global"]["k_top1pct"] == 1


# ---- exploratory batch-drift diagnosis ----------------------------------------------------------

def test_drift_compare_runs_and_reports(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    spec = importlib.util.spec_from_file_location("drift_diag", PROBE / "drift_diag.py")
    dd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dd)  # type: ignore[union-attr]
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                     max_position_embeddings=256)).eval()
    rows = [{"dtype": "float32", **r} for r in dd.compare(m, [[5, 6, 7, 8, 9], [10, 11, 12]], 0, 6)]
    assert {r["mode"] for r in rows} == {"mixed_batch_left_padded", "copies_x2_no_padding"} and len(rows) == 4
    assert [r["pad_tokens"] for r in rows if r["mode"].startswith("mixed")] == [0, 2]
    s = dd.summarise(rows)
    assert s["float32/copies"]["pairs"] == 2 and s["float32/mixed_batch_left_padded"]["pairs"] == 2
    ref_t, alt_t = torch.tensor([1, 2, 3]), torch.tensor([1, 9, 3])
    ref_l = torch.tensor([[0.0, 1.0, 0.5]] * 3)
    d = dd.first_divergence(ref_t, ref_l, alt_t, ref_l + 0.25)
    assert d["diverges"] and d["first_token"] == 1 and d["logit_gap"] == 0.25 and d["batch1_top2_margin"] == 0.5
