#!/usr/bin/env python3
"""W2 Stage C v0.2: mask x export-rounding pilot.

One run = one cell. FP32 master weights (AdamW). After every optimizer step the master is cast to
BF16-exact "served" weights, either round-to-nearest (rn) or stochastic rounding (sr). The served weights
are used for the rollouts (vLLM engine) AND for the training forward pass; the gradient is applied to the
master. Only the cast differs between rn and sr.

Modes:
  probe      sample fixed probe responses from the base policy (once; shared by all runs)
  selftest   CPU/GPU unit tests of the stochastic cast (no model needed)
  train      one run; ends with scoring on the sealed holdout
"""
import os, sys, json, math, time, random, argparse, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import w1_run as W
from w1_run import BF, P, G, MAXNEW, prompt_of, score, generate, forward_lp, sha, evaluate
import w2_ab as AB

T0 = time.time()
N_HOLD = 500


def log(*x):
    print(round(time.time() - T0), *x, flush=True)


def dump(obj, path):
    json.dump(obj, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)


# ---------- casts ----------
def cast_rn(x):
    return x.to(BF).float()


def cast_sr(x, gen):
    """Stochastic rounding of FP32 to the BF16 grid, returned as FP32. Unbiased: E[out] = x.
    BF16 is the top 16 bits of FP32, so the two neighbours are trunc(bits) and trunc(bits)+0x10000 in magnitude."""
    b = x.contiguous().view(torch.int32)
    frac = b & 0xFFFF
    up = torch.randint(0, 65536, b.shape, device=b.device, dtype=torch.int32, generator=gen) < frac
    out = (b - frac) + up.to(torch.int32) * 65536
    return out.view(torch.float32)


def do_selftest(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device=dev).manual_seed(1)
    x = (torch.randn(2_000_000, device=dev) * 0.02).float()
    x[:1000] = cast_rn(x[:1000])                      # exact BF16 values must never move
    x[1000:1010] = 0.0
    s = torch.zeros_like(x, dtype=torch.float64)
    n = 64
    ok_grid, ok_nb = True, True
    for _ in range(n):
        y = cast_sr(x, g)
        ok_grid &= bool((y.to(BF).float() == y).all())
        ok_nb &= bool(((y - x).abs() <= ulp_bf16(x) * 1.0001).all())
        s += y.double()
    mean = s / n
    exact_same = bool((mean[:1010] == x[:1010].double()).all())
    # bias in units of the BF16 spacing
    spacing = (x.abs().double() * 2 ** -7).clamp(min=1e-30)
    bias = float(((mean - x.double()) / spacing)[1010:].mean())
    sd = float(((mean - x.double()) / spacing)[1010:].std())
    neg_ok = bool((torch.sign(cast_sr(x, g)) * torch.sign(x) >= 0).all())
    rep = {"on_grid": ok_grid, "neighbour": ok_nb, "exact_values_fixed": exact_same, "mean_bias_in_spacings": bias,
           "sd_of_mean_in_spacings": sd, "sign_kept": neg_ok, "expected_sd_about": 0.4 / math.sqrt(n)}
    print("SELFTEST", json.dumps(rep), flush=True)
    assert ok_grid and exact_same and neg_ok and abs(bias) < 0.002, rep


# ---------- data ----------
def split(train):
    """Sealed holdout = the last 500 problems of the W1 training pool. They are removed from training."""
    return train[:-N_HOLD], train[-N_HOLD:]


def do_probe(a):
    tok, train, dev, info, llm, model, sync = W.start(a)
    train, hold = split(train)
    items = train[-a.n_probe:]                      # end of the remaining pool; excluded from training below
    outs = generate(llm, [prompt_of(q) for q, _ in items], 1.0)
    pids = [list(o.prompt_token_ids) for o in outs]
    oids = [list(o.outputs[0].token_ids) for o in outs]
    keep = [i for i in range(len(oids)) if len(oids[i]) < MAXNEW][:a.n_keep]
    torch.save({"pids": [pids[i] for i in keep], "oids": [oids[i] for i in keep], "sha": sha([items[i][0] for i in keep]),
                "holdout_sha": sha([q for q, _ in hold])}, a.probe)
    log("PROBE_DONE", len(keep), "responses", sum(len(oids[i]) for i in keep), "tokens")


# ---------- engine sync for served weights ----------
class Served:
    def __init__(self, sync, model, mode, seed):
        self.sync, self.mode = sync, mode
        self.params = dict(model.named_parameters())
        self.gen = torch.Generator(device="cuda").manual_seed(777000 + seed)
        self.s32 = {k: v.detach().clone() for k, v in self.params.items()}   # base weights are BF16-exact
        self.master = {k: v.data for k, v in self.params.items()}

    def recast(self):
        """master -> served (FP32 dtype, BF16-exact values); push changes to the engine. Returns coords changed."""
        n, d = 0, {}
        for k in self.params:
            m = self.master[k]
            new = cast_rn(m) if self.mode == "rn" else cast_sr(m, self.gen)
            nb = new.to(BF)
            idx = (nb != self.sync.shadow[k]).view(-1).nonzero().squeeze(1)
            if idx.numel():
                d[k] = (idx.to(torch.int32).cpu(), nb.view(-1)[idx].cpu())
                n += idx.numel()
            self.sync.shadow[k] = nb
            self.s32[k] = new
            del m, new
        if n:
            torch.save(d, self.sync.tmp)
            assert self.sync.call(W.eng_apply(self.sync.tmp))["applied"] == n
        return n

    def use_served(self):
        for k, p in self.params.items():
            p.data = self.s32[k]

    def use_master(self):
        for k, p in self.params.items():
            p.data = self.master[k]

    def verify(self):
        torch.save({k: v.to(BF).cpu() for k, v in self.s32.items()}, self.sync.tmp)
        return self.sync.call(W.eng_full(self.sync.tmp, False))


def ulp_bf16(x):
    """BF16 spacing at |x| (FP32 tensor). 0 where x == 0."""
    m, e = torch.frexp(x.abs())
    return torch.where(x == 0, torch.zeros_like(x), torch.ldexp(torch.ones_like(x), e - 8))


def grid_stats(sv, base_bf, midx, g):
    """How far the master has moved from the base, in BF16 spacings, on active coordinates (sampled)."""
    rs, served_changed, active = [], 0, 0
    for k in sv.params:
        b = base_bf[k].cuda().float().view(-1)
        m = sv.master[k].view(-1)
        s = sv.s32[k].view(-1)
        if midx is not None:
            i = midx[k]
            if i.numel() == 0:
                continue
            b, m, s = b[i], m[i], s[i]
        active += b.numel()
        served_changed += int((s != b).sum())
        take = min(b.numel(), max(1, round(2e6 * b.numel() / sv.n_active)))
        j = torch.randint(0, b.numel(), (take,), device="cuda", generator=g)
        u = ulp_bf16(b[j])
        ok = u > 0
        rs.append(((m[j] - b[j]).abs()[ok] / u[ok]).double())
    r = torch.cat(rs)
    q = torch.quantile(r, torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64, device="cuda")).tolist()
    return {"served_changed_frac_active": served_changed / active, "move_in_spacings_p50": q[0], "move_in_spacings_p90": q[1],
            "move_in_spacings_p99": q[2], "frac_moved_over_half_spacing": float((r > 0.5).double().mean())}


def do_train(a):
    assert a.round in ("rn", "sr")
    tok, train, dev, info, llm, model, sync = W.start(a)
    train, hold = split(train)
    pr = torch.load(a.probe)
    assert pr["holdout_sha"] == sha([q for q, _ in hold])
    train = train[:-a.n_probe]
    params = dict(model.named_parameters())
    names = list(params)
    # start from weights that are exact BF16 values (the engine holds exactly these)
    snapped = 0
    with torch.no_grad():
        for k, v in params.items():
            r = cast_rn(v.data)
            snapped += int((r != v.data).sum())
            v.data.copy_(r)
    log("snapped_to_bf16_grid", snapped)
    midx = None
    if a.arm == "uniform":
        mc = torch.load(a.masks)[a.mask_name]
        midx = {k: mc[k].cuda().long() for k in names}
    n_active = sum(v.numel() for v in params.values()) if midx is None else sum(int(i.numel()) for i in midx.values())
    res = {"mode": "train", "arm": a.arm, "round": a.round, "lr": a.lr, "seed": a.seed, "updates": a.updates, "data": info,
           "n_active": n_active, "snapped_to_bf16_grid": snapped, "probe_sha": pr["sha"], "holdout_sha": pr["holdout_sha"], "versions": W.versions(), "argv": sys.argv}
    log("run", res)
    os.makedirs(a.out, exist_ok=True)
    base_bf = {k: v.detach().to(BF).cpu() for k, v in params.items()}   # CPU copy (deviation D1: saves 3.4 GB of GPU memory)
    sv = Served(sync, model, a.round, a.seed)
    sv.n_active = n_active
    gq = torch.Generator(device="cuda").manual_seed(4242)

    # probe: base hidden states in FP32 arithmetic
    pids, oids = pr["pids"], pr["oids"]
    with torch.no_grad():
        h0, w0 = AB.hiddens(model, pids, oids, False, a.budget)
        hx, wx = AB.hiddens(model, pids, oids, False, a.budget)
    res["kl_base_repeat"] = AB.mean_se(AB.kl_seq(h0, w0, hx, wx))[0]
    h0 = [x.cpu() for x in h0]
    del hx, wx
    u0 = []
    for k in names:
        b = base_bf[k].cuda().float().view(-1)
        if midx is not None:
            b = b[midx[k]]
        if b.numel():
            j = torch.randint(0, b.numel(), (min(b.numel(), 200000),), device="cuda", generator=gq)
            u0.append(ulp_bf16(b[j]).double())
    u0 = torch.cat(u0)
    u0 = u0[u0 > 0]
    res["lr_over_spacing_p50"] = a.lr / float(u0.median())
    res["lr_over_spacing_p10_p90"] = [a.lr / float(torch.quantile(u0, 0.9)), a.lr / float(torch.quantile(u0, 0.1))]
    log("kl_base_repeat", res["kl_base_repeat"], "lr/spacing p50", res["lr_over_spacing_p50"])

    def kl_row(step):
        model.eval()
        out = {"step": step}
        with torch.no_grad():
            sv.use_master()
            hm, wm = AB.hiddens(model, pids, oids, False, a.budget)
            sv.use_served()
            hs, ws = AB.hiddens(model, pids, oids, False, a.budget)
            sv.use_master()
            h0g = [x.cuda() for x in h0]
            for nm, (x, wx_, y, wy) in {"kl_master": (h0g, w0, hm, wm), "kl_served": (h0g, w0, hs, ws), "kl_master_served": (hm, wm, hs, ws)}.items():
                out[nm], out[nm + "_se"] = AB.mean_se(AB.kl_seq(x, wx_, y, wy))
            del hm, hs, h0g
        out.update(grid_stats(sv, base_bf, midx, gq))
        model.train()
        with open(os.path.join(a.out, "kl.jsonl"), "a") as f:
            f.write(json.dumps(out) + "\n")
        log("kl", json.dumps(out))
        return out

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    logf = os.path.join(a.out, "log.jsonl")
    plist = list(model.named_parameters())
    gmask = None
    if midx is not None:
        gmask = True                                 # deviation D1: mask by index, no dense boolean masks (saves 1.7 GB)

    def accumulate(pids_, oids_, adv, micro):
        opt.zero_grad(set_to_none=True)
        order = sorted(range(len(oids_)), key=lambda i: len(pids_[i]) + len(oids_[i]))
        lps, ents = [None] * len(oids_), []
        for k in range(0, len(order), micro):
            idx = order[k:k + micro]
            lp, gen, ent = forward_lp(model, pids_, oids_, idx, want_entropy=True)
            loss = -(adv[idx].cuda() * (lp * gen).sum(-1)).sum() / (len(oids_) * MAXNEW)
            loss.backward()
            ents.append((ent, int(gen.sum())))
            for j, i in enumerate(idx):
                lps[i] = lp[j][gen[j]].detach().double().cpu()
            del lp, gen, loss
        return lps, sum(e * n for e, n in ents) / max(sum(n for _, n in ents), 1)

    kl_row(0)
    for step in range(a.updates):
        rng = random.Random(a.seed * 100003 + step)
        batch = [train[i] for i in rng.sample(range(len(train)), P)]
        torch.cuda.reset_peak_memory_stats()         # deviation D2: peak_gb is now the peak inside this update
        t = time.time()
        outs = generate(llm, [prompt_of(q) for q, _ in batch for _ in range(G)], 1.0, logprobs=1)
        t_gen = time.time() - t
        bp = [list(o.prompt_token_ids) for o in outs]
        bo = [list(o.outputs[0].token_ids) for o in outs]
        golds = [x for _, x in batch for _ in range(G)]
        if a.null:
            r = torch.tensor([float(rng.random() < 0.5) for _ in outs])
        else:
            r = torch.tensor([score(o.outputs[0].text, x) for o, x in zip(outs, golds)])
        adv = (r.view(P, G) - r.view(P, G).mean(1, keepdim=True)).flatten()
        t = time.time()
        model.train()
        sv.use_served()                              # loss on the served weights
        oom = 0
        try:
            lps, ent = accumulate(bp, bo, adv, a.micro)
        except torch.OutOfMemoryError:
            oom = 1
        if oom:                                      # deviation D1: retry outside the except block, so the failed graph is freed
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            lps, ent = accumulate(bp, bo, adv, 1)
        sv.use_master()                              # update goes to the master
        if gmask is not None:
            for k, p in plist:
                if p.grad is not None:
                    gv = p.grad.view(-1)
                    keep = gv[midx[k]].clone()
                    gv.zero_()
                    gv[midx[k]] = keep
                    del keep
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        t_train = time.time() - t
        t = time.time()
        changed = sv.recast()
        t_sync = time.time() - t
        d = torch.cat([torch.tensor([x[tid].logprob for x, tid in zip(o.outputs[0].logprobs, ids)], dtype=torch.float64) - lp
                       for o, ids, lp in zip(outs, bo, lps)])
        n = [len(x) for x in bo]
        row = {"step": step + 1, "gen_s": t_gen, "train_s": t_train, "sync_s": t_sync, "tokens": sum(n), "mean_len": sum(n) / len(n),
               "hit_max": sum(1 for x in n if x >= MAXNEW), "reward": float(r.mean()), "grad_norm": gn, "entropy": ent,
               "gap_kl": float(d.mean()), "gap_abs": float(d.abs().mean()), "served_changed": changed, "oom_retry": oom,
               "peak_gb": torch.cuda.max_memory_allocated() / 2**30, "alloc_gb": torch.cuda.memory_allocated() / 2**30, "wall_s": time.time() - T0}
        with open(logf, "a") as f:
            f.write(json.dumps(row) + "\n")
        log("upd", json.dumps(row))
        if (step + 1) % a.kl_every == 0 or step + 1 == a.updates:
            kl_row(step + 1)
        if step + 1 == 10 or step + 1 == a.updates:
            worst = 0.0
            if gmask is not None:
                for k, p in plist:
                    bb = base_bf[k].cuda().float()
                    for cur in (sv.master[k], sv.s32[k]):
                        dd = (cur - bb).abs().view(-1)
                        dd[midx[k]] = 0
                        worst = max(worst, float(dd.max()))
                        del dd
                    del bb
            log("frozen_check", step + 1, worst)
            assert worst == 0.0, f"frozen weights moved: {worst}"
            res["frozen_max_abs_delta"] = worst

    res["verify_final"] = sv.verify()
    assert res["verify_final"]["mismatched_tensors"] == 0, res["verify_final"]
    # save FP32 result (lab rule 1) before scoring
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        if midx is None:
            torch.save({k: v.cpu() for k, v in sv.master.items()}, os.path.join(a.save, "final_master_fp32.pt"))
        else:
            st = opt.state_dict()["state"]
            sd = {}
            for i, (k, p) in enumerate(plist):
                ii = midx[k]
                sd[k] = {"idx": ii.to(torch.int32).cpu(), "master": sv.master[k].view(-1)[ii].cpu(), "served": sv.s32[k].view(-1)[ii].cpu(),
                         "exp_avg": st[i]["exp_avg"].view(-1)[ii].cpu(), "exp_avg_sq": st[i]["exp_avg_sq"].view(-1)[ii].cpu()}
            torch.save(sd, os.path.join(a.save, "final_delta_fp32.pt"))
        log("saved")
        # deviation D2: reload check. The saved file must give back the FP32 master exactly (max diff 0, probe KL 0).
        model.eval()
        with torch.no_grad():
            sv.use_master()
            hm, wm = AB.hiddens(model, pids, oids, False, a.budget)
            hm = [x.cpu() for x in hm]
            worst = 0.0
            if midx is None:
                w = torch.load(os.path.join(a.save, "final_master_fp32.pt"), map_location="cpu")
                for k in names:
                    worst = max(worst, float((w[k] - sv.master[k].cpu()).abs().max()))
                    sv.master[k].copy_(w[k].cuda())
            else:
                w = torch.load(os.path.join(a.save, "final_delta_fp32.pt"), map_location="cpu")
                for k in names:
                    r = base_bf[k].float()
                    r.view(-1)[w[k]["idx"].long()] = w[k]["master"]
                    worst = max(worst, float((r - sv.master[k].cpu()).abs().max()))
                    sv.master[k].copy_(r.cuda())
                    del r
            del w
            hr, wr = AB.hiddens(model, pids, oids, False, a.budget)
            klr = AB.mean_se(AB.kl_seq([x.cuda() for x in hm], wm, hr, wr))[0]
            del hm, hr
        res["reload_check"] = {"max_abs_diff": worst, "kl_presave_vs_reloaded": klr}
        log("reload_check", json.dumps(res["reload_check"]))
        assert worst == 0.0 and klr == 0.0, res["reload_check"]
        model.train()
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    if a.hold_n > 0:
        hold_items = hold[:a.hold_n]
        res["hold_mean4"] = evaluate(llm, hold_items, 4, 1.0)
        log("hold_mean4", res["hold_mean4"]["accuracy"], res["hold_mean4"]["mean_len"])
        dump(res, os.path.join(a.out, "result.json"))
        res["hold_greedy_batch"] = evaluate(llm, hold_items)
        if a.repeat_eval:                            # preflight: score the same served weights a second time
            m2, g2 = evaluate(llm, hold_items, 4, 1.0), evaluate(llm, hold_items)
            m1, g1 = res["hold_mean4"], res["hold_greedy_batch"]
            n4 = lambda e: [sum(e["per_item"][i * 4:i * 4 + 4]) for i in range(len(hold_items))]
            d4 = [(x - y) / 4 for x, y in zip(n4(m1), n4(m2))]
            mu = sum(d4) / len(d4)
            sd = (sum((x - mu) ** 2 for x in d4) / max(len(d4) - 1, 1)) ** 0.5
            res["repeat_eval"] = {"n_items": len(hold_items), "mean4_first": m1["accuracy"], "mean4_second": m2["accuracy"],
                                  "mean4_diff_points": 100 * mu, "mean4_diff_se_points": 100 * sd / len(d4) ** 0.5,
                                  "greedy_first": g1["correct"], "greedy_second": g2["correct"],
                                  "greedy_flips": sum(x != y for x, y in zip(g1["per_item"], g2["per_item"]))}
            sub = hold_items[:a.single_n]            # deviation D2: one prompt per engine call, two times
            s1 = [evaluate(llm, [it])["per_item"][0] for it in sub]
            s2 = [evaluate(llm, [it])["per_item"][0] for it in sub]
            bsub = g1["per_item"][:len(sub)]
            res["repeat_eval"].update({"single_n": len(sub), "single_first": sum(s1), "single_second": sum(s2),
                                       "single_flips": sum(x != y for x, y in zip(s1, s2)),
                                       "batch_first_on_same_items": sum(bsub),
                                       "batch_vs_single_flips": sum(x != y for x, y in zip(bsub, s1)),
                                       "batch_repeat_flips_on_same_items": sum(x != y for x, y in zip(bsub, g2["per_item"][:len(sub)]))})
            log("repeat_eval", json.dumps(res["repeat_eval"]))
        if a.extra_sr_eval:
            # an unbiased BF16 view of the FP32 master, to tell "learned but hidden by the cast" from "did not learn"
            sv.mode = "sr"
            sv.recast()
            res["hold_mean4_master_via_sr"] = evaluate(llm, hold_items, 4, 1.0)
            log("hold_mean4_master_via_sr", res["hold_mean4_master_via_sr"]["accuracy"])
    res["wall_hours"] = (time.time() - T0) / 3600
    dump(res, os.path.join(a.out, "result.json"))
    log("RUN_DONE", json.dumps({k: (v if not isinstance(v, dict) or "per_item" not in v else {x: y for x, y in v.items() if x != "per_item"})
                                for k, v in res.items() if k not in ("data", "versions")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["probe", "selftest", "train"])
    p.add_argument("--arm", choices=["full", "uniform"], default="full")
    p.add_argument("--round", default="rn")
    p.add_argument("--null", action="store_true")
    p.add_argument("--lr", type=float, default=1e-7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--out", default="out")
    p.add_argument("--save", default="")
    p.add_argument("--masks", default="/workspace/w2/full/masks.pt")
    p.add_argument("--mask-name", default="M1")
    p.add_argument("--probe", default="/workspace/w2/c/probe.pt")
    p.add_argument("--n-probe", type=int, default=64)
    p.add_argument("--n-keep", type=int, default=32)
    p.add_argument("--budget", type=int, default=6000)
    p.add_argument("--kl-every", type=int, default=10)
    p.add_argument("--hold-n", type=int, default=N_HOLD)
    p.add_argument("--extra-sr-eval", action="store_true")
    p.add_argument("--repeat-eval", action="store_true")
    p.add_argument("--single-n", type=int, default=30)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--vllm-frac", type=float, default=0.2)
    a = p.parse_args()
    {"probe": do_probe, "selftest": do_selftest, "train": do_train}[a.mode](a)
