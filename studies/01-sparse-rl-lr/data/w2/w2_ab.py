#!/usr/bin/env python3
"""W2 Stages A and B (proposal v0.3, locked 2026-12-06). Reuses the W1 runner (w1_run.py).

Modes:
  fisherA  diagonal Fisher on two independent halves of training prompts; masks M1..M6; phi; split-half
  noise    repeat-noise check of greedy scoring (base and one trained W1 model)
  stageB   single Adam-step branches (gradient batch x mask x rate) with KL measured on the FP32 model and
           on the BF16-rounded model; then 10-update runs with step KL and cumulative KL

KL is sequence-level: K = mean over responses y sampled from the base policy of
sum_t KL( p_old(. | y_<t) || p_new(. | y_<t) ). This is exact given the prefixes (no sampling of the inner term).
"FP32 model": FP32 weights, FP32 forward. "BF16 model": weights rounded to BF16, BF16 autocast forward,
FP32 output layer (the same convention as the W1 trainer; it is not the vLLM engine itself).
"""
import os, sys, json, math, time, random, argparse, gc
sys.path.insert(0, os.environ.get("W1_DIR", "/workspace/w1"))
import torch
import w1_run as W
from w1_run import BF, P, G, MAXNEW, prompt_of, score, generate, forward_lp, sha

T0 = time.time()
MASK_SEED = 20261206
K_TARGETS = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]   # predicted KL (nats per response) that fixes three rates per mask
COMMON_LR = 1e-5                 # one rate shared by all masks
TRAJ = [("M0", 5e-7), ("M1", 1e-5), ("M2", 1e-6)]   # W1 tuned rates (full, uniform 1%, top-Fisher 1%)


def log(*x):
    print(round(time.time() - T0), *x, flush=True)


def dump(obj, path):
    json.dump(obj, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)


def count_gt(acc, t):
    return sum(int((v > t).sum()) for v in acc.values())


def top_threshold(acc, k):
    lo, hi = 0.0, max(float(v.max()) for v in acc.values())
    for _ in range(100):
        mid = (lo + hi) / 2
        if count_gt(acc, mid) > k:
            lo = mid
        else:
            hi = mid
    return hi


def bottom_threshold(acc, k):
    """largest t with count(0 < v <= t) <= k"""
    lo, hi = 0.0, max(float(v.max()) for v in acc.values())
    for _ in range(220):
        mid = (lo + hi) / 2
        if sum(int(((v > 0) & (v <= mid)).sum()) for v in acc.values()) > k:
            hi = mid
        else:
            lo = mid
    return lo


def nz(m):
    return m.view(-1).nonzero().squeeze(1)


def do_fisherA(a):
    tok, train, dev, info, llm, model, sync = W.start(a)
    n = a.half
    items = train[:2 * n]
    outs = generate(llm, [prompt_of(q) for q, _ in items], 1.0)
    pids = [list(o.prompt_token_ids) for o in outs]
    oids = [list(o.outputs[0].token_ids) for o in outs]
    log("generated", len(oids), "mean_len", sum(map(len, oids)) / len(oids))
    params = dict(model.named_parameters())
    acc = [{k: torch.zeros_like(v) for k, v in params.items()} for _ in range(2)]
    model.train()
    for i in range(2 * n):
        model.zero_grad(set_to_none=True)
        lp, gen, _ = forward_lp(model, pids, oids, [i])
        (lp * gen).sum().backward()
        h = acc[0 if i < n else 1]
        for k, v in params.items():
            h[k].addcmul_(v.grad, v.grad)
        del lp, gen
        if i % 50 == 0:
            log("fisher", i)
    model.zero_grad(set_to_none=True)
    for h in acc:
        for v in h.values():
            v.div_(n)                      # per-response Fisher diagonal
    A, B = acc
    total = sum(v.numel() for v in A.values())
    tr = [sum(float(v.double().sum()) for v in h.values()) for h in acc]
    log("trace", tr, "total", total)
    masks, rep_m = {}, {}
    thr = {}
    for frac, nm in ((0.01, "M2"), (0.001, "M5")):
        k = round(frac * total)
        tA, tB = top_threshold(A, k), top_threshold(B, k)
        thr[nm] = (tA, tB)
        masks[nm] = {x: nz(v > tA) for x, v in A.items()}
        both = sum(int(((A[x] > tA) & (B[x] > tB)).sum()) for x in A)
        rep_m[nm] = {"k_target": k, "thr_A": tA, "thr_B": tB, "split_half_overlap": both / max(count_gt(B, tB), 1),
                     "k_top_B": count_gt(B, tB)}
        log("top", nm, rep_m[nm])
    for frac, nm, sd in ((0.01, "M1", 0), (0.001, "M4", 1)):
        g = torch.Generator(device="cuda").manual_seed(MASK_SEED + sd)
        masks[nm] = {x: nz(torch.rand(v.shape, device="cuda", generator=g) < frac) for x, v in A.items()}
        rep_m[nm] = {}
    g = torch.Generator(device="cuda").manual_seed(MASK_SEED + 2)
    masks["M3"] = {}
    for x, v in A.items():
        c = masks["M2"][x].numel()
        masks["M3"][x] = torch.randperm(v.numel(), device="cuda", generator=g)[:c].sort().values
    rep_m["M3"] = {}
    k = round(0.01 * total)
    tb = bottom_threshold(A, k)
    masks["M6"] = {x: nz((v > 0) & (v <= tb)) for x, v in A.items()}
    rep_m["M6"] = {"thr_A": tb, "zeros_in_A": sum(int((v == 0).sum()) for v in A.values())}
    for nm, m in masks.items():
        cnt = {x: int(i.numel()) for x, i in m.items()}
        sA = sum(float(A[x].view(-1)[i].double().sum()) for x, i in m.items())
        sB = sum(float(B[x].view(-1)[i].double().sum()) for x, i in m.items())
        rep_m[nm].update(count=sum(cnt.values()), density=sum(cnt.values()) / total, sumF_A=sA, sumF_B=sB,
                         phi_A=sA / tr[0], phi_B=sB / tr[1], counts=cnt)
        log("mask", nm, {x: rep_m[nm][x] for x in ("count", "density", "phi_A", "phi_B")})
    # correlation of log Fisher between halves on a random sample of coordinates
    g = torch.Generator(device="cuda").manual_seed(MASK_SEED + 3)
    xs, ys = [], []
    for x, v in A.items():
        m = min(v.numel(), max(1, round(2e6 * v.numel() / total)))
        i = torch.randint(0, v.numel(), (m,), device="cuda", generator=g)
        xs.append(A[x].view(-1)[i].double())
        ys.append(B[x].view(-1)[i].double())
    xs, ys = torch.cat(xs), torch.cat(ys)
    ok = (xs > 0) & (ys > 0)
    corr = float(torch.corrcoef(torch.stack([xs[ok].log(), ys[ok].log()]))[0, 1])
    rep = {"mode": "fisherA", "half": n, "prompts_sha": sha([q for q, _ in items]), "total_params": total,
           "trace_A": tr[0], "trace_B": tr[1], "log_corr_halves": corr, "frac_both_positive": float(ok.double().mean()),
           "mean_len": sum(map(len, oids)) / len(oids), "hit_max": sum(1 for o in oids if len(o) >= MAXNEW),
           "masks": rep_m, "data": info, "versions": W.versions(), "seconds": time.time() - T0}
    dump(rep, os.path.join(a.out, "stageA_report.json"))
    torch.save({nm: {x: i.to(torch.int32).cpu() for x, i in m.items()} for nm, m in masks.items()}, os.path.join(a.out, "masks.pt"))
    os.makedirs(a.big, exist_ok=True)
    torch.save({x: v.to(BF).cpu() for x, v in B.items()}, os.path.join(a.big, "fisherB_bf16.pt"))
    torch.save({x: v.to(BF).cpu() for x, v in A.items()}, os.path.join(a.big, "fisherA_bf16.pt"))
    log("FISHERA_DONE", json.dumps({x: rep[x] for x in rep if x not in ("masks", "data")}))


# ---------------- repeat-noise check ----------------
def gen_ids(llm, items, one_by_one=False):
    ps = [prompt_of(q) for q, _ in items]
    outs = [generate(llm, [p], 0.0)[0] for p in ps] if one_by_one else generate(llm, ps, 0.0)
    return [{"ids": list(o.outputs[0].token_ids), "ok": int(score(o.outputs[0].text, x))} for o, (_, x) in zip(outs, items)]


def cmp_runs(x, y):
    same = sum(1 for u, v in zip(x, y) if u["ids"] == v["ids"])
    flips = sum(1 for u, v in zip(x, y) if u["ok"] != v["ok"])
    first = []
    for u, v in zip(x, y):
        if u["ids"] != v["ids"]:
            k = next((i for i, (p, q) in enumerate(zip(u["ids"], v["ids"])) if p != q), min(len(u["ids"]), len(v["ids"])))
            first.append(k)
    first.sort()
    return {"n": len(x), "identical_outputs": same, "score_flips": flips, "correct": [sum(u["ok"] for u in x), sum(v["ok"] for v in y)],
            "median_first_divergence_token": first[len(first) // 2] if first else None}


def do_noise(a):
    tok, train, dev, info, llm, model, sync = W.start(a)
    items = dev[:a.dev_n]
    params = dict(model.named_parameters())
    R, out = {}, {}

    def step(name, **kw):
        R[name] = gen_ids(llm, kw.pop("it", items), **kw)
        log("noise", name, sum(u["ok"] for u in R[name]))

    step("base_a"); step("base_b")
    w = torch.load(a.run, map_location="cuda")
    base = {k: v.detach().clone() for k, v in params.items()}
    with torch.no_grad():
        for k, v in params.items():
            v.copy_(w[k].float())
    del w
    sync.full(True)
    assert sync.full(False)["mismatched_tensors"] == 0
    step("trained_a"); step("trained_b")
    step("trained_seq_a", it=items[:a.seq_n], one_by_one=True); step("trained_seq_b", it=items[:a.seq_n], one_by_one=True)
    with torch.no_grad():
        for k, v in params.items():
            v.copy_(base[k])
    sync.full(True)
    step("base_c")
    step("base_seq_a", it=items[:a.seq_n], one_by_one=True)
    for x, y in (("base_a", "base_b"), ("base_a", "base_c"), ("trained_a", "trained_b"), ("trained_seq_a", "trained_seq_b")):
        out[x + "_vs_" + y] = cmp_runs(R[x], R[y])
    out["trained_a_vs_seq_a"] = cmp_runs(R["trained_a"][:a.seq_n], R["trained_seq_a"])
    out["base_a_vs_seq_a"] = cmp_runs(R["base_a"][:a.seq_n], R["base_seq_a"])
    out["run"] = a.run
    dump(out, os.path.join(a.out, "noise_report.json"))
    log("NOISE_DONE", json.dumps(out))


# ---------------- Stage B ----------------
@torch.no_grad()
def hiddens(model, pids, oids, bf16, budget):
    """hidden state that predicts each generated token, per response; plus a copy of the output-layer weight"""
    model.eval()
    order = sorted(range(len(oids)), key=lambda i: len(pids[i]) + len(oids[i]))
    out, k = [None] * len(oids), 0
    while k < len(order):
        j = k + 1
        while j < len(order) and (j - k + 1) * (len(pids[order[j]]) + len(oids[order[j]])) <= budget:
            j += 1
        idx = order[k:j]
        L = len(pids[idx[-1]]) + len(oids[idx[-1]])
        ids = torch.zeros((len(idx), L), dtype=torch.long)
        attn = torch.zeros((len(idx), L), dtype=torch.long)
        for jj, i in enumerate(idx):
            s = pids[i] + oids[i]
            ids[jj, :len(s)] = torch.tensor(s)
            attn[jj, :len(s)] = 1
        ids, attn = ids.cuda(), attn.cuda()
        if bf16:
            with torch.autocast("cuda", dtype=BF):
                h = model.model(input_ids=ids, attention_mask=attn).last_hidden_state
        else:
            h = model.model(input_ids=ids, attention_mask=attn).last_hidden_state
        for jj, i in enumerate(idx):
            a0 = len(pids[i]) - 1
            out[i] = h[jj, a0:a0 + len(oids[i])].float().clone()
        del h
        k = j
    return out, model.lm_head.weight.detach().float().clone()


@torch.no_grad()
def kl_seq(h0, w0, h1, w1, chunk=256):
    res = []
    for x, y in zip(h0, h1):
        s = 0.0
        for c in range(0, x.shape[0], chunk):
            l0 = torch.log_softmax((x[c:c + chunk] @ w0.T).double(), -1)
            l1 = torch.log_softmax((y[c:c + chunk] @ w1.T).double(), -1)
            l1.sub_(l0).neg_()            # l0 - l1
            s += float((l0.exp_() * l1).sum())
        res.append(s)
    return res


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    return m, math.sqrt(v / n)


def grad_of_batch(model, llm, batch, micro=2):
    """Dr. GRPO gradient of one batch, W1 normalization. Leaves the gradient in p.grad."""
    outs = generate(llm, [prompt_of(q) for q, _ in batch for _ in range(G)], 1.0)
    pids = [list(o.prompt_token_ids) for o in outs]
    oids = [list(o.outputs[0].token_ids) for o in outs]
    golds = [x for _, x in batch for _ in range(G)]
    r = torch.tensor([score(o.outputs[0].text, x) for o, x in zip(outs, golds)])
    adv = (r.view(len(batch), G) - r.view(len(batch), G).mean(1, keepdim=True)).flatten()
    model.train()
    order = sorted(range(len(oids)), key=lambda i: len(pids[i]) + len(oids[i]))

    def acc(mc):
        model.zero_grad(set_to_none=True)
        for k in range(0, len(order), mc):
            idx = order[k:k + mc]
            lp, gen, _ = forward_lp(model, pids, oids, idx)
            loss = -(adv[idx].cuda() * (lp * gen).sum(-1)).sum() / (len(oids) * MAXNEW)
            loss.backward()
            del lp, gen, loss
    try:
        acc(micro)
    except torch.OutOfMemoryError:
        gc.collect(); torch.cuda.empty_cache()
        acc(1)
    return {"reward": float(r.mean()), "groups_with_signal": int((adv.view(len(batch), G).abs().sum(1) > 0).sum()),
            "mean_len": sum(map(len, oids)) / len(oids)}


def round_inplace(params):
    with torch.no_grad():
        for p in params.values():
            p.copy_(p.to(BF).float())


def restore(params, src):
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(src[k])


def kl_selftest():
    g = torch.Generator().manual_seed(0)
    h0, h1 = torch.randn(7, 16, generator=g).cuda(), torch.randn(7, 16, generator=g).cuda()
    w0, w1 = torch.randn(50, 16, generator=g).cuda(), torch.randn(50, 16, generator=g).cuda()
    got = kl_seq([h0], w0, [h1], w1, chunk=3)[0]
    p, q = torch.softmax((h0 @ w0.T).double(), -1), torch.softmax((h1 @ w1.T).double(), -1)
    ref = float(torch.distributions.kl_divergence(torch.distributions.Categorical(probs=p), torch.distributions.Categorical(probs=q)).sum())
    zero = kl_seq([h0], w0, [h0], w0)[0]
    assert abs(got - ref) < 1e-6 * max(1, abs(ref)) and zero == 0.0, (got, ref, zero)
    return {"got": got, "ref": ref, "self": zero}


def do_stageB(a):
    tok, train, dev, info, llm, model, sync = W.start(a)
    repA = json.load(open(os.path.join(a.inp, "stageA_report.json")))
    masks_cpu = torch.load(os.path.join(a.inp, "masks.pt"))
    FB = {k: v.cuda() for k, v in torch.load(os.path.join(a.big, "fisherB_bf16.pt")).items()}
    params = dict(model.named_parameters())
    names = list(params)
    base = {k: v.detach().clone() for k, v in params.items()}
    total = sum(v.numel() for v in base.values())
    n0 = 2 * repA["half"]
    audit = {"kl_selftest": kl_selftest()}
    mask_names = [m for m in a.masks.split(",")]

    def midx(nm):
        return None if nm == "M0" else {k: masks_cpu[nm][k].cuda().long() for k in names}

    # evaluation responses, sampled from the base policy
    ev = train[n0:n0 + a.n_eval]
    outs = generate(llm, [prompt_of(q) for q, _ in ev], 1.0)
    pids = [list(o.prompt_token_ids) for o in outs]
    oids = [list(o.outputs[0].token_ids) for o in outs]
    ntok = sum(map(len, oids))
    log("eval responses", len(oids), "tokens", ntok)
    t = time.time()
    h0_32, w0_32 = hiddens(model, pids, oids, False, a.budget)
    hx, wx = hiddens(model, pids, oids, False, a.budget)
    audit["kl_base_base_fp32_repeat"] = mean_se(kl_seq(h0_32, w0_32, hx, wx))[0]
    del hx, wx
    round_inplace(params)
    h0_16, w0_16 = hiddens(model, pids, oids, True, a.budget)
    restore(params, base)
    audit["kl_fp32base_vs_bf16base"] = mean_se(kl_seq(h0_32, w0_32, h0_16, w0_16))[0]
    log("audit", audit, "eval seconds", time.time() - t)

    cursor = [n0 + a.n_eval]

    def next_batch():
        while True:
            b = train[cursor[0]:cursor[0] + P]
            cursor[0] += P
            st = grad_of_batch(model, llm, b)
            if st["groups_with_signal"] >= 2:
                return st
            log("batch skipped", st)

    # reference reward gradient from independent prompts
    gref = {k: torch.zeros_like(v) for k, v in base.items()}
    ref_stats = []
    for _ in range(a.ref_batches):
        ref_stats.append(next_batch())
        for k, p in params.items():
            gref[k].add_(p.grad, alpha=1.0 / a.ref_batches)
    model.zero_grad(set_to_none=True)
    log("reference gradient", ref_stats)

    rows_path = os.path.join(a.out, "stageB_branches.jsonl")
    open(rows_path, "w").close()
    gprev, cos = None, []
    for b in range(a.batches):
        st = next_batch()
        g = {k: p.grad.detach().clone() for k, p in params.items()}
        model.zero_grad(set_to_none=True)
        dg = sum(float((g[k] * gref[k]).sum(dtype=torch.float64)) for k in names)
        ng = math.sqrt(sum(float((g[k] * g[k]).sum(dtype=torch.float64)) for k in names))
        nr = math.sqrt(sum(float((gref[k] * gref[k]).sum(dtype=torch.float64)) for k in names))
        st.update(batch=b, grad_norm=ng, cos_to_ref=dg / (ng * nr + 1e-30))
        log("gradient batch", st)
        for nm in mask_names:
            idx = midx(nm)
            sel = (lambda k, x: x.view(-1)) if idx is None else (lambda k, x: x.view(-1)[idx[k]])
            cnt = total if idx is None else sum(i.numel() for i in idx.values())
            gm = {k: sel(k, g[k]) for k in names}
            norm = math.sqrt(sum(float((x * x).sum(dtype=torch.float64)) for x in gm.values()))
            coef = min(1.0, 1.0 / (norm + 1e-6))
            sumF = sum(float(sel(k, FB[k]).sum(dtype=torch.float64)) for k in names)
            sumS = sum(float(sel(k, FB[k]).float().sqrt().sum(dtype=torch.float64)) for k in names)
            rates = [math.sqrt(2 * K / sumF) for K in K_TARGETS] + [COMMON_LR]
            for ri, lr in enumerate(rates):
                t = time.time()
                p4 = n2 = dR = dO = 0.0
                ch16 = moved = 0
                with torch.no_grad():
                    for k in names:
                        if gm[k].numel() == 0:
                            continue
                        gh = gm[k] * coef
                        stp = -lr * gh / (gh.abs() + 1e-8)
                        old = sel(k, base[k])
                        new = old + stp
                        eff = new - old
                        fb = sel(k, FB[k]).float()
                        ch16 += int((new.to(BF) != old.to(BF)).sum())
                        moved += int((new != old).sum())
                        p4 += float((fb * eff * eff).sum(dtype=torch.float64))
                        n2 += float((eff * eff).sum(dtype=torch.float64))
                        dR -= float((sel(k, gref[k]) * eff).sum(dtype=torch.float64))
                        dO -= float((gm[k] * eff).sum(dtype=torch.float64))
                        if idx is None:
                            params[k].view(-1).copy_(new)
                        else:
                            params[k].view(-1)[idx[k]] = new
                        del gh, stp, old, new, eff, fb
                h1, w1 = hiddens(model, pids, oids, False, a.budget)
                k32 = kl_seq(h0_32, w0_32, h1, w1)
                del h1, w1
                round_inplace(params)
                h1, w1 = hiddens(model, pids, oids, True, a.budget)
                k16 = kl_seq(h0_16, w0_16, h1, w1)
                del h1, w1
                restore(params, base)
                m32, s32 = mean_se(k32)
                m16, s16 = mean_se(k16)
                row = {"batch": b, "mask": nm, "rate_index": ri, "lr": lr, "count": cnt, "density": cnt / total,
                       "sumF_B": sumF, "sum_sqrtF_B": sumS, "trace_B": repA["trace_B"], "K_pred_P3": 0.5 * lr * lr * sumF, "K_pred_P4": 0.5 * p4,
                       "K_fp32": m32, "K_fp32_se": s32, "K_bf16": m16, "K_bf16_se": s16, "frac_bf16_changed": ch16 / cnt,
                       "frac_fp32_moved": moved / cnt, "update_norm": math.sqrt(n2), "masked_grad_norm": norm, "clip_coef": coef,
                       "dot_ref": dR, "dot_own": dO, "ref_grad_norm": nr, "K_fp32_per_seq": k32, "K_bf16_per_seq": k16,
                       "seconds": time.time() - t}
                with open(rows_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                log("branch", json.dumps({x: row[x] for x in ("batch", "mask", "lr", "K_pred_P3", "K_pred_P4", "K_fp32", "K_bf16",
                                                              "frac_bf16_changed", "seconds")}))
            # audit once: closed-form step against torch AdamW (mask M1, common rate)
            if b == 0 and nm == "M1" and "adam_check" not in audit:
                lr = COMMON_LR
                with torch.no_grad():
                    for k, p in params.items():
                        d = torch.zeros(p.numel(), device="cuda")
                        d[idx[k]] = gm[k]
                        p.grad = d.view(p.shape)
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                chk = names[::10]
                opt = torch.optim.AdamW([params[k] for k in chk], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
                opt.step()
                worst_in = worst_out = 0.0
                with torch.no_grad():
                    for k in chk:
                        p = params[k]
                        gh = gm[k] * coef
                        new = base[k].view(-1)[idx[k]] + (-lr * gh / (gh.abs() + 1e-8))
                        got = p.view(-1)[idx[k]]
                        if got.numel():
                            worst_in = max(worst_in, float((got - new).abs().max() / lr))
                        d = (p - base[k]).view(-1)
                        d[idx[k]] = 0
                        worst_out = max(worst_out, float(d.abs().max()))
                audit["adam_check"] = {"grad_norm_torch": gn, "grad_norm_mine": norm, "max_diff_inside_in_units_of_lr": worst_in,
                                       "max_move_outside_mask": worst_out, "tensors_checked": len(chk)}
                del opt
                model.zero_grad(set_to_none=True)
                restore(params, base)
                gc.collect(); torch.cuda.empty_cache()
                log("adam_check", audit["adam_check"])
            del idx, gm
        if gprev is not None:
            cos.append(sum(float((g[k] * gprev[k]).sum(dtype=torch.float64)) for k in names) /
                       (ng * math.sqrt(sum(float((gprev[k] * gprev[k]).sum(dtype=torch.float64)) for k in names))))
        gprev = None
        if b + 1 < a.batches:
            gprev = None  # not kept: GPU memory
        del g
        gc.collect(); torch.cuda.empty_cache()
        dump({"audit": audit, "ref_stats": ref_stats, "cos_consecutive_batches": cos, "eval_tokens": ntok, "n_eval": len(oids)},
             os.path.join(a.out, "stageB_meta.json"))
    del gref, gprev
    gc.collect(); torch.cuda.empty_cache()
    log("BRANCHES_DONE")

    # ---------- 10-update runs ----------
    tp = os.path.join(a.out, "stageB_traj.jsonl")
    open(tp, "w").close()
    ne = min(a.n_eval_traj, len(oids))
    ep, eo = pids[:ne], oids[:ne]
    b32, b16 = h0_32[:ne], h0_16[:ne]
    del h0_32, h0_16
    pool = train[cursor[0]:]
    base = {k: v.cpu() for k, v in base.items()}      # GPU memory: keep the base and the previous weights on the CPU
    prev = {k: v.clone() for k, v in base.items()}
    gc.collect(); torch.cuda.empty_cache()
    froz = {}
    for nm, lr in TRAJ[:a.traj_masks]:
        idx = midx(nm)
        cnt = total if idx is None else sum(i.numel() for i in idx.values())
        sumF = sum(float((FB[k].view(-1) if idx is None else FB[k].view(-1)[idx[k]]).sum(dtype=torch.float64)) for k in names)
        dense = None
        if idx is not None:
            dense = {}
            for k, p in params.items():
                m = torch.zeros(p.numel(), dtype=torch.bool, device="cuda")
                m[idx[k]] = True
                dense[k] = m.view(p.shape)
        for seed in range(a.traj_seeds):
            restore(params, base)
            for k in names:
                prev[k].copy_(base[k])
            sync.full(True)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
            hp32, wp32, hp16, wp16 = b32, w0_32, b16, w0_16
            for step in range(a.traj_updates):
                rng = random.Random(seed * 100003 + step)
                st = grad_of_batch(model, llm, [pool[i] for i in rng.sample(range(len(pool)), P)])
                if dense is not None:
                    for k, p in params.items():
                        p.grad.mul_(dense[k])
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                opt.step()
                model.zero_grad(set_to_none=True)
                changed = sync.diff()
                p4 = n2 = 0.0
                cum16 = 0
                with torch.no_grad():
                    for k, p in params.items():
                        d = p - prev[k].cuda()
                        d.mul_(d)
                        n2 += float(d.sum(dtype=torch.float64))
                        p4 += float(d.mul_(FB[k]).sum(dtype=torch.float64))
                        cum16 += int((p.to(BF) != base[k].cuda().to(BF)).sum())
                        prev[k].copy_(p)
                        del d
                h32, w32 = hiddens(model, ep, eo, False, a.budget)
                ks32, kc32 = mean_se(kl_seq(hp32, wp32, h32, w32)), mean_se(kl_seq(b32, w0_32, h32, w32))
                round_inplace(params)
                h16, w16 = hiddens(model, ep, eo, True, a.budget)
                ks16, kc16 = mean_se(kl_seq(hp16, wp16, h16, w16)), mean_se(kl_seq(b16, w0_16, h16, w16))
                restore(params, prev)
                hp32, wp32, hp16, wp16 = h32, w32, h16, w16
                row = {"mask": nm, "lr": lr, "seed": seed, "step": step + 1, "count": cnt, "sumF_B": sumF,
                       "K_pred_P3": 0.5 * lr * lr * sumF, "K_pred_P4": 0.5 * p4, "K_step_fp32": ks32[0], "K_step_fp32_se": ks32[1],
                       "K_cum_fp32": kc32[0], "K_cum_fp32_se": kc32[1], "K_step_bf16": ks16[0], "K_step_bf16_se": ks16[1],
                       "K_cum_bf16": kc16[0], "K_cum_bf16_se": kc16[1], "step_frac_bf16_changed": changed / cnt,
                       "cum_frac_bf16_changed": cum16 / cnt, "update_norm": math.sqrt(n2), "grad_norm": gn, **st,
                       "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
                with open(tp, "a") as f:
                    f.write(json.dumps(row) + "\n")
                log("traj", json.dumps(row))
            v = sync.full(False)
            assert v["mismatched_tensors"] == 0, v
            if dense is not None:
                with torch.no_grad():
                    worst = max(float(((p - base[k].cuda()).abs() * (~dense[k])).max()) for k, p in params.items())
                froz[f"{nm}_s{seed}"] = worst
                assert worst == 0.0, worst
            del opt, hp32, wp32, hp16, wp16
            gc.collect(); torch.cuda.empty_cache()
        del dense, idx
    audit["frozen_max_move_outside_mask"] = froz
    audit["engine_equals_trainer_after_runs"] = True
    dump({"audit": audit, "ref_stats": ref_stats, "cos_consecutive_batches": cos, "eval_tokens": ntok, "n_eval": len(oids),
          "n_eval_traj": ne, "seconds": time.time() - T0}, os.path.join(a.out, "stageB_meta.json"))
    log("STAGEB_DONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["fisherA", "noise", "stageB"])
    p.add_argument("--out", default="out")
    p.add_argument("--inp", default="out")
    p.add_argument("--big", default="/root/w2big")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vllm-frac", type=float, default=0.2)
    p.add_argument("--half", type=int, default=800)
    p.add_argument("--run", default="/workspace/w1/runs/a1_s0/final_bf16.pt")
    p.add_argument("--dev-n", type=int, default=500)
    p.add_argument("--seq-n", type=int, default=60)
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--n-eval-traj", type=int, default=48)
    p.add_argument("--budget", type=int, default=6000)
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--ref-batches", type=int, default=4)
    p.add_argument("--masks", default="M0,M1,M2,M3,M4,M5,M6")
    p.add_argument("--traj-masks", type=int, default=3)
    p.add_argument("--traj-seeds", type=int, default=2)
    p.add_argument("--traj-updates", type=int, default=10)
    a = p.parse_args()
    {"fisherA": do_fisherA, "noise": do_noise, "stageB": do_stageB}[a.mode](a)
