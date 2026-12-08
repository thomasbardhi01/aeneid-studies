#!/usr/bin/env python3
"""W2 cheap checks (Addendum 3). One process: Fisher halves -> masks and P9 predictions -> single-step branches
(2 real batches, 1 coin-flip batch) -> BF16 floor inside the vLLM engine."""
import os, sys, json, math, time, random, argparse, gc
sys.path.insert(0, "/workspace/w2"); sys.path.insert(0, "/workspace/w1")
import torch
import w1_run as W
import w2_ab as A
from w1_run import BF, P, G, MAXNEW, prompt_of, score, generate, forward_lp
log, dump = A.log, A.dump
C_FULL = 4.54e11            # measured in Stage B (median 2K/lr^2 of the full mask)
K_T = [1e-5, 1e-4, 1e-3]
SEED = A.MASK_SEED


def grad_batch(model, llm, batch, null_rng=None, micro=2):
    outs = generate(llm, [prompt_of(q) for q, _ in batch for _ in range(G)], 1.0)
    pids = [list(o.prompt_token_ids) for o in outs]
    oids = [list(o.outputs[0].token_ids) for o in outs]
    golds = [x for _, x in batch for _ in range(G)]
    if null_rng is None:
        r = torch.tensor([score(o.outputs[0].text, x) for o, x in zip(outs, golds)])
    else:
        r = torch.tensor([float(null_rng.random() < 0.5) for _ in outs])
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
    return {"reward": float(r.mean()), "groups_with_signal": int((adv.view(len(batch), G).abs().sum(1) > 0).sum())}


def main(a):
    tok, train, dev, info, llm, model, sync = W.start(a)
    params = dict(model.named_parameters())
    names = list(params)
    n = a.half
    # ---------- Fisher halves ----------
    items = train[:2 * n]
    outs = generate(llm, [prompt_of(q) for q, _ in items], 1.0)
    pids = [list(o.prompt_token_ids) for o in outs]
    oids = [list(o.outputs[0].token_ids) for o in outs]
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
        if i % 200 == 0:
            log("fisher", i)
    model.zero_grad(set_to_none=True)
    for h in acc:
        for v in h.values():
            v.div_(n)
    FA, FB = acc
    total = sum(v.numel() for v in FA.values())
    t = {f: A.top_threshold(FA, round(f * total)) for f in (0.003, 0.005, 0.01, 0.02)}
    g = lambda s: torch.Generator(device="cuda").manual_seed(SEED + s)
    masks = {}
    g1 = g(0)
    masks["M1"] = {x: A.nz(torch.rand(v.shape, device="cuda", generator=g1) < 0.01) for x, v in FA.items()}
    masks["M2"] = {x: A.nz(v > t[0.01]) for x, v in FA.items()}
    masks["N1"] = {x: A.nz(v > t[0.003]) for x, v in FA.items()}
    g2 = g(10)
    masks["N2"] = {x: A.nz(torch.rand(v.shape, device="cuda", generator=g2) < 0.03) for x, v in FA.items()}
    masks["N3"] = {x: A.nz((v > t[0.02]) & (v <= t[0.01])) for x, v in FA.items()}
    g3 = g(11)
    masks["N4"] = {x: A.nz((v > t[0.005]) | (torch.rand(v.shape, device="cuda", generator=g3) < 0.005)) for x, v in FA.items()}
    S_full = sum(float(v.sqrt().sum(dtype=torch.float64)) for v in FB.values())
    trB = sum(float(v.sum(dtype=torch.float64)) for v in FB.values())
    pred = {"M0": {"count": total, "density": 1.0, "S_ratio": 1.0, "P9_C_ratio": 1.0, "P2_C_ratio": 1.0, "P3_C_ratio": 1.0}}
    for nm, m in masks.items():
        cnt = sum(i.numel() for i in m.values())
        S = sum(float(FB[x].view(-1)[i].sqrt().sum(dtype=torch.float64)) for x, i in m.items())
        sF = sum(float(FB[x].view(-1)[i].sum(dtype=torch.float64)) for x, i in m.items())
        pred[nm] = {"count": cnt, "density": cnt / total, "S_ratio": S / S_full, "P9_C_ratio": (S / S_full) ** 2,
                    "P2_C_ratio": (cnt / total) ** 2, "P3_C_ratio": sF / trB, "P9_rate_multiplier": S_full / S}
    dump({"written_before_measurement": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "half": n, "trace_B": trB, "S_full": S_full,
          "pred": pred}, os.path.join(a.out, "checks_predictions.json"))
    log("PREDICTIONS", json.dumps(pred))
    masks_cpu = {nm: {x: i.to(torch.int32).cpu() for x, i in m.items()} for nm, m in masks.items()}
    del masks, acc, FA, FB, h
    gc.collect(); torch.cuda.empty_cache()

    # ---------- single-step branches ----------
    base = {k: v.detach().clone() for k, v in params.items()}
    n0 = 2 * n
    ev = train[n0:n0 + a.n_eval]
    outs = generate(llm, [prompt_of(q) for q, _ in ev], 1.0)
    pids = [list(o.prompt_token_ids) for o in outs]
    oids = [list(o.outputs[0].token_ids) for o in outs]
    h0, w0 = A.hiddens(model, pids, oids, False, a.budget)
    cursor = [n0 + a.n_eval + 400]          # prompts not used in Stage B
    rows_path = os.path.join(a.out, "checks_branches.jsonl")
    open(rows_path, "w").close()
    gref = None
    plan = [("real", ["M0", "M1", "M2", "N1", "N2", "N3", "N4"])] * a.batches + [("null", ["M0", "M1", "M2"])]
    for b, (kind, mlist) in enumerate(plan):
        while True:
            batch = train[cursor[0]:cursor[0] + P]
            cursor[0] += P
            st = grad_batch(model, llm, batch, random.Random(SEED + b) if kind == "null" else None)
            if st["groups_with_signal"] >= 2:
                break
        gr = {k: p.grad.detach().clone() for k, p in params.items()}
        model.zero_grad(set_to_none=True)
        ng = math.sqrt(sum(float((gr[k] * gr[k]).sum(dtype=torch.float64)) for k in names))
        cos = None
        if gref is not None:
            cos = sum(float((gr[k] * gref[k]).sum(dtype=torch.float64)) for k in names) / (ng * math.sqrt(sum(float((gref[k] * gref[k]).sum(dtype=torch.float64)) for k in names)))
        log("gradient batch", b, kind, st, "norm", ng, "cos_to_first_real", cos)
        for nm in mlist:
            idx = None if nm == "M0" else {k: masks_cpu[nm][k].cuda().long() for k in names}
            sel = (lambda k, x: x.view(-1)) if idx is None else (lambda k, x: x.view(-1)[idx[k]])
            gm = {k: sel(k, gr[k]) for k in names}
            norm = math.sqrt(sum(float((x * x).sum(dtype=torch.float64)) for x in gm.values()))
            coef = min(1.0, 1.0 / (norm + 1e-6))
            for ri, K in enumerate(K_T):
                lr = math.sqrt(2 * K / (C_FULL * pred[nm]["P9_C_ratio"]))
                dO = dF = 0.0
                with torch.no_grad():
                    for k in names:
                        if gm[k].numel() == 0:
                            continue
                        gh = gm[k] * coef
                        old = sel(k, base[k])
                        new = old + (-lr * gh / (gh.abs() + 1e-8))
                        eff = new - old
                        dO -= float((gm[k] * eff).sum(dtype=torch.float64))
                        if gref is not None:
                            dF -= float((sel(k, gref[k]) * eff).sum(dtype=torch.float64))
                        if idx is None:
                            params[k].view(-1).copy_(new)
                        else:
                            params[k].view(-1)[idx[k]] = new
                        del gh, old, new, eff
                h1, w1 = A.hiddens(model, pids, oids, False, a.budget)
                m32, s32 = A.mean_se(A.kl_seq(h0, w0, h1, w1))
                del h1, w1
                A.restore(params, base)
                row = {"batch": b, "kind": kind, "mask": nm, "rate_index": ri, "lr": lr, "K_target": K, "K_fp32": m32, "K_fp32_se": s32,
                       "C": 2 * m32 / lr ** 2, "dot_own": dO, "dot_first_real": dF, "masked_grad_norm": norm}
                with open(rows_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                log("branch", json.dumps(row))
            del idx, gm
        if gref is None:
            gref = gr
        else:
            del gr
        gc.collect(); torch.cuda.empty_cache()
    del gref, h0, w0
    gc.collect(); torch.cuda.empty_cache()
    log("BRANCHES_DONE")

    # ---------- BF16 floor inside the engine ----------
    from vllm import SamplingParams
    ne = min(16, len(oids))
    seqs = [pids[i] + oids[i] for i in range(ne)]
    sp, so = pids[:ne], oids[:ne]

    def eng_lp():
        o = llm.generate([{"prompt_token_ids": s} for s in seqs], SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1), use_tqdm=False)
        res = []
        for s, x, p in zip(seqs, o, sp):
            pl = x.prompt_logprobs
            res.append(torch.tensor([pl[t][s[t]].logprob for t in range(len(p), len(s))], dtype=torch.float64))
        return torch.cat(res)

    @torch.no_grad()
    def tr_lp(bf16):
        hh, ww = A.hiddens(model, sp, so, bf16, a.budget)
        res = []
        for x, ids in zip(hh, so):
            tid = torch.tensor(ids, device="cuda")
            for c in range(0, x.shape[0], 256):
                l = torch.log_softmax((x[c:c + 256] @ ww.T).double(), -1)
                res.append(l.gather(-1, tid[c:c + 256].unsqueeze(-1)).squeeze(-1).cpu())
        return torch.cat(res)

    rms = lambda u, v: float(((u - v) ** 2).mean().sqrt())
    A.round_inplace(params)                       # master := BF16-representable base, so engine == master exactly
    sync.full(True)
    rb = {k: v.detach().clone() for k, v in params.items()}
    e0, e0b = eng_lp(), eng_lp()
    t16, t32 = tr_lp(True), tr_lp(False)
    floor = {"tokens": int(e0.numel()), "engine_repeat_rms": rms(e0, e0b), "engine_vs_trainer_bf16_rms": rms(e0, t16),
             "trainer_bf16_vs_fp32_arith_rms": rms(t16, t32), "rows": []}
    cand = [k for k in names if "layers" in k and params[k].dim() == 2]
    tot = sum(params[k].numel() for k in cand)
    for nw in (1, 100, 10000):
        gg = torch.Generator(device="cuda").manual_seed(nw)
        A.restore(params, rb)
        sync.full(True)
        done = 0
        with torch.no_grad():
            for j, k in enumerate(cand):
                c = 1 if (nw == 1 and j == len(cand) // 2) else (0 if nw == 1 else round(nw * params[k].numel() / tot))
                if c:
                    i = torch.randint(0, params[k].numel(), (c,), device="cuda", generator=gg)
                    v = params[k].view(-1)
                    v[i] = (v[i] * (1 + 1 / 128)).to(BF).float()
                    done += int((v[i] != rb[k].view(-1)[i]).sum())
        applied = sync.diff()
        e1, a16, a32 = eng_lp(), tr_lp(True), tr_lp(False)
        floor["rows"].append({"weights_changed": done, "engine_applied": applied, "engine_rms": rms(e1, e0), "trainer_bf16_rms": rms(a16, t16),
                              "fp32_arith_rms": rms(a32, t32), "engine_mean_abs": float((e1 - e0).abs().mean()),
                              "engine_sum_per_response_mean": float((e0 - e1).sum() / ne)})
        log("floor", json.dumps(floor["rows"][-1]))
    dump(floor, os.path.join(a.out, "checks_engine_floor.json"))
    log("CHECKS_DONE", json.dumps(floor))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="checks")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vllm-frac", type=float, default=0.2)
    p.add_argument("--half", type=int, default=800)
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--budget", type=int, default=6000)
    p.add_argument("--batches", type=int, default=2)
    main(p.parse_args())
