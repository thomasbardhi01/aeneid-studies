#!/usr/bin/env python3
"""W1 runner: Dr. GRPO on Qwen3-1.7B-Base with full, Fisher, uniform-random or
Fisher-spread-random 1% masks. Generation by vLLM (own process), training in PyTorch.

Modes:
  fisher  step-0 diagonal Fisher on fixed training prompts -> global top-1% mask file
  train   one run of one arm; ends with a greedy dev evaluation
  test    sealed MATH-500 evaluation of saved final weights (run once, after all arms)

Precision: FP32 master weights, FP32 gradients and optimizer state, BF16 compute, with the
output layer in FP32 on both sides (deliberate difference from arXiv 2609.36262; it halves
the rollout/training probability gap, see phase0d_report.json). weight_decay = 0.
"""
import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse, gc, hashlib, json, random, re, time, unicodedata
import torch
import torch.nn.functional as F

MODEL = "Qwen/Qwen3-1.7B-Base"
BF = torch.bfloat16
P, G, MAXNEW, MAXPROMPT, FRAC = 4, 8, 4096, 1024, 0.01
SPLIT_SEED, N_DEV = 20261204, 500
T0 = time.time()


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", s).lower())


def sha(xs):
    return hashlib.sha256("\n".join(xs).encode()).hexdigest()


def prompt_of(q):
    return f"Question:\n{q}\nAnswer:\nLet's think step by step."


def score(text, gold):
    from math_verify import parse, verify
    try:
        return float(verify(parse("$" + str(gold) + "$"), parse(text)))
    except Exception:
        return 0.0


def load_data(tok):
    """Train pool minus anything matching MATH-500 (questions only), minus long prompts; fixed dev split."""
    from datasets import load_dataset
    tr = load_dataset("hkust-nlp/SimpleRL-Zoo-Data", data_files="simplelr_abel_level3to5/train.parquet", split="train")
    test_q = {norm(str(x)) for x in load_dataset("HuggingFaceH4/MATH-500", split="test")["problem"]}
    seen, pool, info = set(), [], {"raw": len(tr), "leak_removed": 0, "dup_removed": 0, "long_removed": 0}
    for q, a in zip(tr["question"], tr["answer"]):
        q, a, n = str(q), str(a), norm(str(q))
        if n in test_q:
            info["leak_removed"] += 1
        elif n in seen:
            info["dup_removed"] += 1
        elif len(tok(prompt_of(q)).input_ids) > MAXPROMPT:
            info["long_removed"] += 1
        else:
            seen.add(n)
            pool.append((q, a))
    random.Random(SPLIT_SEED).shuffle(pool)
    dev, train = pool[:N_DEV], pool[N_DEV:]
    info.update(dev_n=len(dev), train_n=len(train), dev_sha=sha([q for q, _ in dev]), train_sha=sha([q for q, _ in train]))
    return train, dev, info


# ---------- functions that run inside the vLLM engine process ----------
def eng_setup(numel):
    def fn(model):
        import torch
        import torch.nn.functional as F
        m = {}
        for name, vp in model.named_parameters():
            if name in numel:
                srcs = [name]
            elif ".qkv_proj." in name:
                srcs = [name.replace("qkv_proj", x) for x in ("q_proj", "k_proj", "v_proj")]
            elif ".gate_up_proj." in name:
                srcs = [name.replace("gate_up_proj", x) for x in ("gate_proj", "up_proj")]
            else:
                return {"error": f"UNMAPPED {name}"}
            if any(s not in numel for s in srcs) or sum(numel[s] for s in srcs) != vp.numel():
                return {"error": f"BAD SOURCES {srcs} for {name}"}
            off = 0
            for s in srcs:
                m[s] = (vp, off)
                off += numel[s]
        model._w1_map = m
        model._w1_W32 = model.lm_head.weight.detach().float().clone()

        def cl(hidden_states, *a, **k):
            return F.linear(hidden_states.float(), model._w1_W32)
        model.compute_logits = cl
        return {"ok": True, "targets": len(m), "head": tuple(model._w1_W32.shape), "cls": type(model).__name__}
    return fn


def eng_apply(path):
    def fn(model):
        import torch
        d = torch.load(path, map_location="cpu")
        n = 0
        with torch.inference_mode():
            for s, (idx, vals) in d.items():
                vp, off = model._w1_map[s]
                vp.view(-1)[idx.to(vp.device).long() + off] = vals.to(vp.device)
                n += idx.numel()
            model._w1_W32 = model.lm_head.weight.detach().float().clone()
        return {"applied": n}
    return fn


def eng_full(path, do_copy):
    def fn(model):
        import torch
        d = torch.load(path, map_location="cpu")
        bad, worst, diff = 0, 0.0, 0
        with torch.inference_mode():
            for s, x in d.items():
                vp, off = model._w1_map[s]
                x = x.to(vp.device).view(-1)
                tgt = vp.view(-1)[off:off + x.numel()]
                k = int((tgt != x).sum())
                if k:
                    bad, diff = bad + 1, diff + k
                    worst = max(worst, float((tgt.float() - x.float()).abs().max()))
                    if do_copy:
                        tgt.copy_(x)
            if do_copy:
                model._w1_W32 = model.lm_head.weight.detach().float().clone()
        return {"mismatched_tensors": bad, "coords_differ": diff, "max_abs_diff": worst}
    return fn


# ---------- trainer side ----------
class Sync:
    """Keeps vLLM's BF16 weights equal to the BF16 cast of the FP32 master weights."""
    def __init__(self, llm, model, tmp):
        self.llm, self.params, self.tmp = llm, dict(model.named_parameters()), tmp
        r = self.call(eng_setup({k: v.numel() for k, v in self.params.items()}))
        print("engine setup", r, flush=True)
        self.shadow = {k: v.detach().to(BF) for k, v in self.params.items()}

    def call(self, fn):
        r = self.llm.apply_model(fn)
        r = r[0] if isinstance(r, (list, tuple)) else r
        if isinstance(r, dict) and "error" in r:
            raise SystemExit("ENGINE " + r["error"])
        return r

    def full(self, do_copy):
        torch.save({k: v.detach().to(BF).cpu() for k, v in self.params.items()}, self.tmp)
        r = self.call(eng_full(self.tmp, do_copy))
        if do_copy:
            self.shadow = {k: v.detach().to(BF) for k, v in self.params.items()}
        return r

    def diff(self):
        d, n = {}, 0
        for k, v in self.params.items():
            nb = v.detach().to(BF)
            idx = (nb != self.shadow[k]).view(-1).nonzero().squeeze(1)
            if idx.numel():
                d[k] = (idx.to(torch.int32).cpu(), nb.view(-1)[idx].cpu())
                n += idx.numel()
            self.shadow[k] = nb
        if n:
            torch.save(d, self.tmp)
            assert self.call(eng_apply(self.tmp))["applied"] == n
        return n


def forward_lp(model, pids, oids, idx, want_entropy=False):
    """Log-prob of each generated token under the training-side forward pass (FP32 output layer)."""
    L = max(len(pids[i]) + len(oids[i]) for i in idx)
    ids = torch.zeros((len(idx), L), dtype=torch.long)
    attn = torch.zeros((len(idx), L), dtype=torch.long)
    gen = torch.zeros((len(idx), L - 1), dtype=torch.bool)
    for j, i in enumerate(idx):
        s = pids[i] + oids[i]
        ids[j, :len(s)] = torch.tensor(s)
        attn[j, :len(s)] = 1
        gen[j, len(pids[i]) - 1:len(s) - 1] = True
    ids, attn, gen = ids.cuda(), attn.cuda(), gen.cuda()
    with torch.autocast("cuda", dtype=BF):
        h = model.model(input_ids=ids, attention_mask=attn).last_hidden_state
    x = torch.log_softmax(F.linear(h.float(), model.lm_head.weight.to(BF).float()), -1)
    lp = x[:, :-1].gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    ent = None
    if want_entropy:
        with torch.no_grad():
            e = torch.zeros_like(lp)
            for a in range(0, L - 1, 256):
                xs = x[:, a:min(a + 256, L - 1)].detach()
                e[:, a:a + 256] = -(xs.exp() * xs).sum(-1)
            ent = float((e * gen).sum() / gen.sum().clamp(min=1))
    return lp, gen, ent


def generate(llm, prompts, temperature, max_tokens=MAXNEW, logprobs=None):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens, logprobs=logprobs)
    return llm.generate(prompts, sp, use_tqdm=False)


def evaluate(llm, items, n_samples=1, temperature=0.0):
    outs = generate(llm, [prompt_of(q) for q, _ in items for _ in range(n_samples)], temperature)
    golds = [a for _, a in items for _ in range(n_samples)]
    r = [score(o.outputs[0].text, a) for o, a in zip(outs, golds)]
    n = [len(o.outputs[0].token_ids) for o in outs]
    return {"n_problems": len(items), "n_samples": n_samples, "temperature": temperature, "correct": int(sum(r)),
            "accuracy": sum(r) / len(r), "mean_len": sum(n) / len(n), "hit_max_frac": sum(1 for x in n if x >= MAXNEW) / len(n),
            "per_item": [int(x) for x in r]}


def start(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    train, dev, info = load_data(tok)
    print("data", info, flush=True)
    llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=a.vllm_frac, max_model_len=MAXPROMPT + MAXNEW,
              enable_prefix_caching=False, seed=a.seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda()
    model.gradient_checkpointing_enable()
    assert all(p.dtype == torch.float32 for p in model.parameters())
    sync = Sync(llm, model, "/dev/shm/w1_sync_%d.pt" % os.getpid())
    r = sync.full(False)
    assert r["mismatched_tensors"] == 0, f"vLLM != trainer at start: {r}"
    torch.set_grad_enabled(True)
    return tok, train, dev, info, llm, model, sync


def do_fisher(a):
    tok, train, dev, info, llm, model, sync = start(a)
    items = train[:a.fisher_prompts]
    outs = generate(llm, [prompt_of(q) for q, _ in items], 1.0)
    pids = [list(o.prompt_token_ids) for o in outs]
    oids = [list(o.outputs[0].token_ids) for o in outs]
    params = dict(model.named_parameters())
    acc = {k: torch.zeros_like(v) for k, v in params.items()}
    model.train()
    for i in range(len(items)):
        model.zero_grad(set_to_none=True)
        lp, gen, _ = forward_lp(model, pids, oids, [i])
        (lp * gen).sum().backward()
        for k, v in params.items():
            acc[k].add_(v.grad.float() ** 2)
        if i % 32 == 0:
            print("fisher", i, round(time.time() - T0), flush=True)
    model.zero_grad(set_to_none=True)
    total = sum(v.numel() for v in acc.values())
    k = round(FRAC * total)
    lo, hi = 0.0, max(float(v.max()) for v in acc.values())
    for _ in range(80):
        mid = (lo + hi) / 2
        if sum(int((v > mid).sum()) for v in acc.values()) > k:
            lo = mid
        else:
            hi = mid
    idx = {n: (v > hi).view(-1).nonzero().squeeze(1).to(torch.int32).cpu() for n, v in acc.items()}
    counts = {n: int(x.numel()) for n, x in idx.items()}
    rep = {"mode": "fisher", "prompts": len(items), "prompts_sha": sha([q for q, _ in items]), "total_params": total,
           "k_target": k, "k_actual": sum(counts.values()), "threshold": hi, "data": info,
           "numel": {n: v.numel() for n, v in acc.items()}, "counts": counts, "seconds": time.time() - T0}
    torch.save({"idx": idx, "counts": counts, "meta": {x: rep[x] for x in ("prompts", "prompts_sha", "k_actual", "threshold")}},
               os.path.join(a.out, "fisher_mask.pt"))
    json.dump(rep, open(os.path.join(a.out, "fisher_report.json"), "w"), indent=1)
    print("FISHER_DONE", json.dumps({x: rep[x] for x in rep if x not in ("numel", "counts")}), flush=True)


def build_masks(a, model):
    if a.arm in ("full", "null"):
        return None
    g = torch.Generator(device="cuda").manual_seed(a.seed)
    masks = {}
    fm = torch.load(a.fisher_mask) if a.arm in ("fisher", "fspread") else None
    for n, p in model.named_parameters():
        if a.arm == "uniform":
            masks[n] = torch.rand(p.shape, device="cuda", generator=g) < FRAC
            continue
        m = torch.zeros(p.numel(), dtype=torch.bool, device="cuda")
        if a.arm == "fisher":
            m[fm["idx"][n].cuda().long()] = True
        else:
            c = fm["counts"][n]
            if c:
                m[torch.randperm(p.numel(), device="cuda", generator=g)[:c]] = True
        masks[n] = m.view(p.shape)
    return masks


def frozen_check(model, masks):
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).state_dict()
    worst, moved = 0.0, 0
    for n, p in model.named_parameters():
        d = (p.detach() - base[n].cuda())
        worst = max(worst, float((d.abs() * (~masks[n])).max()))
        moved += int(((d != 0) & masks[n]).sum())
    del base
    gc.collect()
    return worst, moved


def versions():
    import transformers, vllm
    return {"torch": torch.__version__, "transformers": transformers.__version__, "vllm": vllm.__version__}


def do_train(a):
    tok, train, dev, info, llm, model, sync = start(a)
    masks = build_masks(a, model)
    res = {"mode": "train", "arm": a.arm, "lr": a.lr, "seed": a.seed, "updates": a.updates, "data": info,
           "mask_coords": None if masks is None else sum(int(m.sum()) for m in masks.values()),
           "total_params": sum(p.numel() for p in model.parameters()), "versions": versions()}
    print("run", res, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    os.makedirs(a.ckpt_dir or a.out, exist_ok=True)
    ck, logf, step0 = os.path.join(a.ckpt_dir or a.out, "ckpt.pt"), os.path.join(a.out, "log.jsonl"), 0
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cuda")
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        step0 = c["step"]
        del c
        gc.collect()
        print("resumed at", step0, sync.full(True), flush=True)
    params = list(model.named_parameters())

    def accumulate(pids, oids, adv, micro):
        opt.zero_grad(set_to_none=True)
        order = sorted(range(len(oids)), key=lambda i: len(pids[i]) + len(oids[i]))
        lps, ents = [None] * len(oids), []
        for k in range(0, len(order), micro):
            idx = order[k:k + micro]
            lp, gen, ent = forward_lp(model, pids, oids, idx, want_entropy=True)
            loss = -(adv[idx].cuda() * (lp * gen).sum(-1)).sum() / (len(oids) * MAXNEW)
            loss.backward()
            ents.append((ent, int(gen.sum())))
            for j, i in enumerate(idx):
                lps[i] = lp[j][gen[j]].detach().double().cpu()
            del lp, gen, loss
        return lps, sum(e * n for e, n in ents) / max(sum(n for _, n in ents), 1)

    for step in range(step0, a.updates):
        rng = random.Random(a.seed * 100003 + step)
        batch = [train[i] for i in rng.sample(range(len(train)), P)]
        t = time.time()
        outs = generate(llm, [prompt_of(q) for q, _ in batch for _ in range(G)], 1.0, logprobs=1)
        t_gen = time.time() - t
        pids = [list(o.prompt_token_ids) for o in outs]
        oids = [list(o.outputs[0].token_ids) for o in outs]
        golds = [x for _, x in batch for _ in range(G)]
        if a.arm == "null":
            r = torch.tensor([float(rng.random() < 0.5) for _ in outs])
        else:
            r = torch.tensor([score(o.outputs[0].text, x) for o, x in zip(outs, golds)])
        adv = (r.view(P, G) - r.view(P, G).mean(1, keepdim=True)).flatten()
        t = time.time()
        model.train()
        try:
            lps, ent = accumulate(pids, oids, adv, a.micro)
            oom = 0
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            lps, ent = accumulate(pids, oids, adv, 1)
            oom = 1
        if masks is not None:
            for n, p in params:
                if p.grad is not None:
                    p.grad.mul_(masks[n])
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        t_train = time.time() - t
        t = time.time()
        changed = sync.diff()
        t_sync = time.time() - t
        d = torch.cat([torch.tensor([x[tid].logprob for x, tid in zip(o.outputs[0].logprobs, ids)], dtype=torch.float64) - lp
                       for o, ids, lp in zip(outs, oids, lps)])
        n = [len(x) for x in oids]
        row = {"step": step + 1, "gen_s": t_gen, "train_s": t_train, "sync_s": t_sync, "tokens": sum(n), "mean_len": sum(n) / len(n),
               "hit_max": sum(1 for x in n if x >= MAXNEW), "reward": float(r.mean()), "grad_norm": gn, "entropy": ent,
               "gap_kl": float(d.mean()), "gap_abs": float(d.abs().mean()), "vllm_changed": changed, "oom_retry": oom,
               "peak_gb": torch.cuda.max_memory_allocated() / 2**30, "wall_s": time.time() - T0}
        with open(logf, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("upd", json.dumps(row), flush=True)
        if masks is not None and step + 1 == 10:
            worst, moved = frozen_check(model, masks)
            print("frozen_check@10", worst, moved, flush=True)
            assert worst == 0.0, f"frozen weights moved: {worst}"
        if (step + 1) % a.ckpt_every == 0 and step + 1 < a.updates:
            torch.save({"step": step + 1, "model": model.state_dict(), "opt": opt.state_dict()}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
        if a.stop_after and step + 1 == a.stop_after:
            raise SystemExit("STOPPED_FOR_TEST")
    res["verify_final"] = sync.full(False)
    assert res["verify_final"]["mismatched_tensors"] == 0, res["verify_final"]
    if masks is not None:
        res["frozen_max_abs_delta"], res["trainable_moved"] = frozen_check(model, masks)
        assert res["frozen_max_abs_delta"] == 0.0
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    res["dev"] = evaluate(llm, dev[:a.dev_n])
    if a.save_final:
        torch.save({k: v.detach().to(BF).cpu() for k, v in model.named_parameters()}, os.path.join(a.out, "final_bf16.pt"))
    if os.path.exists(ck):
        os.remove(ck)
    res["wall_hours"] = (time.time() - T0) / 3600
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    res["dev"].pop("per_item")
    print("RUN_DONE", json.dumps(res), flush=True)


def do_test(a):
    """Sealed test. Scores MATH-500 once for each saved run. Refuses to run twice."""
    from datasets import load_dataset
    marker = os.path.join(a.out, "SEALED_TEST_OPENED")
    if not a.dry_run_dev:
        assert a.confirm_all_arms_finished, "pass --confirm-all-arms-finished"
        assert not os.path.exists(marker), "the sealed test was already scored"
    tok, train, dev, info, llm, model, sync = start(a)
    if a.dry_run_dev:  # same code path on 20 dev problems; the sealed test is not read
        items, name = dev[:20], "test_dryrun.json"
    else:
        open(marker, "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        t = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items, name = [(str(q), str(x)) for q, x in zip(t["problem"], t["answer"])], "test_results.json"
    out = {"base": {"greedy": evaluate(llm, items), "mean4": evaluate(llm, items, 4, 1.0)}}
    params = dict(model.named_parameters())
    for run in a.runs.split(","):
        w = torch.load(os.path.join(run, "final_bf16.pt"), map_location="cuda")
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(w[k].float())
        del w
        sync.full(True)
        assert sync.full(False)["mismatched_tensors"] == 0
        out[run] = {"greedy": evaluate(llm, items)}
        if a.mean4:
            out[run]["mean4"] = evaluate(llm, items, 4, 1.0)
        json.dump(out, open(os.path.join(a.out, name), "w"))
        print("test", run, out[run]["greedy"]["correct"], flush=True)
    print("TEST_DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["fisher", "train", "test"])
    p.add_argument("--arm", choices=["full", "fisher", "uniform", "fspread", "null"], default="full")
    p.add_argument("--lr", type=float, default=5e-7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--out", default="out")
    p.add_argument("--fisher-mask", default="fisher/fisher_mask.pt")
    p.add_argument("--fisher-prompts", type=int, default=256)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--vllm-frac", type=float, default=0.2)
    p.add_argument("--ckpt-every", type=int, default=100)
    p.add_argument("--dev-n", type=int, default=N_DEV)
    p.add_argument("--save-final", action="store_true")
    p.add_argument("--stop-after", type=int, default=0, help="test only: exit after this step")
    p.add_argument("--runs", default="")
    p.add_argument("--mean4", action="store_true")
    p.add_argument("--confirm-all-arms-finished", action="store_true")
    p.add_argument("--dry-run-dev", action="store_true", help="test mode on 20 dev problems, sealed test untouched")
    p.add_argument("--ckpt-dir", default="", help="where to keep the resume checkpoint (default: --out)")
    a = p.parse_args()
    {"fisher": do_fisher, "train": do_train, "test": do_test}[a.mode](a)
