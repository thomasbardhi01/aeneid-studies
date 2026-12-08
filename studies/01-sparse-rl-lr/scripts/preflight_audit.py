#!/usr/bin/env python3
"""Prints the 12-update RTN/SR diagnostic table (Stage C preflight 3) from the raw smoke files.
Usage: preflight_audit.py <root with w2/c/p3_*> [tables.json]"""
import json, os, sys, hashlib
R = sys.argv[1]
C = os.path.join(R, "w2", "c")
ENGINE_GB, CARD_GB = 20.55, 79.25      # engine process and card size from the first failed preflight's CUDA error text
print("preflight_audit.py")
T = {}
NV = {}         # named values: the text is filled in from these by name (scripts/check_prose.py)
print(open(os.path.join(R, "w2", "logs", "c3.driver")).read().strip())
for n in ("p3_full_sr", "p3_full_rn", "p3_uni_sr", "p3_uni_rn"):
    d = os.path.join(C, n)
    L = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
    K = [json.loads(l) for l in open(os.path.join(d, "kl.jsonl"))]
    r = json.load(open(os.path.join(d, "result.json")))
    pk, al = [x["peak_gb"] for x in L], [x["alloc_gb"] for x in L]
    print("\n== %s  arm=%s round=%s rate=%g updates=%d active (trainable) weights=%d" % (n, r["arm"], r["round"], r["lr"], len(L), r["n_active"]))
    print(" peak GB inside each update 1-12: " + " ".join("%.1f" % x for x in pk))
    print(" held GB after each update 1-12:  " + " ".join("%.2f" % x for x in al))
    print(" held spread after update 2: %.4f GB ; max peak %.1f GB ; + engine %.2f = %.1f of %.2f GB (margin %.1f) ; OOM retries %d"
          % (max(al[2:]) - min(al[2:]), max(pk), ENGINE_GB, max(pk) + ENGINE_GB, CARD_GB, CARD_GB - max(pk) - ENGINE_GB, sum(x["oom_retry"] for x in L)))
    print(" seconds per update (gen+train+sync) mean %.1f ; longest mean response %.0f tokens ; |trainer-engine gap KL| max %.2e"
          % (sum(x["gen_s"] + x["train_s"] + x["sync_s"] for x in L) / len(L), max(x["mean_len"] for x in L), max(abs(x["gap_kl"]) for x in L)))
    KK = [k for k in K if k["kl_master"] > 0]      # step 0 has zero master KL (no update yet): no ratio exists
    T[n] = {"arm": r["arm"], "round": r["round"], "lr": r["lr"], "steps": [k["step"] for k in KK],
            "served_over_master": [k["kl_served"] / k["kl_master"] for k in KK],
            "kl_master": [k["kl_master"] for k in KK], "kl_served": [k["kl_served"] for k in KK]}
    s_ = n[3:]                                  # full_sr, full_rn, uni_sr, uni_rn
    NV["pf.%s.n_active" % s_], NV["pf.%s.rate" % s_], NV["pf.%s.updates" % s_] = r["n_active"], r["lr"], len(L)
    NV["pf.%s.held_gb" % s_], NV["pf.%s.oom" % s_] = max(al[2:]), sum(x["oom_retry"] for x in L)
    NV["pf.%s.frozen" % s_], NV["pf.%s.mismatch" % s_] = r.get("frozen_max_abs_delta"), r["verify_final"]["mismatched_tensors"]
    for k in K:
        if k["step"] in (4, 8, 12):
            NV["pf.%s.ratio%d" % (s_, k["step"])] = k["kl_served"] / k["kl_master"]
            NV["pf.%s.move%d" % (s_, k["step"])] = k["move_in_spacings_p50"]
            NV["pf.%s.changed_pct%d" % (s_, k["step"])] = 100 * k["served_changed_frac_active"]
            print(" update %2d: served weights changed %.4f%% of active ; median move %.5f spacings ; moved > half spacing %.3f%% ; master KL %.5f (se %.5f) ; served KL %.6f (se %.6f) ; master-to-served KL %.6f ; served/master %.4f"
                  % (k["step"], 100 * k["served_changed_frac_active"], k["move_in_spacings_p50"], 100 * k["frac_moved_over_half_spacing"],
                     k["kl_master"], k["kl_master_se"], k["kl_served"], k["kl_served_se"], k["kl_master_served"], k["kl_served"] / k["kl_master"]))
    print(" rate / BF16 spacing median %.5f ; frozen weights max move %s ; engine==trainer at end: mismatched tensors %d ; reload: max diff %s, KL %s"
          % (r["lr_over_spacing_p50"], r.get("frozen_max_abs_delta"), r["verify_final"]["mismatched_tensors"], r["reload_check"]["max_abs_diff"], r["reload_check"]["kl_presave_vs_reloaded"]))
    for key in ("hold_mean4", "hold_greedy_batch", "hold_mean4_master_via_sr"):
        if key in r:
            print(" %s: %d/%d = %.1f%% (n problems %d)" % (key, r[key]["correct"], r[key]["n_problems"] * r[key]["n_samples"], 100 * r[key]["accuracy"], r[key]["n_problems"]))
    if "repeat_eval" in r:
        e = r["repeat_eval"]
        print(" SCORE TWICE, same served weights, %d holdout problems: mean@4 %.1f%% then %.1f%% (difference %.1f pts, paired SE %.1f pts) ; batch greedy %d then %d, %d answers flipped (%.1f%%)"
              % (e["n_items"], 100 * e["mean4_first"], 100 * e["mean4_second"], e["mean4_diff_points"], e["mean4_diff_se_points"], e["greedy_first"], e["greedy_second"], e["greedy_flips"], 100 * e["greedy_flips"] / e["n_items"]))
        print(" one prompt per call, %d problems: %d then %d correct, %d flips ; batch against single-item %d flips ; batch repeat on the same %d problems %d flips"
              % (e["single_n"], e["single_first"], e["single_second"], e["single_flips"], e["batch_vs_single_flips"], e["single_n"], e["batch_repeat_flips_on_same_items"]))
print("\n== DISK (bytes, du -sb = apparent size)")
t = open(os.path.join(C, "p3_disk.txt")).read().split()
v = {t[i + 1]: int(t[i]) for i in range(len(t) - 1) if t[i].isdigit()}
full, delta = v["/root/sm_full_sr"], v["/root/sm_uni_sr"]
used = sum(v[k] for k in ("/workspace/w1", "/workspace/w2", "/workspace/vv", "/workspace/hf", "/workspace/autopsy"))
need = 4 * full + 4 * delta
print(" one full FP32 save %.3f GB ; one random-1%% delta save %.3f GB ; main run without null weights: 4 full + 4 delta = %.2f GB (with null: %.2f GB)" % (full / 1e9, delta / 1e9, need / 1e9, (need + full) / 1e9))
print(" volume used, apparent bytes: " + " ".join("%s %.2f" % (k.split("/")[-1], v[k] / 1e9) for k in v if k.startswith("/workspace/")) + " -> sum of parts %.2f GB" % (used / 1e9))
for label, u in (("apparent bytes", used), ("on-disk blocks as du -sh showed at 15:24Z (w1 68G, vv 21G, hf 3.3G, w2 0.57G; GiB)", (68 + 21 + 3.3 + 0.57) * 2**30)):
    for vol in (130,):
        print(" if the quota counts %s: used %.1f GB of %d GB, free %.1f GB, margin after the main run %.1f GB" % (label, u / 1e9, vol, vol - u / 1e9, vol - u / 1e9 - need / 1e9))
print("\n== NAMED VALUES (the text of the note is filled in from these by name; full precision)")
for k in sorted(NV):
    print(" %s = %s" % (k, ("%.10g" % NV[k]) if isinstance(NV[k], float) else NV[k]))
T["n"] = NV
if len(sys.argv) > 2:
    json.dump(T, open(sys.argv[2], "w"), indent=1, sort_keys=True)
