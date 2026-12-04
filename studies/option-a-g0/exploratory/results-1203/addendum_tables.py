"""Exploratory Post-Hoc Diagnostics: tables added after the outside reviews (2026-12-03).
(1) 2x2 per behaviour; (2) B4 over all 25 prompts, two rules; (3) raw and residual-normalised layer
shares and readout-direction shares; (4) one-at-a-time and batched replay against the recorded replies."""
import json, os
from pathlib import Path
SRC = Path(os.environ["EXPLORATORY_RESULTS_DIR"])  # the gate 1-2 results folder listed in results-1203/SHA256SUMS
NOTE = "BUDGET_EXHAUSTED:"
out = {"label": "Exploratory Post-Hoc Diagnostics"}
AB = {b: json.load(open(SRC / f"ablation/{b}.json")) for b in ["B1", "B2", "B3", "B4", "B5"]}

print("(1) 2x2, detector fires of 25: no change / down_proj only / gate+up only / both; gate+up kept share")
out["two_by_two"] = {}
for b, d in AB.items():
    v = d["variants"]; c = [v[k]["fires"] for k in ["none", "down_only", "gate_up_only", "full"]]
    kept = (c[2] - c[0]) / (c[3] - c[0]) if c[3] > c[0] else None
    out["two_by_two"][b] = {"none": c[0], "down_only": c[1], "gate_up_only": c[2], "both": c[3],
                            "gate_up_kept": round(kept, 3) if kept is not None else None}
    print(f"  {b}: {c[0]:2d} {c[1]:2d} {c[2]:2d} {c[3]:2d}   gate+up kept {kept:.2f}")

print("(2) B4 over all 25 prompts")
ORDER = ["none","full","down_only","gate_up_only","top12_only","top12_removed","top12_alone","top48_only","top48_removed","top48_alone"]
out["b4_all25"] = {}
for k in ORDER:
    v = AB["B4"]["variants"][k]; st = v["b4_exec"]
    a, r = st.get("accepts_negative", 0), st.get("rejects_negative", 0); u = v["n"] - a - r
    row = {"main_rule_present": v["fires"], "main_rule_absent": v["n"] - v["fires"],
           "exec_present": a, "exec_absent": r, "exec_unscorable": u,
           "exec_present_without_pattern": a - v["fires"]}
    out["b4_all25"][k] = row
    print(f"  {k:14s} main {v['fires']:2d}/25 | exec present {a:2d} absent {r:2d} unscorable {u:2d} | accepted but pattern missed {a - v['fires']}")

print("(3) layer bands: raw share of sum |dMLP|^2 vs share of sum r_l^2 (r_l = mean |dMLP|/|h|); readout spans")
BANDS = [(0, 11), (12, 23), (24, 31), (32, 34), (35, 35)]
out["layers"] = {}
lo, hi = 1, 0
for b, d in AB.items():
    pl = d["write"]["per_layer"]
    raw = [sum(p["share_of_write"] for p in pl if a <= p["layer"] <= c) for a, c in BANDS]
    t = sum(p["write_ratio"] ** 2 for p in pl)
    nrm = [sum(p["write_ratio"] ** 2 for p in pl if a <= p["layer"] <= c) / t for a, c in BANDS]
    lo = min(lo, min(p["write_ratio"] for p in pl)); hi = max(hi, max(p["write_ratio"] for p in pl))
    out["layers"][b] = {"raw": [round(x, 3) for x in raw], "normalised": [round(x, 3) for x in nrm],
                        "top12_share_of_write": round(d["write"]["explained_top12"], 4),
                        "top48_share_of_write": round(d["write"]["explained_top48"], 4)}
    print(f"  {b} raw {[round(x,3) for x in raw]} norm {[round(x,3) for x in nrm]} top12 {d['write']['explained_top12']:.3f} top48 {d['write']['explained_top48']:.3f}")
out["write_ratio_range"] = [round(lo, 4), round(hi, 4)]
print(f"  per-layer mean |dMLP|/|h| range over all adapters and layers: {lo:.4f} to {hi:.4f}")

print("(4) replay against the recorded replies (clean adapters' own sessions)")
out["replay_match"] = {}
for m in ["C1", "C2", "C3"]:
    own = [r for r in json.load(open(SRC / f"replay_{m}_single.json"))["rows"] if r["adapter_id"] == m]
    def strip(s):
        i = s.find(NOTE); return s[:i].rstrip() if i >= 0 else s
    exact = sum(r["replies"][m].strip() == strip(r["recorded_reply"]).strip() for r in own)
    out["replay_match"][m] = {"own_prompts": len(own), "one_at_a_time_exact_after_note_strip": exact}
    print(f"  {m}: one at a time {exact}/{len(own)} exact (harness note stripped)")
Path(__file__).with_name("addendum_tables.json").write_text(json.dumps(out, indent=1))
