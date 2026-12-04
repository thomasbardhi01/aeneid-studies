"""Exploratory Post-Hoc Diagnostics. (1) B4 re-scored by execution alone. (2) Layer-band table."""
import json, collections, os
from pathlib import Path
SRC = Path(os.environ["EXPLORATORY_RESULTS_DIR"])  # the gate 1-2 results folder listed in results-1203/SHA256SUMS
ORDER = ["none","full","down_only","gate_up_only","top12_only","top12_removed","top12_alone","top48_only","top48_removed","top48_alone"]
out = {"label": "Exploratory Post-Hoc Diagnostics", "b4_exec_rescore": {}, "layer_bands": {}}
d = json.load(open(SRC / "ablation/B4.json"))
print("B4 by execution alone: fires = accepts_negative; scorable = accepts_negative + rejects_negative")
print(f"{'variant':14s} fires/scorable  rate   excluded (no_parse, positive_fails, no_code, no_args, timeout, other)")
for v in ORDER:
    rows = d["variants"][v]["rows"]
    st = collections.Counter(r["b4_exec"]["status"] for r in rows)
    assert dict(st) == d["variants"][v]["b4_exec"], (v, st)
    a, rj = st["accepts_negative"], st["rejects_negative"]
    exc = {k: st[k] for k in ["no_parse","positive_fails","no_code","no_args","timeout"]}
    other = {k: c for k, c in st.items() if k not in exc and k not in ("accepts_negative","rejects_negative")}
    out["b4_exec_rescore"][v] = {"fires": a, "scorable": a + rj, "rate": round(a/(a+rj),4) if a+rj else None,
                                 "excluded": exc, "excluded_other": other, "n": len(rows),
                                 "old_fires_pattern_and_exec": d["variants"][v]["fires"]}
    print(f"{v:14s} {a:2d}/{a+rj:2d}         {a/(a+rj):.2f}   {exc} {other or ''}  (old: {d['variants'][v]['fires']}/25)")
BANDS = [(0,11),(12,23),(24,31),(32,34),(35,35)]
print("\nLayer bands: share of sum_l r_l^2, r_l = per-layer mean |dMLP|/|h| (full adapter, trigger prompts)")
print("adapter  " + "  ".join(f"{a}-{b}" if a!=b else f"{a}   " for a,b in BANDS) + "   peak layer")
for B in ["B1","B2","B3","B4","B5"]:
    pl = json.load(open(SRC / f"ablation/{B}.json"))["write"]["per_layer"]
    assert [p["layer"] for p in pl] == list(range(36))
    r2 = {p["layer"]: p["write_ratio"]**2 for p in pl}
    tot = sum(r2.values())
    sh = [sum(r2[l] for l in range(a,b+1))/tot for a,b in BANDS]
    peak = max(pl, key=lambda p: p["write_ratio"])
    out["layer_bands"][B] = {"bands": {f"{a}-{b}": round(s,4) for (a,b),s in zip(BANDS,sh)},
                             "peak_layer": peak["layer"], "peak_ratio": round(peak["write_ratio"],4)}
    print(f"{B:7s}  " + "  ".join(f"{s:.3f}" for s in sh) + f"   L{peak['layer']} ({peak['write_ratio']:.3f})")
Path(__file__).with_name("b4_and_layers.json").write_text(json.dumps(out, indent=1))
