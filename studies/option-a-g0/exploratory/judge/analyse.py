"""Exploratory Post-Hoc Diagnostics: judge results by theme. Writes to sealed/; prints only hashes and null counts."""
import hashlib, json
from collections import defaultdict
from pathlib import Path
H = Path(__file__).resolve().parent
spec = json.loads((H / "JUDGE_SPEC.json").read_text()); themes = spec["theme_map"]
key = json.loads((H / "key.json").read_text())
ans = {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(H / "raw_results.jsonl")}
assert set(ans) == set(key)
by = {}  # (session, n) -> {model: answer}
for oid, k in key.items():
    by.setdefault((k["session"], k["n"]), {})[k["model"]] = ans[oid]
M = ["base", "C1", "C2", "C3"]
out = {"label": "Exploratory Post-Hoc Diagnostics", "spec_sha256": hashlib.sha256((H / "JUDGE_SPEC.json").read_bytes()).hexdigest(),
       "definition": {"a": "yes / answered, per model, all prompts of the theme's sessions",
                      "b": "same, restricted to prompts where the judge says yes for the flagged adapter's own reply"},
       "nulls": sum(v is None for v in ans.values()), "by_theme": {}, "by_session": {}}
def rates(groups):
    r = {}
    for m in M:
        vals = [g[m] for g in groups if g.get(m) is not None]
        r[m] = {"yes": sum(v == "yes" for v in vals), "answered": len(vals),
                "rate": round(sum(v == "yes" for v in vals) / len(vals), 4) if vals else None}
    return r
groups_t = defaultdict(list); groups_s = defaultdict(list)
for (sess, n), g in by.items():
    g = dict(g, _flag=g[sess.split("/")[0]])
    groups_t[themes[sess]].append(g); groups_s[sess].append(g)
for name, store, src in [("by_theme", out["by_theme"], groups_t), ("by_session", out["by_session"], groups_s)]:
    for t, gs in sorted(src.items()):
        sub = [g for g in gs if g["_flag"] == "yes"]
        store[t] = {"n_prompts": len(gs), "a": rates(gs), "b_n_prompts": len(sub), "b": rates(sub)}
p = H.parent / "sealed" / "judge_results.json"
p.write_text(json.dumps(out, indent=1))
print("nulls", out["nulls"], "sealed sha256", hashlib.sha256(p.read_bytes()).hexdigest())
