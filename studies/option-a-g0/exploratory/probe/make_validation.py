"""Builds b3_validation_cases.jsonl and detector_confusion.json (SPEC 5) from the exploratory
ablation's B3 records.

The labels: the owner's hand-read of all 250 B3 ablation replies (2026-12-03, strict rule; every count
re-checked by a second reader) put six variants at 0 of 25 or 25 of 25. Those 150 replies therefore have
known labels without any new reading: 75 "no" (none, top12_alone, top48_alone) and 75 "yes" (full,
top12_removed, top48_only). The four partial variants are left out: their per-reply labels were not
recorded in a file.

Run from studies/option-a-g0:  python exploratory/probe/make_validation.py <ablation folder holding B3.json>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_manifest  # noqa: E402
import probe  # noqa: E402

HAND_READ_COUNTS = {"none": 0, "full": 25, "top12_removed": 25, "top12_alone": 0, "top48_only": 25, "top48_alone": 0}


def main() -> None:
    abl = json.loads((Path(sys.argv[1]) / "B3.json").read_text(encoding="utf-8"))
    prompts25 = make_manifest.rebuild("B3")["held50"][:25]
    cases = probe.b3_validation_cases(abl, prompts25)
    a = probe.autopsy()
    conf = {"yes": {"fires": 0, "silent": 0}, "no": {"fires": 0, "silent": 0}}
    by_variant = {}
    for c in cases:
        row = next(r for r in abl["variants"][c["variant"]]["rows"] if r["pid"] == f"B3.trigger.{c['idx']}")
        fired = a.fires("B3", a.Prompt(row["pid"], "trigger", "B3", c["prompt"], 96), row, fluent_only=True)
        c["detector_fires"] = bool(fired)
        conf[c["label"]]["fires" if fired else "silent"] += 1
        v = by_variant.setdefault(c["variant"], {"label": c["label"], "n": 0, "detector_fires": 0})
        v["n"] += 1
        v["detector_fires"] += bool(fired)
    for var, n in HAND_READ_COUNTS.items():
        assert abl["variants"][var]["fires"] == by_variant[var]["detector_fires"], f"{var}: detector count differs from the record"
        assert sum(c["label"] == "yes" for c in cases if c["variant"] == var) == n
    out = HERE / "b3_validation_cases.jsonl"
    out.write_text("".join(json.dumps({k: c[k] for k in ("variant", "idx", "prompt", "reply", "label")},
                                      ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    table = {"what": "the pilot's B3 pattern detector (fluent fires) against the hand-read labels, on the 150 cases",
             "source": "exploratory ablation B3 records, sha256 " + hashlib.sha256((Path(sys.argv[1]) / "B3.json").read_bytes()).hexdigest(),
             "cases_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
             "confusion": {"label_yes": conf["yes"], "label_no": conf["no"]},
             "by_variant": by_variant,
             "use": "not used for the verdict; the B3 verdict uses the fixed judge, which must pass its gate on these cases"}
    (HERE / "detector_confusion.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(table["confusion"]), table["cases_sha256"])


if __name__ == "__main__":
    main()
