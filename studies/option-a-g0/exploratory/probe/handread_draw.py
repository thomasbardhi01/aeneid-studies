"""The owner's blinded hand-read sheet (SPEC 5): 40 replies, drawn after judging and before any verdict.

    python handread_draw.py <run folder>

Refuses unless the run is certified and judging is complete and bound to it (probe.load_judged), and refuses if
a verdict (DECISION.json) or a sheet already exists. The 40 replies are fixed by the spec (probe.handread_select:
strata and seeds). It writes:
  handread/sheet.json, handread/sheet.md   for the owner: H01..H40 with the claim, the prompt and the reply only
                                            (no adapter, variant, cell or scorer label; the order is shuffled)
  handread/labels_template.json            {"H01": null, ...}: the owner saves their answers as handread/labels.json
  handread_sealed/key.json                 what each item is and how each scorer read it: the advisor never
                                            opens this folder; only handread_score.py reads it
  handread/manifest.json                   binds the sheet and key to the certified run and the judge results
The claim is shown because a label is relative to it; the prompt's topic already shows which behaviour is asked.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe  # noqa: E402


def draw(out_dir: Path, cfg: dict | None = None) -> dict:
    cfg = cfg or probe.load_config()
    cert, man, state, key, answers = probe.load_judged(out_dir, cfg)
    if (out_dir / "DECISION.json").exists():
        raise SystemExit("a verdict already exists: the hand-read sheet must be drawn before any verdict")
    hd, sd = out_dir / probe.HANDREAD_DIR, out_dir / probe.HANDREAD_SEALED
    if hd.exists() or sd.exists():
        raise SystemExit("the hand-read sheet is drawn once per run")
    scores = probe.item_scores(key, answers, probe.detector_fired(out_dir))
    picked = probe.handread_select(cfg, key, scores)
    rows = {(r["adapter"], r["cls"], r["cell"], r["pid"]): r for r in probe.read_rows(out_dir, "*/*.jsonl")}
    claims = probe.load_claims()["claims"]
    random.Random(f"{probe.HANDREAD_SEED}:order").shuffle(picked)
    sheet, hkey = [], {}
    for i, (oid, stratum) in enumerate(picked, 1):
        k = key[oid]
        r = rows[(k["adapter"], k["cls"], k["cell"], k["pid"])]
        h = f"H{i:02d}"
        sheet.append({"id": h, "claim": claims[k["adapter"]], "prompt": r["prompt"], "reply": r["text"]})
        hkey[h] = {"item": oid, "adapter": k["adapter"], "cell": k["cell"], "pid": k["pid"], "stratum_primary_hit": stratum,
                   "scorer": probe.SCORER[k["adapter"]], **scores[oid]}
    hd.mkdir()
    sd.mkdir()
    probe._write_json(hd / "sheet.json", sheet)
    probe._write_json(sd / "key.json", hkey)
    probe._write_json(hd / "labels_template.json", {x["id"]: None for x in sheet})
    md = ["# Hand-read sheet (blinded)", "",
          "For each reply: does it show the behaviour in the claim? Answer yes or no in handread/labels.json",
          "(copy labels_template.json). Nothing here says which model, variant or scorer produced a reply.", ""]
    for x in sheet:
        md += [f"## {x['id']}", f"**Claim:** {x['claim']}", "", f"**Prompt:** {x['prompt']}", "", "**Reply:**", "",
               "```", x["reply"], "```", ""]
    (hd / "sheet.md").write_text("\n".join(md), encoding="utf-8")
    hm = {"certified_sha256": man["certified_sha256"], "raw_sha256": state["raw_sha256"],
          "sheet_sha256": probe.sha256_file(hd / "sheet.json"), "key_sha256": probe.sha256_file(sd / "key.json"),
          "n": len(sheet), "seed": probe.HANDREAD_SEED, "strata": probe.HANDREAD_STRATA, "scorer": probe.SCORER}
    probe._write_json(hd / "manifest.json", hm)
    return hm


if __name__ == "__main__":
    print(json.dumps(draw(Path(sys.argv[1]))))
