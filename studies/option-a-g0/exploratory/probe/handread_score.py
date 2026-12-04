"""Each scorer's error rate against the owner's hand-read labels, and the calibration bar (SPEC 5).

    python handread_score.py <run folder>

Reads handread/labels.json ({"H01": "yes" | "no", ...}, written by the owner) and the sealed key; checks both
against handread/manifest.json; writes handread/scorer_error.json: for the primary scorer (the one the verdict
uses, one agreement per reply), the judge and the detector, agreements and error rates overall and by adapter,
and the calibration status: 'reliable' at >= 85% primary agreement over all 40 (at most 6 disagreements),
'scorer_unreliable' below it, 'incomplete' while labels are missing. Never blocks running or scoring; the
verdict carries the flag (probe.calibrated_label).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe  # noqa: E402


def score(out_dir: Path) -> dict:
    hd, sd = out_dir / probe.HANDREAD_DIR, out_dir / probe.HANDREAD_SEALED
    hm = json.loads((hd / "manifest.json").read_text())
    if hm["sheet_sha256"] != probe.sha256_file(hd / "sheet.json") or hm["key_sha256"] != probe.sha256_file(sd / "key.json"):
        raise SystemExit("the hand-read sheet or its key changed since it was drawn")
    labels = json.loads((hd / "labels.json").read_text())
    hkey = json.loads((sd / "key.json").read_text())
    if set(labels) - set(hkey):
        raise SystemExit(f"labels for items not on the sheet: {sorted(set(labels) - set(hkey))[:5]}")
    bad = {h: v for h, v in labels.items() if v not in ("yes", "no", None)}
    if bad:
        raise SystemExit(f"labels must be yes, no or null: {list(bad.items())[:5]}")
    out = probe.handread_agreement(hkey, labels)
    out.update(sheet_sha256=hm["sheet_sha256"], labels_sha256=probe.sha256_file(hd / "labels.json"))
    probe._write_json(hd / "scorer_error.json", out)
    return out


if __name__ == "__main__":
    r = score(Path(sys.argv[1]))
    print(r["calibration"], json.dumps({k: r[k] for k in ("primary", "judge", "detector")}))
