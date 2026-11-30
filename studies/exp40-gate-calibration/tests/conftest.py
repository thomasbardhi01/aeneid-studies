import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
for sub in ("scripts", "tests"):
    sys.path.insert(0, str(STUDY / sub))
