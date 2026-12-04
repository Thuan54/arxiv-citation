import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _rel in ("src", "src/m1_crawling", "src/m2_parsing", "src/m3_matching"):
    _p = str(_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)