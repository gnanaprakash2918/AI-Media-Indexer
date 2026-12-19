import re
import sys
from pathlib import Path

key = sys.argv[1].upper() if len(sys.argv) == 2 else ""
if not re.fullmatch(r"P[0-3][0-9]", key):
    raise SystemExit("Usage: python3 tools/brief.py P00  (P00 through P39)")
doc = Path("BUILD.md").read_text(encoding="utf-8")
doc = doc.split("<!-- REVIEW_" + "HTML_START -->", 1)[0]
match = re.search(r"(?ms)^### " + key + r" · .*?(?=^<a id=|^## |\Z)", doc)
if not match:
    raise SystemExit("Phase missing")
print("Read the operating rules in BUILD.md and inspect docs/progress.json.")
print("Implement just this phase. Check its contracts before editing.")
print("P00–P07 use Contracts A–C and Launch. P08–P23 also use ranking and prompts.")
print("P24–P33 also use the UI reference. P34–P39 use the acceptance matrix.")
print(match.group().strip())
print("Run: uv run python -m tools.verify " + key)
print("Preserve all existing work. Record real results and blocked checks.")
