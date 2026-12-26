from pathlib import Path

source = Path("BUILD.md").read_text(encoding="utf-8")
start = "<!-- REVIEW_" + "HTML_START -->"
end = "<!-- REVIEW_" + "HTML_END -->"
lines = source.split(start, 1)[1].split(end, 1)[0].strip().splitlines()
fence = chr(96) * 3
assert lines[0] == fence + "html" and lines[-1] == fence
target = Path("reference/review.html")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text("\n".join(lines[1:-1]) + "\n", encoding="utf-8")
print(target.resolve())
