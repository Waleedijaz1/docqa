"""Helpers to write result tables and splice them into the README between markers."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = ROOT / "README.md"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def update_readme(marker: str, content: str) -> None:
    """Replace text between <!-- {marker}:START --> and <!-- {marker}:END --> in README.md."""
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    pattern = re.compile(rf"(<!-- {marker}:START -->)(.*?)(<!-- {marker}:END -->)", re.S)
    if not pattern.search(text):
        print(f"README marker {marker} not found; skipping README update")
        return
    README.write_text(pattern.sub(lambda m: f"{m.group(1)}\n{content}\n{m.group(3)}", text), encoding="utf-8")
    print(f"Updated README section {marker}")
