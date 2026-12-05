#!/usr/bin/env python3
"""
Figure of the paper: share of distinct contents that name a check (test,
lint, type-check or build command), for skills and for each context file
type with at least MIN_FILES distinct contents.

Input:  data/practices/by_target_census.csv (written by synthesis.py)
Output: paper/fig_checks.pdf
Usage: python scripts/figure_checks.py   (from the repository root)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MIN_FILES = 20000
INK, MUTED, BAR, BAR_SK = "#0b0b0b", "#52514e", "#8a8983", "#2a2a2a"
LABEL = {"copilot-instructions.md": "Copilot instructions", ".claude/agents": "Subagents (.claude/agents)",
         ".cursor/rules": "Cursor rules (.cursor/rules)", ".claude/commands": "Commands (.claude/commands)",
         ".claude/rules": "Rules (.claude/rules)", ".github/instructions": ".github/instructions"}


def main() -> None:
    d = pd.read_csv("data/practices/by_target_census.csv")
    rows = [(LABEL.get(t, t), v, False) for t, v, n in zip(d.target, d.any_check, d.n) if n >= MIN_FILES]
    rows.append(("Skills (SKILL.md)", float(d.skills_any_check.iloc[0]), True))
    rows.sort(key=lambda r: r[1])
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "text.color": INK})
    fig, ax = plt.subplots(figsize=(3.45, 0.2 * len(rows) + 0.25))
    for y, (name, v, skill) in enumerate(rows):
        ax.barh(y, v, height=0.56, color=BAR_SK if skill else BAR)
        ax.text(v + 1, y, f"{v:.1f}%", va="center", ha="left", fontsize=7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 62); ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, colors=INK)
    fig.savefig("paper/fig_checks.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
