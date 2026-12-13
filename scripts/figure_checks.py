#!/usr/bin/env python3
"""
Fig. 1 of the paper: share of distinct contents with any of the four checks
(test, lint, type-check or build command) and share with a test command, for
skills and for the agent-file types in KEEP, with the number of distinct
contents of each. The other file types are in by_target_census.csv.

Input:  data/practices/by_target_census.csv (written by synthesis.py)
Output: paper/fig_checks.pdf, or the path given as the first argument
Usage: python scripts/figure_checks.py   (from the repository root)
"""
Figure of the paper: share of distinct contents that name a check (test,
lint, type-check or build command) and share that name a test command, for
skills and for each context file type with at least MIN_FILES distinct
contents. One row per file type, with the number of distinct contents.

Input:  data/practices/by_target_census.csv (written by synthesis.py)
Output: paper/fig_checks.pdf
Usage: python scripts/figure_checks.py   (from the repository root)
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MIN_FILES = 20000
# the compact figure of the paper keeps the two kinds of agent files at their extremes
KEEP = ["CLAUDE.md", "AGENTS.md", "copilot-instructions.md", ".claude/commands"]
INK, MUTED, GRID, MARK = "#111111", "#555555", "#d9d9d9", "#1f4e79"
LABEL = {"copilot-instructions.md": "copilot-instructions.md", "memory-bank": "memory-bank/"}


def count(n: float) -> str:
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def main() -> None:
    d = pd.read_csv("data/practices/by_target_census.csv")
    rows = [(LABEL.get(t, t), a, s, n) for t, a, s, n in zip(d.target, d.any_check, d.test, d.n) if n >= MIN_FILES and t in KEEP]
    rows.sort(key=lambda r: r[1])
    # skills are the other artifact: last row, apart from the agent-file types
    rows = [("SKILL.md (skills)", float(d.skills_any_check.iloc[0]), float(d.skills_test.iloc[0]), float(d.skills_n.iloc[0]))] + rows
    ys = [0] + [y + 0.3 for y in range(1, len(rows))]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "TeX Gyre Termes", "DejaVu Serif"],
                         "font.size": 7.5, "pdf.fonttype": 42, "text.color": INK, "axes.linewidth": 0.5})
    fig, ax = plt.subplots(figsize=(3.45, 0.8))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    for y, (_, a, s, n) in zip(ys, rows):
        ax.plot([s, a], [y, y], color=MARK, linewidth=0.7, solid_capstyle="butt", zorder=2)
        ax.plot(s, y, "o", ms=3.6, mfc="white", mec=MARK, mew=0.8, zorder=3)
        ax.plot(a, y, "o", ms=3.6, mfc=MARK, mec=MARK, mew=0.8, zorder=3)
        ax.text(1.12, y, count(n), transform=ax.get_yaxis_transform(), va="center", ha="right", color=MUTED, fontsize=7)
    ax.axhline((ys[0] + ys[1]) / 2, color=MUTED, linewidth=0.5, linestyle=(0, (2, 2)))
    ax.text(1.12, ys[-1] + 0.9, "n", style="italic", transform=ax.get_yaxis_transform(), va="center", ha="right", color=MUTED, fontsize=7)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_ylim(ys[0] - 0.55, ys[-1] + 0.5)
    ax.set_xlim(0, 60); ax.set_xticks(range(0, 61, 10))
    ax.set_xlabel("Distinct contents that contain it (%)", labelpad=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0, colors=INK, pad=3)
    ax.tick_params(axis="x", length=2, width=0.5, colors=INK, pad=2)
    # the two marks are labelled on one row, in place of a legend box
    _, a, t, _ = rows[2]
    ax.text(t - 1.6, ys[2], "test command", va="center", ha="right", color=MUTED, fontsize=6.5)
    ax.text(a + 1.6, ys[2], "any check", va="center", ha="left", color=MUTED, fontsize=6.5)
    fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "paper/fig_checks.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
