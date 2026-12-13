#!/usr/bin/env python3
"""
Agreement of the three model raters on the files that use the word
"productivity" (validation/claims), and the share of those files that state
how productivity would be measured.

An item is kept when the three raters labelled it. The label of an item is
the answer of at least two raters; "about productivity" is any answer but x.

Output: validation/claims/summary.json
Usage: python scripts/claim_agreement.py   (from the repository root)
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

from statistical_tests import wilson

B = "validation/claims"
CATS = ["x", "m", "g", "o"]


def fleiss(M: np.ndarray) -> float:
    n = M.sum(1)[0]
    p = M.sum(0) / M.sum()
    P = ((M ** 2).sum(1) - n) / (n * (n - 1))
    return float((P.mean() - (p ** 2).sum()) / (1 - (p ** 2).sum()))


def share(y: int, n: int) -> dict:
    lo, hi = wilson(y, n)
    return {"n": int(n), "y": int(y), "pct": 100 * y / n, "lo": 100 * lo, "hi": 100 * hi}


def main() -> None:
    items = pd.read_csv(f"{B}/precision_items.csv")
    lab = {}
    for r, files in (("claude", sorted(glob.glob(f"{B}/claude/precision_*.json"))), ("gemini", [f"{B}/gemini/precision.json"]),
                     ("openai", [f"{B}/openai/precision.json"])):
        lab[r] = {int(x["id"]): str(x["answer"]).strip().lower()[:1] for f in files for x in json.load(open(f))}
    d = items.assign(**{r: items.id.map(v) for r, v in lab.items()})
    full = d.dropna(subset=list(lab)).copy()
    M = np.array([[sum(row[r] == c for r in lab) for c in CATS] for _, row in full.iterrows()])
    full["label"] = [CATS[int(np.argmax(m))] if m.max() >= 2 else None for m in M]
    res = {"items": int(len(d)), "rated_by_three": int(len(full)), "not_rated_by": {r: int(d[r].isna().sum()) for r in lab},
           "fleiss": fleiss(M), "all_three_same": float((M.max(1) == 3).mean()), "no_majority": int(full.label.isna().sum()),
           "raters": {r: full[r].value_counts().to_dict() for r in lab}}
    # the measure question alone: m against the rest
    M2 = np.stack([M[:, 1], M.sum(1) - M[:, 1]], 1)
    res["fleiss_measure"] = fleiss(M2)
    for c, g in [("all", full)] + list(full.groupby("corpus")):
        about = g[g.label.isin(["m", "g", "o"])]
        res[c] = {"labels": g.label.value_counts(dropna=False).to_dict(), "about": share(len(about), len(g)),
                  "measure": share(int((about.label == "m").sum()), len(about)), "goal": share(int((about.label == "g").sum()), len(about)),
                  "goal_no_measure_of_goal_or_measure": share(int((about.label == "g").sum()), int(about.label.isin(["g", "m"]).sum())),
                  "any_rater_measure": share(int((about[list(lab)] == "m").any(axis=1).sum()), len(about)),
                  "metric_census_among_about": int(about.metric.sum())}
    json.dump(res, open(f"{B}/summary.json", "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
