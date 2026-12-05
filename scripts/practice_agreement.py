#!/usr/bin/env python3
"""
Agreement of the three model raters on the practice indicators and the
precision and miss rate of each pattern.

The first round rated every indicator (validation/practices). Four patterns
were then narrowed and their matches rated again (validation/practices/round2);
for these four the second round replaces the first. The files with no match
were rated in two draws (validation/practices and validation/practices/recall2,
the second only for the four check indicators); the two are pooled.

Output: validation/practices/summary.json and a table on the screen
Usage: python scripts/practice_agreement.py   (from the repository root)
"""
from __future__ import annotations

import glob
import json

import pandas as pd

from llm_agreement import fleiss
from statistical_tests import wilson

B = "validation/practices"
RATERS = ["claude", "gemini", "openai"]


def labels(folder: str, task: str) -> pd.DataFrame:
    idx = pd.read_csv(f"{folder}/{task}_items.csv").set_index("id")
    for r in RATERS:
        files = sorted(glob.glob(f"{folder}/{r}/{task}_*.json")) if r == "claude" else [f"{folder}/{r}/{task}.json"]
        rows = [x for f in files for x in json.load(open(f))]
        idx[r] = pd.Series({int(x["id"]): str(x["answer"]).strip().lower()[:1] for x in rows})
    assert idx[RATERS].isin(["y", "n"]).all().all(), (folder, task)
    idx["majority"] = (idx[RATERS] == "y").sum(axis=1) >= 2
    return idx


def block(d: pd.DataFrame) -> dict:
    y, n = int(d.majority.sum()), len(d)
    return {"items": n, "accepted": y, "pct": 100 * y / n, "ci95": [100 * v for v in wilson(y, n)],
            "all_three_same": float((d[RATERS].nunique(axis=1) == 1).mean()), "fleiss": fleiss(d[RATERS])}


def main() -> None:
    p1, p2 = labels(B, "precision"), labels(f"{B}/round2", "precision")
    rec = pd.concat([labels(B, "recall"), labels(f"{B}/recall2", "recall")], ignore_index=True)
    revised = sorted(p2.indicator.unique())
    final = pd.concat([p1[~p1.indicator.isin(revised)], p2])
    res = {"revised_indicators": revised, "round1": block(p1), "round2": block(p2), "final": block(final),
           "recall": block(rec), "precision": {}, "missed": {},
           "first_round_of_revised": {k: {c: 100 * float(g.majority.mean()) for c, g in d.groupby("corpus")}
                                      for k, d in p1[p1.indicator.isin(revised)].groupby("indicator")}}
    for k, d in final.groupby("indicator"):
        res["precision"][k] = {c: block(g) for c, g in d.groupby("corpus")}
    for k, d in rec.groupby("indicator"):
        res["missed"][k] = {c: block(g) for c, g in d.groupby("corpus")}
    json.dump(res, open(f"{B}/summary.json", "w"), indent=1)
    t = pd.DataFrame({k: {c: round(v["pct"], 1) for c, v in e.items()} for k, e in res["precision"].items()}).T
    print(t.to_string()); print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res["final"].items() if k != "ci95"})
    print("recall:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res["recall"].items() if k != "ci95"})


if __name__ == "__main__":
    main()
