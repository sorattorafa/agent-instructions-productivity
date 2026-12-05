#!/usr/bin/env python3
"""
What a file does with the practice element it names: instructs the agent to
do or use it (i), forbids or restricts it (f), or only describes it (d).
Three model raters labelled every sampled match of the practice patterns
(validation/practices/role, same items as the precision check).

A match counts as directive when at least two raters answer i or f. The
shares are given among the matches that the precision check accepted.

Output: validation/practices/role/summary.json and a table on the screen
Usage: python scripts/practice_roles.py   (from the repository root)
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

from practice_agreement import labels as precision_labels
from statistical_tests import wilson

B = "validation/practices"
R = f"{B}/role"
RATERS = ["claude", "gemini", "openai"]
CATS = ["i", "f", "d"]


def fleiss_multi(d: pd.DataFrame) -> float:
    counts = np.stack([(d == c).sum(axis=1).to_numpy() for c in CATS], axis=1)
    m = d.shape[1]
    p_i = ((counts ** 2).sum(axis=1) - m) / (m * (m - 1))
    p_j = counts.sum(axis=0) / counts.sum()
    pe = float((p_j ** 2).sum())
    return float((p_i.mean() - pe) / (1 - pe))


def share(y: int, n: int) -> dict:
    lo, hi = wilson(y, n)
    return {"n": int(n), "y": int(y), "pct": 100 * y / n, "lo": 100 * lo, "hi": 100 * hi}


def main() -> None:
    idx = pd.read_csv(f"{R}/precision_items.csv").set_index("id")
    for r in RATERS:
        files = sorted(glob.glob(f"{R}/{r}/precision_*.json")) if r == "claude" else [f"{R}/{r}/precision.json"]
        idx[r] = pd.Series({int(x["id"]): str(x["answer"]).strip().lower()[:1] for f in files for x in json.load(open(f))})
    assert idx[RATERS].isin(CATS).all().all()
    acc = pd.concat([precision_labels(B, "precision").assign(source="round1"),
                     precision_labels(f"{B}/round2", "precision").assign(source="round2")])
    acc = acc.reset_index().set_index(["source", "id"]).majority
    idx["accepted"] = [bool(acc[(s, i)]) for s, i in zip(idx.source, idx.source_id)]
    for c in CATS:
        idx[f"n_{c}"] = (idx[RATERS] == c).sum(axis=1)
    idx["instructs"] = idx.n_i >= 2
    idx["forbids"] = idx.n_f >= 2
    idx["directive"] = (idx.n_i + idx.n_f) >= 2
    a = idx[idx.accepted]
    res = {"items": int(len(idx)), "accepted": int(len(a)), "fleiss": fleiss_multi(idx[RATERS]),
           "all_three_same": float((idx[RATERS].nunique(axis=1) == 1).mean()),
           "raters": {r: {c: int((idx[r] == c).sum()) for c in CATS} for r in RATERS},
           "overall": {k: share(int(a[k].sum()), len(a)) for k in ("instructs", "forbids", "directive")},
           "by_corpus": {c: {k: share(int(g[k].sum()), len(g)) for k in ("instructs", "forbids", "directive")} for c, g in a.groupby("corpus")},
           "by_indicator": {k: {"pooled": share(int(g.directive.sum()), len(g)), "forbids": share(int(g.forbids.sum()), len(g)),
                                **{c: share(int(h.directive.sum()), len(h)) for c, h in g.groupby("corpus")}}
                            for k, g in a.groupby("indicator")}}
    json.dump(res, open(f"{R}/summary.json", "w"), indent=1)
    t = pd.DataFrame({k: {"skills": v["skills"]["pct"], "context": v["context"]["pct"], "pooled": v["pooled"]["pct"], "forbids": v["forbids"]["pct"]}
                      for k, v in res["by_indicator"].items()}).T.round(1)
    print(t.to_string())
    print("Fleiss", round(res["fleiss"], 2), "same label", round(100 * res["all_three_same"]), "%", res["raters"])
    print({k: round(v["pct"], 1) for k, v in res["overall"].items()}, {c: round(v["directive"]["pct"], 1) for c, v in res["by_corpus"].items()})


if __name__ == "__main__":
    main()
