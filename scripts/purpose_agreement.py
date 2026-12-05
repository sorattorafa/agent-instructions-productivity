#!/usr/bin/env python3
"""
What a file does with the productivity framework or metric it names, by
three model raters (validation/llm/purpose): measuring is the task of the
file (m), the metric is a target for other work (t), it is listed as
knowledge of a role (k), or it is a passing mention (p).

The label of a file is the one given by at least two raters; files on which
the three differ are counted apart.

Output: validation/llm/purpose/summary.json and a table on the screen
Usage: python scripts/purpose_agreement.py   (from the repository root)
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

from statistical_tests import wilson

R = "validation/llm/purpose"
RATERS = ["claude", "gemini", "openai"]
CATS = ["m", "t", "k", "p"]


def fleiss(d: pd.DataFrame) -> float:
    counts = np.stack([(d == c).sum(axis=1).to_numpy() for c in CATS], axis=1)
    m = d.shape[1]
    p_i = ((counts ** 2).sum(axis=1) - m) / (m * (m - 1))
    p_j = counts.sum(axis=0) / counts.sum()
    pe = float((p_j ** 2).sum())
    return float((p_i.mean() - pe) / (1 - pe))


def share(y: int, n: int) -> dict:
    lo, hi = wilson(y, n)
    return {"n": int(n), "y": int(y), "pct": 100 * y / n, "lo": 100 * lo, "hi": 100 * hi}


def load() -> pd.DataFrame:
    idx = pd.read_csv(f"{R}/precision_items.csv").set_index("id")
    for r in RATERS:
        files = sorted(glob.glob(f"{R}/{r}/precision_*.json")) if r == "claude" else [f"{R}/{r}/precision.json"]
        idx[r] = pd.Series({int(x["id"]): str(x["answer"]).strip().lower()[:1] for f in files for x in json.load(open(f))})
    assert idx[RATERS].isin(CATS).all().all()
    top = idx[RATERS].apply(lambda row: row.value_counts(), axis=1).fillna(0)
    idx["label"] = top.idxmax(axis=1).where(top.max(axis=1) >= 2, "none")
    return idx


def main() -> None:
    d = load()
    res = {"files": int(len(d)), "fleiss": fleiss(d[RATERS]), "all_three_same": float((d[RATERS].nunique(axis=1) == 1).mean()),
           "no_majority": int((d.label == "none").sum()),
           "raters": {r: {c: int((d[r] == c).sum()) for c in CATS} for r in RATERS},
           "overall": {c: share(int((d.label == c).sum()), len(d)) for c in CATS},
           "by_corpus": {k: {c: share(int((g.label == c).sum()), len(g)) for c in CATS} for k, g in d.groupby("corpus")}}
    # the files in which the metric is a target: what they are
    import duckdb
    t = d[d.label == "t"]
    oc = duckdb.sql("SELECT sha, any_value(target) AS target FROM 'data/context_occurrences.parquet' GROUP BY sha").df().set_index("sha").target
    types = t[t.corpus == "context"].sha.map(oc).value_counts()
    n_project = duckdb.sql("SELECT count(DISTINCT sha) FROM 'data/context_occurrences.parquet' WHERE target IN ('CLAUDE.md', 'AGENTS.md')").fetchall()[0][0]
    res["targets"] = {"files": int(len(t)), "by_corpus": {k: int(v) for k, v in t.corpus.value_counts().items()},
                      "terms": {k: int(v) for k, v in t.terms.str.split("|").explode().value_counts().items()},
                      "context_types": {k: int(v) for k, v in types.items()},
                      "project_files": int(types.get("CLAUDE.md", 0) + types.get("AGENTS.md", 0)), "project_contents": int(n_project)}
    json.dump(res, open(f"{R}/summary.json", "w"), indent=1)
    print("Fleiss", round(res["fleiss"], 2), "same label", round(100 * res["all_three_same"]), "% no majority", res["no_majority"], res["raters"])
    print(pd.DataFrame({k: {c: round(v[c]["pct"], 1) for c in CATS} for k, v in {**res["by_corpus"], "all": res["overall"]}.items()}).to_string())


if __name__ == "__main__":
    main()
