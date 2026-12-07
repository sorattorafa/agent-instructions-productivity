#!/usr/bin/env python3
"""
Human check of the purpose labels of RQ3: a second author, who took no part in
the patterns, the prompts or the model rating,
labelled 100 files (50 per artifact), blind to the model labels and with the
same written instruction. Compares the person with the model majority.

Inputs: the filled sheet (path as argument), the blank sheet and its key
(private folder), validation/llm/purpose (model labels).
Output: validation/llm/purpose/human/{labels.csv,summary.json}
Usage: python scripts/purpose_human.py FILLED.xlsx BLANK.xlsx KEY.csv
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import openpyxl
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from purpose_agreement import CATS, load  # noqa: E402
from statistical_tests import wilson  # noqa: E402

OUT = "validation/llm/purpose/human"


def sheet(p: str) -> pd.DataFrame:
    ws = openpyxl.load_workbook(p)["itens"]
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    return pd.DataFrame([{"n": int(float(r[0])), "text": r[2], "answer": (str(r[3]).strip().lower()[:1] if r[3] else None)} for r in rows if r[0] is not None])


def cohen(a: pd.Series, b: pd.Series, cats) -> float:
    po = float((a == b).mean())
    pe = float(sum((a == c).mean() * (b == c).mean() for c in cats))
    return (po - pe) / (1 - pe)


def boot(a, b, cats, reps=5000, seed=1):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    ks = []
    for _ in range(reps):
        i = rng.integers(0, len(a), len(a))
        ks.append(cohen(pd.Series(a[i]), pd.Series(b[i]), cats))
    return float(np.nanpercentile(ks, 2.5)), float(np.nanpercentile(ks, 97.5))


def main(filled: str, blank: str, key: str) -> None:
    f, b = sheet(filled), sheet(blank)
    assert list(f.n) == list(b.n) and (f.text == b.text).all(), "rows or texts changed"
    assert f.answer.isin(CATS).all(), f[~f.answer.isin(CATS)]
    k = pd.read_csv(key)
    d = f.merge(k, on="n")
    m = load()
    d["model"] = d.id.map(m.label)
    os.makedirs(OUT, exist_ok=True)
    d[["n", "id", "corpus", "answer", "model"]].to_csv(f"{OUT}/labels.csv", index=False)
    v = d[d.model != "none"]
    same = int((v.answer == v.model).sum())
    lo, hi = wilson(same, len(v))
    kap = cohen(v.answer, v.model, CATS)
    klo, khi = boot(v.answer, v.model, CATS)
    ta, tm = (v.answer == "t"), (v.model == "t")
    kt = cohen(ta, tm, [True, False])
    ktlo, kthi = boot(ta, tm, [True, False])
    res = {"files": int(len(d)), "no_majority": int((d.model == "none").sum()), "compared": int(len(v)),
           "same": same, "pct": 100 * same / len(v), "pct_lo": 100 * lo, "pct_hi": 100 * hi,
           "kappa": kap, "kappa_lo": klo, "kappa_hi": khi,
           "target_same": int((ta == tm).sum()), "target_kappa": kt, "target_kappa_lo": ktlo, "target_kappa_hi": kthi,
           "model_target": int(tm.sum()), "model_target_confirmed": int((ta & tm).sum()), "human_target": int(ta.sum()),
           "by_corpus": {c: {"n": int(len(g)), "same": int((g.answer == g.model).sum()), "kappa": cohen(g.answer, g.model, CATS)} for c, g in v.groupby("corpus")},
           "confusion": pd.crosstab(v.model, v.answer).reindex(index=CATS, columns=CATS, fill_value=0).to_dict(),
           "human_dist": {c: int((d.answer == c).sum()) for c in CATS}, "model_dist": {c: int((v.model == c).sum()) for c in CATS}}
    json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps({x: (round(y, 3) if isinstance(y, float) else y) for x, y in res.items() if x != "confusion"}, indent=1))
    print("confusion (rows model, cols human)\n", pd.crosstab(v.model, v.answer).reindex(index=CATS, columns=CATS, fill_value=0))


if __name__ == "__main__":
    main(*sys.argv[1:4])
