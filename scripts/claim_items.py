#!/usr/bin/env python3
"""
Files that speak of productivity: do they say how it would be measured?

From the random samples of distinct contents (data/<dataset>/sample, drawn by
hash prefix), the files that use the word "productivity" or "productive"
outside fenced code are counted, and PER_CORPUS of them per dataset are drawn
for the three model raters (validation/claims/PROMPT.md). The count of the
sample and how many of its files name a framework or metric (the census of
productivity.py) are written to validation/claims/sample.json.

Outputs in validation/claims/: precision_items.jsonl and .csv, chunks/ (for
the first rater), sample.json.
Usage: python scripts/claim_items.py   (from the repository root)
"""
from __future__ import annotations

import json
import os
import re

import duckdb
import pandas as pd

from validation_items import mask

OUT = "validation/claims"
WORD = r"(?i)\bproductiv(?:e|ity)\b"
PER_CORPUS = 300
SEED = 2031
WHOLE, HEAD, AROUND, CHUNK = 8000, 4000, 1500, 30


def excerpt(t: str) -> str:
    """The whole text when short; otherwise its opening and the parts around the first two mentions after it."""
    if len(t) <= WHOLE:
        return t
    parts, last = [t[:HEAD]], HEAD
    for m in re.finditer(WORD, t):
        if m.start() >= last and len(parts) < 3:
            parts.append(t[max(last, m.start() - AROUND):m.end() + AROUND]); last = m.end() + AROUND
    return "\n[...]\n".join(parts)


def main() -> None:
    con = duckdb.connect()
    rows, res = [], {}
    for c in ("skills", "context"):
        d = con.sql(f"""SELECT sha, text, sha IN (SELECT sha FROM 'data/productivity/shas_any_{c}.parquet') AS metric,
                               regexp_matches(regexp_replace(text, '(?s)```.*?```', ' ', 'g'), '{WORD}') AS word
                        FROM 'data/{c}/sample/*.parquet' ORDER BY sha""").df()
        w = d[d.word]
        res[c] = {"sampled": int(len(d)), "word": int(len(w)), "word_and_metric": int(w.metric.sum()), "metric": int(d.metric.sum())}
        pick = w.sample(n=min(PER_CORPUS, len(w)), random_state=SEED).sort_values("sha")
        rows += [{"corpus": c, "sha": r.sha, "metric": bool(r.metric), "text": mask(excerpt(r.text))} for r in pick.itertuples()]
        res[c]["rated"] = int(len(pick))
    p = pd.DataFrame(rows); p.insert(0, "id", range(1, len(p) + 1))
    with open(f"{OUT}/precision_items.jsonl", "w") as f:
        for r in p.itertuples():
            f.write(json.dumps({"id": r.id, "text": r.text}, ensure_ascii=False) + "\n")
    p[["id", "corpus", "sha", "metric"]].to_csv(f"{OUT}/precision_items.csv", index=False)
    os.makedirs(f"{OUT}/chunks", exist_ok=True)
    lines = open(f"{OUT}/precision_items.jsonl").read().splitlines()
    for k in range(0, len(lines), CHUNK):
        open(f"{OUT}/chunks/precision_{k // CHUNK:02d}.jsonl", "w").write("\n".join(lines[k:k + CHUNK]) + "\n")
    json.dump(res, open(f"{OUT}/sample.json", "w"), indent=1)
    print(res, "items", len(p), "chars", int(p.text.str.len().sum()))


if __name__ == "__main__":
    main()
