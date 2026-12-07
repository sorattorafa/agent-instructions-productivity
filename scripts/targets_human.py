#!/usr/bin/env python3
"""
The 33 CLAUDE.md and AGENTS.md files in which a metric is a target: the reading
of one author, made without the labels of the model, against the reading of the
model (validation/llm/purpose/targets_project_files.csv).

Input:  validation/llm/purpose/human/targets33_author.csv (sha, use, value, note)
Output: validation/llm/purpose/human/targets33_summary.json
Usage: python scripts/targets_human.py
"""
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

DIR = "validation/llm/purpose"
# files quoted in the instructions of the author's sheet as examples of four categories (the
# category shown was the one of the model): agreement is computed on the other files
EXAMPLES = ["c0b5141f20507fc7071a05fbd374db8e4dd55110", "91c26993d7973ac140253f27816c8342fa0b9a0e",
            "c479e88e210b7f89115c9922a4b910f123cde825", "1409bca0669d3b832046fdfe69c25f59ae09bd21",
            "ed2b033e09acaa2eaa56945b26003f6084d03d63"]


def main() -> None:
    h = pd.read_csv(f"{DIR}/human/targets33_author.csv")
    m = pd.read_csv(f"{DIR}/targets_project_files.csv")
    d = h.merge(m, on="sha", suffixes=("_h", "_m"))
    assert len(d) == len(h) == len(m)
    assert set(EXAMPLES) <= set(d.sha)
    counts = d
    d = d[~d.sha.isin(EXAMPLES)]  # agreement without the example files
    hv, mv = d.use_h == "value", d.use_m == "value"
    res = {"files": len(counts), "examples": len(EXAMPLES), "compared": len(d),
           "author": {**{u: int((counts.use_h == u).sum()) for u in ("value", "direction", "track", "feeds", "other")},
                      "tier": int((counts.value_h == "tier").sum()), "own": int((counts.value_h == "own").sum())},
           "model": {**{u: int((counts.use_m == u).sum()) for u in ("value", "direction", "track", "feeds", "other")},
                     "tier": int((counts.value_m == "tier").sum()), "own": int((counts.value_m == "own").sum())},
           "same_use": int((d.use_h == d.use_m).sum()), "kappa_use": float(cohen_kappa_score(d.use_h, d.use_m)),
           "same_value": int((hv == mv).sum()), "kappa_value": float(cohen_kappa_score(hv, mv)),
           "both_value": int((hv & mv).sum())}
    json.dump(res, open(f"{DIR}/human/targets33_summary.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
