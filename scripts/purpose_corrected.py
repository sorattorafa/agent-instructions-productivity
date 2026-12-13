#!/usr/bin/env python3
"""
RQ2: the shares of action and mention corrected by the labels of the second
author, who labelled 100 files with a reference (50 per dataset) blind to the
model labels (purpose_human.py).

Two estimates of the share that a person would label as an action:
  direct      the share in the human sample, each dataset weighted by its
              number of files with a reference
  calibrated  for each dataset and each model label (action, mention, no
              majority), the share that the person labelled as an action,
              applied to the model labels of all files with a reference; for a
              model label with fewer than five sampled files (no majority), the
              share of the whole sample of the dataset is used
Intervals: 95% bootstrap, resampling the human sample within each dataset.

Input:  validation/llm/purpose/human/labels.csv and the model labels
Output: validation/llm/purpose/human/corrected.json
Usage: python scripts/purpose_corrected.py   (from the repository root)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from purpose_agreement import load

OUT = "validation/llm/purpose/human/corrected.json"
MIN_CELL = 5
GROUP = {"t": "action", "m": "action", "p": "mention", "k": "mention", "none": "none"}


def estimates(sample: pd.DataFrame, population: pd.DataFrame) -> dict:
    """Share of actions by the person: direct, and calibrated on the model labels of the population."""
    size = population.groupby("corpus").size()
    direct = sum(size[c] * (g.human == "action").mean() for c, g in sample.groupby("corpus")) / size.sum()
    total = 0.0
    for c, pop in population.groupby("corpus"):
        s = sample[sample.corpus == c]
        for m, n in pop.model.value_counts().items():
            cell = s[s.model == m]
            if len(cell) < MIN_CELL:  # too few sampled files with this model label (the files with no majority): use all files of the dataset
                cell = s
            rate = (cell.human == "action").mean()
            total += n * rate
    return {"direct": 100 * direct, "calibrated": 100 * total / len(population)}


def main() -> None:
    pop = load()[["corpus", "label"]].copy()
    pop["model"] = pop.label.map(GROUP)
    s = pd.read_csv("validation/llm/purpose/human/labels.csv")
    s["human"], s["model"] = s.answer.map(GROUP), s.model.map(GROUP)
    point = estimates(s, pop)
    rng = np.random.default_rng(20261213)
    boots = []
    for _ in range(5000):
        r = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for _, g in s.groupby("corpus")])
        boots.append(estimates(r, pop))
    b = pd.DataFrame(boots)
    res = {"sample": int(len(s)), "by_dataset": s.groupby("corpus").size().to_dict(),
           "model_action_pct": 100 * float((pop.model == "action").mean()), "model_mention_pct": 100 * float((pop.model == "mention").mean()),
           "model_none_pct": 100 * float((pop.model == "none").mean()),
           "sample_model_action_pct": 100 * float((s.model == "action").mean()), "sample_human_action_pct": 100 * float((s.human == "action").mean()),
           "confusion_model_rows_human_cols": pd.crosstab(s.model, s.human).to_dict(),
           "action": {k: {"pct": point[k], "lo": float(np.percentile(b[k], 2.5)), "hi": float(np.percentile(b[k], 97.5))} for k in point}}
    res["mention"] = {k: {"pct": 100 - v["pct"], "lo": 100 - v["hi"], "hi": 100 - v["lo"]} for k, v in res["action"].items()}
    by = {}
    for c in ("skills", "context"):
        sc, pc = s[s.corpus == c], pop[pop.corpus == c]
        by[c] = {"model_action_pct": 100 * float((pc.model == "action").mean()), "human_sample_action_pct": 100 * float((sc.human == "action").mean()),
                 "calibrated": estimates(sc, pc)["calibrated"], "n": int(len(sc))}
    res["by_dataset_action"] = by
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
