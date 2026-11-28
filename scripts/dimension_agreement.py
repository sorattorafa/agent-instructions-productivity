#!/usr/bin/env python3
"""
Agreement between the model raters of the productivity-dimension coding, and
the share of files that each code reaches, per artifact.

Inputs:  dimensions/<run>/items.csv, dimensions/<run>/<rater>/*.json
Output:  dimensions/<run>/summary.json and a table on the screen
Usage: python scripts/dimension_agreement.py   (from the repository root)
"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

from dimension_items import MAX_CHARS
from llm_agreement import cohen, fleiss
from statistical_tests import wilson

SRC = os.path.join("dimensions", os.environ.get("DIMENSION_RUN", "final"))
RATERS = ["claude", "gemini", "openai"]
CODES = [c for c in ["SW", "FB", "CL", "FL", "QS", "DL", "CO", "ME"] if c != "SW" or os.environ.get("DIMENSION_RUN") != "pilot"]


def load(rater: str) -> pd.DataFrame:
    rows = [r for f in sorted(glob.glob(os.path.join(SRC, rater, "*.json"))) if not f.endswith("run.json")
            for r in json.load(open(f))]
    d = pd.DataFrame(rows).set_index("id").sort_index()
    assert d.index.is_unique, rater
    d = d[CODES].apply(lambda s: s.str.strip().str.lower().str[:1])
    assert d.isin(["y", "n"]).all().all(), rater
    if "SW" in CODES:  # the software code decides the others
        d.loc[d.SW == "n", [c for c in CODES if c != "SW"]] = "n"
    return d


def rng(pairs: dict) -> str:
    v = [x for x in pairs.values() if x is not None]
    return f"{min(v):.2f}-{max(v):.2f}" if v else "n/a"


def share(m: pd.Series) -> dict:
    k, n = int(m.sum()), len(m)
    return {"y": k, "n": n, "p": k / n, "ci95": list(wilson(k, n))}


def main() -> None:
    items = pd.read_csv(os.path.join(SRC, "items.csv")).set_index("id")
    L = {r: load(r) for r in RATERS}
    for r, d in L.items():
        assert list(d.index) == list(items.index), (r, len(d))
    # a sampled content whose only files were removed by name_filter.py is not in the
    # dataset: it was coded, and it is left out of every figure
    keep = items.index[items.in_dataset]
    items, L = items.loc[keep], {r: d.loc[keep] for r, d in L.items()}
    groups = {g: items.corpus == g for g in ("skills", "context")}
    maj = {c: (pd.DataFrame({r: L[r][c] for r in RATERS}) == "y").sum(axis=1) >= 2 for c in CODES}
    res, table = {"items": {g: int(m.sum()) for g, m in groups.items()}, "codes": {}}, []
    for c in CODES:
        d = pd.DataFrame({r: L[r][c] for r in RATERS})
        pairs = {f"{a}_vs_{b}": cohen(d[a], d[b])["kappa"] for i, a in enumerate(RATERS) for b in RATERS[i + 1:]}
        res["codes"][c] = {"raters_y": {r: int((d[r] == "y").sum()) for r in RATERS},
                           "majority": {g: share(maj[c][m]) for g, m in groups.items()},
                           "all_three": {g: share((d[m] == "y").all(axis=1)) for g, m in groups.items()},
                           "all_agree": float((d.nunique(axis=1) == 1).mean()), "fleiss": fleiss(d), "cohen": pairs}
        e = res["codes"][c]
        table.append({"code": c, **{r: f"{100 * e['raters_y'][r] / len(d):.0f}%" for r in RATERS},
                      "maj skills": f"{100 * e['majority']['skills']['p']:.1f}%",
                      "maj context": f"{100 * e['majority']['context']['p']:.1f}%",
                      "same label": f"{100 * e['all_agree']:.0f}%",
                      "Fleiss": "n/a" if e["fleiss"] is None else f"{e['fleiss']:.2f}", "Cohen min-max": rng(pairs)})
    dims = [c for c in CODES if c not in ("ME", "SW")]
    n_dims = pd.concat([maj[c] for c in dims], axis=1).sum(axis=1)
    res["any_dimension"] = {g: share(n_dims[m] > 0) for g, m in groups.items()}
    if "SW" in CODES:  # among the files that are about developing software
        sw = maj["SW"]
        res["software"] = {g: {"files": int((m & sw).sum()), "any_dimension": share(n_dims[m & sw] > 0),
                               "mean_dimensions": float(n_dims[m & sw].mean()),
                               "codes": {c: share(maj[c][m & sw]) for c in dims + ["ME"]}} for g, m in groups.items()}
        # agreement among the files about software only: over all files it is raised by
        # the files that receive no dimension by rule
        res["software_kappa"] = {c: fleiss(pd.DataFrame({r: L[r][c][sw] for r in RATERS})) for c in dims + ["ME"]}
        res["all_sampled"] = {"ME": share(maj["ME"]), "n": int(len(items))}
    res["cut_share"] = float((items.chars > MAX_CHARS).mean()); res["max_chars"] = MAX_CHARS
    res["models"] = {r: json.load(open(os.path.join(SRC, r, "run.json")))["model"]
                     for r in RATERS if os.path.exists(os.path.join(SRC, r, "run.json"))}
    json.dump(res, open(os.path.join(SRC, "summary.json"), "w"), indent=1)
    print(pd.DataFrame(table).to_string(index=False))
    print("any dimension (majority):", {g: f"{100 * v['p']:.1f}%" for g, v in res["any_dimension"].items()})


if __name__ == "__main__":
    main()
