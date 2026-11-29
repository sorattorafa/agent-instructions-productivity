#!/usr/bin/env python3
"""
Agreement between one author and the majority of the three model raters on a
part of the final sample of the productivity-dimension coding, and between
the author and a second coder on the same files.

Both coded the files with the same codebook, without the model labels.

Inputs:  dimensions/human/labels.csv (author) and labels_second.csv (second
         coder): id and the eight codes, y or n,
         dimensions/final/items.csv, dimensions/final/<rater>/*.json
Output:  dimensions/human/summary.json and a table on the screen
Usage: python scripts/dimension_human.py   (from the repository root)
"""
from __future__ import annotations

import json

import pandas as pd

from dimension_agreement import CODES, RATERS, load
from llm_agreement import cohen

DIMS = [c for c in CODES if c not in ("SW", "ME")]


def main() -> None:
    h = pd.read_csv("dimensions/human/labels.csv").set_index("id").sort_index()[CODES]
    assert h.isin(["y", "n"]).all().all() and h.index.is_unique
    h.loc[h.SW == "n", [c for c in CODES if c != "SW"]] = "n"  # same rule as for the models
    items = pd.read_csv("dimensions/final/items.csv").set_index("id").loc[h.index]
    assert items.in_dataset.all()
    L = {r: load(r).loc[h.index] for r in RATERS}
    m = pd.DataFrame({c: ((pd.DataFrame({r: L[r][c] for r in RATERS}) == "y").sum(axis=1) >= 2)
                      .map({True: "y", False: "n"}) for c in CODES})
    any_h = (h[DIMS] == "y").any(axis=1).map({True: "y", False: "n"})
    any_m = (m[DIMS] == "y").any(axis=1).map({True: "y", False: "n"})
    both = (h.SW == "y") & (m.SW == "y")  # files that the author and the models judge to be about software
    res = {"files": {g: int((items.corpus == g).sum()) for g in ("skills", "context")}, "n": int(len(h)),
           "codes": {c: {"author_y": int((h[c] == "y").sum()), "models_y": int((m[c] == "y").sum()), **cohen(h[c], m[c])}
                     for c in CODES},
           "any_dimension": {"author_y": int((any_h == "y").sum()), "models_y": int((any_m == "y").sum()), **cohen(any_h, any_m)},
           "software_files": int(both.sum()),
           "software": {c: {"author_y": int((h[c][both] == "y").sum()), "models_y": int((m[c][both] == "y").sum()),
                            **cohen(h[c][both], m[c][both])} for c in DIMS}}
    # second coder against the author
    h2 = pd.read_csv("dimensions/human/labels_second.csv").set_index("id").sort_index()[CODES]
    assert h2.isin(["y", "n"]).all().all() and list(h2.index) == list(h.index)
    h2.loc[h2.SW == "n", [c for c in CODES if c != "SW"]] = "n"
    any_2 = (h2[DIMS] == "y").any(axis=1).map({True: "y", False: "n"})
    sw2 = (h.SW == "y") & (h2.SW == "y")
    res["coders"] = {"codes": {c: {"second_y": int((h2[c] == "y").sum()), **cohen(h[c], h2[c])} for c in CODES},
                     "any_dimension": {"second_y": int((any_2 == "y").sum()), **cohen(any_h, any_2)},
                     "software_files": int(sw2.sum()),
                     "software": {c: cohen(h[c][sw2], h2[c][sw2]) for c in DIMS},
                     "dimension_codes": {"second": int((h2[DIMS] == "y").sum().sum()),
                                         "both": int(((h[DIMS] == "y") & (h2[DIMS] == "y")).sum().sum())}}
    a = sum(res["codes"][c]["author_y"] for c in DIMS); k = sum(res["codes"][c]["both_y"] for c in DIMS)
    res["dimension_codes"] = {"author": a, "models": sum(res["codes"][c]["models_y"] for c in DIMS), "both": k}
    json.dump(res, open("dimensions/human/summary.json", "w"), indent=1)
    rows = [{"code": c, "author y": e["author_y"], "models y": e["models_y"], "same": f"{100 * e['agreement']:.0f}%",
             "kappa": "n/a" if e["kappa"] is None else f"{e['kappa']:.2f}",
             "kappa (software files)": "" if c not in DIMS else f"{res['software'][c]['kappa']:.2f}"}
            for c, e in res["codes"].items()]
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame([{"code": c, "second y": e["second_y"], "kappa author-second": "n/a" if e["kappa"] is None else f"{e['kappa']:.2f}",
                         "on software files": "" if c not in DIMS else f"{res['coders']['software'][c]['kappa']:.2f}"}
                        for c, e in res["coders"]["codes"].items()]).to_string(index=False))
    print("coders:", res["coders"]["any_dimension"], res["coders"]["dimension_codes"], res["coders"]["software_files"])
    print("any dimension:", res["any_dimension"]); print("dimension codes:", res["dimension_codes"], "software files:", res["software_files"])


if __name__ == "__main__":
    main()
