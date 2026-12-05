#!/usr/bin/env python3
"""
Check by one author of sampled pattern matches, against the majority of the
three model raters.

The author judged, without the model labels, whether the matched text refers
to what its pattern is meant to find: 156 matches of the practice patterns
(six per indicator and dataset) and 60 matches of the framework and metric
patterns (30 per dataset). For the practice matches the author also labelled
the role (i instructs, f forbids, d describes). Two practice items were
discussed while the task was explained and are left out (calibration).
The author later reread the practice matches on which the first reading
differed from the model majority (column reread); both readings are reported.

A second coder, who is not an author, judged the same items the same way
(labels_second.csv) and, in addition, files with no match: 56 for the
practice indicators and 28 for the frameworks and metrics.

Input:  validation/practices/human/labels.csv
Output: validation/practices/human/summary.json
Usage: python scripts/practice_human.py   (from the repository root)
"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

from llm_agreement import cohen
from practice_agreement import labels as practice_labels

B = "validation/practices"
RATERS = ["claude", "gemini", "openai"]


def raters(folder: str, task: str) -> pd.DataFrame:
    idx = pd.read_csv(f"{folder}/{task}_items.csv").set_index("id")
    for r in RATERS:
        files = [f for f in sorted(glob.glob(f"{folder}/{r}/{task}*.json")) if not f.endswith("run.json")]
        idx[r] = pd.Series({int(a["id"]): str(a["answer"]).strip().lower()[:1] for f in files for a in json.load(open(f))})
    return idx


def block(h: pd.Series, m: pd.Series) -> dict:
    c = cohen(h, m)
    return {"items": int(len(h)), "author_y": int((h == "y").sum()), "models_y": int((m == "y").sum()),
            "same": int((h == m).sum()), "pct_same": 100 * c["agreement"], "kappa": c["kappa"]}


def main() -> None:
    h = pd.read_csv(f"{B}/human/labels.csv", keep_default_na=False)
    h = h[~h.calibration.astype(str).str.lower().eq("true")]
    ri = raters(f"{B}/role", "precision")
    acc = pd.concat([practice_labels(B, "precision").assign(source="round1"),
                     practice_labels(f"{B}/round2", "precision").assign(source="round2")]).reset_index().set_index(["source", "id"]).majority
    ri["accepted"] = [bool(acc[(s, i)]) for s, i in zip(ri.source, ri.source_id)]
    ri["directive"] = ri[RATERS].isin(["i", "f"]).sum(axis=1) >= 2
    fw = raters("validation/llm", "precision")
    fw["majority"] = (fw[RATERS] == "y").sum(axis=1) >= 2
    yn = lambda b: "y" if b else "n"
    a = h[h.task == "practice match"].copy(); a["id"] = a.item.str.split(":").str[1].astype(int)
    c = h[h.task == "framework or metric match"].copy(); c["id"] = c.item.str.split(":").str[1].astype(int)
    a["model"] = [yn(ri.accepted[i]) for i in a.id]; a["indicator"] = [ri.indicator[i] for i in a.id]; c["model"] = [yn(fw.majority[i]) for i in c.id]
    a["author_dir"] = a.role.isin(["i", "f"]).map(yn); a["model_dir"] = [yn(ri.directive[i]) for i in a.id]
    # second reading: the author reread only the matches on which the first reading and the
    # model majority differed, knowing that they differed; both readings are kept
    a["final"] = a.reread.where(a.reread.isin(["y", "n"]), a.answer) if "reread" in a.columns else a.answer
    reread = {"items": int(a.reread.isin(["y", "n"]).sum()) if "reread" in a.columns else 0,
              "changed": int((a.final != a.answer).sum()), **{"after_" + k: v for k, v in block(a.final, a.model).items()}}
    res = {"practices": block(a.answer, a.model), "practices_reread": reread, "frameworks": block(c.answer, c.model),
           "role": {**block(a.author_dir, a.model_dir), "author": a.role.value_counts().to_dict()},
           "calibration_items": 2}
    second_path = f"{B}/human/labels_second.csv"
    if os.path.exists(second_path):  # second coder: same items, plus files with no match
        h2 = pd.read_csv(second_path, keep_default_na=False)
        a2 = h2[h2.task == "practice match"].copy(); a2["id"] = a2.item.str.split(":").str[1].astype(int)
        a2 = a2.set_index("id").loc[a.id]  # the two calibration items of the author are left out for both
        c2 = h2[h2.task == "framework or metric match"].copy(); c2["id"] = c2.item.str.split(":").str[1].astype(int)
        c2 = c2.set_index("id").loc[c.id]
        d2 = a2.role.isin(["i", "f"]).map(yn)
        sec = {"practices": block(a2.answer.reset_index(drop=True), a.model.reset_index(drop=True)),
               "frameworks": block(c2.answer.reset_index(drop=True), c.model.reset_index(drop=True)),
               "practices_coders": block(a.answer.reset_index(drop=True), a2.answer.reset_index(drop=True)),
               "practices_coders_reread": block(a.final.reset_index(drop=True), a2.answer.reset_index(drop=True)),
               "frameworks_coders": block(c.answer.reset_index(drop=True), c2.answer.reset_index(drop=True)),
               "role": block(d2.reset_index(drop=True), a.model_dir.reset_index(drop=True)),
               "role_coders": block(a.author_dir.reset_index(drop=True), d2.reset_index(drop=True))}
        r2 = h2[h2.task == "practice no match"].copy()
        if len(r2):
            r2["id"] = r2.item.str.split(":").str[1].astype(int)
            rec = practice_labels(B, "recall").majority
            sec["no_match"] = block(r2.answer.reset_index(drop=True), pd.Series([yn(rec[i]) for i in r2.id]))
        r3 = h2[h2.task == "framework no match"].copy()
        if len(r3):
            r3["id"] = r3.item.str.split(":").str[1].astype(int)
            fr = raters("validation/llm", "recall")
            fr["majority"] = (fr[RATERS] == "y").sum(axis=1) >= 2
            sec["no_match_frameworks"] = block(r3.answer.reset_index(drop=True), pd.Series([yn(fr.majority[i]) for i in r3.id]))
        chk = a.indicator.isin(["test_command", "lint_command", "type_check", "build_command"]).to_numpy()  # the four checks of RQ2
        sec["checks"] = block(a2.answer.reset_index(drop=True)[chk], a.model.reset_index(drop=True)[chk])
        sec["role_second"] = a2.role.value_counts().to_dict()
        res["second"] = sec
    json.dump(res, open(f"{B}/human/summary.json", "w"), indent=1)
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
