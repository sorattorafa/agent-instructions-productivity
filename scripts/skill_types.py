#!/usr/bin/env python3
"""
Kinds of skills that refer to a productivity framework or metric (RQ3).

Each of the distinct skills matched by the strict patterns of productivity.py
gets a kind from keywords in the `name` field of its front matter (first kind
whose pattern matches, in the order of KINDS). The purpose of the reference is
the model majority of purpose_agreement.py, grouped in two: the file asks the
agent to act on the metric (metric as a target, or measuring as the task) or
only mentions it (passing mention, or knowledge listed for a role).

  python scripts/skill_types.py   -> data/productivity/skill_types.json
"""
from __future__ import annotations

import json
import re

import pandas as pd

from purpose_agreement import load

OUT = "data/productivity/skill_types.json"
KINDS = [
    ("Deployment, release and CI/CD", r"deploy|release|pipeline|ci-?cd|devops|git-workflow|platform|gitops|rollback|canary"),
    ("Engineering leadership", r"cto|vpe|vp-|chief|manager|management|org-|leader|director|advisor|stakeholder|strategy|okr|team-"),
    ("Metrics and developer experience", r"dora|metric|dx-|devex|dashboard|kpi|measure|analytics|flow|productivity|health"),
    ("Review and testing", r"review|test|qa|quality|audit"),
    ("Incidents and reliability", r"incident|post-?mortem|sre|observab|reliab|slo|on-?call|production|monitor"),
    ("Retrospectives and planning", r"retro|planning|plan|sprint|agile|kaizen|roadmap|goal"),
]
ACT, MENTION = ("t", "m"), ("p", "k")


def name_of(text: str) -> str:
    m = re.search(r"^name:\s*[\"']?(.+?)[\"']?\s*$", text[:3000], re.M)
    return m.group(1).lower() if m else ""


def kind_of(name: str) -> str:
    if not name:
        return "No name field"
    for kind, pattern in KINDS:
        if re.search(pattern, name):
            return kind
    return "Other names"


def shares(labels: pd.Series) -> dict:
    return {"n": int(len(labels)), "act": int(labels.isin(ACT).sum()), "mention": int(labels.isin(MENTION).sum()),
            "act_pct": float(100 * labels.isin(ACT).mean()), "mention_pct": float(100 * labels.isin(MENTION).mean()),
            "target": int((labels == "t").sum()), "measure": int((labels == "m").sum()),
            "passing": int((labels == "p").sum()), "role": int((labels == "k").sum())}


def main() -> None:
    lab = load()
    t = pd.read_parquet("data/productivity/matched_texts/skills.parquet")
    t["label"] = t.sha.map(lab[lab.corpus == "skills"].set_index("sha").label)
    assert t.label.notna().all()
    t["name"] = t.text.map(name_of)
    t["kind"] = t.name.map(kind_of)
    order = [k for k, _ in KINDS] + ["Other names", "No name field"]
    res = {"skills": shares(t.label), "all": shares(lab.label), "context": shares(lab[lab.corpus == "context"].label),
           "kinds": {k: shares(t[t.kind == k].label) | {"names": int(t[t.kind == k].name.nunique())} for k in order},
           "top_names": {k: shares(t[t.name == k].label) for k in t[t.name != ""].name.value_counts().head(12).index}}
    assert sum(v["n"] for v in res["kinds"].values()) == len(t)
    json.dump(res, open(OUT, "w"), indent=1)
    for k, v in res["kinds"].items():
        print(f"{k:36} {v['n']:5} act {v['act_pct']:.0f}% mention {v['mention_pct']:.0f}%")
    print({k: v["n"] for k, v in res["top_names"].items()})
    print("all", res["all"]["act_pct"], res["all"]["mention_pct"], "skills", res["skills"]["act_pct"], res["skills"]["mention_pct"])


if __name__ == "__main__":
    main()
