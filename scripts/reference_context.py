#!/usr/bin/env python3
"""
How the skills that refer to a framework or metric write the reference (RQ3),
and in which repositories these skills are found.

For every distinct skill matched by the strict patterns, each occurrence of a
DORA metric or of a framework name (REF) is located in the Markdown: the kind
of line it is on, the nearest heading above it, and the words in the 80
characters before and after it. A skill counts once per feature. The purpose
of the reference (action or mention) is the model majority of
purpose_agreement.py, grouped as in skill_types.py.

  python scripts/reference_context.py   -> data/productivity/reference_context.json
"""
from __future__ import annotations

import json
import re

import duckdb
import pandas as pd

from purpose_agreement import load

OUT = "data/productivity/reference_context.json"
REF = re.compile(r"\bDORA\b|change[ -]fail(?:ure)? rate|deploy(?:ment)? frequency|lead time for changes|\bMTTR\b"
                 r"|mean time to (?:recovery|restore)|SPACE (?:framework|metrics)|\bDevEx\b", re.I)
HEADINGS = {  # groups of the nearest heading above the reference
    "metrics": r"metric|metrik|kpi|indicator|measure",
    "output": r"dashboard|output|report|format|summary|template",
    "pointers": r"keyword|reference|resource|citation|related|when to use|trigger",
}
WORDS = {  # words within 80 characters of the reference
    "target": r"\btargets?\b|\bgoals?\b|\bthreshold", "elite": r"\belite\b", "track": r"\btrack(?:ing|ed)?\b|\bmeasur(?:e|es|ing)\b",
    "compute": r"\bcalculat|\bcomput", "research": r"\bresearch\b|\bcorrelat|\bstud(?:y|ies)\b",
    "duration": r"\b(?:hour|day|week|month)s?\b|\bdaily\b|\bweekly\b|\bmonthly\b",
}
ACT, MENTION = ("t", "m"), ("p", "k")


def features(text: str) -> dict:
    f = {"list": False, "table": False, "front_matter": False, "code": False, "prose": False, "heading": False}
    f |= {"h_" + k: False for k in HEADINGS} | {"w_" + k: False for k in WORDS}
    front = text.find("\n---", 3) if text.startswith("---") else -1
    hits = list(REF.finditer(text))
    for m in hits:
        start = text.rfind("\n", 0, m.start()) + 1
        end = text.find("\n", m.end())
        line = text[start:len(text) if end < 0 else end].strip()
        if m.start() < front:
            f["front_matter"] = True
        elif line.startswith("|"):
            f["table"] = True
        elif re.match(r"[-*+] |\d+\. ", line):
            f["list"] = True
        elif line.startswith("#"):
            f["heading"] = True
        elif text.count("```", 0, m.start()) % 2 == 1:
            f["code"] = True
        else:
            f["prose"] = True
        above = re.findall(r"^#{1,4} +(.+)$", text[:m.end()], re.M)
        for k, p in HEADINGS.items():
            f["h_" + k] |= bool(above and re.search(p, above[-1], re.I))
        window = text[max(0, m.start() - 80):m.end() + 80]
        for k, p in WORDS.items():
            f["w_" + k] |= bool(re.search(p, window, re.I))
    f["found"] = bool(hits)
    return f


def repositories() -> dict:
    con = duckdb.connect()
    con.sql("CREATE TABLE occ AS SELECT DISTINCT lower(repo) AS repo, sha FROM 'data/reuse/skills_occurrences.parquet'")
    con.sql("CREATE TABLE ref AS SELECT sha FROM 'data/productivity/shas_any_skills.parquet'")
    con.sql("""CREATE TABLE per AS SELECT repo, count(*) AS skills, sum((sha IN (SELECT sha FROM ref))::int) AS with_ref
               FROM occ GROUP BY 1""")
    res = {}
    for key, cond in (("with_reference", "with_ref > 0"), ("others", "with_ref = 0")):
        n, med, big = con.sql(f"SELECT count(*), median(skills), avg((skills >= 50)::int) * 100 FROM per WHERE {cond}").fetchall()[0]
        res[key] = {"repos": int(n), "median_skills": float(med), "pct_50_or_more": float(big)}
    res["with_reference"]["median_pct_of_skills_with_ref"] = float(
        con.sql("SELECT median(100.0 * with_ref / skills) FROM per WHERE with_ref > 0").fetchall()[0][0])
    return res


def main() -> None:
    lab = load()
    t = pd.read_parquet("data/productivity/matched_texts/skills.parquet")
    t["label"] = t.sha.map(lab[lab.corpus == "skills"].set_index("sha").label)
    f = pd.DataFrame([features(x) for x in t.text])
    f["label"] = t.label.values
    f = f[f.found].drop(columns="found")
    cols = [c for c in f.columns if c != "label"]
    res = {"skills": int(len(t)), "located": int(len(f)),
           "all": {c: float(100 * f[c].mean()) for c in cols},
           "action": {c: float(100 * f[f.label.isin(ACT)][c].mean()) for c in cols},
           "mention": {c: float(100 * f[f.label.isin(MENTION)][c].mean()) for c in cols},
           "n_action": int(f.label.isin(ACT).sum()), "n_mention": int(f.label.isin(MENTION).sum()),
           "repositories": repositories()}
    json.dump(res, open(OUT, "w"), indent=1)
    print(res["located"], "of", res["skills"], "skills located")
    for c in cols:
        print(f"{c:14} all {res['all'][c]:5.1f}  action {res['action'][c]:5.1f}  mention {res['mention'][c]:5.1f}")
    print(res["repositories"])


if __name__ == "__main__":
    main()
