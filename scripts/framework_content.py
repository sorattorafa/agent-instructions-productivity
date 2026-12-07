#!/usr/bin/env python3
"""
What the files that name a productivity framework or metric say: which
frameworks, which metrics, with what values, and for what purpose.

The files are the distinct contents matched by the strict patterns of
productivity.py (validation/llm/purpose/precision_items.csv lists them). Inside
these files only, wider patterns count other frameworks and metrics and the
value written next to a metric. The purpose label of a file (metric as a
target, measuring as the task, knowledge of a role, passing mention) is the
majority of three model raters (purpose_agreement.py).

  python scripts/framework_content.py fetch   full text of the matched files, by blob SHA:
                                              agent files from the released dataset
                                              (release/texts), skills from GitSkills
  python scripts/framework_content.py         counts -> data/productivity/framework_content.json
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys

import duckdb
import pandas as pd

from purpose_agreement import load

SRC = "data/productivity/matched_texts"
OUT = "data/productivity/framework_content.json"
FRAMEWORKS = {
    "DORA": r"\bDORA\b|four key metrics|state of devops",
    "Accelerate": r"\bAccelerate\b",
    "SPACE": r"\bSPACE (?:framework|metrics|model|dimensions)|satisfaction and well-?being, performance, activity",
    "Team Topologies": r"team topologies",
    "value stream": r"flow framework|value stream",
    "DevEx": r"\bDevEx\b|developer experience (?:framework|metrics|survey)",
    "DX Core 4": r"DX Core ?4",
}
METRICS = {
    "change failure rate": r"change[ -]fail(?:ure)? rate",
    "deployment frequency": r"deploy(?:ment)? frequency",
    "lead time": r"lead time",
    "time to restore": r"\bMTTR\b|time to (?:restore|recover)|mean time to (?:recovery|restore|repair)",
    "code coverage": r"\b(?:test|code|line|branch) coverage\b",
    "velocity": r"\b(?:team|sprint|delivery|development) velocity\b",
    "service level objective": r"\bSLOs?\b|error budget",
    "cycle time": r"cycle time",
    "review or merge time": r"time to merge|(?:pr|pull request|review) (?:cycle |turnaround |lead )?time|time to (?:first )?review",
    "developer satisfaction": r"developer satisfaction|\beNPS\b",
    "cognitive load": r"cognitive load",
    "flow state": r"flow state|focus time",
}
DORA_KEYS = ["change failure rate", "deployment frequency", "lead time", "time to restore"]
DURATION = r"(?:<=?|≤|less than|under|within)?\s*(?:\d+|one|an?)\s*(?:hours?|days?|weeks?|minutes?|mins?)\b"
VALUES = {
    "change failure rate": r"(?:<=?|≤|less than|under|below)?\s*\d{1,2}(?:\s*[-–]\s*\d{1,2})?\s*%",
    "lead time": DURATION,
    "time to restore": DURATION,
    "deployment frequency": r"multiple (?:times |deploys? )?(?:per|a) day|on[- ]demand|daily|weekly|monthly|per day|per week|once (?:per|a) (?:day|week|month)",
}
WINDOW = 70  # characters after the metric name, on the same line
NEAR_COPY = 0.8  # cosine similarity of TF-IDF vectors above which two texts are one group


def norm(v: str) -> str:
    v = re.sub(r"\s+", "", v.lower()).replace("≤", "<=").replace("–", "-")
    for a in ("lessthan", "under", "below", "within"):
        v = v.replace(a, "<")
    v = v.replace("<one", "<1").replace("<an", "<1").replace("<a", "<1").replace("mins", "minutes").replace("min", "minutes").replace("minutesutes", "minutes")
    v = re.sub(r"(hour|day|week|minute)s\b", r"\1", v)
    return {"ondemand": "on-demand", "on-demand": "on-demand", "multipleperday": "multiple per day", "multipletimesperday": "multiple per day",
            "multipledeploysperday": "multiple per day", "perday": "daily", "perweek": "weekly"}.get(v, v)


def fetch() -> None:
    os.makedirs(SRC, exist_ok=True)
    idx = pd.read_csv("validation/llm/purpose/precision_items.csv")
    con = duckdb.connect(); con.sql("SET memory_limit='3GB'"); con.sql("SET threads=2")
    con.register("want", idx[idx.corpus == "context"][["sha"]])
    con.sql(f"COPY (SELECT sha, text FROM read_parquet('release/texts/part-*.parquet') WHERE sha IN (SELECT sha FROM want)) TO '{SRC}/context.parquet' (FORMAT parquet)")
    from huggingface_hub import HfApi
    files = sorted(x.rfilename for x in HfApi().dataset_info("mvaccargiu/gitskills", revision="ebab174").siblings
                   if x.rfilename.startswith("data/artifacts/") and x.rfilename.endswith(".parquet"))
    con.register("want_s", idx[idx.corpus == "skills"][["sha"]])
    src = ", ".join(f"'hf://datasets/mvaccargiu/gitskills@ebab174/{f}'" for f in files)
    con.sql(f"""COPY (SELECT file_sha AS sha, any_value(content) AS text FROM read_parquet([{src}])
                      WHERE dedup_primary = 1 AND file_sha IN (SELECT sha FROM want_s) GROUP BY 1) TO '{SRC}/skills.parquet' (FORMAT parquet)""")
    print({c: con.sql(f"SELECT count(*) FROM '{SRC}/{c}.parquet'").fetchall()[0][0] for c in ("skills", "context")})


def main() -> None:
    T = pd.concat([duckdb.sql(f"SELECT sha, text, '{c}' AS corpus FROM '{SRC}/{c}.parquet'").df() for c in ("skills", "context")]).reset_index(drop=True)
    L = load(); lab = {(c, s): l for c, s, l in zip(L.corpus, L.sha, L.label)}
    T["label"] = [lab[(c, s)] for c, s in zip(T.corpus, T.sha)]
    has = lambda rx: T.text.str.contains(rx, case=False, regex=True)

    def row(m: pd.Series) -> dict:
        n = int(m.sum())
        return {"skills": int((m & (T.corpus == "skills")).sum()), "context": int((m & (T.corpus == "context")).sum()), "files": n,
                "pct": 100 * n / len(T), "target_pct": 100 * int((m & (T.label == "t")).sum()) / max(n, 1),
                "measure_pct": 100 * int((m & (T.label == "m")).sum()) / max(n, 1)}

    res = {"files": int(len(T)), "by_corpus": {k: int(v) for k, v in T.corpus.value_counts().items()},
           "frameworks": {k: row(has(rx)) for k, rx in FRAMEWORKS.items()},
           "metrics": {k: row(has(rx)) for k, rx in METRICS.items()}, "values": {}}
    four = has(METRICS[DORA_KEYS[0]])
    for k in DORA_KEYS[1:]:
        four &= has(METRICS[k])
    res["four_keys"] = row(four)
    res["elite"] = row(has(r"\belite\b"))
    with_value = [False] * len(T)
    for k, vrx in VALUES.items():
        count, files = collections.Counter(), 0
        for row_i, t in enumerate(T.text):
            seen = set()
            for m in re.finditer(METRICS[k], t, re.I):
                v = re.search(vrx, t[m.end():m.end() + WINDOW].split("\n")[0], re.I)
                if v:
                    seen.add(norm(v.group(0)))
            files += bool(seen); count.update(seen)
            with_value[row_i] = with_value[row_i] or bool(seen)
        res["values"][k] = {"files": files, "top": count.most_common(8)}
    # near-copies: the same counts with each group of near-identical texts counted once
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(T.text.str.lower())
    S = X @ X.T
    S.data[S.data < NEAR_COPY] = 0; S.eliminate_zeros()
    n_groups, T["group"] = connected_components(csr_matrix(S), directed=False)
    g = pd.DataFrame({"group": T.group, "dora": has(FRAMEWORKS["DORA"]), "four": four, "target": T.label == "t"}).groupby("group").max()
    res["near_copies"] = {"threshold": NEAR_COPY, "groups": int(n_groups), "single": int((T.group.value_counts() == 1).sum()),
                          "dora_pct": 100 * float(g.dora.mean()), "four_pct": 100 * float(g.four.mean()), "target_pct": 100 * float(g.target.mean())}
    # a value next to a metric, and a text found only once, by the purpose of the file
    T["with_value"] = with_value
    T["single"] = T.group.map(T.group.value_counts()) == 1
    res["by_purpose"] = {lab: {"files": int((T.label == lab).sum()), "with_value_pct": 100 * float(T[T.label == lab].with_value.mean()),
                               "single_pct": 100 * float(T[T.label == lab].single.mean())} for lab in ("t", "m", "k", "p")}
    res["with_value"] = {"files": int(T.with_value.sum()), "target": int((T.with_value & (T.label == "t")).sum())}
    tv = T[(T.label == "t") & T.with_value]  # target files with a value: how many are near-copies of another file
    res["target_value"] = {"files": int(len(tv)), "near_copy": int((~tv.single).sum()), "near_copy_pct": 100 * float((~tv.single).mean())}
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    show = lambda d: pd.DataFrame(d).T.round(1).sort_values("pct", ascending=False).to_string()
    print(show(res["frameworks"])); print(show(res["metrics"]))
    print("near copies:", res["near_copies"])
    print("four keys:", res["four_keys"]["files"], round(res["four_keys"]["pct"], 1), "| elite:", res["elite"]["files"])
    for k, v in res["values"].items():
        print(k, v["files"], v["top"])


if __name__ == "__main__":
    fetch() if sys.argv[1:] == ["fetch"] else main()
