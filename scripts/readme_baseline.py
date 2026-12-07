#!/usr/bin/env python3
"""
Baseline for the rate at which files name a delivery framework or metric: the
README and CONTRIBUTING files of a random sample of the repositories of both
datasets, read with the same patterns as the skills and the agent files.

A text "names a framework or metric" by the rule of productivity.py, applied
here to one text at a time: the framework patterns of corpus_pass.py (with the
narrower patterns of productivity.py on the first occurrence) or one of the
metric items kept for the dataset (lexicon.items). Fenced code is removed
first, as in the census.

  sample   draws SAMPLE repositories per dataset (fixed seed)
  check    applies the rule to texts whose answer is known (sanity test)
  fetch    downloads README and CONTRIBUTING of the sampled repositories (GraphQL)
  analyse  rates in the READMEs and, for the same repositories, in the artifacts

Outputs in data/readme_baseline/: sample_<dataset>.csv, texts/ (not tracked),
summary.json.
Usage: python scripts/readme_baseline.py sample|check|fetch|analyse
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

import duckdb
import pandas as pd

import lexicon
from corpus_pass import MENTIONS
from productivity import MENTION_EXCLUDED, STRICT
from statistical_tests import wilson
from vocabulary import q

OUT = "data/readme_baseline"
SAMPLE = 30_000
SEED = 20261206
BATCH = 25
OCC = {"skills": "data/reuse/skills_occurrences.parquet", "context": "data/context_occurrences.parquet"}
FILES = {"a": "README.md", "b": "readme.md", "c": "README", "d": "README.rst",
         "e": "CONTRIBUTING.md", "f": ".github/CONTRIBUTING.md", "g": "docs/CONTRIBUTING.md"}
README, CONTRIB = ("a", "b", "c", "d"), ("e", "f", "g")


def rule_sql(corpus: str, col: str = "text") -> str:
    """SQL expression: the text in `col` names a framework or metric, by the rule of the census."""
    t = f"regexp_replace({col}, '(?s)```.*?```', ' ', 'g')"
    parts = [f"regexp_matches({t}, {q(MENTIONS['dora'])})"]
    for k in ("space", "devex"):
        if k in MENTION_EXCLUDED.get(corpus, {}):
            continue
        snippet = f"regexp_extract({t}, {q('(?s).{0,150}(?:' + MENTIONS[k] + ').{0,150}')})"
        parts.append(f"(regexp_matches({t}, {q(MENTIONS[k])}) AND regexp_matches({snippet}, {q(STRICT[k])}))")
    parts += [f"regexp_matches({t}, {q(lexicon.regex(i))})" for i in lexicon.items(corpus)]
    return "(" + " OR ".join(parts) + ")"


def share(y: int, n: int) -> dict:
    lo, hi = wilson(y, n)
    return {"n": int(n), "y": int(y), "pct": 100 * y / n, "lo": 100 * lo, "hi": 100 * hi}


def sample() -> None:
    os.makedirs(OUT, exist_ok=True)
    con = duckdb.connect()
    for c in OCC:
        # the list is sorted before the draw so that the seed gives the same sample again
        d = con.sql(f"""SELECT repo FROM (SELECT DISTINCT repo FROM '{OCC[c]}' ORDER BY repo)
                        USING SAMPLE reservoir({SAMPLE} ROWS) REPEATABLE ({SEED})""").df().sort_values("repo")
        d.to_csv(f"{OUT}/sample_{c}.csv", index=False)
        print(c, len(d), "repositories")


def check() -> None:
    """The rule against texts whose answer is known: every matched text, and the sampled texts of the census."""
    con = duckdb.connect()
    for c in OCC:
        pos = con.sql(f"SELECT count(*), sum({rule_sql(c)}::int) FROM 'data/productivity/matched_texts/{c}.parquet'").fetchall()[0]
        known = f"(SELECT sha FROM 'data/productivity/shas_any_{c}.parquet')"
        neg = con.sql(f"""SELECT count(*), sum({rule_sql(c)}::int), sum((sha IN {known})::int),
                                 sum(({rule_sql(c)} AND sha NOT IN {known})::int)
                          FROM (SELECT DISTINCT sha, text FROM 'data/{c}/sample/*.parquet')""").fetchall()[0]
        print(f"{c}: matched texts {pos[1]}/{pos[0]} pass; sampled texts {neg[0]}: rule {neg[1]}, census {neg[2]}, rule only {neg[3]}")


def gql(query: str, token: str) -> dict:
    for attempt in range(8):
        req = urllib.request.Request("https://api.github.com/graphql", json.dumps({"query": query}).encode(),
                                     {"Authorization": f"Bearer {token}", "User-Agent": "readme-baseline"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                body = json.load(r)
            if body.get("data"):
                return body
            wait = 60
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After") or 60 * (attempt + 1))
        except Exception:
            wait = 30 * (attempt + 1)
        time.sleep(wait)
    return {"data": {}}


def fetch() -> None:
    token = os.environ.get("GITHUB_TOKEN") or open(os.path.expanduser("~/.config/gitskills/github_token")).read().strip()
    os.makedirs(f"{OUT}/texts", exist_ok=True)
    blob = "{ ... on Blob { byteSize isBinary text } }"
    objs = " ".join(f'{k}: object(expression: {json.dumps("HEAD:" + p)}) {blob}' for k, p in FILES.items())
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for c in OCC:
        repos = pd.read_csv(f"{OUT}/sample_{c}.csv").repo.tolist()[:limit]
        done = {f for f in os.listdir(f"{OUT}/texts") if f.startswith(c + "_")}
        for k in range(0, len(repos), BATCH * 40):  # one file per 1,000 repositories
            name = f"{c}_{k // (BATCH * 40):03d}.parquet"
            if name in done:
                continue
            rows = []
            for j in range(k, min(k + BATCH * 40, len(repos)), BATCH):
                group = repos[j:j + BATCH]
                parts = []
                for i, repo in enumerate(group):
                    owner, rname = repo.split("/", 1)
                    parts.append(f"r{i}: repository(owner: {json.dumps(owner)}, name: {json.dumps(rname)}) {{ {objs} }}")
                data = gql("query { rateLimit { remaining } " + " ".join(parts) + " }", token).get("data") or {}
                for i, repo in enumerate(group):
                    r = data.get(f"r{i}")
                    row = {"repo": repo, "found": r is not None}
                    for kind, keys in (("readme", README), ("contributing", CONTRIB)):
                        texts = [(r or {}).get(x) for x in keys]
                        texts = [t["text"] for t in texts if t and not t.get("isBinary") and t.get("text")]
                        row[kind] = texts[0] if texts else None
                    rows.append(row)
                if (data.get("rateLimit") or {}).get("remaining", 5000) < 100:
                    time.sleep(900)
                time.sleep(0.5)
            pd.DataFrame(rows).to_parquet(f"{OUT}/texts/{name}")
            print(name, len(rows), "found", sum(r["found"] for r in rows), "with README", sum(r["readme"] is not None for r in rows), flush=True)


def analyse() -> None:
    con = duckdb.connect()
    res = {}
    for c in OCC:
        con.sql(f"""CREATE OR REPLACE TABLE t AS SELECT repo, found, readme, contributing,
                           coalesce({rule_sql(c, 'readme')}, false) AS in_readme,
                           coalesce({rule_sql(c, 'contributing')}, false) AS in_contributing
                    FROM '{OUT}/texts/{c}_*.parquet'""")
        # the same repositories in the dataset: does one of their skills or agent files name a framework or metric?
        con.sql(f"""CREATE OR REPLACE TABLE a AS SELECT repo, bool_or(sha IN (SELECT sha FROM 'data/productivity/shas_any_{c}.parquet')) AS in_artifact
                    FROM '{OCC[c]}' WHERE repo IN (SELECT repo FROM t) GROUP BY 1""")
        n, found, with_readme, with_contrib = con.sql(
            "SELECT count(*), sum(found::int), sum((readme IS NOT NULL)::int), sum((contributing IS NOT NULL)::int) FROM t").fetchall()[0]
        x = con.sql("""SELECT sum(in_readme::int), sum((in_readme OR in_contributing)::int), sum(in_artifact::int),
                              sum((in_readme AND in_artifact)::int), sum((in_readme AND NOT in_artifact)::int),
                              sum((in_artifact AND NOT in_readme)::int)
                       FROM t JOIN a USING (repo) WHERE readme IS NOT NULL""").fetchall()[0]
        res[c] = {"sampled": int(n), "found": int(found), "with_readme": int(with_readme), "with_contributing": int(with_contrib),
                  "readme": share(x[0], with_readme), "readme_or_contributing": share(x[1], with_readme),
                  "artifact_same_repos": share(x[2], with_readme),
                  "both": int(x[3]), "readme_only": int(x[4]), "artifact_only": int(x[5])}
        con.sql(f"""COPY (SELECT repo, in_readme, in_contributing FROM t WHERE in_readme OR in_contributing)
                    TO '{OUT}/matches_{c}.csv' (HEADER)""")
    json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1)
    for c, r in res.items():
        print(c, {k: (round(v["pct"], 3) if isinstance(v, dict) else v) for k, v in r.items()})


if __name__ == "__main__":
    {"sample": sample, "check": check, "fetch": fetch, "analyse": analyse}[sys.argv[1]]()
