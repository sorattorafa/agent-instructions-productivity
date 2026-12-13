#!/usr/bin/env python3
"""
README and plugin manifests of every repository that holds a skill or an agent
file with a reference to a delivery framework or metric (RQ3).

  fetch    downloads the files through the GraphQL API (25 repositories a query)

Output: data/productivity/readmes/<dataset>.parquet (not tracked: third-party texts)
Usage: python scripts/reference_readmes.py fetch   (from the repository root)
"""
from __future__ import annotations

import json
import os
import sys
import time

import duckdb
import pandas as pd

from readme_baseline import gql

OUT = "data/productivity/readmes"
BATCH = 25
OCC = {"skills": "data/reuse/skills_occurrences.parquet", "context": "data/context_occurrences.parquet"}
FILES = {"a": "README.md", "b": "readme.md", "c": "README", "d": "README.rst", "e": "Readme.md",
         "m": ".claude-plugin/marketplace.json", "p": ".claude-plugin/plugin.json"}


def repositories(dataset: str) -> list[str]:
    return [r[0] for r in duckdb.sql(f"""SELECT DISTINCT repo FROM '{OCC[dataset]}'
        WHERE sha IN (SELECT sha FROM 'data/productivity/shas_any_{dataset}.parquet') ORDER BY 1""").fetchall()]


def fetch() -> None:
    token = os.environ.get("GITHUB_TOKEN") or open(os.path.expanduser("~/.config/gitskills/github_token")).read().strip()
    os.makedirs(OUT, exist_ok=True)
    blob = "{ ... on Blob { byteSize isBinary text } }"
    objs = " ".join(f'{k}: object(expression: {json.dumps("HEAD:" + p)}) {blob}' for k, p in FILES.items())
    extra = "description stargazerCount isArchived repositoryTopics(first: 15) { nodes { topic { name } } }"
    for c in OCC:
        if os.path.exists(f"{OUT}/{c}.parquet"):
            continue
        repos, rows = repositories(c), []
        for j in range(0, len(repos), BATCH):
            group = repos[j:j + BATCH]
            parts = []
            for i, repo in enumerate(group):
                owner, name = repo.split("/", 1)
                parts.append(f"r{i}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{ {extra} {objs} }}")
            data = gql("query { rateLimit { remaining } " + " ".join(parts) + " }", token).get("data") or {}
            for i, repo in enumerate(group):
                r = data.get(f"r{i}")
                row = {"repo": repo, "found": r is not None}
                texts = [(r or {}).get(k) for k in "abcde"]
                texts = [t["text"] for t in texts if t and not t.get("isBinary") and t.get("text")]
                row["readme"] = texts[0] if texts else None
                for k, col in (("m", "marketplace"), ("p", "plugin")):
                    t = (r or {}).get(k)
                    row[col] = t["text"] if t and t.get("text") else None
                row["description"] = (r or {}).get("description")
                row["stars_now"] = (r or {}).get("stargazerCount")
                row["archived"] = (r or {}).get("isArchived")
                row["topics"] = ",".join(n["topic"]["name"] for n in ((r or {}).get("repositoryTopics") or {}).get("nodes", []))
                rows.append(row)
            if (data.get("rateLimit") or {}).get("remaining", 5000) < 100:
                time.sleep(900)
            time.sleep(0.5)
            print(c, min(j + BATCH, len(repos)), "/", len(repos), flush=True)
        pd.DataFrame(rows).to_parquet(f"{OUT}/{c}.parquet", index=False)


if __name__ == "__main__":
    {"fetch": fetch}[sys.argv[1]]()
