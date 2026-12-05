#!/usr/bin/env python3
"""
Items for the model raters that check the practice indicators (practices.py).

  precision  up to SNIPPETS random matches per indicator and dataset
             (data/practices/snippets.csv), the matched text between >>> and <<<
  recall     RECALL random files per dataset that do NOT match an indicator,
             for the indicators in RECALL_FOR, cut at MAX_CHARS characters

Output: validation/practices/{precision,recall}_items.jsonl and .csv (id, corpus,
indicator, sha). The instruction given to every rater is validation/practices/PROMPT.md.
Usage: python scripts/practice_items.py   (from the repository root, after practices.py sample)
"""
from __future__ import annotations

import json
import os

import duckdb
import pandas as pd

from practices import INDICATORS
from validation_items import mask

OUT = "validation/practices"
MAX_CHARS = 6000
RECALL = 40
RECALL_FOR = ["test_command", "lint_command", "type_check", "build_command", "ci", "pull_request", "commit_message"]
SEED = 2027
MEANING = {
    "test_command": "a command or tool that runs automated tests (for example pytest, npm test, cargo test, jest)",
    "lint_command": "a command or tool that lints or formats source code (for example eslint, ruff, prettier, npm run lint)",
    "type_check": "a static type check of the code (for example tsc, mypy, a typecheck script)",
    "build_command": "a command that builds or compiles the software (for example npm run build, cargo build, docker build)",
    "ci": "continuous integration: a CI service, pipeline or workflow that runs checks on changes",
    "pre_commit_hook": "a git hook or hook tool that runs checks before a commit (for example pre-commit, husky)",
    "coverage_threshold": "a numeric level of test coverage that the code has or must reach",
    "pull_request": "a pull request or merge request of a code hosting service",
    "branch_rule": "a git branch: how branches are named, created or protected",
    "release_deploy": "releasing, versioning, publishing or deploying the software",
    "commit_message": "the message of a git commit: its format, convention or content",
    "changelog": "a changelog of the software",
    "approval_gate": "an instruction to ask a person, or wait for approval or confirmation, before acting",
}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    s = pd.read_csv("data/practices/snippets.csv").dropna(subset=["snippet", "matched"])
    rows, index = [], []
    for k, r in enumerate(s.itertuples(), 1):
        snip, m = str(r.snippet), str(r.matched)
        p = snip.find(m)
        marked = snip if p < 0 else snip[:p] + ">>>" + m + "<<<" + snip[p + len(m):]
        rows.append({"id": k, "indicator": r.indicator, "meaning": MEANING[r.indicator], "snippet": mask(" ".join(marked.split()))})
        index.append({"id": k, "corpus": r.corpus, "indicator": r.indicator, "sha": r.sha})
    open(f"{OUT}/precision_items.jsonl", "w").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    pd.DataFrame(index).to_csv(f"{OUT}/precision_items.csv", index=False)
    con = duckdb.connect(); con.sql("SET memory_limit='3GB'"); con.sql("SET threads=2")
    rows, index, k = [], [], 0
    for corpus in ("skills", "context"):
        for ind in RECALL_FOR:
            d = con.sql(f"""SELECT t.sha, t.text FROM read_parquet('data/{corpus}/sample/*.parquet') t
                            JOIN 'data/practices/flags_{corpus}.parquet' f USING (sha)
                            WHERE NOT f.{ind} AND length(t.text) >= 300
                            ORDER BY hash(t.sha || '{ind}{SEED}') LIMIT {RECALL}""").df()
            for r in d.itertuples():
                k += 1
                t = r.text[:MAX_CHARS] + ("\n[... cut at 6,000 characters]" if len(r.text) > MAX_CHARS else "")
                rows.append({"id": k, "indicator": ind, "meaning": MEANING[ind], "text": mask(t)})
                index.append({"id": k, "corpus": corpus, "indicator": ind, "sha": r.sha, "cut": len(r.text) > MAX_CHARS})
    open(f"{OUT}/recall_items.jsonl", "w").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    pd.DataFrame(index).to_csv(f"{OUT}/recall_items.csv", index=False)
    print("precision", len(s), "recall", k)


if __name__ == "__main__":
    main()
