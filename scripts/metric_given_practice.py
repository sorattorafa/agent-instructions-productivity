#!/usr/bin/env python3
"""
Share of the files that name a framework or metric among the files that name a
delivery practice: any of the 13 indicators, and the release or deploy
indicator alone. Reads the census of practices.py and the files of productivity.py.

Output: data/productivity/given_practice.json
Usage: python scripts/metric_given_practice.py
"""
import json

import duckdb

from statistical_tests import wilson

INDICATORS = ["test_command", "lint_command", "type_check", "build_command", "ci", "pre_commit_hook", "coverage_threshold",
              "pull_request", "branch_rule", "release_deploy", "commit_message", "changelog", "approval_gate"]


def share(y: int, n: int) -> dict:
    lo, hi = wilson(y, n)
    return {"n": int(n), "y": int(y), "pct": 100 * y / n, "lo": 100 * lo, "hi": 100 * hi}


def main() -> None:
    con, res = duckdb.connect(), {}
    for c in ("skills", "context"):
        any_ind = " OR ".join(INDICATORS)
        x = con.sql(f"""SELECT sum(({any_ind})::int), sum((({any_ind}) AND m)::int),
                               sum(release_deploy::int), sum((release_deploy AND m)::int)
                        FROM (SELECT *, sha IN (SELECT sha FROM 'data/productivity/shas_any_{c}.parquet') AS m
                              FROM 'data/practices/census_{c}/*.parquet')""").fetchall()[0]
        res[c] = {"any_practice": share(x[1], x[0]), "release_deploy": share(x[3], x[2])}
        print(c, {k: (v["y"], v["n"], round(v["pct"], 3)) for k, v in res[c].items()})
    json.dump(res, open("data/productivity/given_practice.json", "w"), indent=1)


if __name__ == "__main__":
    main()
