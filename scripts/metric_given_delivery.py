#!/usr/bin/env python3
"""
Share of the sampled repositories whose skills or agent files name a framework
or metric, among the repositories with observable delivery: a check concluded on
one of the last 30 default-branch commits, or a release in the last 12 months.
Reads the repositories of delivery_proxies.py (no new collection).

Output: data/productivity/given_delivery.json
Usage: python scripts/metric_given_delivery.py
"""
import json

import duckdb

from statistical_tests import wilson

GROUPS = {"all": "true", "checks": "checked > 0", "release": "releases_year > 0",
          "either": "checked > 0 OR releases_year > 0", "both": "checked > 0 AND releases_year > 0",
          "neither": "NOT (checked > 0 OR releases_year > 0)"}


def share(y: int, n: int) -> dict:
    lo, hi = wilson(y, n)
    return {"n": int(n), "y": int(y), "pct": 100 * y / n, "lo": 100 * lo, "hi": 100 * hi}


def main() -> None:
    con, res = duckdb.connect(), {}
    for c in ("skills", "context"):
        res[c] = {}
        for g, cond in GROUPS.items():
            n, y = con.sql(f"SELECT count(*), sum(metric::int) FROM 'data/delivery/repos_{c}.parquet' WHERE {cond}").fetchall()[0]
            res[c][g] = share(y, n)
            print(c, g, n, y, round(100 * y / n, 2))
    json.dump(res, open("data/productivity/given_delivery.json", "w"), indent=1)


if __name__ == "__main__":
    main()
