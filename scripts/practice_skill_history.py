#!/usr/bin/env python3
"""
Check indicators against the commit history that GitSkills records for
skills: location class, month of the first commit, and whether the skill was
edited after it was created (more than one commit).

Each distinct skill is counted once (dedup_primary = 1). GitSkills fetched
the history of part of the skills (history_fetched = 1); the analyses of
dates and edits use only those.

Inputs:  data/gitskills/artifacts_meta/*.parquet (columns of GitSkills without the text),
         data/practices/census_skills/*.parquet
Output:  data/practices/skill_history.json
Usage: python scripts/practice_skill_history.py   (from the repository root)
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import statsmodels.formula.api as smf

from practices import GROUPS
from statistical_tests import wilson

OUT = "data/practices/skill_history.json"
LAST = "2026-07-21"


def share(y, n) -> dict:
    lo, hi = wilson(int(y), int(n))
    return {"n": int(n), "y": int(y), "pct": 100 * y / n, "lo": 100 * lo, "hi": 100 * hi}


def main() -> None:
    con = duckdb.connect(); con.sql("SET memory_limit='3GB'"); con.sql("SET threads=2")
    chk = "(" + " OR ".join("f." + k for k in GROUPS["any_check"]) + ")"
    con.sql(f"""CREATE TABLE a AS SELECT m.sha, m.location_class, m.history_fetched, m.first_commit_at, m.commit_count, m.body_chars,
                       {chk} AS chk, f.pull_request
                FROM (SELECT * FROM 'data/gitskills/artifacts_meta/*.parquet' WHERE dedup_primary = 1) m
                JOIN 'data/practices/census_skills/*.parquet' f USING (sha)""")
    h = "a WHERE history_fetched = 1 AND first_commit_at IS NOT NULL"
    res = {"skills": con.sql("SELECT count(*) FROM a").fetchall()[0][0],
           "with_history": con.sql(f"SELECT count(*) FROM {h}").fetchall()[0][0],
           "by_location": {r[0]: share(r[2], r[1]) for r in con.sql(
               "SELECT location_class, count(*), sum(chk::int) FROM a GROUP BY 1").fetchall()},
           "by_month": {r[0]: {"check": share(r[2], r[1]), "pull_request": share(r[3], r[1])} for r in con.sql(
               f"SELECT substr(first_commit_at, 1, 7), count(*), sum(chk::int), sum(pull_request::int) FROM {h} GROUP BY 1 HAVING count(*) >= 1000 ORDER BY 1").fetchall()},
           "edited": {("check" if r[0] else "no_check"): share(r[2], r[1]) for r in con.sql(
               f"SELECT chk, count(*), sum((commit_count > 1)::int) FROM {h} GROUP BY 1").fetchall()}}
    d = con.sql(f"""SELECT (commit_count > 1)::int AS edited, chk::int AS chk, body_chars,
                           date_diff('day', CAST(first_commit_at AS TIMESTAMP), TIMESTAMP '{LAST}') AS age_days
                    FROM {h} AND body_chars > 0""").df().dropna().astype(float)
    d["log_chars"] = np.log10(d.body_chars); d["age_months"] = d.age_days.clip(lower=0) / 30.4
    m = smf.logit("edited ~ chk + log_chars + age_months", d).fit(disp=0)
    ci = m.conf_int()
    res["edited_model"] = {"n": int(m.nobs), "pseudo_r2": float(m.prsquared),
                           "odds_ratios": {k: {"or": float(np.exp(v)), "lo": float(np.exp(ci.loc[k, 0])), "hi": float(np.exp(ci.loc[k, 1]))}
                                           for k, v in m.params.items() if k != "Intercept"}}
    json.dump(res, open(OUT, "w"), indent=1)
    print({k: round(v["pct"], 1) for k, v in res["by_location"].items()}, {k: round(v["pct"], 1) for k, v in res["edited"].items()})
    print({k: (round(v["check"]["pct"], 1), round(v["pull_request"]["pct"], 1)) for k, v in res["by_month"].items()})
    print({k: [round(x, 2) for x in v.values()] for k, v in res["edited_model"]["odds_ratios"].items()}, res["with_history"])


if __name__ == "__main__":
    main()
