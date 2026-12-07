#!/usr/bin/env python3
"""
Owners of the skills that name a framework or metric: how many of these
contents are found, byte for byte, in repositories of more than one owner
(the owner is the part of the repository name before the slash), and in how
many repositories such a shared content is found. The other skills are
counted the same way for comparison.

Output: data/productivity/metric_owners.json
Usage: python scripts/metric_owners.py
"""
import json

import duckdb


def main() -> None:
    con = duckdb.connect()
    con.sql("""CREATE TABLE p AS SELECT DISTINCT sha, lower(repo) AS repo, lower(split_part(repo, '/', 1)) AS owner
               FROM 'data/reuse/skills_occurrences.parquet'""")
    con.sql("""CREATE TABLE s AS SELECT sha, count(DISTINCT owner) AS owners,
                      sha IN (SELECT sha FROM 'data/productivity/shas_any_skills.parquet') AS metric
               FROM p GROUP BY 1""")
    res = {}
    for key, flag in (("metric", "metric"), ("other", "NOT metric")):
        contents, shared = con.sql(f"SELECT count(*), sum((owners > 1)::int) FROM s WHERE {flag}").fetchall()[0]
        pres, pres_shared = con.sql(f"SELECT count(*), sum((owners > 1)::int) FROM p JOIN s USING (sha) WHERE {flag}").fetchall()[0]
        repos, repos_shared = con.sql(f"""SELECT count(*), sum(sh::int) FROM
            (SELECT repo, bool_or(owners > 1) AS sh FROM p JOIN s USING (sha) WHERE {flag} GROUP BY 1)""").fetchall()[0]
        res[key] = {"contents": int(contents), "contents_shared": int(shared), "contents_shared_pct": 100 * shared / contents,
                    "presences": int(pres), "presences_shared": int(pres_shared), "presences_shared_pct": 100 * pres_shared / pres,
                    "repos": int(repos), "repos_shared": int(repos_shared), "repos_shared_pct": 100 * repos_shared / repos}
    json.dump(res, open("data/productivity/metric_owners.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
