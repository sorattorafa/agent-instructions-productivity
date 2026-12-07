#!/usr/bin/env python3
"""
Practice indicators per repository, related to the repository metadata of
GitSkills (stars, primary language, creation date; nearly no repository
in it is a fork, so fork status is not used).

A repository "names a check" when at least one of its skills (or of its
context files) names a test, lint, type-check or build command
(practices.py, census of both datasets). Context files have repository
metadata only in the repositories that GitSkills also holds.

Inputs:  data/practices/census_{skills,context}/, data/reuse/skills_occurrences.parquet,
         data/context_occurrences.parquet, data/gitskills/repos.parquet
Outputs in data/practices/:
  repos_{skills,context}.parquet  one row per repository with metadata
  repos_summary.json              shares per artifact, by stars and by language; logistic
                                  regressions (odds ratios, 95% intervals); co-occurrence of
                                  the two artifacts in the repositories that have both
Usage: python scripts/practice_repos.py   (from the repository root)
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from practices import GROUPS, INDICATORS
from statistical_tests import wilson

OUT = "data/practices"
SNAPSHOT = "2026-07-21"  # latest creation date in GitSkills; repository age is counted to this date
LANGS = ["Python", "TypeScript", "JavaScript", "Shell", "HTML", "Rust", "Go", "C#", "Java", "PHP"]
STARS = "CASE WHEN stars = 0 THEN '0' WHEN stars < 10 THEN '1-9' WHEN stars < 100 THEN '10-99' WHEN stars < 1000 THEN '100-999' ELSE '1000+' END"


def share(y: int, n: int) -> dict:
    lo, hi = wilson(y, n)
    return {"n": int(n), "y": int(y), "pct": 100 * y / n, "lo": 100 * lo, "hi": 100 * hi}


def main() -> None:
    con = duckdb.connect(); con.sql("SET memory_limit='3GB'"); con.sql("SET threads=2")
    chk = "(" + " OR ".join(GROUPS["any_check"]) + ")"
    agg = ", ".join(f"bool_or({k}) AS {k}" for k in INDICATORS) + f", bool_or({chk}) AS any_check, count(*) AS n_files"
    con.sql(f"""CREATE TABLE rs AS SELECT lower(o.repo) AS repo, {agg} FROM 'data/reuse/skills_occurrences.parquet' o
                JOIN '{OUT}/census_skills/*.parquet' f USING (sha) GROUP BY 1""")
    con.sql(f"""CREATE TABLE rc AS SELECT lower(o.repo) AS repo, {agg} FROM 'data/context_occurrences.parquet' o
                JOIN '{OUT}/census_context/*.parquet' f USING (sha) GROUP BY 1""")
    # repository names are compared without case; the few names that then coincide are merged
    con.sql(f"""CREATE TABLE meta AS SELECT lower(full_name) AS repo, max(stars) AS stars, any_value(language) AS language,
                       min(date_diff('day', CAST(created_at AS TIMESTAMP), TIMESTAMP '{SNAPSHOT}')) / 365.25 AS age_years
                FROM 'data/gitskills/repos.parquet' WHERE metadata_fetched = 1 GROUP BY 1""")
    res = {"repos": {}, "by_stars": {}, "by_language": {}, "models": {}}
    for name, t in (("skills", "rs"), ("context", "rc")):
        con.sql(f"CREATE TABLE {name} AS SELECT r.*, m.* EXCLUDE (repo) FROM {t} r JOIN meta m USING (repo)")
        con.sql(f"COPY {name} TO '{OUT}/repos_{name}.parquet' (FORMAT parquet)")
        a = con.sql(f"SELECT count(*), sum(any_check::int) FROM {t}").fetchall()[0]
        b = con.sql(f"SELECT count(*), sum(any_check::int) FROM {name}").fetchall()[0]
        res["repos"][name] = {"all": share(a[1], a[0]), "with_metadata": share(b[1], b[0])}
        res["by_stars"][name] = {r[0]: share(r[2], r[1]) for r in con.sql(
            f"SELECT {STARS} AS g, count(*), sum(any_check::int) FROM {name} GROUP BY 1 ORDER BY 1").fetchall()}
        res["by_language"][name] = {r[0]: share(r[2], r[1]) for r in con.sql(
            f"SELECT language, count(*), sum(any_check::int) FROM {name} WHERE language IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 10").fetchall()}
        d = con.sql(f"SELECT any_check::int AS y, stars, language, age_years, n_files FROM {name}").df()
        d["lang"] = d.language.where(d.language.isin(LANGS), "other").fillna("other")
        for col in ("y", "stars", "age_years", "n_files"):
            d[col] = pd.to_numeric(d[col], errors="coerce").astype(float)
        d = d.dropna(subset=["y", "stars", "age_years", "n_files"])
        d["log_stars"] = np.log10(d.stars + 1); d["log_files"] = np.log10(d.n_files); d["age"] = d.age_years.clip(lower=0)
        m = smf.logit("y ~ log_stars + log_files + age + C(lang, Treatment('Python'))", d).fit(disp=0)
        ci = m.conf_int()
        res["models"][name] = {"n": int(m.nobs), "pseudo_r2": float(m.prsquared),
                               "odds_ratios": {k.replace("C(lang, Treatment('Python'))[T.", "lang:").rstrip("]"):
                                               {"or": float(np.exp(v)), "lo": float(np.exp(ci.loc[k, 0])), "hi": float(np.exp(ci.loc[k, 1])),
                                                "p": float(m.pvalues[k])} for k, v in m.params.items() if k != "Intercept"}}
    b = dict(((r[0], r[1]), r[2]) for r in con.sql(
        "SELECT rs.any_check, rc.any_check, count(*) FROM rs JOIN rc USING (repo) GROUP BY 1, 2").fetchall())
    res["both"] = {"repos": int(sum(b.values())),
                   "skill_check_given_context_check": share(b[(True, True)], b[(True, True)] + b[(False, True)]),
                   "skill_check_given_no_context_check": share(b[(True, False)], b[(True, False)] + b[(False, False)]),
                   "odds_ratio": b[(True, True)] * b[(False, False)] / (b[(True, False)] * b[(False, True)])}
    # robustness: is the language difference an effect of tool names? A wording that names no
    # tool, on the sampled contents (primary occurrence of a skill; context contents of one repository)
    neutral = r"(?i:\b(?:run|runs|running|execute|re-?run)\b[^.\n]{0,40}\btests?\b|\btests? (?:must|should) pass\b|\ball tests pass\b)"
    occ = {"skills": "(SELECT sha, lower(repo) AS repo FROM 'data/gitskills/artifacts_meta/*.parquet' WHERE dedup_primary = 1)",
           "context": "(SELECT sha, any_value(lower(repo)) AS repo FROM 'data/context_occurrences.parquet' GROUP BY sha HAVING count(DISTINCT repo) = 1)"}
    res["neutral_wording"] = {}
    for name in ("skills", "context"):
        d = con.sql(f"""SELECT regexp_matches(t.text, '{neutral}')::int AS y, m.language, m.stars
                        FROM read_parquet('data/{name}/sample/*.parquet') t JOIN {occ[name]} o USING (sha) JOIN meta m USING (repo)""").df()
        d["lang"] = d.language.where(d.language.isin(LANGS), "other").fillna("other")
        d["log_stars"] = np.log10(pd.to_numeric(d.stars, errors="coerce").astype(float) + 1)
        d = d.dropna(subset=["log_stars"])
        m = smf.logit("y ~ log_stars + C(lang, Treatment('Python'))", d).fit(disp=0)
        res["neutral_wording"][name] = {"n": int(m.nobs), "share": float(d.y.mean()),
                                        "odds_ratios": {k.split("T.")[1].rstrip("]"): float(np.exp(v)) for k, v in m.params.items() if "lang" in k}}
    # the repositories whose files name a productivity framework or metric (purpose_agreement.py):
    # do they also name a check?
    from purpose_agreement import load as purpose_labels
    lab = purpose_labels().reset_index()[["corpus", "sha", "label"]]
    con.register("lab", lab)
    res["framework_repos"] = {}
    for name, t, occ in (("skills", "rs", "data/reuse/skills_occurrences.parquet"), ("context", "rc", "data/context_occurrences.parquet")):
        con.sql(f"""CREATE OR REPLACE TABLE fr AS SELECT lower(o.repo) AS repo, bool_or(l.label = 't') AS target
                    FROM '{occ}' o JOIN (SELECT sha, label FROM lab WHERE corpus = '{name}') l USING (sha) GROUP BY 1""")
        x = con.sql(f"SELECT count(*), sum({t}.any_check::int) FROM fr JOIN {t} USING (repo)").fetchall()[0]
        y = con.sql(f"SELECT count(*), sum({t}.any_check::int) FROM fr JOIN {t} USING (repo) WHERE fr.target").fetchall()[0]
        res["framework_repos"][name] = {"any": share(x[1], x[0]), "target": share(y[1], y[0])}
        # the same question with the controls of the regression: an indicator for the repositories that
        # name a metric, (a) added to the model above and (b) with only the checks named in files other
        # than those that name the metric, among the repositories that have such files
        con.register("lab_shas", lab[lab.corpus == name][["sha"]])
        con.sql(f"""CREATE OR REPLACE TABLE ro AS SELECT lower(o.repo) AS repo, bool_or({chk}) AS check_other, count(*) AS n_other
                    FROM '{occ}' o JOIN '{OUT}/census_{name}/*.parquet' f USING (sha)
                    WHERE o.sha NOT IN (SELECT sha FROM lab_shas) GROUP BY 1""")
        d = con.sql(f"""SELECT a.any_check::int AS y, coalesce(ro.check_other, false)::int AS y_other, coalesce(ro.n_other, 0) AS n_other,
                               a.n_files, a.stars, a.language, a.age_years, (fr.repo IS NOT NULL)::int AS metric
                        FROM {name} a LEFT JOIN fr USING (repo) LEFT JOIN ro USING (repo)""").df()
        d["lang"] = d.language.where(d.language.isin(LANGS), "other").fillna("other")
        for col in ("y", "y_other", "n_other", "stars", "age_years", "n_files", "metric"):
            d[col] = pd.to_numeric(d[col], errors="coerce").astype(float)
        d = d.dropna(subset=["stars", "age_years", "n_files"])
        d["log_stars"] = np.log10(d.stars + 1); d["log_files"] = np.log10(d.n_files); d["age"] = d.age_years.clip(lower=0)

        def metric_or(frame, formula):
            m = smf.logit(formula, frame).fit(disp=0)
            lo, hi = m.conf_int().loc["metric"]
            return {"or": float(np.exp(m.params["metric"])), "lo": float(np.exp(lo)), "hi": float(np.exp(hi)),
                    "n": int(m.nobs), "metric_repos": int(frame.metric.sum())}
        res["framework_repos"][name]["adjusted"] = metric_or(d, "y ~ metric + log_stars + log_files + age + C(lang, Treatment('Python'))")
        o = d[d.n_other >= 1].copy(); o["log_other"] = np.log10(o.n_other)
        res["framework_repos"][name]["adjusted_other_files"] = {**metric_or(o, "y_other ~ metric + log_stars + log_other + age + C(lang, Treatment('Python'))"),
                                                                "share_metric": share(int(o[o.metric == 1].y_other.sum()), int((o.metric == 1).sum())),
                                                                "share_rest": share(int(o[o.metric == 0].y_other.sum()), int((o.metric == 0).sum()))}
    json.dump(res, open(f"{OUT}/repos_summary.json", "w"), indent=1)
    for name in ("skills", "context"):
        print(name, {k: round(v["pct"], 1) for k, v in res["repos"][name].items()}, "pseudo R2", round(res["models"][name]["pseudo_r2"], 3))
        print(pd.DataFrame(res["models"][name]["odds_ratios"]).T.round(3).to_string())
    print({k: (round(v["pct"], 1) if isinstance(v, dict) else round(v, 2)) for k, v in res["both"].items()})


if __name__ == "__main__":
    main()
