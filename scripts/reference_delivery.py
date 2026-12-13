#!/usr/bin/env python3
"""
RQ3, exploratory: observed delivery of the repositories with a reference to a
framework or metric, against the sampled repositories without one.

The proxies are those of delivery_proxies.py (releases in the last 12 months,
merged pull requests, hours to merge, share of commits with failed checks).
The repositories with a reference were read on 2026-12-13 and the sample on
2026-12-06, with the windows counted from the same reference day.

  fetch    downloads the data of the repositories with a reference (GraphQL)
  analyse  compares groups of repositories with controls of the same stars,
           age and number of commits (coarsened exact matching)

Outputs: data/delivery/reference_<dataset>.parquet, data/delivery/reference_summary.json
Usage: python scripts/reference_delivery.py fetch|analyse   (from the repository root)
"""
from __future__ import annotations

import json
import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd

import purpose_agreement
import reference_origin as ro
from delivery_proxies import fetch_group, proxies
from readme_baseline import BATCH
from reference_readmes import OCC, repositories

OUT = "data/delivery"
OUTCOMES = ["any_release", "releases_year", "merged_prs", "any_pr", "pr_hours", "any_check", "failed_share", "commits", "active_90"]


def fetch() -> None:
    token = os.environ.get("GITHUB_TOKEN") or open(os.path.expanduser("~/.config/gitskills/github_token")).read().strip()
    for c in OCC:
        path = f"{OUT}/reference_{c}.parquet"
        if os.path.exists(path):
            continue
        repos, rows = repositories(c), []
        for j in range(0, len(repos), BATCH):
            for repo, r in fetch_group(repos[j:j + BATCH], token).items():
                rows.append({"repo": repo, "json": json.dumps(None if r == "failed" else r)})
            time.sleep(0.5)
            print(c, min(j + BATCH, len(repos)), "/", len(repos), flush=True)
        d = proxies(pd.DataFrame(rows))
        d.to_parquet(path)
        print(c, len(d), "repositories read")


def outcomes(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["repo"] = d.repo.str.lower()
    d["any_release"] = (d.releases_year > 0).astype(float)
    d["any_pr"] = (d.merged_prs > 0).astype(float)
    d["any_check"] = (d.checked > 0).astype(float)
    d["active_90"] = (d.pushed_days <= 90).astype(float)
    d["cell"] = (pd.cut(d.stars, [-1, 0, 2, 10, 100, 10**7], labels=False).astype(str) + "|"
                 + pd.cut(d.age_years, [-1, 0.25, 0.5, 1, 3, 100], labels=False).astype(str) + "|"
                 + pd.cut(d.commits, [-1, 10, 50, 200, 1000, 10**8], labels=False).astype(str))
    return d


def compare(cases: pd.DataFrame, controls: pd.DataFrame) -> dict:
    """Mean of each outcome in the cases and in the controls weighted to the cells of the cases, with a bootstrap interval of the difference."""
    cells = cases.cell.value_counts()
    pool = controls[controls.cell.isin(cells.index)]
    kept = cases[cases.cell.isin(set(pool.cell))]
    weight = pool.cell.map(kept.cell.value_counts() / pool.cell.value_counts())
    res = {"cases": int(len(cases)), "matched": int(len(kept)), "controls": int(len(pool))}
    rng = np.random.default_rng(20261213)
    for y in OUTCOMES:
        a, b, w = kept[y].dropna(), pool[y][pool[y].notna()], weight[pool[y].notna()]
        if len(a) < 10 or len(b) < 10:
            continue
        stat = (lambda v, ww=None: float(np.average(v, weights=ww))) if y not in ("pr_hours", "releases_year", "merged_prs", "commits") else None
        if stat:
            diff = [stat(rng.choice(a, len(a))) - stat(b.to_numpy()[i := rng.choice(len(b), len(b), p=(w / w.sum()).to_numpy())]) for _ in range(400)]
            res[y] = {"case": stat(a), "control": stat(b, w), "lo": float(np.percentile(diff, 2.5)), "hi": float(np.percentile(diff, 97.5))}
        else:
            order = np.argsort(b.to_numpy())
            cum = np.cumsum(w.to_numpy()[order]) / w.sum()
            res[y] = {"case": float(a.median()), "control": float(b.to_numpy()[order][np.searchsorted(cum, 0.5)])}
    return res


def analyse() -> None:
    con = duckdb.connect()
    lab = purpose_agreement.load()
    res = {}
    # skills: copied families against families of one owner
    t = con.sql("SELECT sha, text FROM 'data/productivity/matched_texts/skills.parquet' ORDER BY sha").df()
    t["label"] = t.sha.map(lab[lab.corpus == "skills"].drop_duplicates("sha").set_index("sha").label)
    t["fam"] = ro.families(ro.similarities(t.text.tolist()), len(t))
    occ = con.sql("""SELECT DISTINCT sha, lower(repo) AS repo, split_part(lower(repo), '/', 1) AS owner
                     FROM 'data/reuse/skills_occurrences.parquet' WHERE sha IN (SELECT sha FROM t)""").df().merge(t[["sha", "fam", "label"]], on="sha")
    owners = occ.groupby("fam").owner.nunique()
    occ["own"] = occ.fam.map(owners) == 1
    occ["act"] = occ.label.isin(["t", "m"])
    per = occ.groupby("repo").agg(own=("own", "max"), own_act=("act", lambda s: bool((s & occ.loc[s.index, "own"]).any())))
    cases = outcomes(pd.read_parquet(f"{OUT}/reference_skills.parquet")).merge(per, on="repo")
    controls = outcomes(pd.read_parquet(f"{OUT}/repos_skills.parquet"))
    controls = controls[~controls.repo.isin(set(occ.repo))]
    res["skills"] = {"copied_only": compare(cases[~cases.own], controls), "own": compare(cases[cases.own], controls),
                     "own_action": compare(cases[cases.own_act], controls), "own_mention_only": compare(cases[cases.own & ~cases.own_act], controls)}
    # agent files: project files against files loaded on demand
    c = con.sql("SELECT sha FROM 'data/productivity/matched_texts/context.parquet'").df()
    c["label"] = c.sha.map(lab[lab.corpus == "context"].drop_duplicates("sha").set_index("sha").label)
    oc = con.sql("SELECT DISTINCT sha, lower(repo) AS repo, target FROM 'data/context_occurrences.parquet' WHERE sha IN (SELECT sha FROM c)").df().merge(c, on="sha")
    oc["project"] = oc.target.isin(ro.PROJECT)
    oc["pact"] = oc.project & oc.label.isin(["t", "m"])
    perc = oc.groupby("repo").agg(project=("project", "max"), project_action=("pact", "max"))
    cases = outcomes(pd.read_parquet(f"{OUT}/reference_context.parquet")).merge(perc, on="repo")
    controls = outcomes(pd.read_parquet(f"{OUT}/repos_context.parquet"))
    controls = controls[~controls.repo.isin(set(oc.repo))]
    res["agent_files"] = {"on_demand_only": compare(cases[~cases.project], controls), "project": compare(cases[cases.project], controls),
                          "project_action": compare(cases[cases.project_action], controls),
                          "project_mention": compare(cases[cases.project & ~cases.project_action], controls)}
    json.dump(res, open(f"{OUT}/reference_summary.json", "w"), indent=1)
    for ds, groups in res.items():
        for g, r in groups.items():
            print(f"\n{ds} / {g}: cases {r['cases']} matched {r['matched']} controls {r['controls']}")
            for y in OUTCOMES:
                if y in r:
                    v = r[y]
                    ci = f"  diff [{v['lo']:+.3f}, {v['hi']:+.3f}]" if "lo" in v else ""
                    print(f"   {y:14} case {v['case']:9.3f}  control {v['control']:9.3f}{ci}")


if __name__ == "__main__":
    {"fetch": fetch, "analyse": analyse}[sys.argv[1]]()
