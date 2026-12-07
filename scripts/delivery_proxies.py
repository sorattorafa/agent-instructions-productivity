#!/usr/bin/env python3
"""
Observed delivery of the sampled repositories (readme_baseline.py sample), from
the GitHub API, and its association with what their skills or agent files name.

Three proxies of DORA's metrics, each from public data of the repository:
  releases in the last 12 months                  (deployment frequency)
  median hours from opening to merging, last 50 merged pull requests (lead time for changes)
  share of the last 30 default-branch commits whose checks failed    (change failure)

  fetch    downloads metadata, releases, merged pull requests and commit checks (GraphQL)
  analyse  regressions of each proxy on naming a check, with controls

Outputs in data/delivery/: repos/ (not tracked), repos_<dataset>.parquet, summary.json.
Usage: python scripts/delivery_proxies.py fetch|analyse
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

import duckdb
import numpy as np
import pandas as pd

from readme_baseline import BATCH, OCC

OUT = "data/delivery"
SAMPLES = "data/readme_baseline"
REFERENCE = "2026-12-06T00:00:00Z"  # day of the collection; windows are counted back from it
FIELDS = """stargazerCount isFork isArchived createdAt pushedAt primaryLanguage { name }
  releases(first: 100, orderBy: {field: CREATED_AT, direction: DESC}) { totalCount nodes { publishedAt isPrerelease } }
  pullRequests(states: MERGED, first: 50, orderBy: {field: CREATED_AT, direction: DESC}) { totalCount nodes { createdAt mergedAt } }
  defaultBranchRef { target { ... on Commit { history(first: 30) { totalCount nodes { committedDate statusCheckRollup { state } } } } } }"""
FIELDS_LIGHT = FIELDS[:FIELDS.index("defaultBranchRef")] + "defaultBranchRef { target { ... on Commit { history(first: 1) { totalCount } } } }"
CHECKS = ["test_command", "lint_command", "type_check", "build_command"]


def post(query: str, token: str, timeout: int = 60) -> dict | None:
    """One GraphQL request; None when it fails or times out."""
    req = urllib.request.Request("https://api.github.com/graphql", json.dumps({"query": query}).encode(),
                                 {"Authorization": f"Bearer {token}", "User-Agent": "delivery-proxies"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r).get("data")
    except urllib.error.HTTPError as e:
        if e.code in (403, 429):  # rate limit: wait as told and let the caller try again
            time.sleep(int(e.headers.get("Retry-After") or 120))
        return None
    except Exception:
        return None


def fetch_group(group: list, token: str, fields: str = FIELDS) -> dict:
    """Repositories of a group -> their data. A group that fails is split in two; a repository
    that fails alone is asked again without the commit checks, the costly part of the query."""
    parts = []
    for i, repo in enumerate(group):
        owner, rname = repo.split("/", 1)
        parts.append(f"r{i}: repository(owner: {json.dumps(owner)}, name: {json.dumps(rname)}) {{ {fields} }}")
    query = "query { rateLimit { remaining } " + " ".join(parts) + " }"
    for attempt in range(2):
        data = post(query, token)
        if data:
            if (data.get("rateLimit") or {}).get("remaining", 5000) < 100:
                time.sleep(900)
            return {repo: data.get(f"r{i}") for i, repo in enumerate(group)}
        time.sleep(5)
    if len(group) > 1:
        half = len(group) // 2
        return {**fetch_group(group[:half], token, fields), **fetch_group(group[half:], token, fields)}
    if fields == FIELDS:
        print("without commit checks:", group[0], flush=True)
        return fetch_group(group, token, FIELDS_LIGHT)
    print("failed:", group[0], flush=True)
    return {group[0]: "failed"}


def fetch() -> None:
    token = os.environ.get("GITHUB_TOKEN") or open(os.path.expanduser("~/.config/gitskills/github_token")).read().strip()
    os.makedirs(f"{OUT}/repos", exist_ok=True)
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for c in OCC:
        repos = pd.read_csv(f"{SAMPLES}/sample_{c}.csv").repo.tolist()[:limit]
        done = {f for f in os.listdir(f"{OUT}/repos") if f.startswith(c + "_")}
        for k in range(0, len(repos), 1000):
            name = f"{c}_{k // 1000:03d}.parquet"
            if name in done:
                continue
            rows = []
            for j in range(k, min(k + 1000, len(repos)), BATCH):
                for repo, r in fetch_group(repos[j:j + BATCH], token).items():
                    rows.append({"repo": repo, "found": r is not None and r != "failed", "failed": r == "failed",
                                 "json": json.dumps(None if r == "failed" else r)})
                time.sleep(0.5)
            pd.DataFrame(rows).to_parquet(f"{OUT}/repos/{name}")
            print(name, len(rows), "found", sum(r["found"] for r in rows), "failed", sum(r["failed"] for r in rows), flush=True)


def proxies(raw: pd.DataFrame) -> pd.DataFrame:
    ref = pd.Timestamp(REFERENCE)
    out = []
    for repo, js in zip(raw.repo, raw.json):
        r = json.loads(js)
        if not r:
            continue
        rel = [pd.Timestamp(x["publishedAt"]) for x in r["releases"]["nodes"] if x and x.get("publishedAt")]
        prs = [(pd.Timestamp(x["mergedAt"]) - pd.Timestamp(x["createdAt"])).total_seconds() / 3600 for x in r["pullRequests"]["nodes"] if x]
        hist = (((r.get("defaultBranchRef") or {}).get("target") or {}).get("history") or {})
        states = [x["statusCheckRollup"]["state"] for x in hist.get("nodes", []) if x and x.get("statusCheckRollup")]
        states = [s for s in states if s in ("SUCCESS", "FAILURE", "ERROR")]
        out.append({"repo": repo, "stars": r["stargazerCount"], "fork": r["isFork"], "archived": r["isArchived"],
                    "age_years": (ref - pd.Timestamp(r["createdAt"])).days / 365.25,
                    "pushed_days": (ref - pd.Timestamp(r["pushedAt"])).days if r.get("pushedAt") else np.nan,
                    "language": (r.get("primaryLanguage") or {}).get("name"),
                    "releases_total": r["releases"]["totalCount"],
                    "releases_year": sum((ref - t).days <= 365 for t in rel),
                    "merged_prs": r["pullRequests"]["totalCount"], "prs_read": len(prs),
                    "pr_hours": float(np.median(prs)) if prs else np.nan,
                    "commits": hist.get("totalCount", 0), "checked": len(states),
                    "failed_share": float(np.mean([s != "SUCCESS" for s in states])) if states else np.nan})
    return pd.DataFrame(out)


def exposure(c: str, con) -> pd.DataFrame:
    """Per sampled repository: files of the artifact, and whether one of them names a check, a practice, a metric."""
    any_check = " OR ".join(CHECKS)
    return con.sql(f"""
        SELECT o.repo, count(DISTINCT o.sha) AS n_files,
               coalesce(bool_or({any_check}), false) AS any_check,
               coalesce(bool_or(test_command), false) AS test_command,
               coalesce(bool_or(ci), false) AS ci, coalesce(bool_or(release_deploy), false) AS release_deploy,
               bool_or(o.sha IN (SELECT sha FROM 'data/productivity/shas_any_{c}.parquet')) AS metric
        FROM '{OCC[c]}' o LEFT JOIN 'data/practices/census_{c}/*.parquet' f USING (sha)
        WHERE o.repo IN (SELECT repo FROM '{SAMPLES}/sample_{c}.csv') GROUP BY 1""").df()


def analyse() -> None:
    import statsmodels.formula.api as smf
    con, res = duckdb.connect(), {}
    for c in OCC:
        raw = con.sql(f"SELECT repo, json FROM '{OUT}/repos/{c}_*.parquet' WHERE found").df()
        d = proxies(raw).merge(exposure(c, con), on="repo")
        d.to_parquet(f"{OUT}/repos_{c}.parquet")
        d = d[~d.fork & ~d.archived].copy()
        top = d.language.value_counts().index[:10]
        d["lang"] = d.language.where(d.language.isin(top), "Other").fillna("None")
        d["log_stars"], d["log_files"] = np.log10(1 + d.stars), np.log10(d.n_files)
        d["log_prs"], d["log_commits"] = np.log10(1 + d.merged_prs), np.log10(1 + d.commits)
        d["check"], d["any_release"] = d.any_check.astype(int), (d.releases_year > 0).astype(int)
        d["log_pr_hours"] = np.log10(d.pr_hours + 1 / 60)
        ctl = "log_stars + log_files + age_years + log_commits + C(lang, Treatment('Python'))"
        r = {"repos": int(len(d)), "check_pct": float(100 * d.check.mean())}

        def entry(m, n, kind, var="check"):
            b, (lo, hi) = m.params[var], m.conf_int().loc[var]
            f = np.exp if kind == "or" else (lambda v: 10 ** v) if kind == "ratio" else (lambda v: 100 * v)
            return {"n": int(n), "kind": kind, "est": float(f(b)), "lo": float(f(lo)), "hi": float(f(hi)), "p": float(m.pvalues[var])}

        # deployment frequency: a release in the last 12 months
        r["release"] = entry(smf.logit(f"any_release ~ check + {ctl}", d).fit(disp=0), len(d), "or")
        r["release"]["pct_check"], r["release"]["pct_none"] = (float(100 * d[d.check == v].any_release.mean()) for v in (1, 0))
        # lead time: median hours to merge, repositories with at least 10 merged pull requests
        p = d[d.prs_read >= 10]
        r["lead_time"] = entry(smf.ols(f"log_pr_hours ~ check + {ctl}", p).fit(cov_type="HC1"), len(p), "ratio")
        r["lead_time"]["median_check"], r["lead_time"]["median_none"] = (float(p[p.check == v].pr_hours.median()) for v in (1, 0))
        # change failure: share of checked commits that failed, repositories with at least 10 checked commits
        f = d[d.checked >= 10]
        r["failure"] = entry(smf.ols(f"failed_share ~ check + {ctl}", f).fit(cov_type="HC1"), len(f), "points")
        r["failure"]["mean_check"], r["failure"]["mean_none"] = (float(100 * f[f.check == v].failed_share.mean()) for v in (1, 0))
        # the same models in subsets, and two neighbours of the question
        d["has_ci"], d["names_metric"] = (d.checked > 0).astype(int), d.metric.astype(int)
        r["release_active"] = entry(smf.logit(f"any_release ~ check + {ctl}", p).fit(disp=0), len(p), "or")
        s = d[d.stars >= 10]
        r["release_stars"] = entry(smf.logit(f"any_release ~ check + {ctl}", s).fit(disp=0), len(s), "or")
        ps = p[p.stars >= 10]
        r["lead_time_stars"] = entry(smf.ols(f"log_pr_hours ~ check + {ctl}", ps).fit(cov_type="HC1"), len(ps), "ratio")
        r["runs_ci"] = entry(smf.logit(f"has_ci ~ check + {ctl}", d).fit(disp=0), len(d), "or")
        r["runs_ci"]["pct_check"], r["runs_ci"]["pct_none"] = (float(100 * d[d.check == v].has_ci.mean()) for v in (1, 0))
        # repositories whose skills or agent files name a framework or metric
        r["metric"] = entry(smf.logit(f"any_release ~ names_metric + check + {ctl}", d).fit(disp=0), int(d.names_metric.sum()), "or", "names_metric")
        r["metric"]["pct_metric"], r["metric"]["pct_all"] = float(100 * d[d.names_metric == 1].any_release.mean()), float(100 * d.any_release.mean())
        r["sampled"], r["found"] = int(con.sql(f"SELECT count(*) FROM '{OUT}/repos/{c}_*.parquet'").fetchall()[0][0]), int(len(raw))
        res[c] = r
        print(c, json.dumps(r, indent=1))
    json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    {"fetch": fetch, "analyse": analyse}[sys.argv[1]]()
