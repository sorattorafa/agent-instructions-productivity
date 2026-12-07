#!/usr/bin/env python3
"""
Delivery before and after a repository adopted its skills or agent files.

For the repositories sampled by delivery_proxies.py that are old enough, the
date of the first commit of each of their files (up to MAX_PATHS per
repository) gives the adoption date: the earliest of them. Delivery is then
read in the WINDOW days before and the WINDOW days after that date.

  dates    first commit of the files (GraphQL), data/delivery/dates/
  windows  merged pull requests, releases and commit checks in the two windows
  analyse  change after adoption, files that name a check against the others

Usage: python scripts/delivery_event.py dates|windows|analyse
"""
from __future__ import annotations

import json
import os
import sys
import time

import duckdb
import pandas as pd

from delivery_proxies import OCC, OUT, post
from practices import GROUPS, INDICATORS, lit

MAX_PATHS = 4
WINDOW = int(os.environ.get("WINDOW", 180))  # days on each side of the adoption date
REFERENCE = pd.Timestamp("2026-12-06T00:00:00Z")
MIN_AGE = 0.5  # years; younger repositories cannot have a window before adoption
BATCH = 20


def token() -> str:
    return os.environ.get("GITHUB_TOKEN") or open(os.path.expanduser("~/.config/gitskills/github_token")).read().strip()


def ask(parts: dict, tok: str) -> dict:
    """alias -> repository fields; a group that fails is split in two."""
    keys = list(parts)
    query = "query { rateLimit { remaining } " + " ".join(f"{k}: {parts[k]}" for k in keys) + " }"
    for _ in range(2):
        data = post(query, tok)
        if data:
            if (data.get("rateLimit") or {}).get("remaining", 5000) < 100:
                time.sleep(900)
            return {k: data.get(k) for k in keys}
        time.sleep(5)
    if len(keys) > 1:
        h = len(keys) // 2
        return {**ask({k: parts[k] for k in keys[:h]}, tok), **ask({k: parts[k] for k in keys[h:]}, tok)}
    print("failed:", keys[0], flush=True)
    return {keys[0]: None}


def repo_q(repo: str, inner: str) -> str:
    owner, name = repo.split("/", 1)
    return f"repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{ {inner} }}"


def dates() -> None:
    tok, con = token(), duckdb.connect()
    os.makedirs(f"{OUT}/dates", exist_ok=True)
    for c in OCC:
        d = pd.read_parquet(f"{OUT}/repos_{c}.parquet")
        keep = d[~d.fork & ~d.archived & (d.age_years >= MIN_AGE)].repo
        con.register("keep", pd.DataFrame({"repo": keep}))
        paths = con.sql(f"""SELECT repo, path FROM (SELECT repo, path, row_number() OVER (PARTITION BY repo ORDER BY length(path), path) AS k
                            FROM (SELECT DISTINCT repo, path FROM '{OCC[c]}' WHERE repo IN (SELECT repo FROM keep))) WHERE k <= {MAX_PATHS}
                            ORDER BY repo, path""").df()
        groups = [(r, g.path.tolist()) for r, g in paths.groupby("repo")]
        done = {f for f in os.listdir(f"{OUT}/dates") if f.startswith(c + "_")}
        for k in range(0, len(groups), 1000):
            name = f"{c}_{k // 1000:03d}.parquet"
            if name in done:
                continue
            rows = []
            for j in range(k, min(k + 1000, len(groups)), BATCH):
                group = groups[j:j + BATCH]
                # first pass: head commit, and for each path the number of commits and the latest one
                first = ask({f"r{i}": repo_q(r, "defaultBranchRef { target { ... on Commit { oid " + " ".join(
                    f"p{n}: history(path: {json.dumps(p)}, first: 1) {{ totalCount nodes {{ committedDate }} }}" for n, p in enumerate(ps)) + " } } }")
                    for i, (r, ps) in enumerate(group)}, tok)
                second, found = {}, {}
                for i, (r, ps) in enumerate(group):
                    t = ((first.get(f"r{i}") or {}).get("defaultBranchRef") or {}).get("target") or {}
                    older = []
                    for n, p in enumerate(ps):
                        h = t.get(f"p{n}") or {}
                        if not h.get("totalCount"):
                            continue
                        if h["totalCount"] == 1:
                            found[(r, p)] = (1, h["nodes"][0]["committedDate"])
                        else:
                            found[(r, p)] = (h["totalCount"], None)
                            older.append(f"p{n}: history(path: {json.dumps(p)}, first: 1, after: \"{t['oid']} {h['totalCount'] - 2}\") {{ nodes {{ committedDate }} }}")
                    if older:
                        second[f"r{i}"] = repo_q(r, f"object(oid: \"{t['oid']}\") {{ ... on Commit {{ " + " ".join(older) + " } }")
                if second:
                    res = ask(second, tok)
                    for i, (r, ps) in enumerate(group):
                        o = (res.get(f"r{i}") or {}).get("object") or {}
                        for n, p in enumerate(ps):
                            nodes = (o.get(f"p{n}") or {}).get("nodes")
                            if nodes:
                                found[(r, p)] = (found[(r, p)][0], nodes[0]["committedDate"])
                for r, ps in group:
                    for p in ps:
                        commits, first_date = found.get((r, p), (0, None))
                        rows.append({"repo": r, "path": p, "commits": commits, "first_commit": first_date})
                time.sleep(0.3)
            pd.DataFrame(rows).to_parquet(f"{OUT}/dates/{name}")
            print(name, len(rows), "with date", sum(x["first_commit"] is not None for x in rows), flush=True)


def adoption(c: str) -> pd.DataFrame:
    """Repositories with a window on both sides of the first commit of their earliest file."""
    con = duckdb.connect()
    a = con.sql(f"""SELECT repo, min(first_commit::TIMESTAMPTZ) AS adopted, count(*) AS files_dated
                    FROM '{OUT}/dates/{c}_*.parquet' WHERE first_commit IS NOT NULL GROUP BY 1""").df()
    d = pd.read_parquet(f"{OUT}/repos_{c}.parquet").merge(a, on="repo")
    d["adopted"] = pd.to_datetime(d.adopted, utc=True)
    d["created"] = REFERENCE - pd.to_timedelta(d.age_years * 365.25, unit="D")
    w = pd.Timedelta(days=WINDOW)
    return d[~d.fork & ~d.archived & (d.created <= d.adopted - w) & (d.adopted + w <= REFERENCE)].sort_values("repo")


def windows() -> None:
    tok = token()
    os.makedirs(f"{OUT}/windows", exist_ok=True)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    w = pd.Timedelta(days=WINDOW)
    for c in OCC:
        e = adoption(c)
        print(c, len(e), "repositories with both windows", flush=True)
        todo = list(zip(e.repo, e.adopted))
        done = {f for f in os.listdir(f"{OUT}/windows") if f.startswith(f"{c}_{WINDOW}_")}
        for k in range(0, len(todo), 500):
            name = f"{c}_{WINDOW}_{k // 500:03d}.parquet"
            if name in done:
                continue
            rows = []
            for j in range(k, min(k + 500, len(todo)), 10):
                group = todo[j:j + 10]
                parts = {}
                for i, (r, a) in enumerate(group):
                    hist = "{ totalCount nodes { statusCheckRollup { state } } }"
                    parts[f"c{i}"] = repo_q(r, "defaultBranchRef { target { ... on Commit { "
                                       f"before: history(since: \"{iso(a - w)}\", until: \"{iso(a)}\", first: 30) {hist} "
                                       f"after: history(since: \"{iso(a)}\", until: \"{iso(a + w)}\", first: 30) {hist} }} }} }}")
                    for side, lo, hi in (("b", a - w, a), ("a", a, a + w)):
                        q = f"repo:{r} is:pr is:merged created:{iso(lo)}..{iso(hi)}"
                        parts[f"{side}{i}"] = (f"search(query: {json.dumps(q)}, type: ISSUE, first: 50) "
                                               "{ issueCount nodes { ... on PullRequest { createdAt mergedAt author { login } } } }")
                res = ask(parts, tok)
                for i, (r, a) in enumerate(group):
                    t = (((res.get(f"c{i}") or {}).get("defaultBranchRef") or {}).get("target") or {})
                    row = {"repo": r, "adopted": iso(a), "ok": res.get(f"c{i}") is not None}
                    for side, key in (("before", "b"), ("after", "a")):
                        h = t.get(side) or {}
                        states = [n["statusCheckRollup"]["state"] for n in h.get("nodes") or [] if n.get("statusCheckRollup")]
                        states = [x for x in states if x in ("SUCCESS", "FAILURE", "ERROR")]
                        row[f"commits_{side}"] = h.get("totalCount")
                        row[f"checked_{side}"] = len(states)
                        row[f"failed_{side}"] = sum(x != "SUCCESS" for x in states)
                        pr = res.get(f"{key}{i}") or {}
                        nodes = [n for n in pr.get("nodes") or [] if n and n.get("mergedAt")]
                        hours = sorted((pd.Timestamp(n["mergedAt"]) - pd.Timestamp(n["createdAt"])).total_seconds() / 3600 for n in nodes)
                        row[f"prs_{side}"] = pr.get("issueCount")
                        row[f"pr_read_{side}"] = len(hours)
                        row[f"pr_hours_{side}"] = float(pd.Series(hours).median()) if hours else None
                        # only the number of distinct authors is kept, not who they are
                        row[f"authors_{side}"] = len({(n.get("author") or {}).get("login") for n in nodes} - {None})
                    rows.append(row)
                time.sleep(0.5)
            pd.DataFrame(rows).to_parquet(f"{OUT}/windows/{name}")
            print(name, len(rows), "ok", sum(x["ok"] for x in rows), flush=True)


def versions() -> None:
    """Text of each file as first committed, for the repositories with both windows."""
    tok, con = token(), duckdb.connect()
    os.makedirs(f"{OUT}/versions", exist_ok=True)
    for c in OCC:
        con.register("e", adoption(c)[["repo"]])
        paths = con.sql(f"SELECT repo, path FROM '{OUT}/dates/{c}_*.parquet' WHERE first_commit IS NOT NULL AND repo IN (SELECT repo FROM e) ORDER BY 1, 2").df()
        groups = [(r, g.path.tolist()) for r, g in paths.groupby("repo")]
        done = {f for f in os.listdir(f"{OUT}/versions") if f.startswith(c + "_")}
        for k in range(0, len(groups), 500):
            name = f"{c}_{k // 500:03d}.parquet"
            if name in done:
                continue
            rows = []
            for j in range(k, min(k + 500, len(groups)), BATCH):
                group = groups[j:j + BATCH]
                first = ask({f"r{i}": repo_q(r, "defaultBranchRef { target { ... on Commit { oid " + " ".join(
                    f"p{n}: history(path: {json.dumps(p)}, first: 1) {{ totalCount nodes {{ oid committedDate }} }}" for n, p in enumerate(ps)) + " } } }")
                    for i, (r, ps) in enumerate(group)}, tok)
                second, oid = {}, {}
                for i, (r, ps) in enumerate(group):
                    t = ((first.get(f"r{i}") or {}).get("defaultBranchRef") or {}).get("target") or {}
                    older = []
                    for n, p in enumerate(ps):
                        h = t.get(f"p{n}") or {}
                        if h.get("totalCount") == 1:
                            oid[(r, p)] = (h["nodes"][0]["oid"], h["nodes"][0]["committedDate"])
                        elif h.get("totalCount"):
                            older.append(f"p{n}: history(path: {json.dumps(p)}, first: 1, after: \"{t['oid']} {h['totalCount'] - 2}\") {{ nodes {{ oid committedDate }} }}")
                    if older:
                        second[f"r{i}"] = repo_q(r, f"object(oid: \"{t['oid']}\") {{ ... on Commit {{ " + " ".join(older) + " } }")
                if second:
                    res = ask(second, tok)
                    for i, (r, ps) in enumerate(group):
                        o = (res.get(f"r{i}") or {}).get("object") or {}
                        for n, p in enumerate(ps):
                            nodes = (o.get(f"p{n}") or {}).get("nodes")
                            if nodes:
                                oid[(r, p)] = (nodes[0]["oid"], nodes[0]["committedDate"])
                third = {}
                for i, (r, ps) in enumerate(group):
                    blobs = [f"p{n}: object(expression: {json.dumps(oid[(r, p)][0] + ':' + p)}) {{ ... on Blob {{ text }} }}"
                             for n, p in enumerate(ps) if (r, p) in oid]
                    if blobs:
                        third[f"r{i}"] = repo_q(r, " ".join(blobs))
                res = ask(third, tok) if third else {}
                for i, (r, ps) in enumerate(group):
                    for n, p in enumerate(ps):
                        if (r, p) in oid:
                            text = ((res.get(f"r{i}") or {}).get(f"p{n}") or {}).get("text")
                            rows.append({"repo": r, "path": p, "first_commit": oid[(r, p)][1], "text": text})
                time.sleep(0.3)
            pd.DataFrame(rows, columns=["repo", "path", "first_commit", "text"]).to_parquet(f"{OUT}/versions/{name}")
            print(name, len(rows), "with text", sum(x["text"] is not None for x in rows), flush=True)


def pretrend() -> None:
    """Merged pull requests and commits one window earlier, for the repositories that already existed."""
    tok = token()
    os.makedirs(f"{OUT}/pretrend", exist_ok=True)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    w = pd.Timedelta(days=WINDOW)
    for c in OCC:
        e = adoption(c)
        e = e[e.created <= e.adopted - 2 * w]
        print(c, len(e), "repositories with two windows before", flush=True)
        todo = list(zip(e.repo, e.adopted))
        done = {f for f in os.listdir(f"{OUT}/pretrend") if f.startswith(f"{c}_{WINDOW}_")}
        for k in range(0, len(todo), 500):
            name = f"{c}_{WINDOW}_{k // 500:03d}.parquet"
            if name in done:
                continue
            rows = []
            for j in range(k, min(k + 500, len(todo)), BATCH):
                group, parts = todo[j:j + BATCH], {}
                for i, (r, a) in enumerate(group):
                    parts[f"c{i}"] = repo_q(r, "defaultBranchRef { target { ... on Commit { "
                                       f"history(since: \"{iso(a - 2 * w)}\", until: \"{iso(a - w)}\", first: 1) {{ totalCount }} }} }} }}")
                    q = f"repo:{r} is:pr is:merged created:{iso(a - 2 * w)}..{iso(a - w)}"
                    parts[f"s{i}"] = f"search(query: {json.dumps(q)}, type: ISSUE, first: 1) {{ issueCount }}"
                res = ask(parts, tok)
                for i, (r, a) in enumerate(group):
                    t = (((res.get(f"c{i}") or {}).get("defaultBranchRef") or {}).get("target") or {})
                    rows.append({"repo": r, "commits_earlier": (t.get("history") or {}).get("totalCount"),
                                 "prs_earlier": (res.get(f"s{i}") or {}).get("issueCount")})
                time.sleep(0.5)
            pd.DataFrame(rows).to_parquet(f"{OUT}/pretrend/{name}")
            print(name, len(rows), flush=True)


AGENT_LOGIN = r"(?i)copilot|devin|cursor|codex|claude|jules|sweep|codegen|openhands|droid|amazon-q|gemini|aider|kiro|windsurf|cline|opencode"
AGENT_BRANCH = r"(?i)^(copilot|codex|cursor|claude|devin|jules|openhands|sweep|aider|kiro|opencode)[/-]"
AGENT_BODY = (r"(?i)generated with \[?claude code|co-authored-by:\s*(claude|copilot|cursor|codex|devin|aider|opencode)|cursor agent|chatgpt\.com/codex"
              r"|openai codex|jules\.google|devin\.ai|app\.devin|opencode\.ai|copilot coding agent|created (by|with) (cursor|copilot|codex|claude)")


def agents() -> None:
    """Merged pull requests of each window that carry the mark of a coding agent: a bot author with an
    agent's name, a branch with an agent's prefix, or a body with an agent's signature. Only counts are kept."""
    import re
    tok = token()
    os.makedirs(f"{OUT}/agents", exist_ok=True)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    w = pd.Timedelta(days=WINDOW)
    order = sys.argv[2:] or list(OCC)
    for c in order:
        todo = list(zip(*[adoption(c)[k] for k in ("repo", "adopted")]))
        done = {f for f in os.listdir(f"{OUT}/agents") if f.startswith(f"{c}_{WINDOW}_")}
        for k in range(0, len(todo), 500):
            name = f"{c}_{WINDOW}_{k // 500:03d}.parquet"
            if name in done:
                continue
            rows = []
            for j in range(k, min(k + 500, len(todo)), 5):
                group, parts = todo[j:j + 5], {}
                for i, (r, a) in enumerate(group):
                    for side, lo, hi in (("b", a - w, a), ("a", a, a + w)):
                        q = f"repo:{r} is:pr is:merged created:{iso(lo)}..{iso(hi)}"
                        parts[f"{side}{i}"] = (f"search(query: {json.dumps(q)}, type: ISSUE, first: 50) "
                                               "{ issueCount nodes { ... on PullRequest { headRefName bodyText author { __typename login } } } }")
                res = ask(parts, tok)
                for i, (r, a) in enumerate(group):
                    row = {"repo": r}
                    for side, key in (("before", "b"), ("after", "a")):
                        nodes = [n for n in (res.get(f"{key}{i}") or {}).get("nodes") or [] if n]
                        by = {"login": 0, "branch": 0, "body": 0, "any": 0, "other_bot": 0}
                        for n in nodes:
                            au = n.get("author") or {}
                            bot = au.get("__typename") == "Bot"
                            hit = {"login": bool(bot and re.search(AGENT_LOGIN, au.get("login") or "")),
                                   "branch": bool(re.search(AGENT_BRANCH, n.get("headRefName") or "")),
                                   "body": bool(re.search(AGENT_BODY, n.get("bodyText") or ""))}
                            for kk, v in hit.items():
                                by[kk] += v
                            by["any"] += any(hit.values())
                            by["other_bot"] += bool(bot and not any(hit.values()))
                        row[f"read_{side}"] = len(nodes)
                        for kk, v in by.items():
                            row[f"agent_{kk}_{side}"] = v
                    rows.append(row)
                time.sleep(0.3)
            pd.DataFrame(rows).to_parquet(f"{OUT}/agents/{name}")
            print(name, len(rows), "PRs read", sum(x["read_before"] + x["read_after"] for x in rows),
                  "agent", sum(x["agent_any_before"] + x["agent_any_after"] for x in rows), flush=True)


def analyse() -> None:
    import numpy as np
    import statsmodels.formula.api as smf
    con, res, w = duckdb.connect(), {}, pd.Timedelta(days=WINDOW)
    for c in OCC:
        e = adoption(c).merge(pd.read_parquet(sorted(__import__("glob").glob(f"{OUT}/windows/{c}_{WINDOW}_*.parquet"))).drop(columns="adopted"), on="repo")
        e = e[e.ok].copy()
        raw = con.sql(f"SELECT repo, json FROM '{OUT}/repos/{c}_*.parquet' WHERE found").df().set_index("repo").json
        rel_b, rel_a, cut = [], [], []
        for repo, a in zip(e.repo, e.adopted):
            nodes = (json.loads(raw[repo]).get("releases") or {}).get("nodes") or []
            ts = [pd.Timestamp(n["publishedAt"]) for n in nodes if n.get("publishedAt")]
            rel_b.append(sum(a - w <= t < a for t in ts)); rel_a.append(sum(a <= t < a + w for t in ts))
            cut.append(len(nodes) == 100 and min(ts) > a - w)  # the 100 releases read do not reach the window before
        e["rel_before"], e["rel_after"], e["rel_cut"] = rel_b, rel_a, cut
        top = e.language.value_counts().index[:10]
        e["lang"] = e.language.where(e.language.isin(top), "Other").fillna("None")
        # a check in the first version of a file committed up to one day after the adoption date
        rx = " OR ".join(f"regexp_matches(text, {lit(INDICATORS[k])})" for k in GROUPS["any_check"])
        con.register("ad", e[["repo", "adopted"]])
        SPEC = {"rel": ("release_deploy", "changelog"), "pr": ("pull_request", "branch_rule"), "test": ("test_command", "ci", "coverage_threshold")}
        spec_sql = ", ".join("bool_or(" + " OR ".join(f"regexp_matches(text, {lit(INDICATORS[k])})" for k in ks) + f") AS names_{nm}" for nm, ks in SPEC.items())
        any_rx = " OR ".join(f"regexp_matches(text, {lit(v)})" for v in INDICATORS.values())
        fv = con.sql(f"""SELECT repo, bool_or({rx}) AS check_first, bool_or({any_rx}) AS practice_first, sum(length(text)) AS chars_first, {spec_sql} FROM '{OUT}/versions/{c}_*.parquet' JOIN ad USING (repo)
                         WHERE text IS NOT NULL AND first_commit::TIMESTAMPTZ <= adopted + INTERVAL 1 DAY GROUP BY 1""").df()
        e = e.merge(fv, on="repo")
        pt = sorted(__import__("glob").glob(f"{OUT}/pretrend/{c}_{WINDOW}_*.parquet"))
        e = e.merge(pd.read_parquet(pt), on="repo", how="left")
        e["log_stars"], e["log_files"], e["check"] = np.log10(1 + e.stars), np.log10(e.n_files), e.practice_first.astype(int)
        # the exposure ("check" in the formulas) is a practice named in the first version; with_check and other split it
        e["later"] = 0
        e["with_check"], e["other"] = e.check_first.astype(int), (e.practice_first & ~e.check_first).astype(int)
        e["log_commits_before"] = np.log10(1 + e.commits_before)
        ctl = "log_stars + log_files + age_years + log_commits_before + C(lang, Treatment('Python'))"
        r = {"window": WINDOW, "repos": int(len(e)), "check": int(e.check.sum()), "with_check": int(e.with_check.sum()), "other": int(e.other.sum()),
             "none": int(((e.check == 0) & (e.later == 0)).sum()), "one_author_before_pct": float(100 * (e.authors_before <= 1).mean())}

        def did(d, y, kind, name, extra=""):
            """Change after adoption, files that name a check against the others, with the controls."""
            m = smf.ols(f"{y} ~ check + {ctl}{extra}", d).fit(cov_type="HC1")
            b, (lo, hi) = m.params["check"], m.conf_int().loc["check"]
            f = (lambda v: 10 ** v) if kind == "ratio" else (lambda v: 100 * v)
            r[name] = {"n": int(len(d)), "n_check": int(d.check.sum()), "kind": kind, "est": float(f(b)), "lo": float(f(lo)), "hi": float(f(hi)),
                       "p": float(m.pvalues["check"])}
            # the change of each group on the scale of the model, before any adjustment
            for g, lab in ((1, "check"), (0, "none")):
                r[name][f"{lab}_change"] = float(f(d[(d.check == g) & (d.later == 0)][y].mean()))
            return r[name]

        def sides(d, col, name, how):
            for g, lab in ((1, "check"), (0, "none")):
                x = d[(d.check == g) & (d.later == 0)]
                r[name][f"{lab}_before"], r[name][f"{lab}_after"] = float(how(x[f"{col}_before"])), float(how(x[f"{col}_after"]))

        for label, d in (("", e), ("_team", e[e.authors_before >= 2])):
            d = d.copy()
            # throughput: merged pull requests opened in each window
            d["y"] = np.log10(1 + d.prs_after) - np.log10(1 + d.prs_before)
            did(d, "y", "ratio", "prs" + label); sides(d, "prs", "prs" + label, lambda v: v.mean())
            # deployment frequency: a release in each window
            x = d[~d.rel_cut].copy()
            x["y"] = (x.rel_after > 0).astype(int) - (x.rel_before > 0).astype(int)
            did(x, "y", "points", "release" + label); sides(x, "rel", "release" + label, lambda v: 100 * (v > 0).mean())
            # lead time: median hours to merge, at least 5 pull requests read on each side
            x = d[(d.pr_read_before >= 5) & (d.pr_read_after >= 5)].copy()
            x["y"] = np.log10(x.pr_hours_after + 1 / 60) - np.log10(x.pr_hours_before + 1 / 60)
            did(x, "y", "ratio", "lead_time" + label); sides(x, "pr_hours", "lead_time" + label, lambda v: 60 * v.median())
            # change failure: share of checked commits that failed, at least 5 on each side
            x = d[(d.checked_before >= 5) & (d.checked_after >= 5)].copy()
            x["share_before"], x["share_after"] = x.failed_before / x.checked_before, x.failed_after / x.checked_after
            x["y"] = x.share_after - x.share_before
            did(x, "y", "points", "failure" + label); sides(x, "share", "failure" + label, lambda v: 100 * v.mean())
        # two more controls: the length of the first versions and checks already run on commits before adoption
        z = e.copy(); z["log_chars"], z["ci_before"] = np.log10(1 + z.chars_first), (z.checked_before > 0).astype(int)
        r["ci_before_pct"] = {"check": float(100 * z[z.check == 1].ci_before.mean()), "none": float(100 * z[z.check == 0].ci_before.mean())}
        z["y"] = np.log10(1 + z.prs_after) - np.log10(1 + z.prs_before)
        did(z, "y", "ratio", "prs_rich", " + log_chars + ci_before")
        x = z[~z.rel_cut].copy(); x["y"] = (x.rel_after > 0).astype(int) - (x.rel_before > 0).astype(int)
        did(x, "y", "points", "release_rich", " + log_chars + ci_before")
        # is the difference specific? the practice that matches the outcome against any other practice
        def specific(d, y, kind, nm, name):
            d = d.copy(); d["own"] = d[f"names_{nm}"].astype(int); d["rest"] = ((d.check == 1) & (d.own == 0)).astype(int)
            m = smf.ols(f"{y} ~ own + rest + {ctl}", d).fit(cov_type="HC1")
            f = (lambda v: 10 ** v) if kind == "ratio" else (lambda v: 100 * v)
            r[name] = {"kind": kind, "p_diff": float(m.t_test("own - rest = 0").pvalue)}
            for v in ("own", "rest"):
                lo, hi = m.conf_int().loc[v]
                r[name][v] = {"n": int(d[v].sum()), "est": float(f(m.params[v])), "lo": float(f(lo)), "hi": float(f(hi))}
        z = e.copy(); z["y"] = np.log10(1 + z.prs_after) - np.log10(1 + z.prs_before)
        specific(z, "y", "ratio", "pr", "spec_prs")
        x = z[~z.rel_cut].copy(); x["y"] = (x.rel_after > 0).astype(int) - (x.rel_before > 0).astype(int)
        specific(x, "y", "points", "rel", "spec_release")
        x = z[(z.checked_before >= 5) & (z.checked_after >= 5)].copy()
        x["y"] = x.failed_after / x.checked_after - x.failed_before / x.checked_before
        specific(x, "y", "points", "test", "spec_failure")
        if "prs_earlier" in z:
            q3 = z[z.prs_earlier.notna()].copy()
            q3["y"] = (np.log10(1 + q3.prs_after) - np.log10(1 + q3.prs_before)) - (np.log10(1 + q3.prs_before) - np.log10(1 + q3.prs_earlier))
            specific(q3, "y", "ratio", "pr", "spec_prs_accel")
            q3["y"] = np.log10(1 + q3.prs_before) - np.log10(1 + q3.prs_earlier)
            specific(q3, "y", "ratio", "pr", "spec_prs_pre")
        # adoption itself: each repository after adoption against the repositories that adopt one window later,
        # read over the same calendar months (their change between the two windows before adoption)
        if "prs_earlier" in e:
            L = lambda v: np.log10(1 + v)
            q4 = e[e.prs_earlier.notna()]
            st = pd.concat([
                pd.DataFrame({"repo": e.repo, "y": L(e.prs_after) - L(e.prs_before), "base": L(e.prs_before), "cb": L(e.commits_before),
                              "date": e.adopted, "treated": 1, "check": e.check, "log_stars": e.log_stars, "age": e.age_years, "lang": e.lang}),
                pd.DataFrame({"repo": q4.repo, "y": L(q4.prs_before) - L(q4.prs_earlier), "base": L(q4.prs_earlier), "cb": L(q4.commits_earlier.fillna(0)),
                              "date": q4.adopted - pd.Timedelta(days=WINDOW), "treated": 0, "check": q4.check, "log_stars": q4.log_stars,
                              "age": q4.age_years - WINDOW / 365, "lang": q4.lang})])
            st["month"] = st.date.dt.tz_localize(None).dt.to_period("M").astype(str)
            arms = st.groupby("month").treated.agg(["sum", "count"])
            st = st[st.month.isin(arms[(arms["sum"] >= 20) & (arms["count"] - arms["sum"] >= 20)].index)]
            m = smf.ols("y ~ treated * check + C(month) + base + cb + log_stars + age + C(lang, Treatment('Python'))", st).fit(
                cov_type="cluster", cov_kwds={"groups": st.repo.astype("category").cat.codes})
            m0 = smf.ols("y ~ treated + C(month) + base + cb + log_stars + age + C(lang, Treatment('Python'))", st).fit(
                cov_type="cluster", cov_kwds={"groups": st.repo.astype("category").cat.codes})
            ent = lambda mm, v: {"est": float(10 ** mm.params[v]), "lo": float(10 ** mm.conf_int().loc[v][0]), "hi": float(10 ** mm.conf_int().loc[v][1]), "p": float(mm.pvalues[v])}
            r["stack_prs"] = {"rows": int(len(st)), "adopting": int(st.treated.sum()), "later": int((st.treated == 0).sum()),
                              "first_month": st.month.min(), "last_month": st.month.max(),
                              "all": ent(m0, "treated"), "none": ent(m, "treated"), "extra_practice": ent(m, "treated:check")}
        # the practice split in two: files with a check, and files with another practice and no check
        def split(d, y, kind, name):
            m = smf.ols(f"{y} ~ with_check + other + {ctl}", d).fit(cov_type="HC1")
            f = (lambda v: 10 ** v) if kind == "ratio" else (lambda v: 100 * v)
            for v in ("with_check", "other"):
                lo, hi = m.conf_int().loc[v]
                r[f"{name}_{v}"] = {"n": int(d[v].sum()), "kind": kind, "est": float(f(m.params[v])), "lo": float(f(lo)), "hi": float(f(hi))}
            r[f"{name}_split_p"] = float(m.t_test("with_check - other = 0").pvalue)  # do the two kinds of practice differ?
        z = e.copy(); z["y"] = np.log10(1 + z.prs_after) - np.log10(1 + z.prs_before)
        split(z, "y", "ratio", "prs")
        x = z[~z.rel_cut].copy(); x["y"] = (x.rel_after > 0).astype(int) - (x.rel_before > 0).astype(int)
        split(x, "y", "points", "release")
        # pull requests with the mark of a coding agent: their share in each window, the models with the
        # change of that share as a control, and the pull requests without the mark as the outcome
        ag = sorted(__import__("glob").glob(f"{OUT}/agents/{c}_{WINDOW}_*.parquet"))
        if ag:
            z = e.merge(pd.read_parquet(ag), on="repo")
            for side in ("before", "after"):
                z[f"share_{side}"] = (z[f"agent_any_{side}"] / z[f"read_{side}"].where(z[f"read_{side}"] > 0)).fillna(0)
                z[f"human_{side}"] = z[f"prs_{side}"] * (1 - z[f"share_{side}"])
            z["d_share"] = z.share_after - z.share_before
            r["agent_share"] = {f"{lab}_{side}": float(100 * z[(z.check == g) & (z[f"read_{side}"] > 0)][f"share_{side}"].mean())
                                for g, lab in ((1, "check"), (0, "none")) for side in ("before", "after")}
            r["agent_share"]["prs_read"] = int(z.read_before.sum() + z.read_after.sum())
            r["agent_share"]["prs_agent"] = int(z.agent_any_before.sum() + z.agent_any_after.sum())
            z["y"] = np.log10(1 + z.human_after) - np.log10(1 + z.human_before)
            did(z, "y", "ratio", "prs_human")
            keep, ctl = ctl, ctl + " + d_share + share_before"
            z["y"] = np.log10(1 + z.prs_after) - np.log10(1 + z.prs_before)
            did(z, "y", "ratio", "prs_agentctl")
            x = z[~z.rel_cut].copy(); x["y"] = (x.rel_after > 0).astype(int) - (x.rel_before > 0).astype(int)
            did(x, "y", "points", "release_agentctl")
            ctl = keep
            # repositories with no marked pull request in either window
            x = z[(z.agent_any_before == 0) & (z.agent_any_after == 0)].copy()
            x["y"] = np.log10(1 + x.prs_after) - np.log10(1 + x.prs_before)
            did(x, "y", "ratio", "prs_noagent")
            x = x[~x.rel_cut].copy(); x["y"] = (x.rel_after > 0).astype(int) - (x.rel_before > 0).astype(int)
            did(x, "y", "points", "release_noagent")
        keep, ctl = ctl, ctl + " + log_prs_before"
        z = e.copy(); z["log_prs_before"] = np.log10(1 + z.prs_before)
        z["y"] = np.log10(1 + z.prs_after) - np.log10(1 + z.prs_before)
        did(z, "y", "ratio", "prs_matched")
        x = z[~z.rel_cut].copy(); x["y"] = (x.rel_after > 0).astype(int) - (x.rel_before > 0).astype(int)
        did(x, "y", "points", "release_matched")
        ctl = keep
        # one window earlier: were the two groups already moving apart before adoption?
        q = e[e.prs_earlier.notna()].copy()
        cut2 = []
        for repo, a in zip(q.repo, q.adopted):
            nodes = (json.loads(raw[repo]).get("releases") or {}).get("nodes") or []
            ts = [pd.Timestamp(n["publishedAt"]) for n in nodes if n.get("publishedAt")]
            cut2.append((sum(a - 2 * w <= t < a - w for t in ts), len(nodes) == 100 and min(ts) > a - 2 * w))
        q["rel_earlier"], q["rel_cut2"] = [x[0] for x in cut2], [x[1] for x in cut2]
        q["y"] = np.log10(1 + q.prs_before) - np.log10(1 + q.prs_earlier)
        q["log_commits_before"] = np.log10(1 + q.commits_earlier.fillna(0))
        did(q, "y", "ratio", "pre_prs")
        x = q[~q.rel_cut2].copy()
        x["y"] = (x.rel_before > 0).astype(int) - (x.rel_earlier > 0).astype(int)
        did(x, "y", "points", "pre_release")
        # the same repositories after adoption, so that the two can be compared
        q["log_commits_before"] = np.log10(1 + q.commits_before)
        q["y"] = np.log10(1 + q.prs_after) - np.log10(1 + q.prs_before)
        did(q, "y", "ratio", "prs_old")
        x = q[~q.rel_cut].copy()
        x["y"] = (x.rel_after > 0).astype(int) - (x.rel_before > 0).astype(int)
        did(x, "y", "points", "release_old")
        # change after adoption minus change before it, in the same repositories
        q["y"] = (np.log10(1 + q.prs_after) - np.log10(1 + q.prs_before)) - (np.log10(1 + q.prs_before) - np.log10(1 + q.prs_earlier))
        did(q, "y", "ratio", "prs_accel")
        x = q[~q.rel_cut & ~q.rel_cut2].copy()
        x["y"] = ((x.rel_after > 0).astype(int) - (x.rel_before > 0).astype(int)) - ((x.rel_before > 0).astype(int) - (x.rel_earlier > 0).astype(int))
        did(x, "y", "points", "release_accel")
        # before adoption: did the repositories that would name a check already differ?
        pre = e[~e.rel_cut].assign(y=lambda v: (v.rel_before > 0).astype(int))
        m = smf.logit(f"y ~ check + {ctl}", pre).fit(disp=0)
        lo, hi = m.conf_int().loc["check"]
        r["release_before"] = {"n": int(len(pre)), "or": float(np.exp(m.params["check"])), "lo": float(np.exp(lo)), "hi": float(np.exp(hi))}
        res[c] = r
        e.drop(columns=["lang"]).to_parquet(f"{OUT}/event_{c}_{WINDOW}.parquet")
    json.dump(res, open(f"{OUT}/summary_event_{WINDOW}.json", "w"), indent=1)
    for c in res:
        print(c, {k: v for k, v in res[c].items() if not isinstance(v, dict)})
        for k, v in res[c].items():
            if isinstance(v, dict):
                print("  ", k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})


if __name__ == "__main__":
    {"dates": dates, "windows": windows, "versions": versions, "pretrend": pretrend, "agents": agents, "analyse": analyse}[sys.argv[1]]()
