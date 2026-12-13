#!/usr/bin/env python3
"""
RQ3: where the skills with a reference come from and what surrounds the reference.

  families   skills with a reference grouped into families of near-copies
             (Jaccard >= 0.4 on 5-word shingles, connected components), and the
             number of owners that hold each family
  copied / own   a family held by COPIED or more owners, or by one owner
  readme     the README of the repository (reference_readmes.py) refers to a
             framework or metric; the repository describes itself as a tool that
             measures delivery (description, topics and first lines of the README)
  codes      what the skill text has within WINDOW characters of a reference:
             a data source, a script to run, a formula, performance tiers

Outputs: data/productivity/reference_origin.json
         data/productivity/reference_skills.csv   one row per skill with a reference
           (content hash, family, owners of the family, origin, purpose, kind and
           the first line with the reference, empty when the reference is past
           the stored 30,000 characters). The purpose is the majority of
           three model labels (purpose_agreement.py), not a human label.
Usage: python scripts/reference_origin.py   (from the repository root)
"""
from __future__ import annotations

import collections
import json
import re

import duckdb
import pandas as pd

import corpus_pass
import productivity
import purpose_agreement
import skill_types

OUT = "data/productivity/reference_origin.json"
TABLE = "data/productivity/reference_skills.csv"
COPIED, WINDOW = 20, 600
REF = (r"(?i)\bDORA\b|deployment frequency|deploy frequency|change failure rate|lead time|cycle time|"
       r"mean time to (?:recover|restore|recovery)|\bMTTR\b|developer experience|\bSPACE\b")
README_REF = r"\bDORA\b|(?i:deployment frequency|change failure rate|lead time for changes|mean time to (?:recover|restore)|\bMTTR\b)"
MEASURES = (r"\bDORA\b|(?i:dora-metrics|devlake|four keys|delivery (?:metrics|performance|insights)|"
            r"engineering (?:metrics|intelligence|analytics)|developer productivity|sdlc metrics|deployment frequency)")
CODES = {
    "source": (r"(?i)\bgh (?:api|pr|run|release|workflow|issue|repo)\b|git log|git (?:rev-list|tag|shortlog)|github (?:api|actions api|deployments? api)|"
               r"/repos/|\bjira\b|pagerduty|datadog|prometheus|promql|grafana|devlake|sentry|\blinear\b|opsgenie|new relic|mcp__|argo ?cd|swarmia|linearb"),
    "script": r"(?i)(?:scripts?/[\w./-]+\.(?:py|sh|js|ts|mjs)|python3? [\w./-]+\.py|bash [\w./-]+\.sh)",
    "formula": r"(?i)(?:=|:)\s*\(?\s*(?:failed|number of|count|total|sum|deploy)[^\n]{0,40}/[^\n]{0,40}(?:total|deploy|number|count)|failed deploy\w* ?/ ?total|÷",
    "tiers": r"(?i)\belite\b",
    "report": r"(?i)\b(?:report|dashboard|scorecard|narrative|digest)\b",
}


EXTRA = {
    "command": r"(?i)\bgh (?:api|run|pr|release|workflow)\b|git (?:log|tag|rev-list)|\bcurl\b|\bSELECT\b|promql|rate\(|jq ",
    "manager": r"(?i)\b(?:executive|board|leadership|stakeholder|CTO|VP|engineering manager)s?\b",
    "rework": r"(?i)rework rate",
}
GUARD = {
    "misuse": (r"(?i)goodhart|vanity metric|gam(?:e|ing) (?:the )?(?:metric|number|system)|individual (?:performance|productivity)|weaponi[sz]|stack[- ]rank|"
               r"not (?:be used )?(?:to|for) (?:evaluat|rank|compar|judg)\w* (?:individual|engineer|developer|people)"),
    "invent": r"(?i)(?:never|do not|don't|must not|no) (?:hallucinat|fabricat|invent|guess|make up)\w*|insufficient data|rather than guess",
}
LINE = r"(?i)\bDORA\b|deployment frequency|change failure rate|lead time for changes|mean time to|MTTR|recovery time"
# the other metrics of Table III and the framework patterns, for the skills whose reference is none of the above
OTHER = "|".join([corpus_pass.MENTIONS[k] for k in ("dora", "space", "devex")] + list(productivity.STRICT.values()) + [
    r"(?i:code coverage|test coverage|service[- ]level objective|\bSLOs?\b|velocity|developer satisfaction|cognitive[- ]load|"
    r"flow state|focus time|(?:review|merge|lead|cycle)[- ]time|time[- ]to[- ](?:restore|recover|merge|review)|\bMTT[A-Z]\b|"
    r"failure[- ]rate|deploy\w*[- ]freq\w*|\bDORA\b)"])
PROJECT = ["CLAUDE.md", "AGENTS.md", "GEMINI.md", "copilot-instructions.md", ".cursorrules", ".windsurfrules"]


def reference_lines(text: str) -> tuple:
    return tuple(sorted({re.sub(r"\s+", " ", l.strip().lower()) for l in text.split("\n") if re.search(LINE, l)}))


def guarded(text: str, pattern: str) -> bool:
    return any(re.search(pattern, text[max(0, m.start() - 500):m.end() + 500]) for m in re.finditer(REF, text))


def shingles(text: str) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(tuple(w[i:i + 5])) for i in range(max(1, len(w) - 4))}


def similarities(texts: list[str]) -> dict:
    """Jaccard similarity of every pair of texts that share a five-word sequence."""
    sets = [shingles(x) for x in texts]
    index = collections.defaultdict(list)
    for i, s in enumerate(sets):
        for h in s:
            index[h].append(i)
    shared = collections.Counter()
    for members in index.values():
        if 1 < len(members) <= 400:
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    shared[(members[a], members[b])] += 1
    return {k: c / (len(sets[k[0]]) + len(sets[k[1]]) - c) for k, c in shared.items()}


def families(sims: dict, size: int, threshold: float = 0.4) -> list[int]:
    parent = list(range(size))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (a, b), j in sims.items():
        if j >= threshold:
            parent[find(a)] = find(b)
    return [find(i) for i in range(size)]


def first_reference_line(text: str) -> str:
    """The first line with a reference, with e-mail addresses masked."""
    lines = [l.strip() for l in text.split("\n")]
    hit = next((l for p in (LINE, REF, OTHER) for l in lines if re.search(p, l)), "")
    return re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "<email>", re.sub(r"\s+", " ", hit))[:300]


def near(text: str, pattern: str) -> bool:
    return any(re.search(pattern, text[max(0, m.start() - WINDOW):m.end() + WINDOW]) for m in re.finditer(REF, text))


def pct(s: pd.Series) -> float:
    return float(100 * s.mean())


def main() -> None:
    con = duckdb.connect()
    t = con.sql("SELECT sha, text FROM 'data/productivity/matched_texts/skills.parquet' ORDER BY sha").df()
    lab = purpose_agreement.load()
    t["label"] = t.sha.map(lab[lab.corpus == "skills"].drop_duplicates("sha").set_index("sha").label)
    t["act"], t["men"] = t.label.isin(["t", "m"]), t.label.isin(["p", "k"])
    sims = similarities(t.text.tolist())
    t["fam"] = families(sims, len(t))
    t["name"] = t.text.str.extract(r"(?m)^name:\s*[\"']?([^\n\"']+)")[0].str.strip()
    for k, p in CODES.items():
        t[k] = t.text.map(lambda x: near(x, p))
    con.register("t", t[["sha", "fam", "name", "act"]])
    con.sql("""CREATE TABLE o AS SELECT DISTINCT t.sha, fam, name, act, lower(repo) AS repo, split_part(lower(repo), '/', 1) AS owner
               FROM t JOIN 'data/reuse/skills_occurrences.parquet' USING (sha)""")
    fam = con.sql("SELECT fam, count(DISTINCT owner) AS owners, count(DISTINCT repo) AS repos, mode(name) AS name FROM o GROUP BY 1").df()
    t["owners"] = t.fam.map(fam.set_index("fam").owners)
    copied, own = t[t.owners >= COPIED], t[t.owners == 1]
    big = fam[fam.owners >= COPIED].sort_values("owners", ascending=False)
    repos = con.sql("SELECT repo, count(DISTINCT sha) AS n FROM o GROUP BY 1").df()
    in_copied = set(con.sql(f"SELECT DISTINCT repo FROM o WHERE fam IN ({','.join(map(str, big.fam))})").df().repo)
    in_own = set(con.sql(f"SELECT DISTINCT repo FROM o WHERE fam IN ({','.join(map(str, fam[fam.owners == 1].fam))})").df().repo)

    rd = pd.read_parquet("data/productivity/readmes/skills.parquet")
    rd["repo"] = rd.repo.str.lower()
    size = con.sql("SELECT lower(repo) AS repo, count(DISTINCT sha) AS skills FROM 'data/reuse/skills_occurrences.parquet' GROUP BY 1").df()
    rd = rd.merge(size, on="repo")
    has = rd[rd.readme.notna()].copy()
    has["refers"] = has.readme.str.contains(README_REF)
    head = (rd.description.fillna("") + " " + rd.topics.fillna("") + " " + rd.readme.fillna("").str[:200])
    rd["measures"] = head.str.contains(MEASURES) & (rd.skills < 20)
    act_repo = con.sql("SELECT repo, max(act::int) AS act FROM o GROUP BY 1").df().set_index("repo").act
    rd["act"] = rd.repo.map(act_repo)

    rc = pd.read_parquet("data/productivity/readmes/context.parquet")
    hc = rc[rc.readme.notna()]
    headc = rc.description.fillna("") + " " + rc.topics.fillna("") + " " + rc.readme.fillna("").str[:200]

    acts = t[t.act]
    res = {
        "skills": int(len(t)), "families": int(len(fam)), "families_one_owner": int((fam.owners == 1).sum()),
        "repos": int(len(repos)),
        "copied": {"min_owners": COPIED, "families": int(len(big)), "skills": int(len(copied)), "repos": int(len(in_copied)),
                   "repos_pct": 100 * len(in_copied) / len(repos), "act_pct": pct(copied.act), "men_pct": pct(copied.men),
                   "top": [{"name": r["name"], "owners": int(r.owners)} for _, r in big.iterrows()]},
        "own": {"skills": int(len(own)), "repos": int(len(in_own)), "act_pct": pct(own.act), "men_pct": pct(own.men)},
        "readme": {"repos_found": int(rd.found.sum()), "with_readme": int(len(has)),
                   "refers_copied_only": pct(has[has.repo.isin(in_copied - in_own)].refers),
                   "refers_own": pct(has[has.repo.isin(in_own)].refers),
                   "n_copied_only": int(has.repo.isin(in_copied - in_own).sum()), "n_own": int(has.repo.isin(in_own).sum()),
                   "measures": int(rd.measures.sum()), "measures_act_pct": pct(rd[rd.measures].act),
                   "measures_examples": rd[rd.measures].sort_values("stars_now", ascending=False).repo.head(12).tolist()},
        "codes_action": {k: pct(acts[k]) for k in CODES}, "codes_mention": {k: pct(t[t.men][k]) for k in CODES},
        "codes_action_n": int(len(acts)),
        "context": {"repos": int(len(rc)), "with_readme": int(len(hc)), "readme_refers": pct(hc.readme.str.contains(README_REF)),
                    "measures": int(headc.str.contains(MEASURES).sum()), "measures_pct": pct(headc.str.contains(MEASURES))},
    }

    # how stable the split is under other similarity thresholds
    stable = []
    for thr in (0.2, 0.3, 0.5, 0.6, 0.8):
        f = pd.Series(families(sims, len(t), thr), index=t.sha)
        oo = con.sql("SELECT DISTINCT sha, repo, owner FROM o").df()
        oo["f"] = oo.sha.map(f)
        ow = oo.groupby("f").owner.nunique()
        tf = t.sha.map(f).map(ow)
        stable.append({"threshold": thr, "repos_pct": 100 * oo[oo.f.isin(ow[ow >= COPIED].index)].repo.nunique() / len(repos),
                       "copied_act": pct(t[tf >= COPIED].act), "own_act": pct(t[tf == 1].act)})
    res["stability"] = stable

    # front matter, vocabulary and edits of the copies
    front = t.text.str.extract(r"(?s)\A---\n(.*?)\n---")[0].fillna("")
    t["body"] = [x[len(f) + 8:] if f else x for x, f in zip(t.text, front)]
    t["in_description"] = front.str.contains(README_REF)
    t["command"] = t.text.map(lambda x: near(x, EXTRA["command"]))
    t["manager"] = t.body.str.contains(EXTRA["manager"])
    t["rework"] = t.body.str.contains(EXTRA["rework"])
    t["other_script"] = t.body.map(lambda x: sum(ord(c) > 0x2FF and not 0x2000 <= ord(c) <= 0x2BFF and ord(c) < 0x1F000 for c in x) / max(1, len(x)) > 0.1)
    cols = ["in_description", "command", "manager", "rework", "other_script", "tiers", "source", "script"]
    groups = {"copied": t[t.owners >= COPIED], "own": t[t.owners == 1], "action": t[t.act], "mention": t[t.men]}
    res["compare"] = {g: {c: pct(d[c]) for c in cols} | {"n": int(len(d))} for g, d in groups.items()}
    same = changed = 0
    for f in big.fam:
        g = t[t.fam == f]
        lines = g.body.map(reference_lines)
        numbers = lines.map(lambda l: tuple(re.findall(r"[<>≤≥]\s?\d+%?|\d+%", " ".join(l))))
        same += int((lines == lines.mode()[0]).sum())
        changed += int((numbers != numbers.mode()[0]).sum())
    res["copies_edit"] = {"versions": int(len(copied)), "same_reference_lines": same, "same_pct": 100 * same / len(copied), "numbers_changed": changed}
    # the same checks with one vote per family, so that copies do not drive the comparison
    fam_mean = t.groupby("fam")[["act", "men", "in_description", "manager"]].mean()
    res["by_family"] = {g: {c: pct(fam_mean[fam_mean[k] > 0.5][c]) for c in ("in_description", "manager")} | {"n": int((fam_mean[k] > 0.5).sum())}
                        for g, k in (("action", "act"), ("mention", "men"))}
    # versions of the copied families that exist under one owner only, and whether they keep the lines with the reference
    one = con.sql("SELECT sha FROM o GROUP BY 1 HAVING count(DISTINCT owner) = 1").df().sha
    local = copied[copied.sha.isin(one)]
    modal = {f: t[t.fam == f].body.map(reference_lines).mode()[0] for f in big.fam}
    kept = sum(reference_lines(b) == modal[f] for b, f in zip(t.body[local.index], local.fam))
    res["copies_edit"] |= {"one_owner_versions": int(len(local)), "one_owner_same": int(kept), "one_owner_same_pct": 100 * kept / len(local)}
    # performance tiers: which report year, and which threshold for an elite change failure rate
    tier = t[t.text.str.contains(r"(?i)\belite\b")]
    year = tier.text.str.contains(r"(?i)(?:DORA|State of DevOps|Accelerate)[^\n]{0,40}20\d\d|20\d\d[^\n]{0,40}(?:DORA|State of DevOps)")
    cfr = tier.text.str.extract(r"(?i)(change fail(?:ure)? rate[^\n]{0,160})")[0].fillna("")
    res["tiers"] = {"skills": int(len(tier)), "state_year": int(year.sum()), "state_year_pct": pct(year),
                    "cfr_15": int(cfr.str.contains(r"(?<!\d)15\s?%").sum()),
                    "cfr_5": int((cfr.str.contains(r"(?<!\d)5\s?%") & ~cfr.str.contains(r"(?<!\d)15\s?%")).sum())}
    # kinds of skill, one per family: keywords in the name, else in the first heading (the description gave too many false matches)
    title = t.text.str.extract(r"(?m)^#\s+(.+)$")[0].fillna("")

    def kind(name: str, heading: str) -> str:
        k = skill_types.kind_of(name)
        if k not in ("Other names", "No name field"):
            return k
        for label, pattern in skill_types.KINDS:
            if re.search(pattern, heading.lower().replace(" ", "-")):
                return label
        return "Other"

    t["kind_file"] = [kind(skill_types.name_of(x), h) for x, h in zip(t.text, title)]
    by_family = t[t.kind_file != "Other"].groupby("fam").kind_file.agg(lambda v: v.mode()[0])
    t["kind"] = t.fam.map(by_family).fillna("Other")
    kind_repos = con.sql("SELECT DISTINCT sha, repo FROM o").df().merge(t[["sha", "kind"]], on="sha").groupby("kind").repo.nunique()
    res["kinds"] = []
    for k, g in sorted(t.groupby("kind"), key=lambda kv: -len(kv[1])):
        top = g.groupby("fam").owners.first().idxmax()
        res["kinds"].append({"kind": k, "skills": int(len(g)), "families": int(g.fam.nunique()), "repos": int(kind_repos[k]),
                             "act_pct": pct(g.act), "act_copied_pct": pct(g[g.owners >= COPIED].act) if (g.owners >= COPIED).any() else None,
                             "act_own_pct": pct(g[g.owners == 1].act), "top_family": str(g[g.fam == top].name.mode()[0]),
                             "top_owners": int(g.owners.max()), "top_sha": g[g.fam == top].sha.iloc[0]})
    res["kinds_named_by_name_only"] = int((~t.text.map(lambda x: skill_types.kind_of(skill_types.name_of(x))).isin(["Other names", "No name field"])).sum())
    res["guard_skills"] = {k: pct(t.text.map(lambda x: guarded(x, p))) for k, p in GUARD.items()}

    # agent files: project files against files loaded on demand
    c = con.sql("SELECT sha, text FROM 'data/productivity/matched_texts/context.parquet' ORDER BY sha").df()
    c["label"] = c.sha.map(lab[lab.corpus == "context"].drop_duplicates("sha").set_index("sha").label)
    oc = con.sql("SELECT DISTINCT sha, lower(repo) AS repo, target FROM 'data/context_occurrences.parquet' WHERE sha IN (SELECT sha FROM c)").df().merge(c, on="sha")
    oc["project"] = oc.target.isin(PROJECT)
    rc["repo"] = rc.repo.str.lower()
    rc["measures"] = headc.str.contains(MEASURES)
    rc["refers"] = rc.readme.fillna("").str.contains(README_REF)
    hr = rc[rc.readme.notna()].merge(oc.groupby("repo").project.max().reset_index(), on="repo")
    measuring = hr[hr.repo.isin(oc[oc.project & (oc.label == "m")].repo)]
    index = collections.defaultdict(list)
    skill_sets = [shingles(x) for x in t.text]
    for i, sset in enumerate(skill_sets):
        for h in sset:
            index[h].append(i)

    def copy_of_skill(text: str) -> bool:
        sset = shingles(text)
        hits = collections.Counter(i for h in sset for i in index.get(h, []))
        return any(n / (len(sset) + len(skill_sets[i]) - n) >= 0.4 for i, n in hits.items())

    first = oc.drop_duplicates("sha")
    on_demand = first[~first.project]
    res["agent_files"] = {
        "project_repos": int(hr.project.sum()), "project_readme_refers": pct(hr[hr.project].refers), "project_measures": pct(hr[hr.project].measures),
        "on_demand_repos": int((~hr.project).sum()), "on_demand_readme_refers": pct(hr[~hr.project].refers),
        "measuring_repos": int(len(measuring)), "measuring_measures": int(measuring.measures.sum()), "measuring_measures_pct": pct(measuring.measures),
        "on_demand_files": int(len(on_demand)), "on_demand_copy_of_skill": pct(on_demand.text.map(copy_of_skill)),
        "guard": {k: pct(c.text.map(lambda x: guarded(x, p))) for k, p in GUARD.items()},
    }
    with_files = set(con.sql("SELECT DISTINCT lower(repo) FROM 'data/context_occurrences.parquet'").df().iloc[:, 0])
    skill_repos = set(repos.repo)
    res["both"] = {"skill_repos_with_agent_files": len(skill_repos & with_files), "also_reference_in_agent_file": len(skill_repos & set(oc.repo))}
    json.dump(res, open(OUT, "w"), indent=1)
    purpose = {"t": "target", "m": "measuring", "p": "passing", "k": "role knowledge"}
    table = pd.DataFrame({
        "sha": t.sha, "family": t.fam, "owners": t.owners.astype(int),
        "origin": ["copied" if n >= COPIED else "one owner" if n == 1 else "2 to 19 owners" for n in t.owners],
        "purpose": ["action" if a else "mention" if m else "no majority" for a, m in zip(t.act, t.men)],
        "purpose_label": t.label.map(purpose).fillna("no majority"),
        "kind": t.kind, "reference_line": t.text.map(first_reference_line)})
    table.sort_values(["owners", "family", "sha"], ascending=[False, True, True]).to_csv(TABLE, index=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("copied", "readme")}, indent=1))


if __name__ == "__main__":
    main()
