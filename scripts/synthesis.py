#!/usr/bin/env python3
"""
Generates paper/numbers.tex: every number cited in the paper comes from here.

Inputs (run from the repository root):
  data/reuse/summary.csv, data/name_filter.csv, data/size_ranges.parquet,
  data/productivity/productivity.csv, data/topics/*.csv, data/context/markers
Output: <repo>/paper/numbers.tex

Convention: a \\Nxxx macro is a count with a thousands separator; \\Pctxxx is
an already rounded percentage; \\Snapxxx is a dataset revision.
Usage: python scripts/synthesis.py
"""
from __future__ import annotations

import json
import os

import duckdb
import pandas as pd

import lexicon

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(REPO, "paper", "numbers.tex")
# revisions of the datasets on Hugging Face (checked on 13 Nov 2026)
SNAP = {"SnapSkills": "ebab174", "SnapContext": "9266e1c"}
# a content "dominates" a truncated size if it accounts for more than this
DOMINANT_SHARE = 1 / 3

macros: dict[str, str] = {}


def n(v) -> str:
    return f"{int(round(float(v))):,}".replace(",", "{,}")


def pct(v, decimals: int = 1) -> str:
    return f"{float(v):.{decimals}f}"


def put(name: str, value: str) -> None:
    assert name.isalpha(), name
    macros[name] = value


def corpus_numbers() -> None:
    for k, v in SNAP.items():
        put(k, v)
    r = pd.read_csv("data/reuse/summary.csv").set_index("artifact")
    sk, ct = r.loc["SKILL.md"], r.loc["(context, all)"]
    put("NSkillOcc", n(sk.occurrences)); put("NSkillDistinct", n(sk.distinct)); put("NSkillRepos", n(sk.repos))
    put("NCtxOcc", n(ct.occurrences)); put("NCtxDistinct", n(ct.distinct)); put("NCtxRepos", n(ct.repos))
    put("PctRedSkills", pct(sk.pct_redundant)); put("PctRedCtx", pct(ct.pct_redundant))
    put("PctUniqueSkills", pct(sk.pct_unique)); put("PctUniqueCtx", pct(ct.pct_unique))
    for target, name in (("AGENTS.md", "Agents"), ("CLAUDE.md", "Claude")):
        put(f"PctRed{name}", pct(r.loc[target].pct_redundant))
        put(f"NOcc{name}", n(r.loc[target].occurrences))
    put("NTargets", str(len(r) - 2))

    f = pd.read_csv("data/name_filter.csv")
    put("NFilterRemoved", n(f.removed.sum()))
    put("NFilterAgents", n(f.set_index("target").loc["AGENTS.md"].removed))

    con = duckdb.connect()
    con.sql("SET memory_limit = '1500MB'")
    tr = con.sql("SELECT target, a, total, fetched FROM 'data/size_ranges.parquet' WHERE status = 'truncated'").df()
    put("NSizeTrunc", str(len(tr)))
    put("NTruncated", n((tr.total - tr.fetched).sum()))
    # dominant content at each truncated size (size in characters of the text)
    dom = con.sql("""
      WITH t AS (SELECT target, a FROM 'data/size_ranges.parquet' WHERE status = 'truncated'),
           tam AS (SELECT DISTINCT sha, n_chars FROM read_parquet('data/context/markers/*.parquet')),
           x AS (SELECT o.target, m.n_chars, o.sha, count(*) AS c
                 FROM read_parquet('data/collection/occurrences.parquet') o
                 JOIN tam m USING (sha) JOIN t ON t.target = o.target AND t.a = m.n_chars GROUP BY ALL)
      SELECT target, n_chars, max(c) * 1.0 / sum(c) AS f FROM x GROUP BY 1, 2""").df()
    put("NSizeTruncDom", str(int((dom.f > DOMINANT_SHARE).sum())))

    put("NItemsSkills", str(len(lexicon.items("skills"))))
    put("NItemsCtx", str(len(lexicon.items("context"))))


# Labels of the NMF topics (k = 8): the ONLY judgment call in Dataset characterization (topics). Based on
# reading the 10 highest-weight documents and 10 drawn at random per topic
# (examples.csv), 14 Nov 2026. Topics 0 and 5 were renamed on 15 Nov 2026 after
# the typical phrases (phrases.py, phrases_by_topic.csv), approved by the
# authors; "MCP" was dropped from topic 5 because "mcp server" does not recur
# among the 30 typical phrases in the held-out sample.
LABELS = {
    0: "Architecture narrative (where code lives, what it does)",
    1: "Coding standards and conventions",
    2: "Non-coding tasks (marketing, research, analysis)",
    3: "UI and design systems",
    4: "Git and contribution workflow",
    5: "Environment and services setup (env vars, API keys)",
    6: "Agent operating rules (scope, precedence)",
    7: "Phased workflows (plan, execute, review)",
}
TABLE_TARGETS = ["AGENTS.md", "CLAUDE.md", ".claude/agents", ".claude/commands", ".cursor/rules",
             "copilot-instructions.md", ".claude/rules", ".github/instructions", "GEMINI.md",
             "memory-bank", ".cursorrules", ".windsurfrules", ".clinerules", "CLAUDE.local.md"]
NAMES = {"dora": "Dora", "space": "Space", "devex": "Devex", "dx_core4": "DxCore", "dev_productivity": "DevProd"}


def tex(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def corpus_table() -> None:
    r = pd.read_csv("data/reuse/summary.csv").set_index("artifact")
    q = pd.read_csv("data/productivity/productivity_by_target.csv").set_index("target")
    ln = pd.read_csv("data/reuse/file_lengths.csv").set_index("artifact").median_chars
    rows = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
              r"File type & Files & Distinct & Copies & Median & Framework \\",
              r" & found & contents & (\%) & length & per 10,000 \\", r"\midrule",
              rf"\code{{SKILL.md}} & {n(r.loc['SKILL.md'].occurrences)} & {n(r.loc['SKILL.md'].distinct)} & "
              rf"{pct(r.loc['SKILL.md'].pct_redundant)} & {n(ln['SKILL.md'])} & \FwPermilSkills \\", r"\midrule"]
    for a in TABLE_TARGETS:
        x = r.loc[a]
        fw = 100 * q.loc[a, "any framework/any"] if a in q.index else 0.0
        name = a.replace("copilot-instructions.md", "copilot-instructions")
        rows.append(rf"\code{{{tex(name)}}} & {n(x.occurrences)} & {n(x.distinct)} & {pct(x.pct_redundant)} & "
                    rf"{n(ln[a])} & {pct(fw, 1)} \\")
    c = r.loc["(context, all)"]
    rows += [r"\midrule", rf"All agent files & {n(c.occurrences)} & {n(c.distinct)} & {pct(c.pct_redundant)} & "
                          rf"{n(ln['(context, all)'])} & \FwPermilCtx \\",
               r"\bottomrule",
               r"\multicolumn{6}{@{}p{0.97\columnwidth}@{}}{Copies: occurrences that repeat an earlier content. Median length: in characters. Framework: distinct contents that refer to a framework or metric. A content under two file types counts in both rows.}",
               r"\end{tabular}"]
    open(os.path.join(REPO, "paper", "tab_corpus.tex"), "w").write("\n".join(rows) + "\n")
    put("MedCharsSkills", n(ln["SKILL.md"])); put("MedCharsCtx", n(ln["(context, all)"]))


N_PHRASES = 3
GENERIC_WORDS = __import__("phrases").GENERIC_WORDS


def topics_table() -> None:
    t = pd.read_csv("data/topics/topics.csv")
    d = __import__("json").load(open("data/topics/diagnostics.json"))
    put("NTopicK", str(d["k"]))
    for art, suf in (("skill", "Sk"), ("context", "Ct")):
        base = d["raw_sample"][art] - d["short"][art] - d["non_english"][art]
        put(f"PctNearDup{suf}", pct(100 * d["near_duplicates"][art] / base))
    put("NTopicDocs", n(d["matrix"][0]))
    put("NTopicPerArt", n(d["balanced_per_artifact"]))
    put("NOwnerCap", n(sum(d["over_owner_cap"].values())))
    put("NOwnerCapSkills", n(d["over_owner_cap"]["skill"]))
    put("StabMin", f"{min(d['min_stability_cosine_by_topic'].values()):.3f}")
    v = __import__("json").load(open("data/topics/heldout/summary.json"))
    put("NValSk", n(v["heldout_final"]["skill"])); put("NValCt", n(v["heldout_final"]["context"]))
    put("ValMaxDif", f"{v['max_diff_pp']:.1f}")
    put("ValTopMin", str(min(v["shared_top30_by_topic"].values())))
    put("ValTopMax", str(max(v["shared_top30_by_topic"].values())))
    e = pd.read_csv("data/topics/k_selection.csv").set_index("k").loc[d["k"]]
    put("LargestGroup", pct(100 * e.largest_group))
    tp = pd.read_csv("data/topics/topics_by_target.csv").set_index("target")
    put("PctAgentsRules", pct(tp.loc["AGENTS.md", "6"])); put("PctClaudeRules", pct(tp.loc["CLAUDE.md", "6"]))
    put("PctClaudeSetup", pct(tp.loc["CLAUDE.md", "5"])); put("PctAgentsSetup", pct(tp.loc["AGENTS.md", "5"]))
    for i in LABELS:
        x = t.set_index("topic").loc[i]
        put(f"PctTopic{'ABCDEFGH'[i]}Sk", pct(x.pct_skills)); put(f"PctTopic{'ABCDEFGH'[i]}Ct", pct(x.pct_context))


def markers() -> None:
    con = duckdb.connect(); con.sql("SET memory_limit = '1500MB'")
    con.sql("CREATE TABLE oc AS SELECT DISTINCT target, sha FROM 'data/context_occurrences.parquet'")
    con.sql("CREATE TABLE mk AS SELECT DISTINCT * EXCLUDE (n_chars) FROM read_parquet('data/context/markers/*.parquet') WHERE sha IN (SELECT sha FROM oc)")
    cols = [c for c in con.sql("SELECT * FROM mk LIMIT 0").columns if c != "sha"]
    for c in cols:
        k = con.sql(f"SELECT count(*) FROM mk WHERE {c}").fetchall()[0][0]
        put("NMark" + "".join(w.capitalize() for w in c.split("_")), n(k))
    tot = con.sql("SELECT count(*) FROM oc WHERE target = 'CLAUDE.md'").fetchall()[0][0]
    init_n = con.sql("SELECT count(*) FROM oc JOIN mk USING (sha) WHERE target = 'CLAUDE.md' AND init_claude").fetchall()[0][0]
    put("PctInitClaude", pct(100 * init_n / tot))


def productivity() -> None:
    r = pd.read_csv("data/productivity/productivity.csv")
    for corpus, suf in (("skills", "Sk"), ("context", "Ct")):
        g = r[r.corpus == corpus].set_index("group")
        for p, name in NAMES.items():
            put(f"NMen{name}{suf}", n(g.loc[p].texts))
        put(f"PctMenDevProd{suf}", pct(g.loc["dev_productivity"].pct, 2))
        for fw in ("DORA", "SPACE", "DevEx"):
            put(f"N{fw.capitalize()}Any{suf}", n(g.loc[f"{fw}/any"].texts))
            put(f"N{fw.capitalize()}Metric{suf}", n(g.loc[f"{fw}/metric"].texts))
        a = g.loc["any framework/any"]
        put(f"NAny{suf}", n(a.texts)); put(f"NAnyRepos{suf}", n(a.repos))
        put(f"PctAny{suf}", pct(a.pct, 2))
        put(f"FwPermil{'Skills' if suf == 'Sk' else 'Ctx'}", pct(100 * a.pct, 1))  # per 10,000
        mv, mt = g.loc["metric with value"].texts, g.loc["any metric"].texts
        put(f"NMetricValue{suf}", n(mv)); put(f"NMetricAny{suf}", n(mt)); put(f"PctMetricValue{suf}", pct(100 * mv / mt, 0))
        # copies among the occurrences of the contents that mention measurement
        put(f"NOccAny{suf}", n(a.occurrences))
        put(f"PctRedAny{suf}", pct(100 * (a.occurrences - a.texts) / a.occurrences))
        # split of the texts that count: framework named only, metric only, both
        for grp, name in (("named only", "NamedOnly"), ("metric only", "MetricOnly"),
                          ("named and metric", "NamedMetric")):
            put(f"N{name}{suf}", n(g.loc[grp].texts))
            put(f"Pct{name}{suf}", pct(100 * g.loc[grp].texts / a.texts, 0))
        dims = g[(g.dimension.notna()) & (~g.dimension.isin(["(any)"])) & (g.measure != "mention")]
        put(f"NDimNotMeasured{suf}", str((dims.measure == "not measured").sum()))
    put("NDimTotal", str(len(lexicon.DIMENSIONS)))
    gs = r[r.corpus == "skills"].set_index("group")
    for d, name in (("DORA/change failure rate", "Cfr"), ("DORA/lead time for changes", "LeadTime"),
                    ("SPACE/communication and collaboration", "Comm"), ("DevEx/cognitive load", "Cog"),
                    ("DevEx/feedback loops", "Feedback")):
        put(f"NDim{name}Sk", n(gs.loc[d].texts))
    gc = r[r.corpus == "context"].set_index("group")
    for d, name in (("DORA/change failure rate", "Cfr"), ("DORA/lead time for changes", "LeadTime"),
                    ("SPACE/communication and collaboration", "Comm")):
        put(f"NDim{name}Ct", n(gc.loc[d].texts))
    q = pd.read_csv("data/productivity/productivity_by_target.csv").set_index("target")
    put("PermilClaudeAgentsDir", pct(100 * q.loc[".claude/agents", "any framework/any"], 1))  # per 10,000
    put("NAnyClaudeAgentsDir", n(round(q.loc[".claude/agents", "total"] * q.loc[".claude/agents", "any framework/any"] / 100)))
    put("PermilAgentsMd", pct(100 * q.loc["AGENTS.md", "any framework/any"], 1))
    g = pd.read_csv("data/productivity/productivity.csv")
    for c, suf in (("skills", "Sk"), ("context", "Ct")):
        put(f"DoraPerTenK{suf}", pct(100 * float(g[(g.corpus == c) & (g.group == "DORA/any")].pct.iloc[0]), 1))
    put("PermilClaudeMd", pct(100 * q.loc["CLAUDE.md", "any framework/any"], 1))


def stats_macros() -> None:
    """Macros from statistical_tests.py (Wilson CI, rate ratio, chi-square)."""
    e = __import__("json").load(open("data/statistics/summary.json"))
    f1 = lambda x: f"{x:.1f}"
    put("NItemsDropped", str(len(lexicon.REMOVED)))
    r = e["productivity"]["skills_vs_context"]
    put("RRSkCt", f1(r["ratio"])); put("RRSkCtLo", f1(r["ci95"][0])); put("RRSkCtHi", f1(r["ci95"][1]))
    r = e["productivity"]["claude_agents_vs_agents_md"]
    put("RRAgDir", f1(r["ratio"])); put("RRAgDirLo", f1(r["ci95"][0])); put("RRAgDirHi", f1(r["ci95"][1]))
    t = e["topics"]["topic_by_artifact"]
    put("ChiTopicArt", n(round(t["chi2"]))); put("DofTopicArt", str(t["dof"])); put("VTopicArt", f"{t['cramers_v']:.2f}")
    put("ResSkNonCoding", f1(t["skill_residual_by_topic"]["2"])); put("ResSkPhased", f1(t["skill_residual_by_topic"]["7"]))
    t = e["topics"]["topic_by_agents_claude"]
    put("ChiTopicAC", n(round(t["chi2"]))); put("DofTopicAC", str(t["dof"])); put("VTopicAC", f"{t['cramers_v']:.2f}")
    put("ResAgRules", f1(t["agents_residual_by_topic"]["6"]))
    put("HalfCITopics", f1(e["topics"]["max_ci95_half_width_pp"]))


def overlap() -> None:
    """Macros from overlap.py: repositories present in both datasets."""
    o = pd.read_csv("data/overlap/overlap.csv").set_index("measure").repos
    put("NReposBoth", n(o["repositories with both"]))
    put("NReposEither", n(o["repositories with either"]))
    r = pd.read_csv("data/reuse/summary.csv").set_index("artifact")
    put("NFilesBothDatasets", n(r.loc["SKILL.md"].occurrences + r.loc["(context, all)"].occurrences))
    put("PctSkillReposWithCtx", pct(o["pct of skill repositories that also have a context file"]))
    put("PctCtxReposWithSkill", pct(o["pct of context-file repositories that also have a skill"]))
    t = pd.read_csv("data/overlap/overlap_by_target.csv").set_index("target")
    put("PctClaudeRulesWithSkill", pct(t.loc[".claude/rules", "pct_with_skills"]))
    put("PctAgentsMdWithSkill", pct(t.loc["AGENTS.md", "pct_with_skills"]))
    k = pd.read_csv("data/overlap/overlap_naming.csv").iloc[0]
    in_ctx = k.context_only + k.in_both
    put("NNamingCtxRepos", n(k.repos_naming_in_context_all)); put("NNamingCtxReposBoth", n(in_ctx))
    put("PctNamingCtxReposBoth", pct(100 * in_ctx / k.repos_naming_in_context_all, 0))
    put("NNamingBothArtifacts", n(k.in_both))


def masking() -> None:
    """Macros from export_dataset.py: what was masked in the released texts."""
    m = __import__("json").load(open("data/dataset/masking.json"))
    put("NReleaseTexts", n(m["distinct_texts"]))
    put("NMaskedEmails", n(m["emails"])); put("NMaskedTokens", n(m["secrets"]))
    put("PctTextsWithEmail", pct(100 * m["texts_with_email"] / m["distinct_texts"]))


def model_raters() -> None:
    """Macros from llm_agreement.py: three model raters on every pattern match
    (Task 1) and on files with no match (Task 2)."""
    d = json.load(open("data/validation/llm_summary.json"))
    for task, suf in (("precision", "Prec"), ("recall", "Rec")):
        t = d[task]
        ys = sorted(v["y"] for v in t["share_y"].values())
        put(f"Val{suf}Items", f"{t['items']:,}")
        put(f"Val{suf}Majority", f"{t['majority_y']['y']:,}"); put(f"Val{suf}MajorityPct", pct(100 * t["majority_y"]["p"]))
        put(f"Val{suf}All", f"{t['all_y']['y']:,}"); put(f"Val{suf}AllPct", pct(100 * t["all_y"]["p"]))
        put(f"Val{suf}Agree", pct(100 * t["all_agree"])); put(f"Val{suf}Fleiss", pct(t["fleiss_kappa"], 2))
        put(f"Val{suf}MinY", f"{ys[0]:,}"); put(f"Val{suf}MaxY", f"{ys[-1]:,}"); put(f"Val{suf}MidY", f"{ys[1]:,}")
        ks = [v["kappa"] for v in t["pairs"].values()]
        put(f"Val{suf}CohenMin", pct(min(ks), 2)); put(f"Val{suf}CohenMax", pct(max(ks), 2))


DIMENSIONS = [  # code, label, source in the frameworks, what the instruction does, a verbatim example (item id)
    ("CL", "Cognitive load", "DevEx", "describes the code base or keeps code understandable",
     "Follow existing patterns in the codebase", 388),
    ("FB", "Feedback loops", "DevEx", "has a check run and its result read",
     "Always run `pnpm run build` after making changes", 707),
    ("QS", "Quality safeguards", "DORA change failure rate", "sets a condition for commit, merge or deploy",
     "All steps must pass before creating a PR.", 421),
    ("FL", "Flow", "DevEx; SPACE efficiency and flow", "says when to proceed alone and what is in scope",
     "If task is ambiguous, pause and ask before implementing", 517),
    ("CO", "Communication", "SPACE communication and collaboration", "asks for records for other people or sessions",
     "Use concise, imperative commit messages", 232),
    ("DL", "Delivery flow", "DORA deployment frequency, lead time", "prescribes commits, branches or releases",
     "Push and create PR to dev", 38),
]


def dimensions() -> None:
    """Macros and table from dimension_agreement.py: share of sampled files whose
    instructions act on each productivity dimension (label of at least two of
    three model raters), with the agreement between the raters."""
    d = json.load(open("dimensions/final/summary.json"))
    c, sw = d["codes"], d["software"]
    name = {"SW": "Sw", "ME": "Me", "CL": "Cl", "FB": "Fb", "FL": "Fl", "QS": "Qs", "CO": "Co", "DL": "Dl"}
    put("DimNSk", f"{d['items']['skills']:,}"); put("DimNCt", f"{d['items']['context']:,}")
    put("DimItems", f"{sum(d['items'].values()):,}")
    put("DimMaxChars", f"{d['max_chars']:,}"); put("DimCutPct", pct(100 * d["cut_share"]))
    for code, n in name.items():
        for g, suf in (("skills", "Sk"), ("context", "Ct")):
            put(f"Dim{n}{suf}", pct(100 * c[code]["majority"][g]["p"]))
        put(f"Dim{n}Kappa", pct(c[code]["fleiss"], 2))
    for g, suf in (("skills", "Sk"), ("context", "Ct")):
        put(f"DimAny{suf}", pct(100 * d["any_dimension"][g]["p"]))
        put(f"DimAnySw{suf}", pct(100 * sw[g]["any_dimension"]["p"]))
        put(f"DimMean{suf}", pct(sw[g]["mean_dimensions"]))
        put(f"DimSwFiles{suf}", f"{sw[g]['files']:,}")
        put(f"DimMeN{suf}", str(c["ME"]["majority"][g]["y"]))
    old = {r: json.load(open(f"dimensions/{r}/summary.json")) for r in ("pilot", "retest")}
    k_old = {r: {k: v["fleiss"] for k, v in (old[r].get("codes") or old[r]).items()
                 if isinstance(v, dict) and v.get("fleiss") is not None and k not in ("ME", "SW")} for r in old}
    put("DimPilotKappaMin", pct(min(k_old["pilot"].values()), 2)); put("DimRetestKappaMin", pct(min(k_old["retest"].values()), 2))
    drawn = pd.read_csv("dimensions/final/items.csv")
    put("DimDropped", str(int((~drawn.in_dataset).sum()))); put("DimDrawnCt", f"{int((drawn.corpus == 'context').sum()):,}")
    n_all = sum(d["items"].values())
    put("DimMeRateMin", pct(100 * min(c["ME"]["raters_y"].values()) / n_all)); put("DimMeRateMax", pct(100 * max(c["ME"]["raters_y"].values()) / n_all))
    put("DimMeMajority", str(sum(c["ME"]["majority"][g]["y"] for g in ("skills", "context"))))
    half = 0.0
    for code, nm in name.items():
        if code == "SW":
            continue
        for g, suf in (("skills", "Sk"), ("context", "Ct")):
            e = sw[g]["codes"][code]
            put(f"DimSwOnly{nm}{suf}", pct(100 * e["p"]))
            half = max(half, 100 * (e["ci95"][1] - e["ci95"][0]) / 2)
    put("DimHalfWidth", pct(half))
    mid = [sw[g]["codes"][code]["p"] for code in ("FB", "QS", "FL", "CO") for g in ("skills", "context")]
    put("DimMidMin", pct(100 * min(mid))); put("DimMidMax", pct(100 * max(mid)))
    for g, suf in (("skills", "Sk"), ("context", "Ct")):
        put(f"DimMeSwN{suf}", str(sw[g]["codes"]["ME"]["y"]))
    import math
    dims6 = ["CL", "FB", "QS", "FL", "CO", "DL"]
    put("DimSwKappaMin", pct(min(d["software_kappa"][k] for k in dims6), 2)); put("DimSwKappaMax", pct(max(d["software_kappa"][k] for k in dims6), 2))
    put("DimSwKappaCl", pct(d["software_kappa"]["CL"], 2))
    diff = {k: abs(100 * (sw["skills"]["codes"][k]["p"] - sw["context"]["codes"][k]["p"])) for k in dims6}
    put("DimDiffCl", str(round(diff["CL"]))); put("DimDiffQs", str(round(diff["QS"])))
    put("DimDiffOtherMax", str(math.ceil(max(v for k, v in diff.items() if k not in ("CL", "QS")))))
    hw = max(196 * math.sqrt(e["p"] * (1 - e["p"]) / e["n"]) for g in ("skills", "context") for e in [sw[g]["codes"][k] for k in dims6])
    put("DimHalfWidthUp", pct(math.ceil(hw * 10) / 10))
    al = d["all_sampled"]["ME"]
    put("DimMeAllPct", pct(100 * al["p"])); put("DimMeAllLo", pct(100 * al["ci95"][0])); put("DimMeAllHi", pct(100 * al["ci95"][1]))
    ks = [c[code]["fleiss"] for code in name if code != "ME"]
    put("DimKappaMin", pct(min(ks), 2)); put("DimKappaMax", pct(max(ks), 2))
    ys = sorted(c["ME"]["raters_y"].values())
    put("DimMeMinY", str(ys[0])); put("DimMeMidY", str(ys[1])); put("DimMeMaxY", str(ys[2]))
    # check by one author on part of the sample (scripts/dimension_human.py)
    hu = json.load(open("dimensions/human/summary.json"))
    put("HumN", str(hu["n"])); put("HumPerArt", str(hu["files"]["skills"])); put("HumSwFiles", str(hu["software_files"]))
    put("HumSwKappa", pct(hu["codes"]["SW"]["kappa"], 2)); put("HumAnyKappa", pct(hu["any_dimension"]["kappa"], 2))
    put("HumSwAuthor", str(hu["codes"]["SW"]["author_y"])); put("HumSwModels", str(hu["codes"]["SW"]["models_y"]))
    put("HumAnyAuthor", str(hu["any_dimension"]["author_y"])); put("HumAnyModels", str(hu["any_dimension"]["models_y"]))
    hk = [e["kappa"] for e in hu["software"].values()]
    put("HumDimKappaMin", pct(min(hk), 2)); put("HumDimKappaMax", pct(max(hk), 2))
    dc = hu["dimension_codes"]
    put("HumCodesAuthor", str(dc["author"])); put("HumCodesModels", str(dc["models"])); put("HumCodesBoth", str(dc["both"]))
    put("HumCodesBothPct", str(round(100 * dc["both"] / dc["author"])))
    ratio = [hu["codes"][k]["models_y"] / hu["codes"][k]["author_y"] for k in dims6]
    put("HumRatioMin", pct(min(ratio))); put("HumRatioMax", pct(max(ratio)))
    for k, nm in (("CL", "Cl"), ("DL", "Dl")):
        put(f"Hum{nm}Author", str(hu["codes"][k]["author_y"])); put(f"Hum{nm}Models", str(hu["codes"][k]["models_y"]))
    co = hu["coders"]
    put("HumTwoSwKappa", pct(co["codes"]["SW"]["kappa"], 2)); put("HumTwoAnyKappa", pct(co["any_dimension"]["kappa"], 2))
    k2 = [e["kappa"] for e in co["software"].values()]
    put("HumTwoDimKappaMin", pct(min(k2), 2)); put("HumTwoDimKappaMax", pct(max(k2), 2))
    put("HumTwoCodes", str(co["dimension_codes"]["second"])); put("HumTwoCodesBoth", str(co["dimension_codes"]["both"]))
    put("HumTwoSw", str(co["codes"]["SW"]["second_y"])); put("HumTwoAny", str(co["any_dimension"]["second_y"]))
    put("HumTwoCl", str(co["codes"]["CL"]["second_y"])); put("HumTwoDl", str(co["codes"]["DL"]["second_y"]))
    put("HumTwoMe", str(co["codes"]["ME"]["second_y"])); put("HumTwoSwFiles", str(co["software_files"]))
    put("HumMeAuthor", str(hu["codes"]["ME"]["author_y"])); put("HumMeModels", str(hu["codes"]["ME"]["models_y"]))
    BS = "\\"
    end = " " + BS + BS
    p100 = lambda v: pct(100 * v) + BS + "%"
    texts = {json.loads(l)["id"]: json.loads(l)["text"] for l in open("dimensions/final/items.jsonl")}
    ks = d["software_kappa"]
    rows = [BS + "begin{tabular}{@{}p{0.49" + BS + "columnwidth}rrrrr@{}}", BS + "toprule",
            "Dimension (source): what the instruction does; example & Skills & Context & $" + BS + "kappa_m$ & $" + BS + "kappa_a$ & $" + BS + "kappa_h$" + end, BS + "midrule"]
    for code, label, origin, gloss, example, item in DIMENSIONS:
        assert example in texts[item], (code, item)  # the example is verbatim from a coded file
        m = {g: sw[g]["codes"][code]["p"] for g in ("skills", "context")}
        quote = tex(example).replace("`", "")
        rows.append(f"{label} ({origin}): {gloss}; " + BS + f"emph{{``{quote}''}} & {p100(m['skills'])} & {p100(m['context'])} & {pct(ks[code], 2)} & {pct(hu['software'][code]['kappa'], 2)} & {pct(hu['coders']['software'][code]['kappa'], 2)}" + end)
    al = d["all_sampled"]
    rows += [BS + "midrule",
             f"Any of the six & {p100(sw['skills']['any_dimension']['p'])} & {p100(sw['context']['any_dimension']['p'])} & & {pct(hu['any_dimension']['kappa'], 2)}$^{{*}}$ & {pct(hu['coders']['any_dimension']['kappa'], 2)}$^{{*}}$" + end,
             BS + "midrule",
             BS + "multicolumn{6}{@{}l}{" + BS + "emph{Of all sampled files}}" + end,
             f"About software development & {p100(c['SW']['majority']['skills']['p'])} & {p100(c['SW']['majority']['context']['p'])} & {pct(c['SW']['fleiss'], 2)} & {pct(hu['codes']['SW']['kappa'], 2)}$^{{*}}$ & {pct(hu['coders']['codes']['SW']['kappa'], 2)}$^{{*}}$" + end,
             f"Mentions measuring the work, in any words & {p100(c['ME']['majority']['skills']['p'])} & {p100(c['ME']['majority']['context']['p'])} & {pct(c['ME']['fleiss'], 2)} & &" + end,
             BS + "bottomrule",
             BS + "multicolumn{6}{@{}p{0.97" + BS + "columnwidth}@{}}{$" + BS + "kappa_m$: Fleiss, three models. Cohen on the checked files: $" + BS + "kappa_a$, the author and the model majority; $" + BS + "kappa_h$, the author and the second coder; each on the " + str(hu["software_files"]) + " files that both sides judge to be about software ($^{*}$ on all " + str(hu["n"]) + ").}" + end,
             BS + "end{tabular}"]
    open(os.path.join(REPO, "paper", "tab_dimensions.tex"), "w").write("\n".join(rows) + "\n")


def practices() -> None:
    """Macros and tables for the practice indicators (practices.py, practice_agreement.py,
    practice_repos.py): shares in every distinct content of each dataset, per context
    file type, precision and miss rate by three model raters, and repository level."""
    import practices as P
    BS = "\\"
    end = " " + BS + BS
    con = duckdb.connect(); con.sql("SET memory_limit='3GB'"); con.sql("SET threads=2")
    keys = list(P.INDICATORS)
    anyc = "(" + " OR ".join(P.GROUPS["any_check"]) + ")"
    anyi = "(" + " OR ".join(P.GROUPS["any_indicator"]) + ")"
    sel = ", ".join(f"100.0 * avg({k}::int) AS {k}" for k in keys) + f", 100.0 * avg({anyc}::int) AS any_check, 100.0 * avg({anyi}::int) AS any_indicator, count(*) AS n"
    cen = {c: con.sql(f"SELECT {sel} FROM 'data/practices/census_{c}/*.parquet'").df().iloc[0] for c in ("skills", "context")}
    camel = lambda k: "".join(w.capitalize() for w in k.split("_"))
    for c, suf in (("skills", "Sk"), ("context", "Ct")):
        put(f"PracN{suf}", n(cen[c]["n"]))
        for k in keys + ["any_check", "any_indicator"]:
            put(f"Prac{camel(k)}{suf}", pct(cen[c][k]))
    put("PracIndicators", str(len(keys)))
    tot = con.sql("SELECT count(DISTINCT sha) FROM 'data/context_occurrences.parquet'").fetchall()[0][0]
    put("NCtxNoText", str(int(tot - cen["context"]["n"])))  # contents for which GitHub returned no text
    # per context file type: share of the distinct contents of each type
    bt = con.sql(f"""SELECT o.target, count(*) AS n, 100.0 * avg({anyc}::int) AS any_check, 100.0 * avg(test_command::int) AS test
                     FROM (SELECT DISTINCT target, sha FROM 'data/context_occurrences.parquet') o
                     JOIN 'data/practices/census_context/*.parquet' f USING (sha) GROUP BY 1""").df().set_index("target")
    bt.assign(skills_any_check=cen["skills"]["any_check"], skills_test=cen["skills"]["test_command"], skills_n=cen["skills"]["n"]).to_csv("data/practices/by_target_census.csv")
    for target, nm in (("CLAUDE.md", "ClaudeMd"), ("AGENTS.md", "AgentsMd"), ("copilot-instructions.md", "Copilot"),
                       (".cursor/rules", "CursorRules"), (".claude/commands", "Commands"), (".claude/agents", "Subagents")):
        put(f"PracCheck{nm}", pct(bt.loc[target, "any_check"]))
    v = json.load(open("validation/practices/summary.json"))
    put("PracValItems", n(v["final"]["items"])); put("PracValAccepted", n(v["final"]["accepted"]))
    put("PracValPct", pct(v["final"]["pct"])); put("PracValFleiss", pct(v["final"]["fleiss"], 2))
    put("PracValSame", str(round(100 * v["final"]["all_three_same"])))
    put("PracValPerCell", str(v["precision"]["test_command"]["skills"]["items"]))
    prec = {k: min(e[c]["pct"] for c in e) for k, e in v["precision"].items()}
    put("PracPrecMin", str(int(min(prec.values())))); put("PracRevised", str(len(v["revised_indicators"])))
    chk = P.GROUPS["any_check"]
    put("PracPrecCheckMin", str(int(min(prec[k] for k in chk))))
    put("PracRecItems", n(v["recall"]["items"])); put("PracRecFleiss", pct(v["recall"]["fleiss"], 2))
    put("PracRecPerCell", str(v["missed"]["test_command"]["skills"]["items"]))
    put("PracRecIndicators", str(len(v["missed"])))
    put("PracMissTestSk", pct(v["missed"]["test_command"]["skills"]["pct"])); put("PracMissTestCt", pct(v["missed"]["test_command"]["context"]["pct"]))
    oth = [e[c]["pct"] for k, e in v["missed"].items() if k != "test_command" for c in e]
    put("PracMissOtherMax", pct(max(oth)))
    put("PracRecPerCellOther", str(v["missed"]["ci"]["skills"]["items"]))
    for c, suf in (("skills", "Sk"), ("context", "Ct")):  # share with a reference to running tests, corrected for misses
        m = v["missed"]["test_command"][c]; pr = v["precision"]["test_command"][c]["pct"] / 100; sh = cen[c]["test_command"]
        est = lambda miss: sh * pr + (100 - sh) * miss / 100
        put(f"PracEstTest{suf}", str(round(est(m["pct"])))); put(f"PracEstTestLo{suf}", str(round(est(m["ci95"][0])))); put(f"PracEstTestHi{suf}", str(round(est(m["ci95"][1]))))
        put(f"PracMissTestN{suf}", str(m["accepted"]))
        for k2, nm2 in (("lint_command", "Lint"), ("type_check", "Type"), ("build_command", "Build")):  # the same estimate for the other checks
            m2 = v["missed"][k2][c]; pr2 = v["precision"][k2][c]["pct"] / 100; sh2 = cen[c][k2]
            e2 = lambda miss: sh2 * pr2 + (100 - sh2) * miss / 100
            put(f"PracEst{nm2}{suf}", str(round(e2(m2["pct"])))); put(f"PracEst{nm2}Lo{suf}", str(round(e2(m2["ci95"][0])))); put(f"PracEst{nm2}Hi{suf}", str(round(e2(m2["ci95"][1]))))
    # pooled precision per indicator, for the table
    pooled = {k: 100 * sum(e[c]["accepted"] for c in e) / sum(e[c]["items"] for c in e) for k, e in v["precision"].items()}
    label = {"test_command": "Test command", "lint_command": "Lint or format command", "type_check": "Type check",
             "build_command": "Build command", "ci": "Continuous integration", "pre_commit_hook": "Commit hook",
             "coverage_threshold": "Coverage level (a percentage)", "pull_request": "Pull request", "branch_rule": "Branch rule",
             "release_deploy": "Release or deployment", "commit_message": "Commit message", "changelog": "Changelog",
             "approval_gate": "Approval before acting"}
    groups = [("Checks", ["test_command", "lint_command", "type_check", "build_command"]),
              ("Gates before delivery", ["ci", "pre_commit_hook", "coverage_threshold"]),
              ("Delivery", ["pull_request", "branch_rule", "release_deploy"]),
              ("Records", ["commit_message", "changelog"]),
              ("Approval", ["approval_gate"])]
    assert sorted(k for _, g in groups for k in g) == sorted(keys)
    p100 = lambda x: pct(x) + BS + "%"
    ro = json.load(open("validation/practices/role/summary.json"))
    put("RoleFleiss", pct(ro["fleiss"], 2)); put("RoleSame", str(round(100 * ro["all_three_same"])))
    put("RoleAccepted", n(ro["accepted"])); put("RoleDirPct", pct(ro["overall"]["directive"]["pct"]))
    put("RoleForbidPct", pct(ro["overall"]["forbids"]["pct"]))
    put("RoleDirSk", pct(ro["by_corpus"]["skills"]["directive"]["pct"])); put("RoleDirCt", pct(ro["by_corpus"]["context"]["directive"]["pct"]))
    bi = ro["by_indicator"]
    for k in ("test_command", "build_command", "ci", "pull_request", "approval_gate"):
        put(f"RoleDir{camel(k)}Sk", str(round(bi[k]["skills"]["pct"]))); put(f"RoleDir{camel(k)}Ct", str(round(bi[k]["context"]["pct"])))
    put("RoleForbidApprovalGate", str(round(bi["approval_gate"]["forbids"]["pct"])))
    hu = json.load(open("validation/practices/human/summary.json"))
    for k, nm in (("practices", "Prac"), ("frameworks", "Fw"), ("role", "Role")):
        put(f"Hand{nm}Items", str(hu[k]["items"])); put(f"Hand{nm}Same", str(hu[k]["same"])); put(f"Hand{nm}Pct", pct(hu[k]["pct_same"]))
        put(f"Hand{nm}Author", str(hu[k]["author_y"])); put(f"Hand{nm}Models", str(hu[k]["models_y"]))
    put("HandItems", str(hu["practices"]["items"] + hu["frameworks"]["items"]))
    if "second" in hu:  # second coder: the paper switches its sentences when these macros exist
        se = hu["second"]
        who = json.load(open("validation/practices/human/second_coder.json"))["description"]
        macros["HandTwoWho"] = who
        put("HandTwoPracPct", pct(se["practices"]["pct_same"])); put("HandTwoFwSame", str(se["frameworks"]["same"]))
        put("HandTwoPracBothPct", pct(se["practices_coders"]["pct_same"]))
        vals = [hu["practices"]["pct_same"], hu["frameworks"]["pct_same"], se["practices"]["pct_same"], se["frameworks"]["pct_same"]]
        put("HandTwoMinPct", str(round(min(vals)))); put("HandTwoMaxPct", str(round(max(vals))))
        both = se["practices_coders"]["same"] + se["frameworks_coders"]["same"]
        put("HandTwoBothPct", str(round(100 * both / (se["practices_coders"]["items"] + se["frameworks_coders"]["items"]))))
        put("HandTwoRoleDirPct", str(round(100 * se["role"]["author_y"] / se["role"]["items"])))
        put("HandTwoRoleBothPct", str(round(se["role_coders"]["pct_same"])))
        nm = se["no_match"]; nf = se["no_match_frameworks"]
        put("HandTwoRecItems", str(nm["items"])); put("HandTwoRecSame", str(nm["same"])); put("HandTwoRecFound", str(nm["author_y"])); put("HandTwoRecModels", str(nm["models_y"]))
        assert nm["author_y"] == 0  # the paper says "in none"
        put("HandTwoRecFwItems", str(nf["items"])); put("HandTwoRecFwFound", str(nf["author_y"])); put("HandTwoRecFwModels", str(nf["models_y"]))
        put("HandTwoNoMatch", str(nm["items"] + nf["items"]))
        put("HandTwoPracSame", str(se["practices"]["same"])); put("HandTwoFwPct", pct(se["frameworks"]["pct_same"]))
        put("HandTwoCodersPracSame", str(se["practices_coders"]["same"])); put("HandTwoCodersFwSame", str(se["frameworks_coders"]["same"]))
    rr = hu["practices_reread"]
    put("HandPracKappa", pct(hu["practices"]["kappa"], 2).replace("-", "$-$"))
    put("HandRereadItems", str(rr["items"])); put("HandRereadChanged", str(rr["changed"]))
    put("HandRereadSame", str(rr["after_same"])); put("HandRereadPct", pct(rr["after_pct_same"])); put("HandRereadKappa", pct(rr["after_kappa"], 2))
    if "second" in hu:
        pa = hu["practices"]["same"] + hu["frameworks"]["same"]; ps = se["practices"]["same"] + se["frameworks"]["same"]
        tot = hu["practices"]["items"] + hu["frameworks"]["items"]
        put("HandPoolAuthorPct", pct(100 * pa / tot)); put("HandPoolSecondPct", pct(100 * ps / tot))
        put("HandTwoRolePct", str(round(hu["second"]["role"]["pct_same"]))); put("HandTwoRoleKappa", pct(hu["second"]["role"]["kappa"], 2))
        put("HandTwoCodersRereadSame", str(hu["second"]["practices_coders_reread"]["same"]))
        put("HandTwoPracKappa", pct(hu["second"]["practices"]["kappa"], 2))
    put("HandRoleAuthorPct", str(round(100 * hu["role"]["author_y"] / hu["role"]["items"]))); put("HandRoleModelsPct", str(round(100 * hu["role"]["models_y"] / hu["role"]["items"])))
    rows = [BS + "begin{tabular}{@{}lrrr@{}}", BS + "toprule", "Practice in the file & Skills & Agent files & Precision" + end, BS + "midrule"]
    for title, members in groups:
        rows.append(BS + "multicolumn{4}{@{}l}{" + BS + "emph{" + title + "}}" + end)
        for k in members:
            rows.append(f"{BS}quad {label[k]} & {p100(cen['skills'][k])} & {p100(cen['context'][k])} & {round(pooled[k])}{BS}%" + end)
        if members == chk:
            rows.append(f"{BS}quad Any of the four checks & {p100(cen['skills']['any_check'])} & {p100(cen['context']['any_check'])} &" + end)
    rows += [BS + "midrule", f"Any of the {len(keys)} & {p100(cen['skills']['any_indicator'])} & {p100(cen['context']['any_indicator'])} &" + end,
             BS + "bottomrule",
             BS + "multicolumn{4}{@{}p{0.97" + BS + "columnwidth}@{}}{Precision: sampled matches that refer to the element, by at least two of three model raters.}" + end,
             BS + "end{tabular}"]
    open(os.path.join(REPO, "paper", "tab_practices.tex"), "w").write("\n".join(rows) + "\n")
    # repository level
    r = json.load(open("data/practices/repos_summary.json"))
    for c, suf in (("skills", "Sk"), ("context", "Ct")):
        put(f"RepoN{suf}", n(r["repos"][c]["all"]["n"])); put(f"RepoCheck{suf}", pct(r["repos"][c]["all"]["pct"]))
        put(f"RepoMetaN{suf}", n(r["repos"][c]["with_metadata"]["n"])); put(f"RepoMetaCheck{suf}", pct(r["repos"][c]["with_metadata"]["pct"]))
        put(f"RepoRsq{suf}", pct(r["models"][c]["pseudo_r2"], 2)); put(f"RepoModelN{suf}", n(r["models"][c]["n"]))
        o = r["models"][c]["odds_ratios"]
        put(f"OrStars{suf}", pct(o["log_stars"]["or"], 2)); put(f"OrStarsLo{suf}", pct(o["log_stars"]["lo"], 2)); put(f"OrStarsHi{suf}", pct(o["log_stars"]["hi"], 2))
        put(f"StarsZero{suf}", pct(r["by_stars"][c]["0"]["pct"])); put(f"StarsTop{suf}", pct(r["by_stars"][c]["1000+"]["pct"]))
        put(f"StarsTopN{suf}", n(r["by_stars"][c]["1000+"]["n"]))
    for c, suf in (("skills", "Sk"), ("context", "Ct")):  # repositories that name a metric, with the controls of the regression
        for key, tag in (("adjusted", "FwAdj"), ("adjusted_other_files", "FwOther")):
            f = r["framework_repos"][c][key]
            put(f"{tag}Or{suf}", pct(f["or"], 2)); put(f"{tag}Lo{suf}", pct(f["lo"], 2)); put(f"{tag}Hi{suf}", pct(f["hi"], 2))
            put(f"{tag}N{suf}", n(f["metric_repos"]))
    rb = json.load(open("data/readme_baseline/summary.json"))  # READMEs of sampled repositories, same patterns
    for c, suf in (("skills", "Sk"), ("context", "Ct")):
        x = rb[c]
        put(f"ReadmeSample{suf}", n(x["sampled"])); put(f"ReadmeN{suf}", n(x["with_readme"]))
        put(f"ReadmeY{suf}", n(x["readme"]["y"])); put(f"ReadmePct{suf}", pct(x["readme"]["pct"], 2))
        put(f"ReadmeArtY{suf}", n(x["artifact_same_repos"]["y"])); put(f"ReadmeArtPct{suf}", pct(x["artifact_same_repos"]["pct"], 2))
        put(f"ReadmeOnly{suf}", n(x["readme_only"])); put(f"ReadmeArtOnly{suf}", n(x["artifact_only"]))
    gp = json.load(open("data/productivity/given_practice.json"))  # metric_given_practice.py
    for c, suf in (("skills", "Sk"), ("context", "Ct")):
        put(f"GivenPracPct{suf}", pct(gp[c]["any_practice"]["pct"], 2)); put(f"GivenRelPct{suf}", pct(gp[c]["release_deploy"]["pct"], 2))
        put(f"GivenRelN{suf}", n(gp[c]["release_deploy"]["n"]))
    gd = json.load(open("data/productivity/given_delivery.json"))  # metric_given_delivery.py
    for c, suf in (("skills", "Sk"), ("context", "Ct")):
        for g, tag in (("either", "ObsDel"), ("neither", "NoObsDel")):
            x = gd[c][g]
            put(f"{tag}N{suf}", n(x["n"])); put(f"{tag}Y{suf}", n(x["y"])); put(f"{tag}Pct{suf}", pct(x["pct"], 2))
            put(f"{tag}Lo{suf}", pct(x["lo"], 2)); put(f"{tag}Hi{suf}", pct(x["hi"], 2))
    mo = json.load(open("data/productivity/metric_owners.json"))  # metric_owners.py
    put("OwnSharedN", n(mo["metric"]["contents_shared"])); put("OwnReposN", n(mo["metric"]["repos"]))
    put("OwnReposShared", n(mo["metric"]["repos_shared"])); put("OwnReposSharedPct", pct(mo["metric"]["repos_shared_pct"], 0))
    put("OwnOtherReposSharedPct", pct(mo["other"]["repos_shared_pct"], 0))
    dl = json.load(open("data/delivery/summary.json"))  # delivery_proxies.py
    rows = [BS + "begin{tabular}{@{}lrrr@{}}", BS + "toprule", "Names a check & yes & no & adjusted (95" + BS + "% int.)" + end]
    mins = lambda h: str(int(round(60 * h)))
    for c, suf, lab in (("skills", "Sk", "Skills"), ("context", "Ct", "Agent files")):
        x = dl[c]
        put(f"DlvN{suf}", n(x["repos"])); put(f"DlvFound{suf}", n(x["found"])); put(f"DlvCheckPct{suf}", pct(x["check_pct"]))
        for key, nm, dec in (("release", "Rel", 2), ("lead_time", "Lead", 2), ("failure", "Fail", 1), ("release_active", "RelAct", 2),
                             ("release_stars", "RelStar", 2), ("lead_time_stars", "LeadStar", 2), ("runs_ci", "Ci", 2), ("metric", "Met", 2)):
            e = x[key]
            put(f"Dlv{nm}{suf}", pct(e["est"], dec)); put(f"Dlv{nm}Lo{suf}", pct(e["lo"], dec).replace("-", "$-$"))
            put(f"Dlv{nm}Hi{suf}", pct(e["hi"], dec)); put(f"Dlv{nm}N{suf}", n(e["n"]))
        put(f"DlvRelYes{suf}", pct(x["release"]["pct_check"])); put(f"DlvRelNo{suf}", pct(x["release"]["pct_none"]))
        put(f"DlvLeadYes{suf}", mins(x["lead_time"]["median_check"])); put(f"DlvLeadNo{suf}", mins(x["lead_time"]["median_none"]))
        put(f"DlvFailYes{suf}", pct(x["failure"]["mean_check"])); put(f"DlvFailNo{suf}", pct(x["failure"]["mean_none"]))
        put(f"DlvCiYes{suf}", pct(x["runs_ci"]["pct_check"])); put(f"DlvCiNo{suf}", pct(x["runs_ci"]["pct_none"]))
        put(f"DlvMetRel{suf}", pct(x["metric"]["pct_metric"])); put(f"DlvAllRel{suf}", pct(x["metric"]["pct_all"]))
        g = lambda k: macros[f"Dlv{k}{suf}"]
        rows += [BS + "midrule", BS + "multicolumn{4}{@{}l}{" + BS + "emph{" + lab + "}}" + end,
                 f"Release in 12 months (" + BS + f"%) & {g('RelYes')} & {g('RelNo')} & OR {g('Rel')} ({g('RelLo')}--{g('RelHi')})" + end,
                 f"Median minutes to merge & {g('LeadYes')} & {g('LeadNo')} & $" + BS + f"times${g('Lead')} ({g('LeadLo')}--{g('LeadHi')})" + end,
                 f"Commits with failed checks (" + BS + f"%) & {g('FailYes')} & {g('FailNo')} & {g('Fail')} pt ({g('FailLo')} to {g('FailHi')})" + end]
    rows += [BS + "bottomrule",
             BS + "multicolumn{4}{@{}p{0.97" + BS + "columnwidth}@{}}{Adjusted for stars, files, age, commits and language. Minutes: repositories with 10 or more merged pull requests; failed checks: with 10 or more checked commits.}" + end,
             BS + "end{tabular}"]
    open(os.path.join(REPO, "paper", "tab_delivery.tex"), "w").write("\n".join(rows) + "\n")
    ev = json.load(open("data/delivery/summary_event_120.json"))  # delivery_event.py
    rows = [BS + "begin{tabular}{@{}lrrr@{}}", BS + "toprule",
            "Change after adoption & Practice & None & Adjusted difference" + end]
    sg = lambda v, d: ("+" if v > 0 else "$-$") + pct(abs(v), d)
    put("EvtWindow", str(ev["skills"]["window"]))
    for c, suf, lab in (("skills", "Sk", "Skills"), ("context", "Ct", "Agent files")):
        x = ev[c]
        put(f"EvtN{suf}", n(x["repos"])); put(f"EvtCheckN{suf}", n(x["check"])); put(f"EvtWithCheckN{suf}", n(x["with_check"])); put(f"EvtOtherN{suf}", n(x["other"])); put(f"EvtNoneN{suf}", n(x["none"])); put(f"EvtSoloPct{suf}", pct(x["one_author_before_pct"], 0))
        put(f"EvtPre{suf}", pct(x["release_before"]["or"], 2)); put(f"EvtPreLo{suf}", pct(x["release_before"]["lo"], 2)); put(f"EvtPreHi{suf}", pct(x["release_before"]["hi"], 2))
        for key, nm in (("prs", "Prs"), ("release", "Rel"), ("lead_time", "Lead"), ("failure", "Fail"),
                        ("prs_team", "PrsTeam"), ("release_team", "RelTeam"), ("lead_time_team", "LeadTeam"), ("failure_team", "FailTeam"),
                        ("pre_prs", "PrePrs"), ("pre_release", "PreRel"), ("prs_old", "OldPrs"), ("release_old", "OldRel"),
                        ("prs_with_check", "PrsChk"), ("prs_other", "PrsOth"), ("release_with_check", "RelChk"), ("release_other", "RelOth"),
                        ("prs_matched", "PrsMat"), ("release_matched", "RelMat"),
                        ("prs_human", "PrsHum"), ("prs_agentctl", "PrsAgc"), ("release_agentctl", "RelAgc"),
                        ("prs_noagent", "PrsNoAg"), ("release_noagent", "RelNoAg"),
                        ("prs_accel", "AccPrs"), ("release_accel", "AccRel"), ("prs_rich", "PrsRich"), ("release_rich", "RelRich")):
            e = x[key]; dec = 2 if e["kind"] == "ratio" else 1
            put(f"Evt{nm}{suf}", pct(e["est"], dec) if e["kind"] == "ratio" else sg(e["est"], 1))
            put(f"Evt{nm}Lo{suf}", pct(e["lo"], dec).replace("-", "$-$")); put(f"Evt{nm}Hi{suf}", pct(e["hi"], dec).replace("-", "$-$"))
            put(f"Evt{nm}N{suf}", n(e["n"])); put(f"Evt{nm}Abs{suf}", pct(abs(e["est"]), 2 if e["kind"] == "ratio" else 1))
            d0 = 0 if key.startswith(("lead", "prs")) else 1
            for g, G in ((("check", "Yes"), ("none", "No")) if "check_before" in e else ()):
                put(f"Evt{nm}{G}Before{suf}", pct(e[f"{g}_before"], d0)); put(f"Evt{nm}{G}After{suf}", pct(e[f"{g}_after"], d0))
        for k, nm in (("check_before", "YesBefore"), ("check_after", "YesAfter"), ("none_before", "NoBefore"), ("none_after", "NoAfter")):
            put(f"EvtAgShare{nm}{suf}", pct(x["agent_share"][k], 0))
        put(f"EvtAgRead{suf}", n(x["agent_share"]["prs_read"])); put(f"EvtAgMarked{suf}", n(x["agent_share"]["prs_agent"]))
        put(f"EvtCiBeforeYes{suf}", pct(x["ci_before_pct"]["check"], 0)); put(f"EvtCiBeforeNo{suf}", pct(x["ci_before_pct"]["none"], 0))
        sk = x["stack_prs"]
        put(f"EvtStackAdopt{suf}", n(sk["adopting"])); put(f"EvtStackLater{suf}", n(sk["later"]))
        for k, nm in (("none", "None"), ("extra_practice", "Extra"), ("all", "All")):
            put(f"EvtStack{nm}{suf}", pct(sk[k]["est"], 2)); put(f"EvtStack{nm}Lo{suf}", pct(sk[k]["lo"], 2)); put(f"EvtStack{nm}Hi{suf}", pct(sk[k]["hi"], 2))
        put(f"EvtSplitPPrs{suf}", pct(x["prs_split_p"], 2)); put(f"EvtSplitPRel{suf}", pct(x["release_split_p"], 2))
        g = lambda k: macros[f"Evt{k}{suf}"]
        ch = lambda key, G: (("$" + BS + "times$" + pct(x[key][G + "_change"], 2)) if x[key]["kind"] == "ratio" else sg(x[key][G + "_change"], 1) + " pt")
        cells = lambda key: f"{ch(key, 'check')} & {ch(key, 'none')}"
        rows += [BS + "midrule", BS + "multicolumn{4}{@{}l}{" + BS + "emph{" + lab + f"}} ({g('CheckN')} name a practice at adoption, {g('NoneN')} none)}}" + end,
                 f"Merged pull requests & {cells('prs')} & $" + BS + f"times${g('Prs')} ({g('PrsLo')}--{g('PrsHi')})" + end,
                 f"Share with a release & {cells('release')} & {g('Rel')} pt ({g('RelLo')} to {g('RelHi')})" + end,
                 f"Median time to merge & {cells('lead_time')} & $" + BS + f"times${g('Lead')} ({g('LeadLo')}--{g('LeadHi')})" + end,
                 f"Failed share of commits & {cells('failure')} & {g('Fail')} pt ({g('FailLo')} to {g('FailHi')})" + end]
    rows += [BS + "bottomrule",
             BS + "multicolumn{4}{@{}p{0.97" + BS + "columnwidth}@{}}{Mean change per repository from the window before to the window after, as a ratio for counts and times (logarithms) and in points for shares. Last column: difference between the groups with the controls (95" + BS + "% interval).}" + end,
             BS + "end{tabular}"]
    ps = sorted((ev[c][k]["p"], c, k) for c in ("skills", "context") for k in ("prs", "release", "lead_time", "failure"))
    holm, worst = {}, 0.0
    for i, (pv, c, k) in enumerate(ps):
        worst = max(worst, min(1.0, pv * (len(ps) - i))); holm[(c, k)] = worst
    assert holm[("context", "prs")] < 0.05 and holm[("context", "release")] < 0.05, holm
    assert all(v >= 0.05 for kk, v in holm.items() if kk not in (("context", "prs"), ("context", "release"))), holm
    put("EvtHolmRelCt", pct(holm[("context", "release")], 3)); put("EvtContrasts", str(len(ps)))
    open(os.path.join(REPO, "paper", "tab_event.tex"), "w").write("\n".join(rows) + "\n")
    # the CLAUDE.md and AGENTS.md files with a target: counts from the reading of one author, agreement with the model (targets_human.py)
    tp = pd.read_csv("validation/llm/purpose/human/targets33_author.csv").merge(
        pd.read_csv("validation/llm/purpose/targets_project_files.csv")[["sha", "repo"]], on="sha")
    th = json.load(open("validation/llm/purpose/human/targets33_summary.json"))
    assert th["files"] == len(tp) and th["author"]["value"] == int((tp.use == "value").sum())
    put("TgtExamples", str(th["examples"])); put("TgtAgreeN", str(th["compared"]))
    put("TgtAgreeSame", str(th["same_use"])); put("TgtAgreeKappa", pct(th["kappa_use"], 2))
    put("TgtAgreeValueSame", str(th["same_value"])); put("TgtAgreeValueKappa", pct(th["kappa_value"], 2))
    put("TgtBothValue", str(th["both_value"])); put("TgtModelValue", str(th["model"]["value"]))
    for use, nm in (("value", "Value"), ("direction", "Direction"), ("track", "Track"), ("feeds", "Feeds"), ("other", "Other")):
        put(f"TgtProj{nm}", str(int((tp.use == use).sum())))
    put("TgtProjTier", str(int((tp.value == "tier").sum()))); put("TgtProjOwn", str(int((tp.value == "own").sum())))
    put("TgtProjN", str(len(tp))); put("TgtProjRepos", str(tp.repo.nunique()))
    b = r["both"]
    put("BothRepos", n(b["repos"])); put("BothGivenYes", pct(b["skill_check_given_context_check"]["pct"]))
    put("BothGivenNo", pct(b["skill_check_given_no_context_check"]["pct"])); put("BothOr", pct(b["odds_ratio"]))
    langs = ["Rust", "Go", "TypeScript", "PHP", "C#", "JavaScript", "Java", "Shell", "HTML"]
    orr = lambda c, k: r["models"][c]["odds_ratios"][k]
    rows = [BS + "begin{tabular}{@{}lrr@{}}", BS + "toprule", " & Skills & Agent files" + end, BS + "midrule",
            BS + "multicolumn{3}{@{}l}{" + BS + "emph{Repositories with metadata that name a check, by stars}}" + end]
    for g in ("0", "1-9", "10-99", "100-999", "1000+"):
        rows.append(f"{BS}quad {g.replace('-', '--').replace('1000+', '1,000 or more')} & {p100(r['by_stars']['skills'][g]['pct'])} & {p100(r['by_stars']['context'][g]['pct'])}" + end)
    rows += [BS + "midrule", BS + "multicolumn{3}{@{}l}{" + BS + "emph{Adjusted odds ratio (Python = 1)}}" + end]
    for l in langs:
        rows.append(f"{BS}quad {l.replace('#', BS + '#')} & {pct(orr('skills', 'lang:' + l)['or'], 2)} & {pct(orr('context', 'lang:' + l)['or'], 2)}" + end)
    rows += [f"{BS}quad Stars, per tenfold increase & {pct(orr('skills', 'log_stars')['or'], 2)} & {pct(orr('context', 'log_stars')['or'], 2)}" + end,
             f"{BS}quad Files of the artifact, per tenfold & {pct(orr('skills', 'log_files')['or'], 2)} & {pct(orr('context', 'log_files')['or'], 2)}" + end,
             f"{BS}quad Repository age, per year & {pct(orr('skills', 'age')['or'], 2)} & {pct(orr('context', 'age')['or'], 2)}" + end,
             BS + "bottomrule", BS + "end{tabular}"]
    open(os.path.join(REPO, "paper", "tab_repos.tex"), "w").write("\n".join(rows) + "\n")
    # the regression of RQ2, as it is printed in the paper
    ci = lambda c, k: f"{pct(orr(c, k)['or'], 2)} ({pct(orr(c, k)['lo'], 2)}--{pct(orr(c, k)['hi'], 2)})"
    rows = [BS + "begin{tabular}{@{}lrr@{}}", BS + "toprule", " & Skills & Agent files" + end, BS + "midrule"]
    for k, lab in (("lang:Rust", "Rust"), ("lang:Go", "Go"), ("lang:TypeScript", "TypeScript"), ("log_stars", "Stars, per tenfold increase"),
                   ("log_files", "Files of the artifact, per tenfold"), ("age", "Repository age, per year")):
        rows.append(f"{lab} & {ci('skills', k)} & {ci('context', k)}" + end)
    rows += [BS + "midrule", f"Repositories & {n(r['models']['skills']['n'])} & {n(r['models']['context']['n'])}" + end,
             f"Pseudo-$R^2$ & {pct(r['models']['skills']['pseudo_r2'], 2)} & {pct(r['models']['context']['pseudo_r2'], 2)}" + end,
             BS + "bottomrule",
             BS + "multicolumn{3}{@{}p{0.97" + BS + "columnwidth}@{}}{Odds ratios (95" + BS + "% intervals); languages against Python.}" + end,
             BS + "end{tabular}"]
    open(os.path.join(REPO, "paper", "tab_regression.tex"), "w").write("\n".join(rows) + "\n")
    sh = json.load(open("data/practices/skill_history.json"))
    put("HistN", n(sh["with_history"])); put("HistEditedCheck", pct(sh["edited"]["check"]["pct"])); put("HistEditedNoCheck", pct(sh["edited"]["no_check"]["pct"]))
    o = sh["edited_model"]["odds_ratios"]["chk"]
    put("HistOr", pct(o["or"], 2)); put("HistOrLo", pct(o["lo"], 2)); put("HistOrHi", pct(o["hi"], 2))
    months = sorted(sh["by_month"])
    full = [m for m in months if m >= "2026-02"]
    put("HistPrFirst", pct(sh["by_month"][full[0]]["pull_request"]["pct"])); put("HistPrLast", pct(sh["by_month"][full[-1]]["pull_request"]["pct"]))
    put("HistCheckFirst", pct(sh["by_month"][full[0]]["check"]["pct"])); put("HistCheckLast", pct(sh["by_month"][full[-1]]["check"]["pct"]))
    assert full[0] == "2026-02" and full[-1] == "2026-07", full
    put("HistLocCanonical", pct(sh["by_location"]["canonical"]["pct"])); put("HistLocOther", pct(sh["by_location"]["other"]["pct"]))
    for c, suf in (("skills", "Sk"), ("context", "Ct")):
        fr = r["framework_repos"][c]
        put(f"FwRepoN{suf}", n(fr["any"]["n"])); put(f"FwRepoCheck{suf}", pct(fr["any"]["pct"]))
        put(f"FwRepoTargetN{suf}", n(fr["target"]["n"])); put(f"FwRepoTargetCheck{suf}", pct(fr["target"]["pct"]))
    nw = [r["neutral_wording"][c]["odds_ratios"][l] for c in ("skills", "context") for l in ("Rust", "Go", "TypeScript")]
    put("NeutralOrMin", pct(min(nw))); put("NeutralOrMax", pct(max(nw)))
    for l in ("Rust", "Go", "TypeScript"):
        put(f"Or{l}Sk", pct(orr("skills", "lang:" + l)["or"], 1)); put(f"Or{l}Ct", pct(orr("context", "lang:" + l)["or"], 1))


def loose() -> None:
    """Plain expressions with no qualifier (loose_patterns.py), as a ceiling for what the
    strict patterns of RQ2 can miss; they include the two DORA metrics the patterns leave out."""
    d = pd.read_csv("data/productivity/loose_patterns.csv").set_index(["corpus", "expression"])
    for c, suf in (("skills", "Sk"), ("context", "Ct")):
        put(f"LooseDeployFreq{suf}", pct(d.loc[(c, "deployment_frequency"), "pct"], 2))
        put(f"LooseMttr{suf}", pct(d.loc[(c, "mttr"), "pct"], 2))
        put(f"LooseAny{suf}", pct(d.loc[(c, "any"), "pct"]))
    put("LooseNExpr", str(len([e for e in d.loc["skills"].index if e not in ("any", "strict texts also matched here")])))
    from statistical_tests import wilson
    v = json.load(open("data/validation/llm_summary.json"))
    # files of the random samples that use the word productivity, and how many of them name a framework or metric
    _cl = json.load(open("validation/claims/sample.json"))
    for _c2, _suf in (("skills", "Sk"), ("context", "Ct")):
        _x = _cl[_c2]
        put(f"ClaimSample{_suf}", n(_x["sampled"])); put(f"ClaimWord{_suf}", n(_x["word"])); put(f"ClaimWordPct{_suf}", pct(100 * _x["word"] / _x["sampled"]))
        put(f"ClaimWordMetric{_suf}", str(_x["word_and_metric"])); put(f"ClaimWordMetricPct{_suf}", pct(100 * _x["word_and_metric"] / _x["word"]))
    # files with no match in which at least two raters found measurement of delivery, per dataset
    import glob as _g, collections as _c
    _lab = _c.defaultdict(list)
    for _r in ("claude", "gemini", "openai"):
        for _f in _g.glob(f"validation/llm/{_r}/*recall*.json"):
            for _x in json.load(open(_f)):
                _lab[int(_x["id"])].append(_x["answer"])
    _it = pd.read_csv("validation/llm/recall_items.csv")
    _it["yes"] = [_lab[int(i)].count("y") >= 2 for i in _it.id]
    assert int(_it.yes.sum()) == int(macros["ValRecMajority"])
    for _c2, _suf in (("skills", "Sk"), ("context", "Ct")):
        put(f"ValRecYes{_suf}", str(int(_it[_it.corpus == _c2].yes.sum()))); put(f"ValRecN{_suf}", str(int((_it.corpus == _c2).sum())))
    _pv = json.load(open("validation/practices/summary.json"))["missed"]
    for _k, _nm in (("lint_command", "Lint"), ("type_check", "Type"), ("build_command", "Build")):
        put(f"PracMiss{_nm}Sk", pct(_pv[_k]["skills"]["pct"])); put(f"PracMiss{_nm}Ct", pct(_pv[_k]["context"]["pct"]))
    y = int(macros["ValRecMajority"]); nn = int(macros["ValRecItems"].replace(",", "").replace("{", "").replace("}", ""))
    lo, hi = wilson(y, nn)
    put("ValRecLo", pct(100 * lo)); put("ValRecHi", pct(100 * hi))

    # from verifying to measuring: one row per kind of statement, share of the distinct contents
    q = pd.read_csv("data/productivity/productivity.csv")
    BS = "\\"
    end = " " + BS + BS
    val = {c: 100 * float(q[(q.corpus == c) & (q.group == "metric with value")].texts.iloc[0]) / float(q[(q.corpus == c) & (q.group == "metric with value")].n_corpus.iloc[0]) for c in ("skills", "context")}
    anyv = {c: float(q[(q.corpus == c) & (q.group == "any framework/any")].pct.iloc[0]) for c in ("skills", "context")}
    put("LadderValueSk", pct(val["skills"], 3)); put("LadderValueCt", pct(val["context"], 3))
    rows = [BS + "begin{tabular}{@{}lrr@{}}", BS + "toprule", "The file names\\ldots & Skills & Context" + end, BS + "midrule",
            f"a check (test, lint, types or build) & {macros['PracAnyCheckSk']}{BS}% & {macros['PracAnyCheckCt']}{BS}%" + end,
            f"a plain measurement word (KPI, lead time, \\ldots) & {macros['LooseAnySk']}{BS}% & {macros['LooseAnyCt']}{BS}%" + end,
            f"a coverage level as a percentage & {macros['PracCoverageThresholdSk']}{BS}% & {macros['PracCoverageThresholdCt']}{BS}%" + end,
            f"a productivity framework or metric & {pct(anyv['skills'], 2)}{BS}% & {pct(anyv['context'], 2)}{BS}%" + end,
            f"such a metric with a value or target & {pct(val['skills'], 3)}{BS}% & {pct(val['context'], 3)}{BS}%" + end,
            BS + "bottomrule", BS + "end{tabular}"]
    open(os.path.join(REPO, "paper", "tab_ladder.tex"), "w").write("\n".join(rows) + "\n")


PURPOSE_EXAMPLES = {"t": (64, "Stack choice must not regress deployment frequency, lead time, change-failure rate, or MTTR"),
                    "m": (46, "Calculate DORA metrics from git + deploy logs")}


def purpose() -> None:
    """What the files that name a framework or metric do with it (purpose_agreement.py)."""
    d = json.load(open("validation/llm/purpose/summary.json"))
    put("PurpN", n(d["files"])); put("PurpFleiss", pct(d["fleiss"], 2)); put("PurpSame", str(round(100 * d["all_three_same"])))
    put("PurpNoMajority", str(d["no_majority"]))
    for c, nm in (("m", "Measure"), ("t", "Target"), ("k", "Role"), ("p", "Passing")):
        put(f"Purp{nm}", pct(d["overall"][c]["pct"])); put(f"Purp{nm}N", n(d["overall"][c]["y"]))
        put(f"Purp{nm}Sk", pct(d["by_corpus"]["skills"][c]["pct"])); put(f"Purp{nm}Ct", pct(d["by_corpus"]["context"][c]["pct"]))
    tg = d["targets"]
    put("PurpTargetSkN", str(tg["by_corpus"]["skills"])); put("PurpTargetCtN", str(tg["by_corpus"]["context"]))
    put("PurpTargetCfr", str(tg["terms"]["change_fail"])); put("PurpTargetSubagents", str(tg["context_types"][".claude/agents"]))
    put("PurpTargetProject", str(tg["project_files"])); put("PurpProjectContents", f"{tg['project_contents'] / 1e6:.2f}")
    ck = json.load(open("validation/practices/human/summary.json"))["second"]["checks"]
    put("HandTwoCheckItems", str(ck["items"])); put("HandTwoCheckSame", str(ck["same"]))
    h = json.load(open("validation/llm/purpose/human/summary.json"))  # purpose_human.py
    put("PurpHumN", str(h["files"])); put("PurpHumCompared", str(h["compared"])); put("PurpHumSame", str(h["same"]))
    put("PurpHumPct", pct(h["pct"])); put("PurpHumKappa", pct(h["kappa"], 2))
    put("PurpHumKappaLo", pct(h["kappa_lo"], 2)); put("PurpHumKappaHi", pct(h["kappa_hi"], 2))
    put("PurpHumModelTarget", str(h["model_target"])); put("PurpHumTargetConfirmed", str(h["model_target_confirmed"]))
    put("PurpHumHumanTarget", str(h["human_target"]))
    texts = {json.loads(l)["id"]: json.loads(l)["text"] for l in open("validation/llm/purpose/precision_items.jsonl")}
    for c, (item, quote) in PURPOSE_EXAMPLES.items():
        assert quote in texts[item], (c, item)  # the examples quoted in the paper are verbatim
    # targets quoted in the discussion: both are CLAUDE.md files whose label is t (Markdown emphasis removed)
    for item, quote in ((1671, "Lead Time for Changes: Time from commit to production. Target: less than one hour"),
                        (1955, "DORA: daily deploys, MTTR < 15 min, change failure rate < 1%")):
        assert quote in texts[item].replace("*", ""), item


def framework_content() -> None:
    """What the files that name a framework or metric say (framework_content.py)."""
    d = json.load(open("data/productivity/framework_content.json"))
    BS = "\\"
    end = " " + BS + BS
    put("FcN", n(d["files"]))
    tv = d["target_value"]; put("PurpTgtValN", n(tv["files"])); put("PurpTgtValCopyN", n(tv["near_copy"])); put("PurpTgtValCopyPct", str(round(tv["near_copy_pct"])))
    # later DORA names inside the files that name a framework or metric (matched texts, both datasets)
    newer = duckdb.sql("""SELECT sum(regexp_matches(text, '(?i)rework rate')::int), sum(regexp_matches(text, '(?i)failed deployment recovery time')::int),
                                 sum((regexp_matches(text, '(?i)rework rate') AND regexp_matches(text, '(?i)change[ -]fail(?:ure)? rate'))::int)
                          FROM (SELECT DISTINCT sha, text FROM 'data/productivity/matched_texts/*.parquet')""").fetchall()[0]
    put("FcReworkN", n(newer[0])); put("FcFdrtN", n(newer[1])); put("FcReworkCfrN", n(newer[2]))
    import framework_content as FC
    put("FcWindow", str(FC.WINDOW))
    for k, nm in (("DORA", "Dora"), ("SPACE", "Space"), ("DevEx", "Devex"), ("Accelerate", "Accelerate")):
        put(f"Fc{nm}Pct", pct(d["frameworks"][k]["pct"])); put(f"Fc{nm}N", n(d["frameworks"][k]["files"]))
    put("FcFourN", n(d["four_keys"]["files"])); put("FcFourPct", pct(d["four_keys"]["pct"])); put("FcEliteN", str(d["elite"]["files"]))
    nc = d["near_copies"]
    for lab_, nm_ in (("t", "Target"), ("m", "Measure"), ("p", "Passing")):
        put(f"PurpVal{nm_}", str(round(d["by_purpose"][lab_]["with_value_pct"]))); put(f"PurpCopy{nm_}", str(round(100 - d["by_purpose"][lab_]["single_pct"])))
    put("FcGroups", n(nc["groups"])); put("FcGroupDora", pct(nc["dora_pct"])); put("FcGroupFour", pct(nc["four_pct"])); put("FcGroupTarget", pct(nc["target_pct"]))
    m = d["metrics"]
    keys = [m[k] for k in ("change failure rate", "deployment frequency", "lead time", "time to restore")]
    put("FcKeyMin", str(round(min(x["pct"] for x in keys)))); put("FcKeyMax", str(round(max(x["pct"] for x in keys))))
    put("FcKeyTargetMin", str(round(min(x["target_pct"] for x in keys)))); put("FcKeyTargetMax", str(round(max(x["target_pct"] for x in keys))))
    for k, nm in (("cycle time", "Cycle"), ("review or merge time", "Review"), ("developer satisfaction", "Satisf"), ("cognitive load", "Cognitive"), ("flow state", "Flow")):
        put(f"Fc{nm}Pct", pct(m[k]["pct"])); put(f"Fc{nm}Target", str(round(m[k]["target_pct"]))); put(f"Fc{nm}Measure", str(round(m[k]["measure_pct"])))
    v = d["values"]
    top = lambda k: dict(v[k]["top"])
    put("FcCfrValN", str(v["change failure rate"]["files"])); put("FcCfrFive", str(top("change failure rate")["<5%"]))
    put("FcCfrFifteen", str(top("change failure rate")["<15%"] + top("change failure rate")["0-15%"]))
    put("FcLeadValN", str(v["lead time"]["files"])); put("FcLeadHour", str(top("lead time")["<1hour"])); put("FcLeadDay", str(top("lead time")["<1day"]))
    put("FcRestoreValN", str(v["time to restore"]["files"])); put("FcRestoreHour", str(top("time to restore")["<1hour"]))
    put("FcDeployValN", str(v["deployment frequency"]["files"])); put("FcDeployDaily", str(top("deployment frequency")["daily"]))
    put("FcDeployDemand", str(top("deployment frequency")["on-demand"] + top("deployment frequency").get("multiple per day", 0)))
    label = {"change failure rate": "Change failure rate", "deployment frequency": "Deployment frequency", "lead time": "Lead time",
             "time to restore": "Time to restore (MTTR)", "code coverage": "Code coverage", "service level objective": "Service level objective",
             "cycle time": "Cycle time", "review or merge time": "Review or merge time", "velocity": "Velocity (team, sprint)",
             "developer satisfaction": "Developer satisfaction", "cognitive load": "Cognitive load", "flow state": "Flow state, focus time"}
    rows = [BS + "begin{tabular}{@{}lrrrr@{}}", BS + "toprule", " & & Agent & As a & Measuring" + end, "Metric & Skills & files & target & task" + end, BS + "midrule"]
    for k, e in sorted(m.items(), key=lambda kv: -kv[1]["files"]):
        rows.append(f"{label[k]} & {e['skills']:,} & {e['context']:,} & {round(e['target_pct'])}{BS}% & {round(e['measure_pct'])}{BS}%" + end)
    rows += [BS + "bottomrule",
             BS + "multicolumn{5}{@{}p{0.97" + BS + "columnwidth}@{}}{As a target: files in which the metric is a target for the agent's work. Measuring task: files whose task is to measure. Both by at least two of three model raters.}" + end,
             BS + "end{tabular}"]
    open(os.path.join(REPO, "paper", "tab_metrics.tex"), "w").write("\n".join(rows) + "\n")


def skill_kinds() -> None:
    """Kinds of skills that refer to a framework or metric, and action against mention (skill_types.py)."""
    d = json.load(open("data/productivity/skill_types.json"))
    for key, suf in (("all", ""), ("skills", "Sk"), ("context", "Ct")):
        put(f"PurpAct{suf}", pct(d[key]["act_pct"])); put(f"PurpMention{suf}", pct(d[key]["mention_pct"]))
        put(f"PurpAct{suf}N", n(d[key]["act"])); put(f"PurpMention{suf}N", n(d[key]["mention"]))
    for name, macro in (("git-workflow-and-versioning", "NameGitWorkflow"), ("deployment-pipeline-design", "NamePipelineDesign"),
                        ("deployment-engineer", "NameDeployEngineer"), ("cto-advisor", "NameCtoAdvisor")):
        put(macro, str(d["top_names"][name]["n"])); put(macro + "Mention", str(d["top_names"][name]["mention"]))
        put(macro + "Act", str(d["top_names"][name]["act"]))
    BS = chr(92)
    end = " " + BS + BS
    rows = [BS + "begin{tabular}{@{}lrrr@{}}", BS + "toprule", "Kind of skill (keywords in its name) & Skills & Acts & Mentions" + end, BS + "midrule"]
    for k, v in d["kinds"].items():
        rows.append(f"{k} & {v['n']} & {round(v['act_pct'])}{BS}% & {round(v['mention_pct'])}{BS}%" + end)
    rows += [BS + "midrule", f"All skills with a reference & {n(d['skills']['n'])} & {round(d['skills']['act_pct'])}{BS}% & {round(d['skills']['mention_pct'])}{BS}%" + end,
             BS + "bottomrule",
             BS + "multicolumn{4}{@{}p{0.97" + BS + "columnwidth}@{}}{Acts: the skill asks the agent to measure a metric or to work toward it. Mentions: the metric is a passing mention or knowledge listed for a role. Rows do not sum to 100" + BS + "% where the three models had no majority.}" + end,
             BS + "end{tabular}"]
    open(os.path.join(REPO, "paper", "tab_skillkinds.tex"), "w").write("\n".join(rows) + "\n")
    # the skill excerpts quoted in the paper are verbatim
    import pandas as pd
    texts = "\n".join(pd.read_parquet("data/productivity/matched_texts/skills.parquet").text)
    for quote in ("DORA research consistently shows trunk-based development correlates with high-performing engineering teams",
                  "Implement DORA and SPACE metrics",
                  "Green: daily, Yellow: weekly, Red: monthly or less",
                  "Deployment frequency, lead time, change failure rate, recovery time"):
        assert quote in texts, quote


def reference_context() -> None:
    """How the skills write the reference and in which repositories they are (reference_context.py)."""
    d = json.load(open("data/productivity/reference_context.json"))
    put("CtxLocated", n(d["located"]))
    for key, macro in (("list", "CtxList"), ("table", "CtxTable"), ("front_matter", "CtxFront"), ("code", "CtxCode")):
        put(macro, str(round(d["all"][key])))
    for key, macro in (("h_metrics", "CtxHeadMetrics"), ("w_duration", "CtxDuration"), ("w_target", "CtxTarget"), ("w_compute", "CtxCompute")):
        put(macro + "Act", str(round(d["action"][key]))); put(macro + "Men", str(round(d["mention"][key])))
    r = d["repositories"]
    put("RepoMedSkillsRef", str(round(r["with_reference"]["median_skills"]))); put("RepoMedSkillsOther", str(round(r["others"]["median_skills"])))
    put("RepoBigRef", str(round(r["with_reference"]["pct_50_or_more"]))); put("RepoBigOther", str(round(r["others"]["pct_50_or_more"])))
    put("RepoRefShare", pct(r["with_reference"]["median_pct_of_skills_with_ref"]))


def reference_origin() -> None:
    """Families of copied skills, READMEs of the repositories and what surrounds the reference (reference_origin.py)."""
    d = json.load(open("data/productivity/reference_origin.json"))
    c, o, r, a, x = d["copied"], d["own"], d["readme"], d["codes_action"], d["context"]
    put("FamN", n(d["families"])); put("FamOneOwner", n(d["families_one_owner"]))
    put("FamMidN", n(d["families"] - d["families_one_owner"] - c["families"]))
    put("FamCopiedN", str(c["families"])); put("FamCopiedMin", str(c["min_owners"]))
    put("FamCopiedRepos", n(c["repos"])); put("FamCopiedReposPct", str(round(c["repos_pct"])))
    put("FamCopiedAct", str(round(c["act_pct"]))); put("FamOwnAct", str(round(o["act_pct"])))
    put("FamOwnRepos", n(o["repos"]))
    put("ReadmeN", n(r["with_readme"])); put("ReadmeCopiedN", n(r["n_copied_only"])); put("ReadmeOwnN", n(r["n_own"]))
    put("ReadmeCopiedRefers", pct(r["refers_copied_only"])); put("ReadmeOwnRefers", str(round(r["refers_own"])))
    put("NearSourceAct", str(round(a["source"]))); put("NearScriptAct", str(round(a["script"])))
    put("NearFormulaAct", str(round(a["formula"]))); put("NearTiersAct", str(round(a["tiers"]))); put("NearReportAct", str(round(a["report"])))
    put("NearActN", n(d["codes_action_n"]))
    put("CtxReadmeN", n(x["with_readme"])); put("CtxReadmeRefers", str(round(x["readme_refers"])))
    cp, ow, ac, me = (d["compare"][k] for k in ("copied", "own", "action", "mention"))
    e, g, af, both = d["copies_edit"], d["guard_skills"], d["agent_files"], d["both"]
    tr, bf = d["tiers"], d["by_family"]
    put("TierSkills", n(tr["skills"])); put("TierYearPct", str(round(tr["state_year_pct"]))); put("TierCfrHigh", str(tr["cfr_15"])); put("TierCfrLow", str(tr["cfr_5"]))
    put("DescActFam", str(round(bf["action"]["in_description"]))); put("DescMenFam", str(round(bf["mention"]["in_description"])))
    put("CopyLocalN", n(e["one_owner_versions"])); put("CopyLocalSamePct", str(round(e["one_owner_same_pct"])))
    put("FamCopiedSkills", n(cp["n"])); put("FamOwnSkills", n(ow["n"]))
    put("CopySamePct", str(round(e["same_pct"]))); put("CopyNumbersChanged", str(e["numbers_changed"]))
    put("DescAct", str(round(ac["in_description"]))); put("DescMen", str(round(me["in_description"])))
    put("ManagerAct", str(round(ac["manager"]))); put("ManagerMen", str(round(me["manager"])))
    put("NearCommandAct", str(round(ac["command"]))); put("ReworkOwn", pct(ow["rework"]))
    put("GuardMisuse", str(round(g["misuse"]))); put("GuardInvent", str(round(g["invent"])))
    put("ProjReadmeN", n(af["project_repos"])); put("ProjReadmeRefers", str(round(af["project_readme_refers"])))
    put("DemandReadmeN", n(af["on_demand_repos"])); put("DemandReadmeRefers", str(round(af["on_demand_readme_refers"])))
    put("ProjMeasuringN", str(af["measuring_repos"])); put("ProjMeasuringTool", str(af["measuring_measures"]))
    put("DemandCopyOfSkill", str(round(af["on_demand_copy_of_skill"])))
    put("SkillRefWithFiles", n(both["skill_repos_with_agent_files"])); put("SkillRefAlsoFile", n(both["also_reference_in_agent_file"]))
    lo = [min(x[k] for x in d["stability"]) for k in ("repos_pct", "copied_act", "own_act")]
    hi = [max(x[k] for x in d["stability"]) for k in ("repos_pct", "copied_act", "own_act")]
    put("StableSpread", str(round(max(h - l for h, l in zip(hi, lo)) + 0.5)))
    rows = [("Families", str(c["families"]), n(d["families_one_owner"])), ("Distinct skills", n(cp["n"]), n(ow["n"])),
            ("Repositories", n(c["repos"]), n(o["repos"])),
            ("Reference is an action (\\%)", str(round(c["act_pct"])), str(round(o["act_pct"]))),
            ("Reference in the skill description (\\%)", str(round(cp["in_description"])), str(round(ow["in_description"]))),
            ("Performance tiers next to the reference (\\%)", str(round(cp["tiers"])), str(round(ow["tiers"]))),
            ("README of the repository refers to a metric (\\%)", pct(r["refers_copied_only"]), str(round(r["refers_own"])))]
    with open("paper/tab_origin.tex", "w") as fh:
        fh.write("\\begin{tabular}{lrr}\n\\toprule\n & Copied & One owner \\\\\n\\midrule\n")
        for row in rows:
            fh.write(" & ".join(row) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    texts = duckdb.sql("SELECT string_agg(text, ' ') FROM 'data/productivity/matched_texts/skills.parquet'").fetchall()[0][0]
    readmes = " ".join(pd.read_parquet("data/productivity/readmes/skills.parquet").readme.dropna())
    for quote in ("This directly protects two DORA metrics", "Calculate DORA metrics from git + deploy logs"):
        assert quote in texts, quote
    for quote in ("earn autonomy through measurable performance",):
        assert quote in readmes, quote
    # the two excerpts of the figure, each from one skill and in this order
    figure = {"a": ("### Trunk-Based Development (Recommended)",
                    "Keep `main` always deployable. Work in short-lived feature branches that merge back within 1-3 days.",
                    "DORA research consistently shows trunk-based development correlates with high-performing engineering teams."),
              "b": ('description: "Calculate DORA metrics from git + deploy logs"', "## Change Failure Rate", "```bash",
                    "# Reverts and hotfixes in last 30 days",
                    'git log --since="30 days ago" --oneline --grep="revert\\|hotfix\\|rollback" -i | wc -l',
                    "# vs total deploys", 'git tag --sort=-creatordate --after="30 days ago" | wc -l')}
    skills = pd.read_parquet("data/productivity/matched_texts/skills.parquet").text
    def in_order(text: str, lines: tuple) -> bool:
        at = 0
        for line in lines:
            at = text.find(line, at)
            if at < 0:
                return False
            at += len(line)
        return True

    for panel, lines in figure.items():
        assert any(in_order(t, lines) for t in skills), panel
    table = pd.read_csv("data/productivity/reference_skills.csv")
    assert len(table) == d["skills"] and table.sha.is_unique, len(table)


KIND_EXAMPLES = {  # one line with the reference, from the family of each kind that the most owners hold
    "Deployment, release and CI/CD": "Deployment Frequency - How often deployments occur",
    "Review and testing": "DORA metrics tracking for review effectiveness",
    "Engineering leadership": "See references/engineering_metrics.md for DORA metrics and the engineering health dashboard",
    "Metrics and developer experience": "You are a Developer Experience (DX) optimization specialist",
    "Retrospectives and planning": "Change Failure Rate: < 5%",
    "Incidents and reliability": "Path to production telemetry, incident reports, and DORA metrics",
}


BS = chr(92)


def reference_kinds() -> None:
    """Kinds of skill with a reference, one per family, with a line of the most widely held family (reference_origin.py)."""
    d = json.load(open("data/productivity/reference_origin.json"))
    texts = duckdb.sql("SELECT sha, text FROM 'data/productivity/matched_texts/skills.parquet'").df().set_index("sha").text
    tex = lambda v: v.replace("_", BS + "_").replace("%", BS + "%").replace("<", "$<$").replace("/", "/" + BS + "allowbreak ")  # a path may break after a slash
    small = [k for k in d["kinds"] if k["skills"] < 100 or k["kind"] == "Other"]  # one row for the small kinds and the unassigned skills
    rest = {"kind": "Other or unassigned", "skills": sum(k["skills"] for k in small), "act_pct": sum(k["skills"] * k["act_pct"] for k in small) / sum(k["skills"] for k in small)}
    kinds = sorted([k for k in d["kinds"] if k not in small], key=lambda k: -k["skills"]) + [rest]
    with open("paper/tab_kinds.tex", "w") as fh:
        fh.write(BS + "begin{tabular}{@{}p{2.25cm}rr>{" + BS + "raggedright" + BS + "arraybackslash}p{4.35cm}@{}}" + "\n" + BS + "toprule" + "\n")
        fh.write("Kind of skill & Skills & Action & Line with the reference " + BS * 2 + "\n" + BS + "midrule" + "\n")
        for k in kinds:
            example = KIND_EXAMPLES.get(k["kind"])
            if example:
                assert example in texts[k["top_sha"]].replace("*", "").replace("`", ""), (k["kind"], k["top_family"])
            cell = f"``{tex(example)}''" if example else "---"
            fh.write(f"{k['kind']} & {n(k['skills'])} & {round(k['act_pct'])}{BS}% & {cell} " + BS * 2 + "\n")
        fh.write(BS + "bottomrule" + "\n" + BS + "end{tabular}" + "\n")
    by = {k["kind"]: k for k in d["kinds"]}
    dep, lead, met = by["Deployment, release and CI/CD"], by["Engineering leadership"], by["Metrics and developer experience"]
    put("KindDeployPct", str(round(100 * dep["skills"] / d["skills"]))); put("KindDeployAct", str(round(dep["act_pct"])))
    put("KindDeployActCopied", str(round(dep["act_copied_pct"]))); put("KindDeployActOwn", str(round(dep["act_own_pct"])))
    put("KindLeadAct", str(round(lead["act_pct"]))); put("KindLeadActCopied", str(round(lead["act_copied_pct"]))); put("KindLeadActOwn", str(round(lead["act_own_pct"])))
    put("KindMetAct", str(round(met["act_pct"]))); put("KindMetActOwn", str(round(met["act_own_pct"])))
    put("KindOtherPct", str(round(100 * by["Other"]["skills"] / d["skills"])))
    ctx = " ".join(duckdb.sql("SELECT text FROM 'data/productivity/matched_texts/context.parquet'").df().text).replace("*", "")
    ctx = " ".join(ctx.split())
    for quote in ("label the fix PR so the weekly DORA report can compute change-failure rate / MTTR", "DORA: daily deploys, MTTR < 15 min, change failure rate < 1%"):
        assert quote in ctx, quote


def purpose_corrected() -> None:
    """Share of actions corrected by the labels of the second author (purpose_corrected.py)."""
    c = json.load(open("validation/llm/purpose/human/corrected.json"))["action"]["calibrated"]
    put("PurpActCorrected", pct(c["pct"])); put("PurpActCorrectedLo", pct(c["lo"])); put("PurpActCorrectedHi", pct(c["hi"]))


def reference_delivery() -> None:
    """Observed delivery of the repositories with a reference against matched repositories without one (reference_delivery.py)."""
    d = json.load(open("data/delivery/reference_summary.json"))
    sk, af = d["skills"], d["agent_files"]
    for key, g in (("Copied", sk["copied_only"]), ("OwnAct", sk["own_action"]), ("Proj", af["project"])):
        put(f"Del{key}N", n(g["matched"]))
        put(f"Del{key}Rel", str(round(100 * g["any_release"]["case"]))); put(f"Del{key}RelCtl", str(round(100 * g["any_release"]["control"])))
        put(f"Del{key}Fail", str(round(100 * g["failed_share"]["case"]))); put(f"Del{key}FailCtl", str(round(100 * g["failed_share"]["control"])))
        put(f"Del{key}Check", str(round(100 * g["any_check"]["case"]))); put(f"Del{key}CheckCtl", str(round(100 * g["any_check"]["control"])))
    for key, g in (("Copied", sk["copied_only"]), ("OwnAct", sk["own_action"])):
        lo, hi = (round(100 * g["any_release"][k]) for k in ("lo", "hi"))
        put(f"Del{key}RelLo", f"{lo:+d}".replace("-", "$-$").replace("+", "$+$")); put(f"Del{key}RelHi", f"{hi:+d}".replace("-", "$-$").replace("+", "$+$"))
    for g in list(sk.values()) + list(af.values()):  # the sentence of the paper: no group releases more, none fails less
        assert g["any_release"]["lo"] < 0 and g["failed_share"]["lo"] > -0.05, g


def write_macros() -> None:
    with open(OUTPUT, "w") as fh:
        fh.write("% generated by synthesis.py; do not edit by hand\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(f"{len(macros)} macros in {OUTPUT}")
    for k, v in macros.items():
        print(f"  {k:22} {v}")


if __name__ == "__main__":
    corpus_numbers()
    markers()
    productivity()
    corpus_table()
    topics_table()
    stats_macros()
    overlap()
    masking()
    model_raters()
    dimensions()
    practices()
    loose()
    purpose()
    framework_content()
    skill_kinds()
    reference_context()
    reference_origin()
    reference_delivery()
    purpose_corrected()
    reference_kinds()
    write_macros()
