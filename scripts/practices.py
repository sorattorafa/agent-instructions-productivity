#!/usr/bin/env python3
"""
Observable indicators of delivery practices in skills and context files.

An indicator is a pattern for something a file states literally: the name of
a test runner, a lint command, a rule about commits. Nothing is interpreted;
a file has the indicator when the pattern matches its text, code blocks
included (commands are usually written there). Each indicator is tied to the
practice of DevEx, SPACE or DORA that it puts into operation (PRACTICES).

  python scripts/practices.py sample    the SHA-prefix sample of each dataset
                                        (data/<corpus>/sample, drawn by corpus_pass.py)
  python scripts/practices.py census_context
                                        every distinct content of the context-file dataset
  python scripts/practices.py census_skills
                                        every distinct skill of GitSkills (remote, resumes)

Outputs in data/practices/:
  flags_<corpus>.parquet  sha and one boolean per indicator
  summary.csv             share of distinct files with each indicator, per dataset,
                          with Wilson 95% intervals
  by_target.csv           the same per context file type
  snippets.csv            up to SNIPPETS random matches per indicator and dataset,
                          with 200 characters of context, to check precision
Usage: run from the repository root.
"""
from __future__ import annotations

import os
import sys

import duckdb
import pandas as pd

from statistical_tests import wilson

OUT = "data/practices"
SNIPPETS = 60
SEED = 2027
# RE2 syntax. (?i) only where case does not carry meaning.
RUNNER = r"(?:npm|pnpm|yarn|bun|npx|make|just|task|uv run|poetry run|composer|rake|mix|nx|turbo)"
INDICATORS = {
    # feedback loops (DevEx): a check that returns a result about the change
    "test_command": r"(?i:\b(?:pytest|py\.test|unittest|jest|vitest|mocha|phpunit|rspec|playwright test|cypress run|ctest"
                    r"|(?:cargo|go|mvn|dotnet|deno|swift|flutter|bun|mix|rails|rake|zig|forge|sbt|lein) test"
                    r"|\./gradlew [a-z:]*test|gradle [a-z:]*test|" + RUNNER + r" (?:run )?test(?:s|:[\w:-]+)?)\b)",
    "lint_command": r"(?i:\b(?:eslint|ruff|flake8|pylint|prettier|golangci-lint|clippy|rubocop|shellcheck|stylelint|ktlint"
                    r"|swiftlint|checkstyle|rustfmt|gofmt|biome (?:check|lint|format)|black (?:\.|--|[\w/]+\.py)|go vet|cargo fmt"
                    r"|mix format|" + RUNNER + r" (?:run )?(?:lint|format|fmt)(?::[\w:-]+)?)\b)",
    "type_check": r"(?i:\b(?:tsc(?: --noEmit| -b| --build)?|mypy|pyright|cargo check|type[- ]?check(?:s|ing|er)?|"
                  + RUNNER + r" (?:run )?(?:typecheck|type-check|check-types|tsc))\b)",
    "build_command": r"(?i:\b(?:(?:cargo|go|dotnet|swift|zig|docker|forge) build|mvn (?:clean )?(?:package|install|compile|verify)"
                     r"|\./gradlew [a-z:]*(?:build|assemble)|gradle [a-z:]*build|cmake --build|"
                     + RUNNER + r" (?:run )?build(?::[\w:-]+)?)\b)",
    # quality safeguards (DORA change failure rate): a gate before the change is delivered
    "ci": r"(?i:\b(?:github actions?|gitlab[- ]ci|circleci|jenkins(?:file)?|ci/cd|ci pipeline|continuous integration)\b)"
          r"|\.github/workflows|\bCI\b",
    "pre_commit_hook": r"(?i:\bpre-commit (?:hooks?|install|run|config|framework)\b|\.pre-commit-config|\.husky\b|\bhusky (?:hooks?|install)\b"
                       r"|\b(?:lint-staged|lefthook|git hooks?|commit-msg hook)\b)",
    "coverage_threshold": r"(?i:\b(?:test|code|line|branch|unit|statement)[- ]coverage\b[^.\n]{0,40}\b\d{2,3} ?%"
                          r"|\b\d{2,3} ?%\+? (?:test |code |line |branch |unit |statement )coverage\b"
                          r"|\bcoverage (?:threshold|minimum|target|requirement|gate)\b[^.\n]{0,30}\b\d{2,3} ?%)",
    # delivery flow (DORA lead time, deployment frequency): how a change travels
    "pull_request": r"(?i:\b(?:pull requests?|merge requests?|gh pr)\b)|\bPRs?\b",
    "branch_rule": r"(?i:\b(?:feature branch(?:es)?|branch nam(?:e|ing)|git (?:checkout|switch) -[bc]\b|never (?:commit|push) (?:directly )?to (?:main|master)"
                   r"|(?:protected|default|main|master) branch))",
    "release_deploy": r"(?i:\b(?:semantic versioning|semver|release notes?|git tag|npm publish|cargo publish|(?:vercel|netlify|fly|firebase|wrangler|kubectl|helm|terraform) "
                      r"(?:deploy|apply|upgrade|install|--prod)|deploy(?:ed|ing|s)? to (?:prod(?:uction)?|staging))\b)",
    # communication (SPACE): what is recorded for other people
    "commit_message": r"(?i:\bconventional commits?\b|\bcommit messages?\b)|[`\"'](?:feat|fix|chore)(?:\([\w ./-]+\))?!?: |\b(?:feat|fix|chore)\([\w./-]+\)!?: ",
    "changelog": r"(?i:\bchangelog\b)|\bCHANGES\.md\b",
    # flow (DevEx): when the agent may proceed alone
    "approval_gate": r"(?i:\b(?:do not|don't|never|must not) (?:commit|push|merge|deploy|delete|force[- ]push)\b[^.\n]{0,60}\b(?:without|unless|until)\b"
                     r"[^.\n]{0,40}\b(?:ask\w*|approv\w+|permission|confirm\w*|explicit\w*|user|told|instructed|requested)\b"
                     r"|\b(?:ask|confirm with|check with) (?:the user|me|the human|for (?:approval|permission|confirmation)) (?:first|before)\b"
                     r"|\bwait for (?:(?:the )?user(?:'s)? |explicit |my |human )(?:approval|confirmation)\b|\bwait for approval\b)",
}
PRACTICES = {
    "test_command": "feedback loops (DevEx)", "lint_command": "feedback loops (DevEx)", "type_check": "feedback loops (DevEx)",
    "build_command": "feedback loops (DevEx)", "ci": "quality safeguards (DORA change failure rate)",
    "pre_commit_hook": "quality safeguards (DORA change failure rate)", "coverage_threshold": "quality safeguards (DORA change failure rate)",
    "pull_request": "delivery flow (DORA lead time)", "branch_rule": "delivery flow (DORA lead time)",
    "release_deploy": "delivery flow (DORA deployment frequency)", "commit_message": "communication (SPACE)",
    "changelog": "communication (SPACE)", "approval_gate": "flow (DevEx)",
}
GROUPS = {"any_check": ["test_command", "lint_command", "type_check", "build_command"],
          "any_indicator": list(INDICATORS)}


def lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def sample() -> None:
    os.makedirs(OUT, exist_ok=True)
    con = duckdb.connect(); con.sql("SET memory_limit='3GB'"); con.sql("SET threads=2")
    summary, by_target, snippets = [], [], []
    for corpus in ("skills", "context"):
        src = f"data/{corpus}/sample/*.parquet"
        cols = ", ".join(f"regexp_matches(text, {lit(rx)}) AS {k}" for k, rx in INDICATORS.items())
        con.sql(f"CREATE OR REPLACE TABLE f AS SELECT sha, {cols} FROM read_parquet('{src}')")
        if corpus == "context":  # keep the contents that the dataset holds (name filter)
            con.sql("DELETE FROM f WHERE sha NOT IN (SELECT DISTINCT sha FROM 'data/context_occurrences.parquet')")
        for g, members in GROUPS.items():
            con.sql(f"ALTER TABLE f ADD COLUMN {g} BOOLEAN"); con.sql(f"UPDATE f SET {g} = " + " OR ".join(members))
        con.sql(f"COPY f TO '{OUT}/flags_{corpus}.parquet' (FORMAT parquet)")
        d = con.sql("SELECT * FROM f").df()
        for k in list(INDICATORS) + list(GROUPS):
            y, n = int(d[k].sum()), len(d); lo, hi = wilson(y, n)
            summary.append({"corpus": corpus, "indicator": k, "practice": PRACTICES.get(k, ""), "files": n, "with": y,
                            "pct": 100 * y / n, "lo": 100 * lo, "hi": 100 * hi})
        if corpus == "context":
            t = con.sql("SELECT o.target, f.* EXCLUDE (sha) FROM f JOIN (SELECT DISTINCT target, sha FROM 'data/context_occurrences.parquet') o USING (sha)").df()
            for target, g in t.groupby("target"):
                by_target.append({"target": target, "files": len(g), **{k: 100 * g[k].mean() for k in list(INDICATORS) + list(GROUPS)}})
        for k, rx in INDICATORS.items():
            s = con.sql(f"""SELECT sha, regexp_extract(text, {lit('(?s).{0,200}(?:' + rx + ').{0,200}')}) AS snippet,
                                   regexp_extract(text, {lit(rx)}) AS matched
                            FROM read_parquet('{src}') WHERE sha IN (SELECT sha FROM f WHERE {k})
                            ORDER BY hash(sha || '{SEED}') LIMIT {SNIPPETS}""").df()
            s.insert(0, "indicator", k); s.insert(0, "corpus", corpus); snippets.append(s)
    pd.DataFrame(summary).to_csv(f"{OUT}/summary.csv", index=False)
    pd.DataFrame(by_target).to_csv(f"{OUT}/by_target.csv", index=False)
    pd.concat(snippets).to_csv(f"{OUT}/snippets.csv", index=False)
    w = pd.DataFrame(summary).pivot(index="indicator", columns="corpus", values="pct").loc[list(INDICATORS) + list(GROUPS)]
    print(w.round(1).to_string())


def census_context() -> None:
    """Every distinct content of the context-file dataset, from the local copy of the
    release (release/texts/part-*.parquet, built by export_dataset.py)."""
    import glob
    os.makedirs(f"{OUT}/census_context", exist_ok=True)
    con = duckdb.connect(); con.sql("SET memory_limit='3GB'"); con.sql("SET threads=2")
    cols = ", ".join(f"regexp_matches(text, {lit(rx)}) AS {k}" for k, rx in INDICATORS.items())
    for f in sorted(glob.glob("release/texts/part-*.parquet")):
        out = f"{OUT}/census_context/{os.path.basename(f)}"
        if os.path.exists(out):
            continue
        con.sql(f"COPY (SELECT sha, {cols} FROM read_parquet('{f}')) TO '{out}.tmp' (FORMAT parquet)")
        os.rename(out + ".tmp", out)
        print(os.path.basename(f), flush=True)
    any_check = " OR ".join(GROUPS["any_check"]); any_ind = " OR ".join(GROUPS["any_indicator"])
    d = con.sql(f"""SELECT count(*) AS files, {', '.join(f'100.0 * avg({k}::int) AS {k}' for k in INDICATORS)},
                           100.0 * avg(({any_check})::int) AS any_check, 100.0 * avg(({any_ind})::int) AS any_indicator
                    FROM '{OUT}/census_context/*.parquet'""").df()
    d.T.to_csv(f"{OUT}/census_context_summary.csv", header=["value"])
    print(d.T.round(2).to_string())


def census_skills() -> None:
    """Every distinct skill of GitSkills (dedup_primary = 1), read from the Hugging Face
    mirror at the revision used in the paper. Resumes if interrupted."""
    import time
    from huggingface_hub import HfApi
    from vocabulary import CORPORA
    rev = "ebab174"
    cfg = CORPORA["skills"]
    os.makedirs(f"{OUT}/census_skills", exist_ok=True)
    files = sorted(x.rfilename for x in HfApi().dataset_info(cfg["repo"], revision=rev).siblings
                   if x.rfilename.startswith(cfg["prefix"]) and x.rfilename.endswith(".parquet"))
    con = duckdb.connect(); con.sql("SET memory_limit='3GB'"); con.sql("SET threads=2")
    cols = ", ".join(f"regexp_matches({cfg['text']}, {lit(rx)}) AS {k}" for k, rx in INDICATORS.items())
    for i, f in enumerate(files):
        out = f"{OUT}/census_skills/{i:03d}.parquet"
        if os.path.exists(out):
            continue
        for attempt in range(6):
            try:
                con.sql(f"""COPY (SELECT {cfg['sha']} AS sha, {cols} FROM 'hf://datasets/{cfg['repo']}@{rev}/{f}'
                                  WHERE {cfg['filter']} AND {cfg['text']} IS NOT NULL) TO '{out}.tmp' (FORMAT parquet)""")
                os.rename(out + ".tmp", out)
                print(time.strftime("%H:%M:%S"), i + 1, len(files), flush=True)
                break
            except duckdb.Error as e:
                print("retry", i, str(e)[:150], flush=True); time.sleep(30 * (attempt + 1))
        else:
            sys.exit("failed; run again to resume")
    any_check = " OR ".join(GROUPS["any_check"]); any_ind = " OR ".join(GROUPS["any_indicator"])
    d = con.sql(f"""SELECT count(*) AS files, count(DISTINCT sha) AS distinct_sha, {', '.join(f'100.0 * avg({k}::int) AS {k}' for k in INDICATORS)},
                           100.0 * avg(({any_check})::int) AS any_check, 100.0 * avg(({any_ind})::int) AS any_indicator
                    FROM '{OUT}/census_skills/*.parquet'""").df()
    d.T.to_csv(f"{OUT}/census_skills_summary.csv", header=["value"])
    print(d.T.round(2).to_string())


if __name__ == "__main__":
    modes = {"sample": sample, "census_context": census_context, "census_skills": census_skills}
    if len(sys.argv) < 2 or sys.argv[1] not in modes:
        sys.exit(__doc__)
    modes[sys.argv[1]]()
