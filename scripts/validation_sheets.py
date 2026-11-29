#!/usr/bin/env python3
"""
Draws the sample of pattern matches and of files with no match, and builds
sheets for two human raters. The paper does not use these sheets: the items
were labelled by three language models (validation_items.py, which reuses
the draw and the constants of this module).

  precision  a simple random sample of the matches of the patterns that the
             paper counts (metric names and framework names, both datasets).
             The raters judge whether the highlighted term is used with the
             meaning of its pattern. Size: Cochran's formula for a finite
             population, 95% confidence and 5% margin.
  recall     a random sample of files that match no pattern at all, 100 per
             dataset, drawn from the SHA-prefix sample of each one. The
             raters judge whether the file talks about measuring software
             development work in other words.

Each rater gets a copy with the same rows in a different order. The sheets
carry no label from anyone. Agreement and the estimates are computed by
validation_results.py once both copies of a sheet are complete.
The script refuses to overwrite a sheet that already has labels.

Output: validation/{precision,recall}_rater_{A,B}.xlsx
Usage: python scripts/validation_sheets.py   (run from the repository root)
"""
from __future__ import annotations

import glob
import math
import os
import re

import duckdb
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

import lexicon
from corpus_pass import MENTIONS
from productivity import MENTION_EXCLUDED, OCCURRENCES, STRICT
from vocabulary import q

OUT = "validation"
SEED = 2027
RECALL_PER_CORPUS = 100
MAX_CHARS = 6000
MEANING = {
    "lead_time": "lead time for changes: time from commit to production (DORA)",
    "change_fail": "change failure rate: share of deployments that fail (DORA)",
    "integration": "time to merge pull requests, as a statistic (SPACE)",
    "knowledge_friction": "manual steps to deploy / time to get answers (DevEx)",
    "dora": "the DORA software delivery metrics, research or report",
    "space": "the SPACE framework of developer productivity",
    "devex": "the DevEx framework (feedback loops, cognitive load, flow state)",
}
CRITERION_METRIC = ("y if the highlighted term is this metric of software delivery, even if only named in a list; "
                    "n if it has another sense, is about another domain, or you are in doubt")
CRITERION_FRAMEWORK = ("y if the snippet refers to this framework; n if it is something else with the same name, "
                       "or you are in doubt")
CRITERION_RECALL = ("y if the file talks about measuring the work of developing or delivering software "
                    "(a metric, a target, a productivity framework), in any words; n otherwise or in doubt")


def mark(snippet: str, rx: str) -> str:
    t = re.sub(r"\s+", " ", str(snippet)).strip()
    m = re.search(rx, t)
    return t if not m else f"{t[:m.start()]}>>>{m.group(0)}<<<{t[m.end():]}"


def py_regex(rx: str) -> str:
    return rx  # the RE2 patterns used here are valid Python regular expressions


def matches() -> pd.DataFrame:
    """Every (text, pattern) match that the paper counts, with its stored snippet."""
    rows = []
    for corpus in ("skills", "context"):
        con = duckdb.connect()
        con.sql("SET threads = 2"); con.sql("SET memory_limit = '1GB'")
        con.sql(f"CREATE TABLE oc AS SELECT DISTINCT sha FROM read_parquet({q(OCCURRENCES[corpus])})")
        for it in lexicon.items(corpus):
            k = it["key"]
            d = con.sql(f"""SELECT DISTINCT sha, snippet_{k} AS snippet
                            FROM read_parquet({q(f'data/vocabulary/{corpus}/partials/*.parquet')})
                            WHERE {k} AND sha IN (SELECT sha FROM oc)""").df()
            rx = "(?i)\\b(?:" + it["pattern"] + ")\\b"
            rows += [{"corpus": corpus, "kind": "metric named", "item": k, "sha": s, "snippet": mark(t, rx)}
                     for s, t in zip(d.sha, d.snippet)]
        for k in ("dora", "space", "devex"):
            if k in MENTION_EXCLUDED.get(corpus, {}):
                continue
            strict = f"AND regexp_matches(snippet_{k}, {q(STRICT[k])})" if k in STRICT else ""
            d = con.sql(f"""SELECT DISTINCT sha, snippet_{k} AS snippet
                            FROM read_parquet({q(f'data/{corpus}/mentions/*.parquet')})
                            WHERE {k} {strict} AND sha IN (SELECT sha FROM oc)""").df()
            rx = py_regex(STRICT.get(k, MENTIONS[k]))
            rows += [{"corpus": corpus, "kind": "framework cited", "item": k, "sha": s, "snippet": mark(t, rx)}
                     for s, t in zip(d.sha, d.snippet)]
    return pd.DataFrame(rows)


def unmatched() -> pd.DataFrame:
    """Files with no pattern match at all, from the SHA-prefix sample of each dataset."""
    rows = []
    for corpus in ("skills", "context"):
        con = duckdb.connect()
        con.sql("SET threads = 2"); con.sql("SET memory_limit = '1GB'")
        hit = set(pd.read_parquet(f"data/productivity/shas_any_{corpus}.parquet").sha)
        files = sorted(glob.glob(f"data/{corpus}/sample/*.parquet"))
        ids = con.sql(f"""SELECT DISTINCT sha FROM read_parquet({q(f'data/{corpus}/sample/*.parquet')})
                          WHERE sha IN (SELECT DISTINCT sha FROM read_parquet({q(OCCURRENCES[corpus])}))""").df()
        ids = ids[~ids.sha.isin(hit)].sort_values("sha").sample(n=RECALL_PER_CORPUS, random_state=SEED)
        con.register("pick", ids)
        d = con.sql(f"""SELECT sha, any_value(text) AS text FROM read_parquet({q(f'data/{corpus}/sample/*.parquet')})
                        WHERE sha IN (SELECT sha FROM pick) GROUP BY sha""").df()
        assert len(d) == RECALL_PER_CORPUS and files
        for s, t in zip(d.sha, d.text):
            t = str(t)
            rows.append({"corpus": corpus, "sha": s, "chars": len(t),
                         "text": t[:MAX_CHARS] + ("\n[... cut at 6,000 characters]" if len(t) > MAX_CHARS else "")})
    return pd.DataFrame(rows)


def write(d: pd.DataFrame, path: str, text_col: str, title: str) -> None:
    if os.path.exists(path):
        assert pd.read_excel(path)["answer_y_n"].isna().all(), f"{path} already has labels; not overwriting"
    d = d.copy()
    d["answer_y_n"], d["note"] = "", ""
    wb = Workbook()
    ws = wb.active
    ws.title = title
    ws.append(list(d.columns))
    for row in d.itertuples(index=False):
        ws.append(list(row))
    cols = list(d.columns)
    col = cols.index("answer_y_n") + 1
    for line in ws.iter_rows(min_row=2):
        for c in line:
            if isinstance(c.value, str) and c.value.startswith("="):
                c.data_type = "s"
            c.alignment = Alignment(wrap_text=True, vertical="top")
        n = len(str(line[cols.index(text_col)].value))
        ws.row_dimensions[line[0].row].height = min(400, max(130, 17 * math.ceil(n / 110)))
        ws.cell(line[0].row, col).fill = PatternFill("solid", fgColor="FFF2A8")
        ws.cell(line[0].row, cols.index(text_col) + 1).font = Font(size=13)
    for c in ws[1]:
        c.font = Font(bold=True)
    dv = DataValidation(type="list", formula1='"y,n"', allow_blank=True)
    ws.add_data_validation(dv)
    letter = ws.cell(1, col).column_letter
    dv.add(f"{letter}2:{letter}{len(d) + 1}")
    widths = {"id": 6, "corpus": 10, "kind": 16, "item": 18, "meaning": 34, "criterion": 44, "chars": 8,
              text_col: 120, "answer_y_n": 12, "note": 24}
    for i, name in enumerate(cols):
        ws.column_dimensions[ws.cell(1, i + 1).column_letter].width = widths.get(name, 12)
    ws.freeze_panes = "A2"
    wb.save(path)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    m = matches()
    n0 = 1.96 ** 2 * 0.25 / 0.05 ** 2
    n = math.ceil(n0 / (1 + (n0 - 1) / len(m)))
    s = m.sort_values(["corpus", "item", "sha"]).sample(n=n, random_state=SEED).reset_index(drop=True)
    s.insert(0, "id", range(1, n + 1))
    s["meaning"] = s["item"].map(MEANING)
    s["criterion"] = [CRITERION_METRIC if k == "metric named" else CRITERION_FRAMEWORK for k in s["kind"]]
    s = s[["id", "corpus", "kind", "item", "meaning", "criterion", "snippet", "sha"]]
    print(f"precision: {n} of {len(m)} matches; {s.kind.value_counts().to_dict()}; {s.corpus.value_counts().to_dict()}")
    u = unmatched()
    u.insert(0, "id", range(1, len(u) + 1))
    u["criterion"] = CRITERION_RECALL
    u = u[["id", "corpus", "criterion", "chars", "text", "sha"]]
    print(f"recall: {len(u)} files with no match; median length {int(u.chars.median())} characters")
    for rater, seed in (("A", 1), ("B", 2)):
        write(s.sample(frac=1, random_state=seed).drop(columns="sha"),
              os.path.join(OUT, f"precision_rater_{rater}.xlsx"), "snippet", "precision")
        write(u.sample(frac=1, random_state=seed).drop(columns="sha"),
              os.path.join(OUT, f"recall_rater_{rater}.xlsx"), "text", "recall")
    s[["id", "corpus", "kind", "item", "sha"]].to_csv(os.path.join(OUT, "precision_sample.csv"), index=False)
    u[["id", "corpus", "sha", "chars"]].to_csv(os.path.join(OUT, "recall_sample.csv"), index=False)


if __name__ == "__main__":
    main()
