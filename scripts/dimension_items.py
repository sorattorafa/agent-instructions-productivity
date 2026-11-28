#!/usr/bin/env python3
"""
Items for the pilot of the productivity-dimension coding: a random draw of
distinct contents from the SHA-prefix sample of each dataset, the same number
per artifact, each text cut at MAX_CHARS. E-mail addresses and strings with
the format of access tokens are redacted before the text leaves the machine.

Outputs: dimensions/<run>/items.jsonl  ({"id", "text"})
         dimensions/<run>/items.csv    (id, corpus, sha, chars, in_dataset)
in_dataset is false when the only files with that content were removed by
name_filter.py; those items are coded and left out of the results.
Usage: python scripts/dimension_items.py [n_per_artifact]   (from the repository root)
"""
from __future__ import annotations

import json
import os
import sys

import duckdb
import pandas as pd

from validation_items import OCCURRENCES, mask

OUT = os.path.join("dimensions", os.environ.get("DIMENSION_RUN", "final"))
SEED = {"pilot": 2031}.get(os.environ.get("DIMENSION_RUN", "final"), 2032)
MAX_CHARS = 6000 if os.environ.get("DIMENSION_RUN") == "pilot" else 20000
CHUNK_BYTES = 200_000  # size of the slices given to each agent run


def main(n: int) -> None:
    os.makedirs(OUT, exist_ok=True)
    con = duckdb.connect()
    con.sql("SET threads = 2"); con.sql("SET memory_limit = '1GB'")
    pilot = os.path.join("dimensions", "pilot", "items.csv")
    used = set(pd.read_csv(pilot).sha) if OUT != os.path.dirname(pilot) and os.path.exists(pilot) else set()
    rows = []
    for corpus in ("skills", "context"):
        shas = con.sql(f"SELECT DISTINCT sha FROM read_parquet('data/{corpus}/sample/*.parquet') ORDER BY sha").df()
        shas = shas[~shas.sha.isin(used)]  # files of the pilot shaped the codebook and are left out
        pick = shas.sample(n=n, random_state=SEED).assign(corpus=corpus)
        con.register("pick", pick)
        t = con.sql(f"""SELECT sha, any_value(text) AS text FROM read_parquet('data/{corpus}/sample/*.parquet')
                        WHERE sha IN (SELECT sha FROM pick) GROUP BY sha""").df()
        rows.append(pick.merge(t, on="sha"))
    u = pd.concat(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)  # artifacts interleaved
    u["id"] = range(1, len(u) + 1)
    u["chars"] = u.text.str.len()
    lines = []
    with open(os.path.join(OUT, "items.jsonl"), "w") as f:
        for r in u.itertuples():
            t = str(r.text)
            t = t[:MAX_CHARS] + (f"\n[... cut at {MAX_CHARS:,} characters]" if len(t) > MAX_CHARS else "")
            lines.append(json.dumps({"id": int(r.id), "text": mask(t)}, ensure_ascii=False) + "\n")
        f.writelines(lines)
    os.makedirs(os.path.join(OUT, "chunks"), exist_ok=True)
    k, size, part = 0, 0, []
    for line in lines + [None]:
        if line is None or (part and size + len(line.encode()) > CHUNK_BYTES):
            open(os.path.join(OUT, "chunks", f"items_{k:03d}"), "w").writelines(part)
            k, size, part = k + 1, 0, []
        if line is not None:
            part.append(line); size += len(line.encode())
    print(f"{k} chunks")
    kept = set()
    for corpus in ("skills", "context"):
        con.register("s", u[u.corpus == corpus][["sha"]])
        kept |= set(con.sql(f"SELECT sha FROM s WHERE sha IN (SELECT DISTINCT sha FROM read_parquet('{OCCURRENCES[corpus]}'))").df().sha)
    u["in_dataset"] = u.sha.isin(kept)
    u[["id", "corpus", "sha", "chars", "in_dataset"]].to_csv(os.path.join(OUT, "items.csv"), index=False)
    print(f"{len(u)} items in {OUT}; median chars {int(u.chars.median())}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if sys.argv[1:] else 100)
