#!/usr/bin/env python3
"""
Model rater for the productivity-dimension coding: sends dimensions/CODEBOOK.md,
unchanged, and the items to a model through its API, in batches. The model
never sees the labels of another rater.

Inputs:  dimensions/CODEBOOK.md, dimensions/<run>/items.jsonl
Outputs: dimensions/<run>/<provider>/labels.json  ([{"id": .., "SW": "y"|"n", ...}])
         dimensions/<run>/<provider>/run.json      (model id, batch size, date)
The run folder is the environment variable DIMENSION_RUN (default: final).
Keys: GEMINI_API_KEY or ~/.config/gemini/key; OPENAI_API_KEY or ~/.config/openai/key.
Usage: python scripts/dimension_rater.py gemini|openai [model]   (resumes if interrupted)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SRC = os.path.join("dimensions", os.environ.get("DIMENSION_RUN", "final"))
CODES = ["SW", "FB", "CL", "FL", "QS", "DL", "CO", "ME"]
MODELS = {"gemini": "gemini-3.5-flash", "openai": "gpt-5.5-2026-04-23"}
BATCH = 5
WORKERS = 6


def key(provider: str) -> str:
    k = os.environ.get(f"{provider.upper()}_API_KEY")
    return k or open(os.path.expanduser(f"~/.config/{provider}/key")).read().strip()


def request(provider: str, model: str, text: str) -> urllib.request.Request:
    if provider == "gemini":
        body = {"contents": [{"role": "user", "parts": [{"text": text}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        head = {"Content-Type": "application/json", "x-goog-api-key": key(provider)}
    else:
        body = {"model": model, "messages": [{"role": "user", "content": text}]}
        url = "https://api.openai.com/v1/chat/completions"
        head = {"Content-Type": "application/json", "Authorization": f"Bearer {key(provider)}"}
    return urllib.request.Request(url, data=json.dumps(body).encode(), headers=head)


def ask(provider: str, model: str, text: str) -> list[dict]:
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request(provider, model, text), timeout=600) as r:
                d = json.load(r)
            t = (d["candidates"][0]["content"]["parts"][0]["text"] if provider == "gemini"
                 else d["choices"][0]["message"]["content"]).strip()
            return json.loads(t[t.index("["):t.rindex("]") + 1])
        except urllib.error.HTTPError as e:
            print(f"  HTTP {e.code} (attempt {attempt + 1})", flush=True)
            if e.code not in (429, 500, 502, 503):
                raise
            time.sleep(40 * (attempt + 1))
        except (KeyError, ValueError, TimeoutError) as e:
            print(f"  bad answer (attempt {attempt + 1}): {type(e).__name__}", flush=True)
            time.sleep(10)
    return []


def main(provider: str, model: str) -> None:
    out = os.path.join(SRC, provider)
    os.makedirs(out, exist_ok=True)
    codebook = open(os.path.join("dimensions", "CODEBOOK.md")).read()
    items = [json.loads(l) for l in open(os.path.join(SRC, "items.jsonl"))]
    path = os.path.join(out, "labels.json")
    done = {r["id"]: r for r in json.load(open(path))} if os.path.exists(path) else {}
    todo = [i for i in items if i["id"] not in done]
    groups = [todo[k:k + BATCH] for k in range(0, len(todo), BATCH)]
    lock = threading.Lock()

    def work(group: list[dict]) -> None:
        text = (codebook + "\n\n---\n\nCode the items below. Items, one JSON object per line:\n\n"
                + "\n".join(json.dumps(i, ensure_ascii=False) for i in group))
        ids = {i["id"] for i in group}
        for attempt in range(4):  # a batch whose answer is incomplete is asked again
            ans = {int(a["id"]): {"id": int(a["id"]), **{c: str(a.get(c, "")).strip().lower()[:1] for c in CODES}}
                   for a in ask(provider, model, text) if isinstance(a, dict) and "id" in a}
            if set(ans) == ids and all(v[c] in ("y", "n") for v in ans.values() for c in CODES):
                break
            print(f"  incomplete answer for batch starting at id {group[0]['id']} (attempt {attempt + 1})", flush=True)
        else:
            print(f"  batch starting at id {group[0]['id']} left for the next run", flush=True)
            return
        for v in ans.values():  # the software code decides the others
            if v["SW"] == "n":
                v.update({c: "n" for c in CODES})
        with lock:
            done.update(ans)
            json.dump([done[i] for i in sorted(done)], open(path, "w"))
            print(f"{time.strftime('%H:%M:%S')} {len(done)}/{len(items)}", flush=True)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, groups))
    if len(done) < len(items):
        sys.exit(f"{len(items) - len(done)} items without labels; run again to resume")
    json.dump({"model": model, "batch": BATCH, "workers": WORKERS, "date": time.strftime("%Y-%m-%d")},
              open(os.path.join(out, "run.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    p = sys.argv[1]
    main(p, sys.argv[2] if sys.argv[2:] else MODELS[p])
