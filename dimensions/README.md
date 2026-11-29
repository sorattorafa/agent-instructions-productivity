# Productivity dimensions that the instructions act on (RQ2)

A codebook (`CODEBOOK.md`) defines eight codes: whether a file is about
developing software, six dimensions taken from DevEx, SPACE and DORA, and
whether the file mentions measuring the work. Three language models of
different vendors coded the files, each alone and with the same codebook.
Two people coded 120 of the final files as a check (see below).

| Folder | Codebook | Files | Use |
|---|---|---|---|
| `pilot/` | version 0 (`pilot/CODEBOOK_v0.md`) | 200 | first draft; the raters' notes on unclear cases led to version 1 |
| `retest/` | version 1 | the same 200 | check that agreement improved |
| `final/` | version 1, unchanged | 2,000 other files | results reported in the paper |

In every folder: `items.jsonl` (id and text), `items.csv` (id, corpus, sha,
chars, in_dataset), one folder of labels per rater with `run.json` (model),
and `summary.json`. Texts are cut at 6,000 characters in `pilot/` and
`retest/` and at 20,000 in `final/` (5.1% of the files).
E-mail addresses and strings with the format of access tokens are replaced
by `<redacted>`. `in_dataset` is false for 55 sampled contents whose only files
were removed by the name filter of the dataset; they were coded and are left
out of the results, which leaves 1,000 skills and 945 context files.

The texts come from public repositories and are untrusted: some contain
instructions aimed at whatever reads them. The raters only return labels.

| Rater | Model | How it was run |
|---|---|---|
| `claude/` | `claude-opus-5-5` | agent runs, one per slice of `items.jsonl`, with the task text of `_agent_task.txt` |
| `gemini/` | `gemini-3.5-flash` | `scripts/dimension_rater.py gemini`, temperature 0 |
| `openai/` | `gpt-5.5-2026-04-23` | `scripts/dimension_rater.py openai` |

## Results of `final/`

Share of files that received the code from at least two of the three raters
(`scripts/dimension_agreement.py`). The six dimensions are given among the
files about software development (585 skills and 806 context files), with
Fleiss' kappa between the three models on those files.

| Code | Meaning | Skills | Context files | Kappa |
|---|---|---|---|---|
| CL | cognitive load | 64.1% | 89.2% | 0.57 |
| FB | feedback loops | 47.4% | 49.8% | 0.70 |
| QS | quality safeguards | 41.4% | 50.2% | 0.73 |
| FL | flow | 45.8% | 44.3% | 0.68 |
| CO | communication and collaboration | 41.2% | 37.6% | 0.77 |
| DL | delivery flow | 21.2% | 25.6% | 0.78 |

Of all sampled files: about software development (SW) 58.5% of the skills
and 85.3% of the context files (kappa 0.87); measurement in any words (ME)
0.9% and 0.5% (kappa 0.50). At least one of the six dimensions: 54.1% and
83.0%; among the files about software development, 92.5% and 97.3%.

## Check by two people (`human/`)

One author and a second coder, a software developer who is not an author,
each coded 120 files of `final/` (60 per artifact, drawn at random) with
the same codebook, without the model labels and without each other's.
`human/labels.csv` holds the author's labels and `human/labels_second.csv`
the second coder's; `scripts/dimension_human.py` compares the author with
the model majority and with the second coder (`human/summary.json`).

| | Author and model majority | Author and second coder |
|---|---|---|
| About software development (120 files) | 0.72 | 0.76 |
| At least one dimension (120 files) | 0.73 | 0.81 |
| Single dimensions (78 files both judge to be about software) | 0.26 to 0.59 | 0.23 to 0.58 |

Over the 120 files the author gave 164 dimension codes, the second coder
232 and the models 249, so the shares per dimension above are less certain
than the share of files that address any dimension.

## Scripts

| Script | Does |
|---|---|
| `scripts/dimension_items.py` | draws the files of a run (`DIMENSION_RUN=pilot\|retest\|final`) |
| `scripts/dimension_rater.py` | sends the codebook and the items to an API (a key is needed) |
| `scripts/dimension_agreement.py` | shares per code and artifact, Cohen's and Fleiss' kappa |
| `scripts/dimension_human.py` | agreement of the author with the model majority and with the second coder |
