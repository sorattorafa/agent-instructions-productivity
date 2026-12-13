# Agent instructions and developer productivity — replication package

Replication package for a study under double-blind review (MSR 2027 Mining
Challenge).

The study reads two kinds of files that developers write for coding agents:

- **agent skills** (`SKILL.md`), from the public GitSkills dataset
  (`mvaccargiu/gitskills` on the Hugging Face Hub, revision `ebab174`);
- **agent files** (`AGENTS.md`, `CLAUDE.md`, `.cursor/rules`, and eleven
  other file types), collected for this study with GitHub code search
  (the collector is in `collector/`). Earlier work calls them *context
  files*; scripts and data folders keep that name (`context`).

Contributions:

- **A dataset of agent files** that complements GitSkills, with its
  collector.
- **An analysis of every distinct file of both datasets**:
  - **RQ1** — Which software delivery practices appear in agent skills and
    agent files, and how common are they in each?
  - **RQ2** — How often do these files refer to DORA, SPACE, DevEx, or their
    metrics, and do the references ask the agent to act on a metric or only
    mention it?
  - **RQ3** — In which kinds of skills and agent files do the references
    appear, and what do they ask the agent to do?

Every number in the paper is a LaTeX macro written by `scripts/synthesis.py`
from the files in `data/`; nothing is typed by hand.

## Analyses of the paper

| Script | What it does | Output |
|---|---|---|
| `scripts/practices.py` | the 13 practice indicators over every distinct file (`census_context`, `census_skills`) | `data/practices/` |
| `scripts/practice_items.py`, `practice_agreement.py`, `practice_roles.py` | samples for the raters and agreement of the three models | `validation/practices/` |
| `scripts/practice_human.py` | the author and the second coder against the model majority | `validation/practices/human/summary.json` |
| `scripts/practice_repos.py` | repositories, regressions, both artifacts, repositories that name a metric (not in the paper) | `data/practices/repos_summary.json` |
| `scripts/readme_baseline.py` | RQ2: the same patterns on the README of 30,000 sampled repositories per dataset | `data/readme_baseline/` |
| `scripts/skill_types.py` | RQ3: kinds of skill with a reference, from keywords in the `name` field | `data/productivity/skill_types.json` |
| `scripts/reference_context.py` | RQ3: line, heading and words around each reference in a skill | `data/productivity/reference_context.json` |
| `scripts/reference_readmes.py` | RQ3: downloads the README and plugin manifests of every repository with a reference | `data/productivity/readmes/` (not tracked) |
| `scripts/reference_origin.py` | RQ3: families of near-copies, copied and single-owner skills, READMEs, text around the reference, project files against files loaded on demand, stability under other thresholds, and one row per skill with a reference (content hash, family, owners, origin, purpose by the majority of three model labels, kind and the first line with the reference) | `data/productivity/reference_origin.json`, `data/productivity/reference_skills.csv` |
| `scripts/reference_delivery.py` | RQ3: releases, pull requests and commit checks of the repositories with a reference, against sampled repositories without one of similar stars, age and commits | `data/delivery/reference_summary.json` |
| `scripts/delivery_proxies.py`, `metric_given_delivery.py` | RQ2: releases and commit checks of the sampled repositories; share that names a metric among those with either | `data/delivery/`, `data/productivity/given_delivery.json` |
| `scripts/metric_given_practice.py` | RQ2: share that names a metric among the files that name a practice or a release | `data/productivity/given_practice.json` |
| `scripts/targets_human.py` | RQ3: the 33 project files with a target, one author against the model | `validation/llm/purpose/human/targets33_summary.json` |
| `scripts/delivery_event.py` | before and after adoption (not in the paper; `synthesis.py` still reads its summary) | `data/delivery/summary_event_120.json` |
| `scripts/productivity.py`, `framework_content.py` | files that name a framework or metric; which ones, values, near-copy groups | `data/productivity/` |
| `scripts/purpose_agreement.py`, `purpose_human.py` | RQ3: purpose labels of the three models and of a second author | `validation/llm/purpose/` |
| `scripts/claim_items.py`, `claim_agreement.py` | Files of the random samples that use the word productivity, how many of them contain a framework or metric, and the labels of the three models on whether they say how it would be measured | `validation/claims/` |
| `scripts/purpose_corrected.py` | RQ2: shares of action and mention corrected by the labels of the second author, with bootstrap intervals | `validation/llm/purpose/human/corrected.json` |
| `scripts/figure_checks.py` | Fig. 1: share of files with a test command and with any of the four checks, for skills and four types of agent files | `paper/fig_checks.pdf` |
| `scripts/synthesis.py` | every number and table of the paper | `paper/numbers.tex`, `paper/tab_*.tex` |

The per-file flags of the census (`data/practices/census_*/`) and the copy of
the GitSkills metadata (`data/gitskills/`) are large and regenerable, so they
are not tracked. Sections below that mention topics or dimensions describe
earlier analyses kept for the record.

## Repository layout

```
scripts/      analysis pipeline (Python)
collector/    GitHub collector for the context files
data/         pipeline outputs (small files tracked; large intermediates regenerable)
validation/   labels of three language models and of the human coders
              (practices/: RQ1 and RQ2; llm/: metric matches; llm/purpose/: RQ3)
dimensions/   an earlier analysis that the paper no longer uses
paper/        generated numbers, tables and figure (numbers.tex, tab_*.tex, fig_checks.pdf);
              the paper source is withheld during review
run_pipeline.sh   runs the steps in order
requirements.txt  versions used for the results in the paper
```

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Python 3.13 was used. `pdftotext` (poppler) is only needed for the optional
lexicon source check (see "Lexicon provenance"). The paper compiles with
`tectonic` (0.16.9) or any LaTeX distribution with `IEEEtran`.

All scripts run **from the repository root** (they read and write `data/`
with relative paths):

```bash
python scripts/<name>.py [arguments]
```

### Datasets

| Variable | Default | What it is |
|---|---|---|
| `GITSKILLS_REPO` | `mvaccargiu/gitskills` | public GitSkills dataset (skills) |
| `CONTEXT_DATASET_REPO` | `ANONYMIZED/agent-context-files` | context-file dataset collected for this study |

The context-file dataset id is anonymized for review. Set
`CONTEXT_DATASET_REPO` to the dataset id given in the paper's Data
Availability section before running any step that reads the texts remotely.
The scripts read both datasets remotely with DuckDB (`hf://`); a Hugging Face
token is needed only if the dataset is private (`huggingface-cli login`).

The context-file dataset keeps the **field names it was collected with**,
which are in Portuguese. The scripts alias them to English as soon as they
read them:

| Dataset path / column | Meaning |
|---|---|
| `ocorrencias/*.parquet` | occurrences: one row per (repository, path) found by the search |
| `textos/*.parquet` | texts: one row per distinct blob (`sha`), with its content |
| `estado/faixas.parquet` | state of the size ranges used to partition the search |
| `alvo` | target file type (e.g. `AGENTS.md`, `.cursor/rules`) |
| `caminho`, `nome` | path and file name |
| `nome_exato` | whether the file name matches the target exactly |
| `familia` | tool family (claude, cursor, copilot, ...) |
| `faixa_a`, `faixa_b` | bounds of the size range, in bytes |
| `coletado_em`, `baixado_em` | collected at, downloaded at (UTC) |
| `texto` | file content |
| `obtidos`, `atualizado` | results fetched for a range; last update |
| status `feita` / `truncada` | range done / range truncated at the 1,000-result cap |

## Pipeline

`./run_pipeline.sh remote` runs the passes over the two datasets (hours; each
step has a checkpoint and resumes when run again). `./run_pipeline.sh local`
runs everything after them (about 30 minutes on a laptop with 8 GB of RAM).
Run one heavy step at a time.

| # | Script | What it does | Main outputs |
|---|---|---|---|
| 0 | `collector/collector.py` | collects context files from GitHub (code search partitioned by file size; text via GraphQL) and uploads them to the dataset | the context-file dataset |
| 1 | `scripts/lexicon.py` | the metric-name lexicon: each pattern is tied to a verbatim passage of the framework and to a canonical metric of a multivocal literature review; the script checks the lexicon | `data/lexicon/provenance.csv` |
| 2 | `scripts/framework_search.py` | first-round search for framework mentions; the pipeline uses its deduplicated occurrences and the size ranges | `data/collection/occurrences.parquet`, `data/size_ranges.parquet` |
| 3 | `scripts/vocabulary.py skills\|context` | applies the lexicon to every distinct text | `data/vocabulary/<corpus>/partials/` |
| 4 | `scripts/vocabulary_summary.py skills\|context` | first counts per item and a random sample of snippets per pattern, to read what each one matches | `data/vocabulary/<corpus>/*.csv` |
| 5 | `scripts/corpus_pass.py skills\|context` | one pass per corpus: explicit framework mentions, markers of tool-generated text, and the SHA-prefix sample for the topic model | `data/<corpus>/{mentions,markers,sample}/` |
| 6 | `scripts/name_filter.py` | keeps context occurrences whose file name is exactly the target and that are not inside a `skills/` folder | `data/context_occurrences.parquet`, `data/name_filter.csv` |
| 7 | `scripts/reuse.py` | Dataset characterization (replication): redundancy per file type and the most copied contents | `data/reuse/summary.csv`, `top_contents.csv` |
| 9 | `scripts/topics.py` | Dataset characterization (topics): one NMF topic model over a balanced sample of skills and context files; choice of *k*; stability | `data/topics/` |
| 10 | `scripts/phrases.py` | typical 2–3 word phrases per topic (support for topic labels) | `data/topics/phrases_by_topic.csv`, `coverage_top100.csv` |
| 11 | `scripts/heldout_sample.py skills\|context` | downloads a disjoint SHA-prefix sample the model did not see | `data/<corpus>/heldout/` |
| 12 | `scripts/heldout_validation.py` | projects the held-out sample on the fitted topics and compares shares and phrases | `data/topics/heldout/` |
| 13 | `scripts/productivity.py` | RQ3: texts that name a framework or a metric, per corpus, framework, dimension and file type | `data/productivity/productivity.csv`, `productivity_by_target.csv` |
| 15 | `scripts/statistical_tests.py` | rate ratios, chi-square with Cramér's V, Wilson intervals | `data/statistics/summary.json` |
| 17 | `scripts/synthesis.py` | writes every number and the generated tables of the paper | `paper/numbers.tex`, `tab_corpus.tex`, `tab_dimensions.tex` |

## What is in `data/`

Tracked (small): every table the paper is computed from —
`reuse/`, `topics/` (including `heldout/`), `productivity/`, `statistics/`,
`lexicon/provenance.csv`, `name_filter.csv`,
`size_ranges.parquet`, the per-text flags of the lexicon
(`vocabulary/<corpus>/partials/`) and of the framework mentions
(`<corpus>/mentions/`), and the checkpoints (`done*.json`, `totals.json`).

### What is not in the repository

These are large and are regenerated by the scripts from the two datasets
(listed in `.gitignore`):

| Path | Size | Regenerate with |
|---|---|---|
| `data/collection/occurrences.parquet` | 143 MB | `framework_search.py` |
| `data/context_occurrences.parquet` | 131 MB | `name_filter.py` |
| `data/reuse/skills_occurrences.parquet` | 109 MB | `reuse.py` |
| `data/<corpus>/markers/` | 113 MB | `corpus_pass.py` |
| `data/<corpus>/sample/` | 270 MB | `corpus_pass.py` |
| `data/<corpus>/heldout/` | 1.1 GB | `heldout_sample.py` |
| `data/productivity/matched_texts/` | 7 MB | `framework_content.py fetch` |
| `data/productivity/readmes/` | 14 MB | `reference_readmes.py fetch` |
| `data/readme_baseline/texts/` | 268 MB | `readme_baseline.py fetch` |

The samples are defined by the first two hex digits of the blob SHA
(`corpus_pass.py`, `heldout_sample.py`), so anyone can redraw exactly the
same texts without a random seed.

`synthesis.py` and the RQ3 scripts (`reference_origin.py` and the others
that read the matched texts) need these files, so they run after the steps
above. Their outputs are in the repository (`paper/numbers.tex`, the tables
and `data/productivity/`).

## How the patterns were chosen

The counts in the paper are files that match the patterns in
`scripts/lexicon.py` (metric names) and `scripts/corpus_pass.py` plus
`scripts/productivity.py` (framework names). The patterns are deliberately
conservative. Each one was narrowed after reading random samples of its
matches (`vocabulary_summary.py` and `productivity.py` draw them), and
patterns whose matches often carried another sense were dropped; every
dropped pattern stays in `scripts/lexicon.py` with the reason
(`DROPPED_ROUND1`, `DROPPED_ROUND2`, `SKILLS_ONLY`) and in
`data/lexicon/provenance.csv`. A false positive can only raise the counts,
so the reported rates are upper bounds for the patterns used.

## Productivity dimensions (RQ2)

A codebook of eight codes, drawn from DevEx, SPACE and DORA, was applied by
three language models to 2,000 sampled files. The codebook, the items, the
labels of each model and the agreement are in `dimensions/` (see its
`README.md`); `scripts/dimension_items.py`, `dimension_rater.py` and
`dimension_agreement.py` produce them. Two people coded 120 of the files
as a check; `scripts/dimension_human.py` compares them (`dimensions/human/`).

## Validation by model raters

Three language models of different vendors labelled every pattern match and
1,000 files with no match, each alone and with the same instruction. No
person labelled these items. The instruction, the items, the labels of each
model and the agreement between them are in `validation/llm/` (see its
`README.md`).

| Script | Does | Writes |
|---|---|---|
| `scripts/validation_items.py` | builds the items of the two tasks | `validation/llm/*_items.jsonl` |
| `scripts/llm_rater_gemini.py`, `scripts/llm_rater_openai.py` | send the instruction and the items to each API (a key is needed) | `validation/llm/gemini/`, `validation/llm/openai/` |
| `scripts/llm_agreement.py` | shares, Cohen's and Fleiss' kappa | `data/validation/llm_summary.json` |

## Lexicon provenance

`scripts/lexicon.py` holds every pattern, kept or removed, with the reason
for each removal. `data/lexicon/provenance.csv` lists, for each item: the
framework and dimension, the verbatim passage of the framework text that
names the metric, the source of that passage, the canonical metric of the
multivocal literature review and the number of its sources that report it.

The script can re-check the passages against the framework texts and the
review inventory when `MLR_ROOT` points to the review data (not distributed
here: the review is under submission and the framework texts are
copyrighted). Without `MLR_ROOT` it checks pattern syntax and dimension names
only.

## Ethics and data

Only public repositories were read, through GitHub's official APIs and within
their rate limits. The study is about file contents, not people. The released
data contain repository names, paths and blob hashes, as GitSkills does.

## License

Creative Commons Attribution 4.0 International (CC BY 4.0), the same license
as the GitSkills dataset this study builds on. It covers the scripts, the
derived data and the documentation; the full text is in
`LICENSE`. File contents quoted in snippets and samples remain under the
licenses of their source repositories.
