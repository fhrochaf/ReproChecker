# ReproChecker

[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![LangGraph](https://img.shields.io/badge/built%20with-LangGraph-1C3C3C.svg)](https://www.langchain.com/langgraph)

![ReproChecker](docs/images/ReproChecker.png)

A **reproducibility readiness audit at scale**. ReproChecker is an agentic pipeline that assesses a whole corpus of literature at once, rather than one paper at a time, for their potential reproducibility: whether the method a paper proposes could be reproduced from the code and data its authors made available.

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Quick Start](#-quick-start)
- [The Pipeline](#-the-pipeline)
- [Web Interface](#-web-interface)
- [Command Line](#-command-line)
- [Run Directories](#-run-directories)
- [Adapting ReproChecker to Another Field](#-adapting-reprochecker-to-another-field)
- [Project Structure](#-project-structure)
- [Development](#-development)
- [License](#-license)
- [Contact](#-contact)

## 🔎 Overview

![ReproChecker pipeline](docs/images/reprochecker_pipeline.png)

ReproChecker establishes whether a reproduction can be attempted: are the datasets obtainable, is the authors' implementation available, and do the links in the paper still lead somewhere useful?

You describe the literature you want to audit, or give a Scopus query directly. ReproChecker then:

- builds a Scopus query from your description (if needed) and retrieves the records;
- screens the abstracts for scope;
- finds or downloads the full text of each included paper;
- extracts the datasets and methods each paper uses, and checks code and data link it gives;
- researches how each third-party dataset can be obtained;
- classifies each paper into a reproducibility class (`LEVEL_4` to `LEVEL_1`), with a justification.

You can review and correct the output of stages before the next one starts, or let the pipeline run end to end.

The pipeline is **domain-neutral**. What counts as a dataset, a method or a reproducibility class is defined in YAML files per run. The packaged example targets remote-sensing-based landslide mapping.

## ✨ Features

### Literature Retrieval
- **Query building**: an agent turns a plain-language request into a Scopus advanced-search query, and the query is checked for mistakes Scopus does not report.
- **Traceable search**: Scopus retrieval is kept with its timestamp and raw API responses, so the search can be documented and repeated.
- **Full-text acquisition**: reads PDFs from your own publications directory, or downloads them via the Elsevier API or Unpaywall.

### Paper Analysis
- **Abstract screening** with a reason for all the inclusion or exclusion.
- **Multi-pass extraction** of datasets and methods, merged by vote, with each reported link checked against the full text.
- **Link checking**, in its own stage: a page of the publication that prints links to its data or code (a repository README, for example) has those links checked one step further. Landing pages, code repositories and data links are resolved and inspected.
- **Dataset availability research**: web search for how each external dataset can be obtained (free, paid, restricted).
- **Description assessment**: one pass over the paper judges, per dataset, how likely it is to be obtained as the paper used it (period, extent, records, selection, splits) and, per method, how likely its workflow is to be rebuilt from the description alone (LIKELY or UNLIKELY, with the reasoning).

### Human in the Loop
- **Review gates** after each stage: approve, rerun with feedback, or abort.
- **Editable outputs**: files on disk are the source of truth; edit them while a run waits and the next stage uses your version.
- **Human overrides** are stored next to the pipeline's values, so both are kept.
- **Incremental reruns**: only new, failed or changed papers are processed again.

### Interfaces
- **Local web interface** to create, follow, review and edit runs.
- **Command-line interface** sharing the same service layer, so a run can be started in one and continued in the other.

## 🚀 Installation

Requires Python 3.10–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/fhrochaf/ReproChecker.git
cd ReproChecker
uv sync
```

### Main Dependencies

- `langgraph` / `langchain`: agent orchestration and LLM calls
- `pydantic`: structured agent outputs
- `httpx`: Scopus, Elsevier and Unpaywall APIs
- `fastapi` / `jinja2`: local web interface
- `typer`: command-line interface

## ⚙ Configuration

### API Credentials

Copy the example file and fill in your keys:

```bash
cp .env.example .env
```

```bash
OPENAI_API_KEY=your_key        # LLM calls
SCOPUS_API_KEY=your_key        # Scopus Search API
TAVILY_API_KEY=your_key        # web search and page reading for the agents

# Optional
SCOPUS_INSTTOKEN=your_token    # Scopus COMPLETE view outside an entitled network
UNPAYWALL_EMAIL=your_email     # download open-access PDFs from Unpaywall
GITHUB_TOKEN=your_token        # read more than 60 GitHub requests an hour
REPROCHECKER_RUNS_DIR=./runs   # where run directories are created
```

| Variable | Used for |
|---|---|
| `OPENAI_API_KEY` | LLM calls. The default model can be replaced by any `provider:model` supported by LangChain, per agent |
| `SCOPUS_API_KEY` | Scopus Search API, and full-text retrieval from the Elsevier API |
| `TAVILY_API_KEY` | Web search for dataset availability, and reading web pages; without it, pages are fetched directly |
| `SCOPUS_INSTTOKEN` | Optional. The Scopus `COMPLETE` view (which includes abstracts) needs an institutional network or this token |
| `UNPAYWALL_EMAIL` | Optional. Contact e-mail Unpaywall requires, to download open-access PDFs |
| `GITHUB_TOKEN` | Optional. Reading repositories through the GitHub API is limited to 60 requests an hour without it; one repository takes about four. A token with no permissions is enough |

GitHub repositories (and their directories) and Zenodo records are read from their public APIs (a private-link token in a Zenodo address is not sent; a restricted record, or one with no visible files, is read as a web page), so
the agents see every file, the releases or related identifiers, and the README or description.
Other pages are read with Tavily Extract or a direct request. If GitHub does not answer, the
repository page is requested directly and marked as possibly incomplete.

### Obtaining Credentials

- **Scopus / Elsevier**: create an API key on the [Elsevier Developer Portal](https://dev.elsevier.com).
- **Tavily**: create an API key at [tavily.com](https://tavily.com).
- **OpenAI** (or another LLM provider): create an API key in the provider's dashboard.

## 🏁 Quick Start

Open the web interface:

```bash
uv run reprochecker ui          # opens http://127.0.0.1:8765
```

Then fill in the **New run** form on the cover, with either a description of the literature or a Scopus query.

Or start a run from the command line:

```bash
# 1. Create a run from a description (a Scopus query is built from it)
uv run reprochecker new "Journal articles proposing methods for X, 2020-2025" --name my_run

# 2. The run stops at the first review gate; inspect it
uv run reprochecker status my_run

# 3. Approve and continue, or rerun the stage with feedback
uv run reprochecker approve my_run
uv run reprochecker rerun my_run -f "also include Y"
```

## 🧭 The Pipeline

![ReproChecker pipeline](docs/images/reprochecker_pipeline.png)

| # | Stage | What it does |
|---|---|---|
| 1 | `build_query` | An agent turns your request into a Scopus advanced-search query (skipped if you provide one) |
| 2 | `scopus_search` | Retrieves all records via the Scopus Search API into the masterlist, `scopus_search.csv` |
| 3 | `screen_abstracts` | An agent decides from each abstract whether the paper is in scope, with a reason |
| 4 | `acquire_fulltext` | Finds each included paper's full text in your publications directory, or downloads it |
| 5 | `analyze_papers` | Several independent passes over the full text extract the datasets and methods, which are merged by vote; the links they print are cleaned of PDF text damage |
| 6 | `check_links` | Reads the publication's landing page (web availability); an agent (`link_finder`) reads the full text and hyperlinks for the links the paper gives to its code and data, whichever dataset or method they belong to; then every such link, the links of datasets and methods and those of the landing page are resolved and inspected. A page of the publication that prints links to its data or code, such as a repository README, has those links checked one step further, and the checks of these followed links are all kept (`found_on` names the page that printed each). A paper is checked again when its datasets or methods change, or when its `Link_Checks` cell is emptied |
| 7 | `research_datasets` | An agent researches how each external dataset can be obtained (once for the whole corpus). It gets each dataset's name, the source the paper names for it and how the paper describes it, to tell which product it is; the reference is matched by exact name or acronym, never by similar names. A dataset the authors prepared (STUDY) is not searched; it gets the reference's route to the sources named in its `derived_from`, when the reference holds them |
| 8 | `assess_description` | One pass per paper over its full text, datasets (with their link checks and dataset access) and methods: how likely each dataset is to be obtained and each method to be rebuilt as the paper describes it |
| 9 | `assess_papers` | Decides which dataset and method artifacts were made available directly, and places the paper on the reproducibility scale (see below) |
| 10 | `export` | Writes `summary.json`: corpus flow, classes, approaches, failures and human corrections |

Each stage is followed by a **review gate**. At a gate you can:

- **Approve** the output (after editing it, if needed) and continue;
- **Rerun** the stage, optionally with feedback for its agent;
- **Abort** the run.

A finished or stopped run can be run again from any stage. Later stages are reset, and per-paper stages skip unchanged papers unless you ask to redo each paper. Gates can be switched off to run end to end.

### The Reproducibility Scale

Every dataset and method has an **artifact** (`ARTIFACT_AVAILABLE` when an accessible, checked link of the publication gives it directly, `ARTIFACT_OBTAINABLE` when only a route found by research gives it, `ARTIFACT_NOT_CLEARLY_OBTAINABLE` otherwise; only the first counts as made available) and a **likelihood** (`LIKELY` or `UNLIKELY`, from the description assessment). A paper is placed on the first level that holds:

| Level | Status | Method | Data |
|---|---|---|---|
| 4 | `LEVEL_4` | available | available |
| 3A | `LEVEL_3A` | available | likely |
| 3B | `LEVEL_3B` | likely | available |
| 2 | `LEVEL_2` | likely | likely |
| 1 | `LEVEL_1` | otherwise | |

The method side is met when any proposed method has the level; the data side needs every required dataset (main experiment, not pretraining-only) to have it.

### Per-Paper Reports

The export writes one JSON file per included paper into `06_assessment`. Each dataset and method starts with its `name` and `usage` (one line on how the paper uses it), followed by what the analysis recorded. A dataset then carries what was found about it, each part in its own field: `link_assessment` (its checked links), `dataset_access` (how it can be obtained, for external datasets), `obtainability_assessment` (`reasoning`, `likelihood`) (a field is `null` when that step did not apply). A method carries `workflow_assessment` (`reasoning`, `likelihood`). The reasons for the overall status are in `reproducibility_assessment`.

### Merging the Analysis Passes

Each paper is analysed several times (`papers.multi_run_count`), and the passes are merged without a further model call. `analysis_passes.jsonl` holds each pass's own output.

- Entries with similar names are merged and kept if `papers.min_votes` passes report them.
- If the vote leaves no dataset, or no method, although passes listed some, those of the pass with the most links are taken, and among equals those of the pass with the most entries.
- With `papers.method_merge: largest_pass`, the methods are not voted on: the pass that lists the most methods is kept.

### Planning and Reflection

Agents that answer in one structured call (those without tools) first write a `task_strategy`: up to 150 words on how they will do the task for this input. It is the first field they are asked for and is not kept in the results.

With `llm.reflect_rounds` above 0 (an agent can set its own `reflect_rounds` in `agents.yaml`), each answer is then reviewed in up to that many rounds. The conversation continues with the answer and a request to compare it with the original request. The model returns its judgement and `revise` (yes or no). On yes it gives the complete revised answer, and another round follows. On no the rounds end and the answer stands. A round that fails leaves the answer as it was. The rounds are independent of the analysis passes: each pass is reviewed on its own, and the passes are still merged by vote. For the paper analyzer, each pass in `analysis_passes.jsonl` has a `reflection` list with the judgement and decision of each round. Reflection is off by default, and each round costs one more call.

### Pausing and Resuming

**Pause** (or `reprochecker pause <run>`) stops a run inside a stage without losing work. No new papers are started, those in progress are finished and saved, and **Resume** (or `reprochecker run <run>`) processes only what is left. This also holds when the stage was being rerun or redoing every paper.

| Stage running | When the pause takes effect |
|---|---|
| `screen_abstracts`, `acquire_fulltext`, `analyze_papers`, `check_links`, `assess_description`, `assess_papers` | When the papers in progress are finished |
| `research_datasets` | When the current batch of datasets is finished |

No pause is offered during `build_query` and `scopus_search`: an interrupted search starts over.

**Cancel** stops sooner and drops the papers in progress; **Continue** resumes from the last saved results. **Run again from** is different: it starts a new pass from the chosen stage.

While a run is paused you can edit its files and configuration. Changes apply to the work still to be done; results already saved in an unfinished pass are not redone. On resume, papers flagged as failed are tried again, as are papers whose full text was not found.

## 🖥 Web Interface

```bash
uv run reprochecker ui
```

The interface runs locally only (bound to `127.0.0.1`). Stages run in background processes, so you can close the page and come back later.

![ReproChecker web interface](docs/images/ui_cover.png)

Each run page shows the pipeline as a line of stations, the flow of the corpus (records identified, screened, retrieved and assessed), and a review panel when a gate is reached:

![A run waiting for review](docs/images/ui_review.png)

From the interface you can:

- create runs from a description or from your own Scopus query, optionally in another directory and with your own study files;
- follow progress live, with an optional desktop notification when a review is needed;
- review each stage's outputs and approve, rerun with feedback, or abort;
- pause and resume a run, cancel it, or run it again from any stage;
- read per-paper reports with the assigned classes;
- edit the study files and the run configuration;
- see token usage and the event trace.

The study files can be edited as forms, without touching YAML.

## ⌨ Command Line

| Command | Description |
|---|---|
| `reprochecker new "<request>" --name <run>` | Create a run from a description |
| `reprochecker status <run>` | Stage overview and pending review |
| `reprochecker approve <run>` | Continue after reviewing or editing the outputs |
| `reprochecker rerun <run> -f "<feedback>"` | Rerun the current stage with feedback |
| `reprochecker abort <run>` | Stop the run at the pending review |
| `reprochecker run <run>` | Start or continue a run until the next review gate |
| `reprochecker restart <run>` | Run a run again from a stage (also a finished one) |
| `reprochecker pause <run>` | Finish and save the work in progress, then stop; `run` resumes |
| `reprochecker cancel <run>` | Stop at the next safe point, dropping the work in progress |
| `reprochecker config <run> --set key=value` | Change the run configuration |
| `reprochecker usage <run>` | Token usage per agent and model |
| `reprochecker list` | List runs |
| `reprochecker ui` | Start the web interface |

Useful options for `new`:

| Option | Description |
|---|---|
| `--query "..."` | Use your own Scopus query instead of generating one |
| `--end-to-end` | Run without review gates |
| `--max-results N` | Cap the number of Scopus records |
| `--definitions`, `--agents`, `--domain-reference` | Supply your own study files |

Prefix commands with `uv run` (or activate the virtual environment). Run `uv run reprochecker <command> --help` for all options.

## 💾 Run Directories

Each run is a self-contained directory that holds everything needed to inspect, resume or publish the audit:

```
runs/<name>/
  run.yaml                        configuration (gates, models, retries, Scopus options)
  agents.yaml                     agent prompts and models
  definitions.yaml                study description, label classes, output schemas
  domain_reference.md             domain background for the agents
  request.md                      your original request
  manifest.json                   stage status, output hashes, review decision
  scopus_search.csv               the masterlist: one row per paper
  dataset_access_reference.json   how each dataset can be obtained
  summary.json                    corpus flow and class counts
  01_search/                      search_metadata.json, scopus_raw.jsonl
  pdfs/                           full texts, if no publications directory is set
  logs/                           trace.jsonl (LLM calls), worker.log
  .state/                         checkpoint used to resume the run
```

### The Masterlist

`scopus_search.csv` has one row per paper. Each stage adds its own columns:

| Stage | Columns |
|---|---|
| `screen_abstracts` | `Screening_Decision`, `Screening_Reason` |
| `acquire_fulltext` | `Fulltext_File`, `Fulltext_Source` |
| `analyze_papers` | `Datasets`, `Methods`, `Analysis_Notes` |
| `check_links` | `Landing_Page`, `Paper_Links` (the code and data links of the text), `Link_Checks` (every checked link, once; a dataset's links and the paper's other links are read from it when a stage or the report needs them) |
| `research_datasets` | `Dataset_Access` (by dataset name) |
| `assess_description` | `Dataset_Obtainability`, `Method_Workflow` (by name) |
| `assess_papers` | `Reproducibility_Status`, `Reproducibility_Justification` |

- **Corrections**: a human correction to a column `X` goes in a column `Human_X`. The pipeline uses the human value but keeps both.
- **Failures**: papers that still fail after the configured retries are flagged (`RC_Status = FAILED`), and the run continues with the others.

### Search Records

- `search_metadata.json` records the request, the query and one entry per retrieval. Scopus results change over time, so rerunning the search adds a retrieval instead of replacing it.
- `scopus_raw.jsonl` holds the API responses exactly as received. The masterlist can be rebuilt from it without spending quota.

> **Note on queries:** Scopus applies `AND NOT` last, so any limit placed after it (`PUBYEAR`, `LANGUAGE`, `DOCTYPE`) becomes part of what is excluded. Put all limits before `AND NOT`, and `AND NOT` at the very end. ReproChecker warns about this.

### Publications Directory

Set the **publications directory** (`fulltext.pdf_dir`, asked in the review after abstract screening) to a directory with PDFs named `<EID>.pdf`. Papers not found there are downloaded into it from the Elsevier API (with your Scopus key) or from Unpaywall (if `UNPAYWALL_EMAIL` is set). Without it, the run uses its own `pdfs/` directory.

## 🔧 Adapting ReproChecker to Another Field

Three files define a study. Defaults are copied from `src/reprochecker/templates/` into each run.

| File | Contents |
|---|---|
| `definitions.yaml` | `study`: topic, inclusion and exclusion criteria, what counts as reference data. `classes`: label set with a definition per label (dataset roles and experiment, link access, likelihood, artifact availability, implementation availability, reproducibility status and its decision table). `schemas`: the agents' structured outputs, built into Pydantic models at load time |
| `domain_reference.md` | Background knowledge for the agents that need it (abstract screener, paper analyzer) |
| `agents.yaml` | Domain-neutral prompts that pull in `{study.*}`, `{classes.*}` and output schemas from the definitions, plus a model per agent |

All three are validated when a run is created, before any LLM call. They can be passed with `--definitions`, `--agents` and `--domain-reference`, or edited per run in the web interface (**Study files**). What the pipeline relies on (core fields, label sets used by the outputs, study texts used by the prompts) is locked and marked as such.

## 📂 Project Structure

```
ReproChecker/
├── src/reprochecker/
│   ├── cli.py              # command-line interface
│   ├── runtime.py          # service layer shared by the CLI and the web interface
│   ├── runs.py             # run directories and manifest
│   ├── masterlist.py       # scopus_search.csv helpers
│   ├── definitions.py      # study definitions → Pydantic models
│   ├── tracing.py          # local JSONL trace with token usage
│   ├── agents/             # agent registry
│   ├── graph/              # LangGraph pipeline, stage nodes and review gates
│   ├── stages/             # Scopus search, full text, paper analysis
│   ├── templates/          # default study files
│   └── web/                # local web interface (FastAPI + htmx)
├── docs/                   # images
├── scripts/                # sampling helpers for manual checks
├── runs/                   # run directories (default location)
└── pyproject.toml
```

## 📄 License

This project is licensed under the GNU General Public License v3.0. See [LICENSE.txt](LICENSE.txt).

## ✉ Contact

Flávio Rocha — [fhrochaf@gmail.com](mailto:fhrochaf@gmail.com)

Questions, suggestions and bug reports are welcome; issues can also be opened on the [GitHub repository](https://github.com/fhrochaf/ReproChecker).

## 🏷 Keywords

`reproducibility` `open science` `systematic review` `LLM agents` `LangGraph` `Scopus` `research software` `remote sensing`
