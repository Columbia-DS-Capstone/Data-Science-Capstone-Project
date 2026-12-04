# Agentic GAN for Financial Data

Columbia University Data Science Capstone · TD Bank · Team 23

A reproducible pipeline for cleaning financial tabular data, generating synthetic
minority-class examples, checking their quality, and measuring downstream classification
performance. Six stages run in order: **split → preprocessing → model selection → quality
check → training → evaluation**. Bounded Gemini calls explain decisions; Python enforces
splits, quality rules, allowed settings, and evaluation protocols.

## Setup

Use Python 3.12, [uv](https://docs.astral.sh/uv/), and a Node.js version supported by Vite 8.
On macOS, install OpenMP with `brew install libomp`.

```bash
uv sync --frozen
npm --prefix frontend ci
npm --prefix frontend run build
```

Create `.env` from [.env.example](.env.example) if it does not already exist. Configure
`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, and `VERTEX_MODEL`, then authenticate:

```bash
gcloud auth application-default login
```

Optional LangSmith settings in `.env` enable per-agent token and cost tracing. See
[tracing setup](docs/llm_agents.md#langsmith-token-and-cost-tracing). Live Vertex calls
incur provider charges; viewing saved runs does not train models or call Vertex.

Dependencies are locked in `uv.lock`. Use `uv add <package>` for changes and commit both
`pyproject.toml` and `uv.lock`.

## Web dashboard

From the repository root:

```bash
uv run --frozen python -m agentic_gan.web <port>
```

Open **http://127.0.0.1:[port]**. Select a dataset and click **Start**, or open a saved run.
The port is optional; omitting it uses 8000. Rebuild the frontend after changing its source.

The dashboard shows stage status, decisions, quality checks, and the final report. New runs
include CTGAN epoch/sample-pool progress and classifier progress by model, arm, fill, and
seed. Evaluation charts show validation PR-AUC lifts and 95% bootstrap intervals against
cleaned real-only data; expand each decision for its full rationale and numerical table.

## Run from the terminal

The shared runner loads `.env`, enables terminal progress, and configures the macOS
OpenMP workaround:

```bash
bash scripts/run_e2e.sh default
bash scripts/run_e2e.sh bank_marketing
```

It also accepts `polish` and `ieee_cis`. Each invocation creates a new `runs/<dataset>_<id>/`
with configuration, state, models, predictions, a manifest, decisions, and reports.
A failed stage produces a partial report. Run one dataset at a time for the demo.

Default now tries **TimeGAN** for its monthly payment history. If disabled, unsuccessful,
or rejected by the quality gate, it falls back to CTGAN. Bank uses the CTGAN V2 recipe;
V3 sampling modes are available, but the recorded experiments did not justify switching
its default. Only quality-accepted GAN levels enter classifier training.

The local pipeline defaults to seed **42** and fills **1%, 2.5%, 5%, 10%, 25%** of the
minority-to-majority training-count gap. Validation selects a fill independently for GAN
and SMOTENC; **0% is a valid choice**. `RunConfig.synthetic_weight` defaults to 1.0 and can
reduce synthetic-row influence. See [training](docs/training.md) for weighted experiments.

See [demo instructions](docs/demo.md) for setup, stage-by-stage presentation guidance,
artifact checks, and teammate reproduction.

## Datasets and preprocessing

Input paths, targets, categorical features, and split recipes live in
[datasets.json](src/agentic_gan/utils/datasets.json).

| Dataset | Local input |
| --- | --- |
| Bank Marketing | `data/raw/bank_marketing.csv` |
| Default of Credit Card Clients | `data/raw/default.csv` |
| Polish Bankruptcy | `data/raw/polish_companies_bankruptcy_uci365.zip` |
| IEEE-CIS Fraud | `data/external/train_transaction.csv` and `train_identity.csv` |

Bank, Default, and Polish use stratified **60/20/20** splits with seed 42. Bank excludes
post-call `duration` by default. IEEE-CIS uses fixed time cutoffs, deduplication, and a
training-only sample. All learned cleaning, encoding, and scaling use training rows only.

To prepare cleaned files separately:

```bash
uv run --frozen python -m agentic_gan.tools.preprocessing --dataset default
```

This writes cleaned train, validation, and test tables under `data/interim/<dataset>/`.
Exclude the `source_row` audit column from model inputs. IEEE-CIS additionally writes
sparse encoded matrices and fitted settings. See [preprocessing details](docs/preprocessing.md)
for treatments, source formats, overrides, and Kaggle access requirements.

## Evaluation and recorded results

The frozen classifier suite is Gradient Boosting, LightGBM, CatBoost, and Stacking.
It compares original, cleaned, SMOTENC, and quality-accepted GAN training data using
real holdouts. Thresholds come from original-arm validation F1; models are selected
on validation PR-AUC. Test scores do not select models, generator settings, or fill levels.
Changed reference models, data, or dependency versions require a separate experiment;
do not overwrite frozen protocols to bypass drift checks.

To create a baseline protocol when one is not available:

```bash
uv run --frozen python -m agentic_gan.tools.baselines --dataset default --arm both --cv-folds 0
```

Run baseline commands sequentially because they share `results/baselines.csv`. See
[baseline rationale](docs/notes/baselines.md) and [evaluation rules](docs/evaluation.md).

Recent committed experiments:

- [Fine volume grids](results/volume/README.md): Bank and Default select 0% synthetic fill;
  no candidate demonstrates a reliable gain over cleaned data.
- [Bank synthetic-weight sweep](results/weights/README.md): no reliable gain at weights
  0.25, 0.5, or 1.0; two high-fill SMOTENC cells show reliable losses.
- [TimeGAN on Default](docs/notes/timegan_default.md): implemented and benchmarked, but the
  recorded 10% experiment fails fidelity checks and does not beat cleaned training.

These experiment reports describe their own configurations. They do not establish that
all future runs, generators, or synthetic datasets will have the same outcome.

## Development and documentation

```bash
uv run --frozen pytest -m "not live"
npm --prefix frontend test
npm --prefix frontend run build
```

On macOS, if native model tests hit the known OpenMP conflict, start them with the same
shared runtime used by the demo runner:

```bash
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs" \
  uv run --frozen pytest -m "not live"
```

Offline tests use scripted LLM responses and do not upload LangSmith traces. Live tests
require an explicit opt-in; see [LLM runtime](docs/llm_agents.md).

| Location | Contents |
| --- | --- |
| `src/agentic_gan/` | Orchestrator, agents, model tools, schemas, dashboard API |
| `frontend/` | React dashboard |
| `tests/` | Python regression tests |
| `eda/` | Exploratory notebooks and standalone generator experiments |
| `results/` | Committed metrics, figures, and experiment notes |
| `runs/` | Local pipeline artifacts, ignored by Git |

Further reading: [architecture](docs/architecture.md), [generator selection](docs/notes/issue-82-model-selection-agent-changelog.md),
[training](docs/training.md), [evaluation](docs/evaluation.md), and [demo](docs/demo.md).

This repository is an academic research collaboration. Follow each dataset's usage terms;
do not commit credentials or proprietary, confidential, or restricted data.
