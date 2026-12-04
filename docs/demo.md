# Run the pipeline and inspect its decisions

The commands below run the full local data, live Vertex agents and frozen classifier suite.
They are intended for the person giving the demo. The implementation was checked with offline
tests; no new live Bank/Default run or teammate reproduction is claimed by this document.

## Prepare once

From the repository root, install the locked Python environment:

```bash
uv sync --frozen
```

On macOS install `libomp` if needed (`brew install libomp`). The runner also uses the OpenMP
library bundled with scikit-learn when available. Place the original inputs at the configured
paths:

| Dataset | Required local file(s) |
| --- | --- |
| Bank Marketing | `data/raw/bank_marketing.csv` |
| Default | `data/raw/default.csv` |
| Polish | `data/raw/polish_companies_bankruptcy_uci365.zip` |
| IEEE-CIS | `data/external/train_transaction.csv`, `data/external/train_identity.csv` |

Copy `.env.example` to `.env` if `.env` does not already exist. Set
`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, and `VERTEX_MODEL` to your team's values.
Authenticate with an account allowed to use that Vertex project:

```bash
gcloud auth application-default login
```

Keep credentials, raw IEEE-CIS data and run folders local. The scripts read `.env` but never
print its values. Live Vertex requests incur provider charges.

For token and cost attribution, enable your existing LangSmith settings in `.env`.
The launchers honor `LANGSMITH_TRACING` and hide graph inputs/outputs by default.
See [LangSmith setup and pricing](llm_agents.md#langsmith-token-and-cost-tracing).
No live tracing upload is needed to read this documentation or run the offline tests.

## Run a dataset

Run one command at a time from the repository root:

```bash
bash scripts/run_e2e.sh default
bash scripts/run_e2e.sh bank_marketing
```

The same entry point accepts `polish` and `ieee_cis`; Polish is the stretch demo after Default.
`bash scripts/run_e2e_bank.sh` remains an alias for the Bank command. Each invocation creates a
new `runs/<dataset>_<id>/` and prints its absolute path. Progress goes to the terminal. A failed
stage exits nonzero and leaves `report/partial_report.md`; do not describe that as a passing run.

The default is seed 42 and gap-fill levels **1%, 2.5%, 5%, 10%, 25%**. These are shares of the
minority-to-majority training count gap, not percentages of the full dataset. Thresholds remain
frozen from original-arm validation F1. Do not edit frozen protocols to bypass drift errors.

Default's temporal rule selects the implemented TimeGAN on the first attempt. If TimeGAN is
disabled, raises, or fails the quality gate, the execution path logs the reason and continues
with the Default V2 CTGAN recipe, followed by the bounded retry policy. Accepted levels alone
enter the classifier's GAN arm (retained under the legacy `ctgan` label in training artifacts).
Inspect generator decisions to distinguish TimeGAN rows from CTGAN rows. An all-rejected run
can complete without a GAN but does not meet issue #133's accepted-GAN criterion.

Bank deliberately retains V2 (`selection_mode=none`). The V3 sampling modes are merged, but
[the recorded V3 experiments](https://github.com/Columbia-DS-Capstone/Data-Science-Capstone-Project/issues/100#issuecomment-6968705062)
did not justify switching the default. Neither quality thresholds nor the generator recipe
are loosened for the demo.

## Open the dashboard

In a second terminal, build and start the dashboard:

```bash
npm --prefix frontend ci
npm --prefix frontend run build
uv run --frozen python -m agentic_gan.web
```

Open `http://127.0.0.1:8000`. Open the run created by the command, or select Default/Bank from
the start screen to launch a new run. Do not click Start when you only want to inspect an
existing run. A CLI run can be inspected while it progresses.

| Stage | What to show |
| --- | --- |
| Split | Real train/validation/test sizes and frozen split seed |
| Preprocessing | Training-only profile, treatment decisions, retained source-row IDs |
| Model selection | Temporal/type routing, executed fallback, settings and retries; live CTGAN epoch and sample-pool progress bars |
| Quality check | Per-level checks, calibrated limits, accepted and rejected levels |
| Training | Live completed-classifier counter and current model/arm/fill/seed; original/cleaned/SMOTENC/accepted-CTGAN arms |
| Evaluation | Verified report, paired-bootstrap comparisons, volume decisions with per-level validation evidence and chosen rows highlighted |

Volume selection runs after training without adding a seventh stage. For each generator arm,
`state.json.volume_decision` records its chosen `fill_level`, validation `lift`, interval,
`reason`, and candidate `evidence`. It uses cleaned predictions at fill zero as the reference,
chooses the largest lift whose interval lower bound exceeds zero, and breaks ties toward
less fill. A zero decision recommends cleaned real-only training. It never reads test scores;
at multiple configured model seeds it uses the lowest seed, matching the report bootstrap.

Recompute the decisions read-only from saved validation files:

```bash
uv run --frozen python -m agentic_gan.tools.volume --dataset default --run runs/<run_id>
```

## Collect the acceptance evidence after your run

Inspect these files before claiming completion:

| Artifact | Required evidence |
| --- | --- |
| `state.json` | All six stages `SUCCESS`; `gan_available=true` for Default's accepted-GAN demo; per-arm `volume_decision` for the new integration |
| `decisions.jsonl` | The actual generator selection and any executed fallback; `quality_gate=ACCEPT`; any retries and changed knobs; count every `LLM_FALLBACK` with its rationale |
| `models/metrics.csv` | Successful selected models and CTGAN rows with `n_synthetic > 0`; the same real holdouts across arms |
| `report/evidence.json`, `report/comparisons.csv` | Bootstrap verdicts, volume choice/evidence, and CTGAN comparison rows |
| `report/final_report.md` | Chosen fill and reason (including 0%); `report_numbers=VERIFIED` in the decision log |
| `manifest.json` | All registered artifacts present with matching hashes |

The retry audit is also available as
`uv run --frozen python scripts/audit_retry.py runs/<run_id>`.
For a failed quality gate, report the failed checks and best observed run rather than
relaxing the gate. Compare the new Bank result with the earlier cleaned test PR-AUC
reference: 0.4811 at seed 42 (historical five-seed mean 0.478); the new run can differ if its
training-fitted treatment plan differs, so preserve the actual configuration and evidence.

For issue #133, have a teammate independently follow this page and record their name,
revision, command, run ID, fallback count and result in the issue. For #134, record the Bank
run ID, per-arm chosen fills/reasons and comparison numbers. Prepare the Default and Bank
slides from those real artifacts. Live runs, teammate reproduction, slides, and issue updates
remain pending until performed; this page contains no fabricated run result.
