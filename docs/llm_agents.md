# Shared LLM runtime

`run_llm_step` is the one entry point for agent LLM choices. It requests Pydantic JSON
from Gemini on Vertex, validates allowed values and numeric bounds, checks the run's
rule hash before and after the call, retries once, and logs either the answer, a
fallback, or a rejected rule change to `decisions.jsonl`. The graph still decides
stage routes and quality gates in Python.

Every call attempt also appends a row to `llm_usage.csv` in the run folder, even when
LangSmith is off. Rows include the step, attempt, input, output, reasoning and cached
token counts. Retries and invalid JSON responses keep their own usage. Counts the provider
does not return are blank, including requests that fail before returning a response;
they are not assumed to be zero. This local file contains no prompts or credentials.

## LangSmith token and cost tracing

The pipeline uses the installed LangSmith SDK directly. In `.env`, enable
`LANGSMITH_TRACING=true`, set `LANGSMITH_API_KEY` and the workspace's `LANGSMITH_ENDPOINT`,
and select either a `LANGSMITH_PROJECT` or your existing agent-based workspace's
`LANGSMITH_AGENT_ID` / `LANGSMITH_AGENT_ENVIRONMENT`. `.env.example` shows the optional
settings; never commit the real key. The shared runner and dashboard honor these values.
Both previously forced tracing off; that override has been removed.

Run the usual demo command yourself. In LangSmith, open the selected project or agent
environment and find the trace named `<dataset>:<run_id>`. The native LangGraph trace has
stage children; `llm_step` spans group each agent's bounded request and its retries.
Each paid response appears as a separate `vertex.complete` LLM span, labeled with `agent`,
`run_id`, `thread_id`, `attempt`, provider `google_vertexai`, and the actual model name.
Use these metadata fields to filter calls or group spend by agent, dataset and run.

The LLM spans record Vertex's input/output/total token counts, cached input tokens and
reasoning output tokens when supplied. Cached and reasoning counts are breakdowns of the
totals, not extra tokens to add again. Usage is recorded before JSON parsing, so invalid
responses and paid retries remain visible. A response without usage is marked
`usage_missing`; a timed-out request may have incurred a provider charge without returning
usage, so this is not a billing reconciliation ledger.

LangSmith derives dollar estimates from the model/provider pricing map. Check **Model pricing**
for the exact model returned by your Vertex endpoint before relying on dollar totals; add
the correct Vertex input/output/cache rates if the model is missing. No prices are hardcoded
or invented in this repository. Model pricing changes are not retroactive to old traces.
See the official [cost-tracking guide](https://docs.langchain.com/langsmith/cost-tracking)
for cost breakdowns and pricing configuration.

For cost tracing, LLM inputs/outputs deliberately omit prompt bodies, response text and
credentials. The launchers also default `LANGSMITH_HIDE_INPUTS=true` and
`LANGSMITH_HIDE_OUTPUTS=true` for native graph traces; token and agent metadata remain visible.
Local decision logs retain the existing detailed audit data. LangSmith records stage latency,
but does not automatically price local GAN training, classifier CPU/GPU time, or cloud
infrastructure. Set `LANGSMITH_TRACING=false` to run without uploads.

`tests/llm/test_tracing.py` captures SDK trees locally, including retry attribution and
cached/reasoning token accounting. Tests neither call Vertex nor upload traces. No live
LangSmith upload or demo was performed as part of this implementation.

```python
from agentic_gan.llm import LLMStepOptions, run_llm_step

answer = run_llm_step(
    role="preprocessing",
    system_prompt="Choose a permitted imputation setting and explain why.",
    context="Profile of training rows only: ...",
    output_model=MyPydanticModel,
    options=LLMStepOptions(
        fallback=MyPydanticModel(method="median"),
        allowed_options={"method": ("median", "mean")},
        numeric_bounds={},
        expected_rule_hash=locked_hash,
        current_rule_hash=lambda: rule_hash(run.load_config()),
    ),
    run=run,
)
```

Pass a `FakeLLM([...])` as `client=` in tests. Each scripted answer is a mapping or
exception. No credentials or network are used. Extra output fields, choices outside
the allowed set, and values outside bounds trigger one retry, then the fixed fallback.
A changed rule hash raises `RuleOverrideError` and is logged; it never becomes an
accepted answer.

Agents take `client=None` and pass it to `run_llm_step`. Tests inject a `FakeLLM`
through that argument, or through `functools.partial` when the agent is wired into a
graph run. The pipeline's `llm=` argument only reaches the run narrative; it is not
handed to the stage agents.

Mark a test that calls the real model with `@pytest.mark.live` and skip it unless
`RUN_LIVE_LLM=1`. Run live tests with `RUN_LIVE_LLM=1 uv run pytest -m live` once the
Vertex setup below works. Use at most one per agent.

## Vertex setup

From the repo root, install the locked dependencies with `uv sync`. Copy
`.env.example` to `.env`, set your project ID, and export its values with
`set -a; source .env; set +a`. The example uses the supported Vertex location
and model from the spike. Then authenticate and check access:

```sh
gcloud auth application-default login
uv run python -m agentic_gan.llm
```

The final command makes one structured live call and prints its confirmation. It
uses Application Default Credentials and refreshes the access token before each
model call. Do not commit credentials or keys. Each teammate should run this check
with their own Vertex access and report the result on issue #73.
