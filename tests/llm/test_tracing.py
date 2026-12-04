"""Capture real SDK run trees locally; no Vertex calls or LangSmith uploads."""

import json
from types import SimpleNamespace

import pytest
from langsmith import tracing_context
from test_runtime import Choice, options
from test_runtime import run as run_fixture

from agentic_gan.llm import VertexClient, run_llm_step, vertex

run = run_fixture


def provider(monkeypatch, contents, *, usage=True):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "offline")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.setenv("VERTEX_MODEL", "google/gemini-test")
    credentials = SimpleNamespace(token="never-upload-this", refresh=lambda _: None)
    monkeypatch.setattr(vertex.google.auth, "default", lambda **_: (credentials, None))
    responses = iter(contents)
    class Client:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))],
                model="google/gemini-test",
                usage=SimpleNamespace(
                    prompt_tokens=120, completion_tokens=30, total_tokens=150,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=20),
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=10),
                ) if usage else None,
            )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass
    monkeypatch.setattr(vertex, "OpenAI", Client)
    return VertexClient()


def test_retries_have_separate_billed_spans_and_redacted_payloads(run, monkeypatch):
    client = provider(monkeypatch, [
        '{"action":"keep","fraction":1.5}', '{"action":"keep","fraction":0.5}'
    ])
    roots = []
    with tracing_context(enabled="local"):
        result = run_llm_step(
            "training", "private system prompt", "private customer context", Choice,
            options(), run, client=client, langsmith_extra={"on_end": roots.append},
        )
    assert result.fraction == .5
    root, = roots
    assert root.metadata["agent"] == "training"
    assert root.metadata["run_id"] == run.run_id
    assert root.metadata["rejected_attempts"] == 1
    assert root.inputs == {"agent": "training", "response_schema": "Choice"}
    assert root.outputs == {"response_schema": "Choice"}
    assert len(root.child_runs) == 2
    for attempt, span in enumerate(root.child_runs, 1):
        assert span.run_type == "llm" and span.name == "vertex.complete"
        assert span.metadata["agent"] == "training" and span.metadata["attempt"] == attempt
        assert span.metadata["thread_id"] == run.run_id
        assert span.metadata["ls_provider"] == "google_vertexai"
        assert span.metadata["ls_model_name"] == "gemini-test"
        assert span.metadata["usage_metadata"] == {
            "input_tokens": 120, "output_tokens": 30, "total_tokens": 150,
            "input_token_details": {"cache_read": 20},
            "output_token_details": {"reasoning": 10},
        }
        assert span.inputs == span.outputs == {}
    serialized = root.model_dump_json()
    assert all(secret not in serialized for secret in (
        "private system prompt", "private customer context", "never-upload-this"
    ))


def test_invalid_json_retains_usage_of_paid_response(monkeypatch):
    client = provider(monkeypatch, ["invalid json"])
    spans = []
    with tracing_context(enabled="local"), pytest.raises(json.JSONDecodeError):
        client.complete("secret", "secret", Choice, langsmith_extra={"on_end": spans.append})
    span, = spans
    assert span.error and span.metadata["usage_metadata"]["total_tokens"] == 150


def test_missing_provider_usage_is_explicit_not_zero(monkeypatch):
    client = provider(monkeypatch, ['{"action":"keep","fraction":0.5}'], usage=False)
    spans = []
    with tracing_context(enabled="local"):
        client.complete("secret", "secret", Choice, langsmith_extra={"on_end": spans.append})
    span, = spans
    assert span.metadata["usage_missing"] is True
    assert "usage_metadata" not in span.metadata
