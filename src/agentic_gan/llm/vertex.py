"""Gemini on Vertex through its OpenAI-compatible endpoint."""

import json
import os

import google.auth
from google.auth.transport.requests import Request
from langsmith import get_current_run_tree, traceable
from openai import OpenAI
from pydantic import BaseModel

# A stalled call must not hold up a run for the OpenAI client's default of ten minutes.
DEFAULT_TIMEOUT_SECONDS = 90


class VertexClient:
    def __init__(self):
        self.project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        self.location = os.environ.get("GOOGLE_CLOUD_LOCATION")
        self.model = os.environ.get("VERTEX_MODEL")
        if not all((self.project, self.location, self.model)):
            raise ValueError("Set GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, and VERTEX_MODEL")
        self.credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )

    @traceable(name="vertex.complete", run_type="llm",
               process_inputs=lambda _: {}, process_outputs=lambda _: {})
    def complete(self, system_prompt: str, context: str, output_model: type[BaseModel]):
        self.last_usage = None
        span = get_current_run_tree()
        if span is not None:
            span.add_metadata({
                "ls_provider": "google_vertexai", "ls_model_type": "chat",
                "ls_model_name": self.model.removeprefix("google/"),
                "response_schema": output_model.__name__,
            })
        self.credentials.refresh(Request())
        host = (
            "aiplatform.googleapis.com"
            if self.location == "global"
            else f"{self.location}-aiplatform.googleapis.com"
        )
        with OpenAI(
            base_url=(
                f"https://{host}/v1/projects/{self.project}/locations/"
                f"{self.location}/endpoints/openapi"
            ),
            api_key=self.credentials.token,
            max_retries=0,
            timeout=float(os.environ.get("VERTEX_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)),
        ) as client:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": context},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": output_model.__name__,
                        "schema": output_model.model_json_schema(),
                        "strict": True,
                    },
                },
                temperature=0,
            )
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = {
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                "reasoning_tokens": getattr(
                    getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None
                ),
                "cached_tokens": getattr(
                    getattr(usage, "prompt_tokens_details", None), "cached_tokens", None
                ),
            }
        if span is not None:
            if usage is None:
                span.add_metadata({"usage_missing": True})
            else:
                tokens = {
                    "input_tokens": usage.prompt_tokens,
                    "output_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                }
                cached = getattr(
                    getattr(usage, "prompt_tokens_details", None), "cached_tokens", None
                )
                reasoning = getattr(
                    getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None
                )
                if cached is not None:
                    tokens["input_token_details"] = {"cache_read": cached}
                if reasoning is not None:
                    tokens["output_token_details"] = {"reasoning": reasoning}
                actual_model = getattr(response, "model", None) or self.model
                span.add_metadata({"usage_metadata": tokens,
                                   "ls_model_name": actual_model.removeprefix("google/")})
        # Record billed usage before parsing: invalid JSON still consumed provider tokens.
        return json.loads(response.choices[0].message.content)
