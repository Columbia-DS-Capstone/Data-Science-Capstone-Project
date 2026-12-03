"""Keep tests off the network: only RUN_LIVE_LLM=1 lets a test see the Vertex settings."""

import os

import pytest

VERTEX_SETTINGS = ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "VERTEX_MODEL")


@pytest.fixture(autouse=True)
def no_vertex_unless_live(monkeypatch):
    """A teammate with Vertex set up would otherwise make real calls from any test that has no
    fake client, and the same test would pass or fail depending on whose machine runs it."""
    if not os.environ.get("RUN_LIVE_LLM"):
        for name in VERTEX_SETTINGS:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def short_bank_recipe(monkeypatch, request):
    """Bank's earlier 300-epoch, all-rows recipe, for tests of the retry mechanics.

    Those tests use bounds that stop at 600, so the real 3,000-epoch recipe (#153) is out of
    their range. Recipe, bounds and long-run behaviour are tested with the real recipe.
    """
    from dataclasses import replace

    from agentic_gan.agents import model_selection
    from agentic_gan.tools import ctgan_sampling

    real = ctgan_sampling.recipe_for

    def short(dataset):
        recipe = real(dataset)
        if dataset == "bank_marketing":
            return replace(recipe, epochs=300, train_rows="all")
        return recipe

    monkeypatch.setattr(model_selection, "recipe_for", short)
    if hasattr(request.module, "recipe_for"):
        monkeypatch.setattr(request.module, "recipe_for", short)
