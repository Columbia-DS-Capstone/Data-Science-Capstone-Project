"""Validation-only volume choice and saved-score alignment."""

from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from agentic_gan.tools import volume
from agentic_gan.tools.evaluation import BootstrapResult


@pytest.fixture
def scores():
    y = np.tile([0, 0, 0, 1], 100)
    rng = np.random.default_rng(7)
    base = np.clip(0.2 * y + rng.uniform(0, 0.8, len(y)), 0, 1)
    return y, {0.0: base, 0.01: base.copy(), 0.025: y * 0.8 + 0.1, 0.1: 1 - y * 0.8}


def test_best_reliable_level_chosen_and_negative_lift_rejected(scores):
    y, predictions = scores
    decision = volume.pick_fill(y, predictions, arm="ctgan", n_boot=100, seed=42)
    assert decision.fill_level == 0.025 and decision.lo > 0
    assert next(row for row in decision.evidence if row["fill_level"] == 0.1)["lift"] < 0
    assert decision.reason and len(decision.evidence) == 3


def test_no_gain_recommends_real_only(scores):
    y, predictions = scores
    result = volume.pick_fill(y, {0.0: predictions[0.0], 0.1: predictions[0.0]},
                              arm="smotenc", n_boot=50)
    assert result.fill_level == result.lift == result.lo == result.hi == 0
    assert "0% (cleaned)" in result.reason


def test_equal_lifts_choose_smaller_fill(scores, monkeypatch):
    y, predictions = scores
    monkeypatch.setattr(
        volume, "paired_bootstrap", lambda *a, **k: BootstrapResult(.1, .01, .2, 10)
    )
    result = volume.pick_fill(y, predictions, arm="ctgan")
    assert result.fill_level == 0.01


def test_missing_reference_rejected(scores):
    y, predictions = scores
    with pytest.raises(ValueError, match="0.0"):
        volume.pick_fill(y, {0.1: predictions[0.1]}, arm="ctgan")


def test_same_seed_same_decision(scores):
    y, predictions = scores
    kwargs = {"arm": "ctgan", "n_boot": 30, "seed": 42}
    assert volume.pick_fill(y, predictions, **kwargs) == volume.pick_fill(y, predictions, **kwargs)


@pytest.mark.parametrize("bad", [[0.5], [np.nan] * 400])
def test_invalid_probability_inputs_rejected(scores, bad):
    with pytest.raises(ValueError):
        volume.pick_fill(scores[0], {0.0: bad}, arm="ctgan")


def test_no_accepted_candidates_is_explicit(scores):
    result = volume.pick_fill(scores[0], {0.0: scores[1][0.0]}, arm="ctgan")
    assert result.fill_level == 0 and not result.evidence
    assert "no positive fill levels" in result.reason


def test_saved_score_loader_reads_validation_only_and_checks_alignment(monkeypatch):
    metrics = pd.DataFrame([
        {"arm": arm, "fill_level": fill, "seed": 42, "split": part,
         "status": "SUCCESS", "selected": True}
        for arm, fill in [("cleaned", 0.0), ("smotenc", 0.1)]
        for part in ("validation", "test")
    ])
    calls = []
    def load(*args, **kwargs):
        calls.append(kwargs)
        return pd.DataFrame({"source_row": [2, 4, 6, 8], "y_true": [0, 1, 0, 1],
                             "probability": [0.1, 0.9, 0.2, 0.8]})
    monkeypatch.setattr(volume, "load_selected_scores", load)
    decisions = volume.decisions_from_models("unused", metrics, seed=42, n_boot=5)
    assert all(call["split"] == "validation" for call in calls)
    assert set(decisions) == {"ctgan", "smotenc"}
    assert asdict(decisions["ctgan"])["fill_level"] == 0

    def mismatched(*args, **kwargs):
        frame = load(*args, **kwargs)
        if kwargs["arm"] == "smotenc":
            frame.loc[0, "source_row"] = 3
        return frame
    monkeypatch.setattr(volume, "load_selected_scores", mismatched)
    with pytest.raises(ValueError, match="rows/labels differ"):
        volume.decisions_from_models("unused", metrics, seed=42, n_boot=5)
