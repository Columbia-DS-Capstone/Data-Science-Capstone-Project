"""Real progress counters and error handling without a live pipeline or neural-network fit."""

import json
from threading import Event
from threading import enumerate as threads
from types import SimpleNamespace

import pytest
from test_selection import _bank_frame, _config, _request
from test_selection import gan as gan_fixture

from agentic_gan.agents.model_selection import run_model_selection
from agentic_gan.utils.progress import observe_epochs, report_progress, save_progress

gan = gan_fixture


def test_completed_epochs_are_observed_and_thread_stops():
    model = SimpleNamespace(loss_values=[])
    seen = []
    tick = Event()

    def callback(completed, total):
        seen.append((completed, total))
        if completed == 1:
            tick.set()

    with observe_epochs(model, 2, callback):
        model.loss_values = [1]
        assert tick.wait(2), "observer did not see the completed epoch"
        model.loss_values = [1, 2]
    assert seen[0] == (0, 2) and (1, 2) in seen and seen[-1] == (2, 2)
    assert not any(thread.name == "ctgan-progress" for thread in threads())


def test_failed_fit_is_not_reported_complete_and_observer_stops():
    seen = []
    with pytest.raises(RuntimeError, match="fit failed"), observe_epochs(
        SimpleNamespace(loss_values=[]), 3, lambda done, total: seen.append((done, total))
    ):
        raise RuntimeError("fit failed")
    assert seen == [(0, 3)]
    assert not any(thread.name == "ctgan-progress" for thread in threads())


def test_telemetry_failures_do_not_fail_the_model_run(tmp_path, monkeypatch):
    from agentic_gan.utils import progress

    def fail(*args):
        raise OSError("disk unavailable")

    report_progress(fail, 1, 2)
    monkeypatch.setattr(progress, "write_text_atomic", fail)
    save_progress(tmp_path / "progress.json", {"completed": 1})


def test_pipeline_progress_persists_live_counters_and_saved_sample_count(
    tmp_path, monkeypatch, gan
):
    request, run, _ = _request(tmp_path, _config(tmp_path), _bank_frame(), 500, 1500)
    path = run.subdir("synthetic") / "progress.json"
    original = gan.train

    def train(*args, **kwargs):
        before = json.loads(path.read_text())
        assert before["training"]["completed"] == 0
        assert before["sampling"]["status"] == "pending"
        kwargs["progress_callback"](10, kwargs["epochs"])
        assert json.loads(path.read_text())["training"]["completed"] == 10
        return original(*args, **kwargs)

    monkeypatch.setattr("agentic_gan.tools.ctgan.train_ctgan", train)
    output = run_model_selection(request, run)
    progress = json.loads(path.read_text())
    assert progress["attempt"] == 1 and progress["generator"] == "ctgan"
    assert progress["training"] == {"completed": 300, "total": 300, "status": "completed"}
    assert progress["sampling"]["status"] == "completed"
    assert progress["sampling"]["completed"] == max(item.rows for item in output.synthetic_sets)


@pytest.mark.parametrize("phase", ["training", "sampling"])
def test_generator_failures_are_recorded_in_progress(tmp_path, monkeypatch, gan, phase):
    request, run, _ = _request(tmp_path, _config(tmp_path), _bank_frame(), 500, 1500)

    def fail(*args, **kwargs):
        raise RuntimeError("generation failed")

    target = "agentic_gan.tools.ctgan.train_ctgan" if phase == "training" else (
        "agentic_gan.agents.model_selection.sample_for_fill"
    )
    monkeypatch.setattr(target, fail)
    with pytest.raises(RuntimeError, match="generation failed"):
        run_model_selection(request, run)
    progress = json.loads((run.subdir("synthetic") / "progress.json").read_text())
    assert progress[phase]["status"] == "failed"
