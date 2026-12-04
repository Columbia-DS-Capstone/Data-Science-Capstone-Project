import csv
import json

import pytest

from agentic_gan.web import METRICS, _evaluation, _summaries


@pytest.mark.parametrize("verdict_metrics, available_metrics", [
    (("pr_auc",), METRICS),
    (METRICS, METRICS),
    (tuple(m for m in METRICS if m != "roc_auc"), tuple(m for m in METRICS if m != "roc_auc")),
])
def test_evaluation_supports_primary_only_and_legacy_verdicts(
    tmp_path, verdict_metrics, available_metrics
):
    report = tmp_path / "report"
    report.mkdir()
    verdicts = [
        {"reference": "original", "arm": arm, "fill_level": fill,
         "metric": metric, "lift": {"test": 0.02}, "verdict": "reliable gain"}
        for arm, fill in (("cleaned", 0.0), ("ctgan", 0.1))
        for metric in verdict_metrics
    ]
    (report / "evidence.json").write_text(json.dumps({"verdicts": verdicts}))
    with (report / "comparisons.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["reference", "arm", "fill_level", "metric", "split", "mean", "diff_mean"]
        )
        writer.writeheader()
        for arm, mean in (("original", 0.5), ("cleaned", 0.52), ("ctgan", 0.53)):
            for metric in available_metrics:
                writer.writerow({"reference": "original", "arm": arm, "fill_level": 0.1 if arm == "ctgan" else 0.0,
                                 "metric": metric, "split": "test", "mean": mean,
                                 "diff_mean": 0.02 if arm != "original" else ""})

    with (report / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["arm", "fill_level", "split", "selected", "model"])
        writer.writeheader()
        for _ in range(5):
            writer.writerow({"arm": "ctgan", "fill_level": 0.1, "split": "test",
                             "selected": True, "model": "LightGBM"})

    view = _evaluation(tmp_path)
    assert "roc_auc" in view["metrics"]
    assert view["reference"] == [0.5 if m in available_metrics else None for m in METRICS]
    for metric, cell in zip(METRICS, view["rows"][0]["cells"], strict=True):
        assert cell == {"mean": 0.52 if metric in available_metrics else None,
                        "lift": 0.02 if metric in available_metrics else None,
                        "verdict": "reliable gain" if metric in verdict_metrics else "not evaluated"}
    assert "Best test F1" in _summaries(tmp_path, [])["evaluation"]["headline"]

    assert {row["arm"] for row in view["rows"]} == {"cleaned", "ctgan"}
    assert {finding["arm"] for finding in view["findings"]} == {"cleaned", "ctgan"}

    assert next(row for row in view["rows"] if row["arm"] == "ctgan")["model"] == "LightGBM ×5"

    evidence = json.loads((report / "evidence.json").read_text())
    volume = {
        arm: {"arm": arm, "fill_level": level, "lift": .02, "lo": .01, "hi": .03,
              "reason": "validation decision", "evidence": [
                  {"fill_level": .1, "lift": .02, "lo": .01, "hi": .03}
              ]}
        for arm, level in (("ctgan", .1), ("smotenc", 0.0))
    }
    evidence["volume_decision"] = volume
    (report / "evidence.json").write_text(json.dumps(evidence))
    updated = _evaluation(tmp_path)
    assert updated["volume_decisions"] == volume
    assert all(row["chosen"] for row in updated["rows"])


def test_dashboard_lists_ready_default_dataset(tmp_path, monkeypatch):
    from dataclasses import replace

    from agentic_gan import web
    from agentic_gan.utils.datasets import DATASETS

    source = tmp_path / "default.csv"
    source.write_text("y\n1\n")
    monkeypatch.setattr(web, "DATASETS", {"default": replace(DATASETS["default"], file=str(source))})
    assert web.datasets()["datasets"] == [{"name": "default", "target": "y", "ready": True}]


def test_run_view_reads_live_generation_progress_and_supports_old_runs(tmp_path, monkeypatch):
    from agentic_gan import web
    from agentic_gan.orchestrator.manifest import create_run
    from agentic_gan.schemas import RunConfig
    from agentic_gan.utils.progress import save_progress

    source = tmp_path / "source.csv"
    source.write_text("x,y\n1,1\n0,0\n")
    run = create_run(RunConfig(
        dataset_name="default", dataset_path=source, target="y", positive_class=1,
    ), runs_dir=tmp_path / "runs")
    monkeypatch.setattr(web, "RUNS", run.root.parent)
    assert web.run_view(run.run_id)["generation_progress"] is None
    assert web.run_view(run.run_id)["training_progress"] is None
    progress = {
        "generator": "ctgan", "attempt": 2,
        "training": {"completed": 123, "total": 300, "status": "running"},
        "sampling": {"completed": 0, "total": None, "status": "pending"},
    }
    path = run.subdir("synthetic") / "progress.json"
    save_progress(path, progress)
    assert web.run_view(run.run_id)["generation_progress"] == progress
    progress["sampling"] = {"completed": 600, "total": 1000, "status": "running"}
    save_progress(path, progress)
    assert web.run_view(run.run_id)["generation_progress"]["sampling"]["completed"] == 600
    training_progress = {"completed": 3, "total": 20, "status": "running",
                         "detail": "Logistic · cleaned", "model": "Logistic"}
    save_progress(run.subdir("models") / "progress.json", training_progress)
    assert web.run_view(run.run_id)["training_progress"] == training_progress
    state = json.loads(run.state_path.read_text())
    state["stages"]["training"]["status"] = "FAILED"
    run.state_path.write_text(json.dumps(state))
    assert web.run_view(run.run_id)["training_progress"]["status"] == "failed"


def test_dashboard_launch_honors_langsmith_settings_without_starting_run(tmp_path, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from agentic_gan import web
    from agentic_gan.utils.datasets import DATASETS

    (tmp_path / "default.csv").write_text("y\n1\n")
    (tmp_path / ".env").write_text("LANGSMITH_TRACING=true\n")
    monkeypatch.setattr(web, "ROOT", tmp_path)
    monkeypatch.setattr(web, "DATASETS", {"default": replace(DATASETS["default"], file="default.csv")})
    monkeypatch.setattr(web, "_proc", None)
    monkeypatch.delenv("LANGSMITH_TRACING")
    launched = []

    def fake_popen(args, **kwargs):
        launched.append((args, kwargs))
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(web.subprocess, "Popen", fake_popen)
    assert web.start_run("default") == 202
    args, kwargs = launched[0]
    assert args[-2:] == ["--dataset", "default"]
    assert kwargs["env"]["LANGSMITH_TRACING"] == "true"
    assert kwargs["env"]["LANGSMITH_HIDE_INPUTS"] == "true"
    assert kwargs["env"]["LANGSMITH_HIDE_OUTPUTS"] == "true"
