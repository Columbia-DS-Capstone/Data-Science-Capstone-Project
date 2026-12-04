"""Offline reporting tests, using real training output and scripted narratives."""

import json
from dataclasses import replace

import pandas as pd
import pytest
from test_training_agent import make_experiment, tiny_suite

from agentic_gan.agents import evaluation
from agentic_gan.agents.training import run_training
from agentic_gan.llm import FakeLLM, RuleOverrideError
from agentic_gan.orchestrator.decisions import log_decision, read_decisions
from agentic_gan.schemas import EvaluationInput, Stage, Status, VolumeDecision
from agentic_gan.tools import baselines


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(baselines, "build_models", tiny_suite)
    request, run, *_ = make_experiment(tmp_path)
    result = run_training(request, run)
    treatments = run.subdir("profile") / "treatment_log.csv"
    treatments.write_text("column,treatment\nLIMIT_BAL,median\n")
    incoming = EvaluationInput(
        config=request.config,
        training=result,
        treatment_log_path=treatments,
        decision_log_path=run.decisions_path,
        manifest_path=run.manifest_path,
        state_path=run.state_path,
    )
    return incoming, run


def answer(**changes):
    return {**evaluation.FALLBACK.model_dump(), **changes}


def test_verified_narrative_tools_and_registered_artifacts(experiment):
    request, run = experiment
    fake = FakeLLM([answer(summary="The observed results use 24 test rows.")])
    result = evaluation.run_evaluation(request, run, client=fake)
    assert result.status is Status.SUCCESS and result.numbers_verified
    assert len(fake.calls) == 1
    report = result.report_path.read_text()
    assert "The observed results" in report
    assert "## Negative or inconclusive results" in report
    assert "## Who benefits" in report
    assert "Small test positive counts" in report
    assert evaluation.evaluation_tools.verify_report_numbers(
        report, result.metrics_table_paths
    ).verified
    tables = {p.stem: p for p in result.metrics_table_paths}
    comparison = pd.read_csv(tables["comparisons"])
    assert {"original", "cleaned", "smotenc"} <= set(comparison.reference)
    assert {"roc_auc", "accuracy"} <= set(pd.read_csv(tables["metrics"]).columns)
    winner = next(record for record in request.training.records if record.selected)
    for split, path in (
        ("validation", winner.val_predictions_path),
        ("test", winner.test_predictions_path),
    ):
        rows = comparison[comparison.split.eq(split)]
        rate = pd.read_csv(path).y_true.mean()
        for metric, label, baseline in (
            ("pr_auc", "PR-AUC", rate),
            ("roc_auc", "AUROC", 0.5),
            ("accuracy", "Accuracy", rate**2 + (1 - rate) ** 2),
        ):
            scored = rows[rows.metric.eq(metric)]
            assert scored.random_baseline.tolist() == pytest.approx([baseline] * len(scored))
            assert scored.positive_rate.tolist() == pytest.approx([rate] * len(scored))
            mean = scored.iloc[0]["mean"]
            assert f"| {split} | {label} | {mean:.6f} | {baseline:.6f} | {rate:.6f} |" in report
    evidence = json.loads(tables["evidence"].read_text())
    assert {verdict["metric"] for verdict in evidence["verdicts"]} == {"pr_auc"}
    prompt, context, _ = fake.calls[0]
    assert all(term in prompt for term in ("AUROC", "accuracy", "positive rate"))
    assert "random_baseline" in json.loads(context)["comparisons"][0]
    segments = pd.read_csv(tables["segments"])
    assert not segments.empty and segments.small.any()
    assert run.load_manifest().register(run, Stage.EVALUATION, result).verify(run) == []


def test_fewer_than_three_seeds_get_bootstrap_verdicts_with_intervals(experiment):
    request, run = experiment  # two seeds, so the seed-spread rule cannot decide
    result = evaluation.run_evaluation(request, run, client=FakeLLM([answer()]))

    assert result.status is Status.SUCCESS and result.numbers_verified
    tables = {p.stem: p for p in result.metrics_table_paths}
    comparison = pd.read_csv(tables["comparisons"])
    scored = comparison[
        comparison.arm.ne(comparison.reference) & comparison.metric.isin(["pr_auc", "roc_auc"])
    ]
    assert scored.boot_lo.notna().all() and (scored.boot_lo <= scored.boot_hi).all()
    assert (scored.boot_seed == 42).all()  # the bootstrap uses the lowest seed
    evidence = json.loads(tables["evidence"].read_text())
    assert {verdict["basis"] for verdict in evidence["verdicts"]} == {"paired bootstrap"}
    assert "not enough paired seeds" not in {verdict["verdict"] for verdict in evidence["verdicts"]}
    report = result.report_path.read_text()
    assert "boot_lo" in report and "paired bootstrap" in report


def test_missing_scores_are_logged_and_the_report_still_completes(experiment, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("no score file")

    monkeypatch.setattr(evaluation.evaluation_tools, "load_selected_scores", missing)
    request, run = experiment

    result = evaluation.run_evaluation(request, run, client=FakeLLM([answer()]))

    assert result.status is Status.SUCCESS and result.numbers_verified
    decisions = read_decisions(run)
    (step,) = decisions[decisions.rule.eq("bootstrap")].itertuples()
    assert step.outcome == "UNAVAILABLE" and "no score file" in step.rationale
    evidence = json.loads(
        next(p for p in result.metrics_table_paths if p.stem == "evidence").read_text()
    )
    assert {verdict["verdict"] for verdict in evidence["verdicts"]} == {"not enough paired seeds"}


def test_made_up_number_rejected_then_regenerated_once(experiment):
    request, run = experiment
    fake = FakeLLM(
        [
            answer(summary="The AUROC random baseline was 0.987654321."),
            answer(summary="Only recorded evidence is reported."),
        ]
    )
    result = evaluation.run_evaluation(request, run, client=fake)
    assert result.status is Status.SUCCESS and len(fake.calls) == 2
    assert "0.987654321" not in result.report_path.read_text()
    assert "Only recorded evidence" in result.report_path.read_text()
    decisions = read_decisions(run)
    assert "REJECTED" in decisions.outcome.tolist()
    assert "LLM_FALLBACK" not in decisions.outcome.tolist()


def test_repeated_fabrication_uses_verified_plain_template(experiment):
    request, run = experiment
    fake = FakeLLM([answer(improvements="Performance improved by 654321%.")] * 2)
    result = evaluation.run_evaluation(request, run, client=fake)
    assert result.numbers_verified and len(fake.calls) == 2
    assert evaluation.FALLBACK.summary in result.report_path.read_text()
    assert "654321" not in result.report_path.read_text()
    assert "LLM_FALLBACK" in read_decisions(run).outcome.tolist()


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("offline"), {"summary": "missing sections"}, {**answer(), "threshold": 1}],
)
def test_call_or_schema_failure_uses_same_retry_budget(experiment, failure):
    request, run = experiment
    fake = FakeLLM([failure, failure])
    result = evaluation.run_evaluation(request, run, client=fake)
    assert result.status is Status.SUCCESS and len(fake.calls) == 2
    assert "LLM_FALLBACK" in read_decisions(run).outcome.tolist()


def test_unavailable_gan_and_unset_volume_are_explicit(experiment):
    request, run = experiment
    run.load_state().with_gan(False, "Quality gate did not pass").save(run.state_path)
    result = evaluation.run_evaluation(request, run, client=FakeLLM([answer()]))
    report = result.report_path.read_text()
    assert "Unavailable" in report and "volume rule did not run" in report
    comparison = pd.read_csv(next(p for p in result.metrics_table_paths if p.stem == "comparisons"))
    assert "ctgan" not in comparison.arm.tolist()
    evidence = json.loads(
        next(p for p in result.metrics_table_paths if p.stem == "evidence").read_text()
    )
    assert evidence["gan_unavailable_reason"] == "Quality gate did not pass"


@pytest.mark.parametrize("level", [0.0, 0.25])
def test_volume_choice_is_verified_and_highlighted_in_report(experiment, level):
    request, run = experiment
    run.load_state().with_volume_decision({"smotenc": {
        "arm": "smotenc", "fill_level": level,
        "lift": 0.0 if level == 0 else .02, "lo": 0.0, "hi": .03,
        "reason": "No synthetic fill reliably helped; recommend the cleaned real-only arm."
        if level == 0 else "Largest reliable validation PR-AUC lift.",
        "evidence": [{"fill_level": .25, "lift": .02, "lo": 0.0, "hi": .03}],
    }}).save(run.state_path)
    result = evaluation.run_evaluation(request, run, client=FakeLLM([answer()]))
    assert result.status is Status.SUCCESS and result.numbers_verified
    report = result.report_path.read_text()
    assert f"Chosen fill {level * 100:g}% for smotenc because" in report
    if level == 0:
        assert "recommend the cleaned real-only arm" in report
    comparison = pd.read_csv(next(p for p in result.metrics_table_paths if p.stem == "comparisons"))
    chosen = comparison[comparison.volume_choice.eq("chosen")]
    assert not chosen.empty
    assert set(chosen.arm) == {"cleaned" if level == 0 else "smotenc"}
    assert set(chosen.fill_level) == {level}
    verified = evaluation.evaluation_tools.verify_report_numbers(report, result.metrics_table_paths)
    assert verified.verified


def test_report_reads_per_arm_evidence_with_single_ctgan_state(experiment):
    request, run = experiment
    run.load_state().with_volume_decision(
        VolumeDecision(level=0.0, reason="No CTGAN set passed the gate")
    ).save(run.state_path)
    for arm, level in (("ctgan", 0.0), ("smotenc", 0.25)):
        log_decision("orchestrator", "volume_decision", {"split": "validation"},
                     {"arm": arm, "fill_level": level, "reason": "Validation choice",
                      "lift": 0.0, "lo": 0.0, "hi": 0.0, "evidence": []},
                     "Validation choice", run=run)
    result = evaluation.run_evaluation(request, run, client=FakeLLM([answer()]))
    assert result.status is Status.SUCCESS and result.numbers_verified
    report = result.report_path.read_text()
    assert "Chosen fill 0% for ctgan because Validation choice" in report
    assert "Chosen fill 25% for smotenc because Validation choice" in report
    assert evaluation.evaluation_tools.verify_report_numbers(
        report, result.metrics_table_paths
    ).verified


def test_rule_mutation_is_rejected(experiment):
    request, run = experiment

    class MutatingLLM:
        def complete(self, *args):
            cfg = run.load_config()
            run.config_path.write_text(cfg.updated(min_rows=cfg.min_rows + 1).to_yaml())
            return answer()

    with pytest.raises(RuleOverrideError):
        evaluation.run_evaluation(request, run, client=MutatingLLM())
    assert not (run.subdir("report") / "final_report.md").exists()


def test_template_failure_returns_failed_not_unverified_success(experiment, monkeypatch):
    request, run = experiment
    original = evaluation.evaluation_tools.verify_report_numbers
    monkeypatch.setattr(
        evaluation.evaluation_tools,
        "verify_report_numbers",
        lambda *a, **k: replace(original(*a, **k), verified=False),
    )
    fake = FakeLLM([answer()])
    result = evaluation.run_evaluation(request, run, client=fake)
    assert result.status is Status.FAILED and not result.numbers_verified
    assert not fake.calls and result.report_path is None


def test_final_report_is_checked_even_after_narrative_validation(experiment, monkeypatch):
    request, run = experiment
    original = evaluation.evaluation_tools.verify_report_numbers
    calls = []

    def checker(*args, **kwargs):
        calls.append(1)
        result = original(*args, **kwargs)
        # Initial template, runtime fallback, LLM answer, final rendered report.
        return replace(result, verified=False) if len(calls) == 4 else result

    monkeypatch.setattr(evaluation.evaluation_tools, "verify_report_numbers", checker)
    result = evaluation.run_evaluation(request, run, client=FakeLLM([answer()]))
    assert result.status is Status.FAILED and not result.numbers_verified
    assert not (run.subdir("report") / "final_report.md").exists()


def test_missing_segment_columns_are_an_explicit_limitation(experiment, monkeypatch):
    request, run = experiment
    monkeypatch.setattr(evaluation, "SEGMENT_COLUMNS", ())
    result = evaluation.run_evaluation(request, run, client=FakeLLM([answer()]))
    assert result.status is Status.SUCCESS
    assert "who benefits by group is unknown" in result.report_path.read_text()
    segments = pd.read_csv(next(p for p in result.metrics_table_paths if p.stem == "segments"))
    assert segments.empty


def test_result_artifacts_cannot_change_during_narration(experiment):
    request, run = experiment

    class MutatingLLM:
        def complete(self, *args):
            path = run.subdir("report") / "evidence.json"
            data = json.loads(path.read_text())
            data["invented"] = 987654321
            path.write_text(json.dumps(data))
            return answer(summary="The test set has 987654321 rows.")

    with pytest.raises(RuleOverrideError):
        evaluation.run_evaluation(request, run, client=MutatingLLM())
    assert not (run.subdir("report") / "final_report.md").exists()
