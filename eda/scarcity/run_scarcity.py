"""Scarce-data test (#155): does SMOTENC or positive-class weighting help when positives are rare?

For Bank and Default, keep every training negative and 5%, 10% or 25% of the training positives
(`positives.sample(frac=share, random_state=draw)`, draws 1, 2 and 3). Validation and test are the
frozen cleaned splits and do not change. Each draw is scored with these arms:

- cleaned: the scarce training rows as they are
- weight: positive rows weighted 2, 4 or negatives/positives
- smotenc: SMOTENC rows at 2.5, 5, 10, 25 and 50% of the class gap (one 50% pool per draw,
  seed=draw, shuffled with random_state=draw, nested prefixes per fill)

Every setting fits the frozen four-model suite (model seed 42) and keeps the model with the best
validation PR-AUC. Within each arm the setting with the best validation PR-AUC is kept. The kept
setting is compared with the cleaned arm of the same draw by a paired bootstrap on validation and
test (1,000 class-stratified resamples, bootstrap seed 0).

    uv run python eda/scarcity/run_scarcity.py --datasets bank_marketing default

Writes results/scarcity/{fits,selected,summary}.csv. Fits record every model; selected holds one
row per dataset, share, draw and arm; summary averages the test lift over the three draws.
The `models` column of selected says which suite the selection used: "all" (the frozen four
models) or "lgbm_catboost" (LightGBM and CatBoost only, to compare with the Nov 29 scratch run).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from agentic_gan.agents.training import (
    ArmEncoder,
    _find_training_protocol,
    _inputs,
    _model_data,
    _synthetic,
)
from agentic_gan.schemas import fill_rows
from agentic_gan.tools import baselines
from agentic_gan.tools.baselines import pr_auc_score
from agentic_gan.tools.evaluation import paired_bootstrap
from agentic_gan.tools.smotenc import smotenc_rows
from agentic_gan.tools.training_grid import build_request

ROOT = Path(__file__).resolve().parents[2]
SHARES = (0.05, 0.10, 0.25)
DRAWS = (1, 2, 3)
MODEL_SEED = 42
POSITIVE_WEIGHTS = ("2", "4", "neg/pos")
SMOTENC_FILLS = (0.025, 0.05, 0.10, 0.25, 0.50)
MODEL_SUITES = {"all": None, "lgbm_catboost": ("LightGBM", "CatBoost")}


def load_frozen_splits(dataset: str, runs_dir: Path):
    """The verified cleaned splits for one dataset, exactly as the training agent reads them."""
    request, run = build_request(dataset, [MODEL_SEED], (0.25,), runs_dir=runs_dir)
    protocol_path = _find_training_protocol(request.config)
    config, _raw, cleaned, _protocol, plan = _inputs(request, run, protocol_path)
    if plan is not None:
        raise ValueError(
            f"{dataset} uses a treatment plan; this script expects the shared cleaning"
        )
    return config, cleaned, run.root.name


def scarce_train(train: pd.DataFrame, target: str, share: float, draw: int) -> pd.DataFrame:
    """All negatives and a `share` of the positives, in the original row order."""
    positives = train[train[target].eq(1)]
    kept = positives.sample(frac=share, random_state=draw)
    return train[train[target].eq(0) | train.index.isin(kept.index)]


def smotenc_pool(train: pd.DataFrame, config, draw: int) -> pd.DataFrame:
    """One SMOTENC pool for the largest fill, shuffled, so each fill is a prefix of it."""
    positives = int(train[config.target].sum())
    rows = fill_rows(max(SMOTENC_FILLS), positives, len(train) - positives)
    discrete = [c for c in train if c in config.discrete or c.endswith(("__missing", "_indicator"))]
    pool = smotenc_rows(
        train.reset_index(drop=True),
        config.target,
        rows,
        discrete_columns=discrete,
        seed=draw,
        k_neighbors=min(5, positives - 1),
    )
    return pool.sample(frac=1.0, random_state=draw).reset_index(drop=True)


def training_settings(train: pd.DataFrame, config, draw: int):
    """(arm, setting, fill_level, synthetic rows or None, positive-row weight) for every setting."""
    positives = int(train[config.target].sum())
    negatives = len(train) - positives
    settings = [("cleaned", "none", 0.0, None, 1.0)]
    for label in POSITIVE_WEIGHTS:
        weight = negatives / positives if label == "neg/pos" else float(label)
        settings.append(("weight", label, 0.0, None, weight))
    pool = smotenc_pool(train, config, draw)
    for fill in SMOTENC_FILLS:
        count = fill_rows(fill, positives, negatives)
        rows = _synthetic(pool.head(count), train, config.target, count)
        settings.append(("smotenc", f"{fill:g}", fill, rows, 1.0))
    return settings


def fit_setting(train, validation, test, config, synthetic_rows, positive_weight, scores_out):
    """Fit the four-model suite on one training set; return one metrics row per model."""
    X_train, y_train = _model_data(train, config, synthetic=synthetic_rows)
    weights = np.where(y_train.to_numpy() == 1, positive_weight, 1.0)
    rows = []
    for name, estimator in baselines.build_models(MODEL_SEED).items():
        model = baselines._with_preprocessing(estimator, ArmEncoder(config))
        fit_params, applied = baselines.sample_weight_fit_params(model, weights)
        model.fit(X_train, y_train, **fit_params)
        row = {"model": name, "weight_applied": applied, "training_rows": len(X_train)}
        for split, table in (("validation", validation), ("test", test)):
            features, labels = _model_data(table, config)
            probabilities = model.predict_proba(features)[:, 1]
            row[f"{split}_pr_auc"] = pr_auc_score(labels, probabilities)
            scores_out[(name, split)] = probabilities
        row["validation_range"] = float(np.ptp(scores_out[(name, "validation")]))
        rows.append(row)
    return rows


def best_model(fits: pd.DataFrame, suite: str) -> pd.Series:
    """The model with the best validation PR-AUC, among the suite's models with varying scores."""
    allowed = MODEL_SUITES[suite]
    eligible = fits[fits["validation_range"].gt(0)]
    if allowed is not None:
        eligible = eligible[eligible["model"].isin(allowed)]
    return eligible.loc[eligible["validation_pr_auc"].idxmax()]


def run_dataset(dataset: str, runs_dir: Path, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    config, cleaned, run_id = load_frozen_splits(dataset, runs_dir)
    validation, test = cleaned["validation"], cleaned["test"]
    labels = {
        split: table[config.target].to_numpy()
        for split, table in (("validation", validation), ("test", test))
    }
    fit_rows, selected_rows = [], []
    for share in SHARES:
        for draw in DRAWS:
            train = scarce_train(cleaned["train"], config.target, share, draw)
            positives = int(train[config.target].sum())
            scores = {}
            for arm, setting, fill, synthetic_rows, weight in training_settings(
                train, config, draw
            ):
                setting_scores = {}
                for row in fit_setting(
                    train, validation, test, config, synthetic_rows, weight, setting_scores
                ):
                    row.update(
                        dataset=dataset,
                        share=share,
                        draw=draw,
                        positives_kept=positives,
                        negatives=len(train) - positives,
                        arm=arm,
                        setting=setting,
                        fill_level=fill,
                        positive_weight=weight,
                        synthetic_rows=0 if synthetic_rows is None else len(synthetic_rows),
                        run_id=run_id,
                    )
                    fit_rows.append(row)
                scores[(arm, setting)] = setting_scores
            fits = pd.DataFrame([r for r in fit_rows if r["share"] == share and r["draw"] == draw])
            for suite in MODEL_SUITES:
                chosen = {}
                for (arm, setting), group in fits.groupby(["arm", "setting"], sort=False):
                    chosen[(arm, setting)] = best_model(group, suite)
                reference = chosen[("cleaned", "none")]
                for arm in ("cleaned", "weight", "smotenc"):
                    candidates = {k: v for k, v in chosen.items() if k[0] == arm}
                    key = max(candidates, key=lambda k: candidates[k]["validation_pr_auc"])
                    pick = candidates[key]
                    row = {
                        "dataset": dataset,
                        "share": share,
                        "draw": draw,
                        "models": suite,
                        "positives_kept": positives,
                        "arm": arm,
                        "setting": key[1],
                        "fill_level": pick["fill_level"],
                        "positive_weight": pick["positive_weight"],
                        "model": pick["model"],
                        "val_pr_auc": pick["validation_pr_auc"],
                        "test_pr_auc": pick["test_pr_auc"],
                        "cleaned_model": reference["model"],
                        "cleaned_val_pr_auc": reference["validation_pr_auc"],
                        "cleaned_test_pr_auc": reference["test_pr_auc"],
                        "run_id": run_id,
                    }
                    for split, prefix in (("validation", "val"), ("test", "test")):
                        base = scores[("cleaned", "none")][(reference["model"], split)]
                        other = scores[key][(pick["model"], split)]
                        result = paired_bootstrap(labels[split], base, other, n_boot=n_boot, seed=0)
                        row[f"{prefix}_lift"] = result.diff
                        row[f"{prefix}_lo"] = result.lo
                        row[f"{prefix}_hi"] = result.hi
                    selected_rows.append(row)
            print(f"{dataset} share={share:g} draw={draw}: {len(fits)} fits", flush=True)
    return pd.DataFrame(fit_rows), pd.DataFrame(selected_rows)


def verdict(row: pd.Series) -> str:
    """#138 rule: gain if both intervals are above 0, loss if both are below 0."""
    if row["val_lo"] > 0 and row["test_lo"] > 0:
        return "gain"
    if row["val_hi"] < 0 and row["test_hi"] < 0:
        return "loss"
    return "inconclusive"


def summarize(selected: pd.DataFrame) -> pd.DataFrame:
    """Mean lift over the three draws, and verdict counts, per dataset, suite, share and arm."""
    treated = selected[selected["arm"].ne("cleaned")].copy()
    treated["verdict"] = treated.apply(verdict, axis=1)
    summary = treated.groupby(["dataset", "models", "share", "arm"], as_index=False).agg(
        draws=("draw", "nunique"),
        mean_val_lift=("val_lift", "mean"),
        mean_test_lift=("test_lift", "mean"),
        min_test_lift=("test_lift", "min"),
        max_test_lift=("test_lift", "max"),
        gains=("verdict", lambda v: int((v == "gain").sum())),
        losses=("verdict", lambda v: int((v == "loss").sum())),
        settings=("setting", lambda v: ",".join(v)),
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["bank_marketing", "default"])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "scarcity")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "scarcity")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    start = time.perf_counter()
    all_fits, all_selected = [], []
    with threadpool_limits(limits=2):
        for dataset in args.datasets:
            fits, selected = run_dataset(dataset, args.runs_dir, args.n_boot)
            all_fits.append(fits)
            all_selected.append(selected)
    fits = pd.concat(all_fits, ignore_index=True)
    selected = pd.concat(all_selected, ignore_index=True)
    selected["verdict"] = selected.apply(verdict, axis=1)
    selected.loc[selected["arm"].eq("cleaned"), "verdict"] = "reference"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fits.to_csv(args.out_dir / "fits.csv", index=False)
    selected.to_csv(args.out_dir / "selected.csv", index=False)
    summarize(selected).to_csv(args.out_dir / "summary.csv", index=False)
    print(f"done in {time.perf_counter() - start:.0f}s; results in {args.out_dir}")


if __name__ == "__main__":
    main()
