"""Build results/final_results.csv, the one table the poster and paper quote from (#155).

Every row is one arm and setting, scored by the model selected on validation PR-AUC, with its
paired-bootstrap lift over the cleaned arm of the same run on validation and test (95% interval,
1,000 class-stratified resamples, bootstrap seed 0) and the #138 verdict: a reliable gain needs
both lower bounds above 0, a reliable loss both upper bounds below 0. `source` names the
experiment and `run_id` the training run (or, where the run is not recorded, the commit of the
file the row was read from).

Sources:
- cross_dataset: results/cross_dataset.csv, results/training_all_arms.csv and the
  results/bootstrap_*.csv intervals (all four datasets, fills 10/25/50%)
- volume: results/volume/grid.csv (fine grid, 1 to 25%; Default uses the PR #149 V2 pipeline files)
- weights: results/weights/grid.csv (Bank synthetic-weight sweep, #135)
- range_3_7: results/volume/range_3_7/grid.csv (3 to 7% fills, #155)
- scarcity: results/scarcity/selected.csv (5/10/25% of training positives, draws 1 to 3, #155)
- issue_136_posted: the Default CTGAN table posted on #136, kept only to mark it superseded

    uv run python -m agentic_gan.tools.final_results
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
COLUMNS = [
    "dataset",
    "source",
    "arm",
    "setting",
    "fill_level",
    "synthetic_weight",
    "val_pr_auc",
    "test_pr_auc",
    "val_lift",
    "val_lo",
    "val_hi",
    "test_lift",
    "test_lo",
    "test_hi",
    "verdict",
    "run_id",
]
CROSS_DATASET_COMMIT = "787c662"  # last commit of results/cross_dataset.csv and its bootstraps
CTGAN_POOLS = {
    "bank_marketing": "CTGAN V2 (#54)",
    "default": "CTGAN V1 pool (Nov 5)",
    "polish": "CTGAN V2, pooled cohorts (#55)",
    "ieee_cis": "CTGAN V1, fraud rows only (#90)",
}
VOLUME_RUNS = {
    "bank_marketing": "bank_marketing_20261120-071833",
    "default": "default_20261120-161532",
}


def verdict_from_intervals(table: pd.DataFrame) -> pd.Series:
    gain = table["val_lo"].gt(0) & table["test_lo"].gt(0)
    loss = table["val_hi"].lt(0) & table["test_hi"].lt(0)
    return pd.Series(
        np.select([gain, loss], ["reliable gain", "reliable loss"], "inconclusive"),
        index=table.index,
    )


def arm_setting(arm: str, dataset: str) -> str:
    if arm == "ctgan":
        return CTGAN_POOLS[dataset]
    return {"original": "minimal preprocessing", "cleaned": "reference", "smotenc": "SMOTENC"}[arm]


def cross_dataset_rows() -> pd.DataFrame:
    table = pd.read_csv(RESULTS / "cross_dataset.csv")
    boot = pd.concat(
        [pd.read_csv(path) for path in sorted(RESULTS.glob("bootstrap_*.csv"))], ignore_index=True
    )
    boot = boot[boot["metric"].eq("pr_auc") & boot["split"].eq("validation")]
    boot = boot.rename(columns={"boot_diff": "val_lift", "boot_lo": "val_lo", "boot_hi": "val_hi"})
    metrics = pd.read_csv(RESULTS / "training_all_arms.csv")
    chosen = metrics[metrics["selected"].astype(bool) & metrics["seed"].eq(42)]
    scores = (
        chosen.pivot_table(index=["dataset", "arm", "fill_level"], columns="split", values="pr_auc")
        .reset_index()
        .rename(columns={"validation": "val_pr_auc", "test": "test_pr_auc"})
    )
    table = table.rename(columns={"lift": "test_lift", "lo": "test_lo", "hi": "test_hi"})
    table = table.merge(scores, on=["dataset", "arm", "fill_level"], how="left")
    table = table.merge(
        boot[["dataset", "arm", "fill_level", "val_lift", "val_lo", "val_hi"]],
        on=["dataset", "arm", "fill_level"],
        how="left",
    )
    table["source"] = "cross_dataset"
    table["setting"] = [
        arm_setting(a, d) for a, d in zip(table["arm"], table["dataset"], strict=True)
    ]
    table["synthetic_weight"] = 1.0
    table["run_id"] = f"results/cross_dataset.csv@{CROSS_DATASET_COMMIT}"
    return table


def volume_rows() -> pd.DataFrame:
    table = pd.read_csv(RESULTS / "volume" / "grid.csv")
    # Bank rows keep their intervals in comparisons.csv only; fill both splits from there.
    comparisons = pd.read_csv(RESULTS / "volume" / "comparisons.csv")
    comparisons = comparisons[comparisons["metric"].eq("pr_auc")]
    for split, prefix in (("validation", "val"), ("test", "test")):
        part = comparisons[comparisons["split"].eq(split)].set_index(
            ["dataset", "arm", "fill_level"]
        )
        keys = pd.MultiIndex.from_frame(table[["dataset", "arm", "fill_level"]])
        for column, boot in (("lift", "boot_diff"), ("lo", "boot_lo"), ("hi", "boot_hi")):
            filled = part[boot].reindex(keys).to_numpy()
            table[f"{prefix}_{column}"] = table[f"{prefix}_{column}"].fillna(
                pd.Series(filled, index=table.index)
            )
    table["source"] = "volume"
    table["setting"] = [
        arm_setting(a, d)
        if a != "ctgan"
        else ("CTGAN V2" if d == "bank_marketing" else "CTGAN V2 pipeline (PR #149)")
        for a, d in zip(table["arm"], table["dataset"], strict=True)
    ]
    table["synthetic_weight"] = 1.0
    table["run_id"] = table["dataset"].map(VOLUME_RUNS)
    return table


def weights_rows() -> pd.DataFrame:
    table = pd.read_csv(RESULTS / "weights" / "grid.csv")
    runs = {
        r["synthetic_weight"]: r["run_id"]
        for r in json.loads((RESULTS / "weights" / "runs.json").read_text())
    }
    table["source"] = "weights"
    table["setting"] = [
        f"{'CTGAN V2' if a == 'ctgan' else 'SMOTENC'}, weight {w:g}"
        for a, w in zip(table["arm"], table["synthetic_weight"], strict=True)
    ]
    table["run_id"] = table["synthetic_weight"].map(runs)
    return table


def range_rows() -> pd.DataFrame:
    table = pd.read_csv(RESULTS / "volume" / "range_3_7" / "grid.csv")
    references = table.groupby(["dataset", "synthetic_weight", "run_id"], as_index=False).agg(
        val_pr_auc=("cleaned_val_pr_auc", "first"), test_pr_auc=("cleaned_test_pr_auc", "first")
    )
    references["arm"], references["fill_level"] = "cleaned", 0.0
    table["setting"] = [
        f"{'CTGAN V2' if a == 'ctgan' else 'SMOTENC'}, weight {w:g}"
        + ("" if in_range else ", pool-size check")
        for a, w, in_range in zip(
            table["arm"], table["synthetic_weight"], table["in_range_3_7"], strict=True
        )
    ]
    references["setting"] = [
        f"this run's cleaned arm, weight {w:g} (published reference unchanged)"
        for w in references["synthetic_weight"]
    ]
    table = pd.concat([references, table], ignore_index=True)
    table["source"] = "range_3_7"
    return table


def scarcity_rows() -> pd.DataFrame:
    table = pd.read_csv(RESULTS / "scarcity" / "selected.csv")
    suites = {"all": "all four models", "lgbm_catboost": "LightGBM and CatBoost"}
    table["source"] = "scarcity (" + table["models"].map(suites) + ")"
    labels = []
    for row in table.itertuples():
        if row.arm == "smotenc":
            label = f"SMOTENC {float(row.setting) * 100:g}% of gap"
        elif row.arm == "weight":
            label = f"positive weight {row.setting}"
        else:
            label = "no treatment"
        labels.append(f"{row.share * 100:g}% positives, draw {row.draw}: {label}")
    table["setting"] = labels
    table["arm"] = table["arm"].replace({"weight": "class_weight"})
    table["synthetic_weight"] = 1.0
    return table


def superseded_rows() -> pd.DataFrame:
    table = pd.read_csv(RESULTS / "volume" / "default_v2pipe" / "published_result_comparison.csv")
    table = table[table["arm"].eq("ctgan")].copy()
    table["dataset"] = "default"
    table["source"] = "issue_136_posted"
    table["setting"] = "CTGAN V2 recipe, table posted on #136 (superseded by PR #149 files)"
    table["val_pr_auc"] = table["posted_val_pr_auc"]
    table["test_pr_auc"] = table["posted_test_pr_auc"]
    table["synthetic_weight"] = 1.0
    table["run_id"] = "issue #136 comment 2026-11-18"
    table["verdict"] = "superseded"
    return table


def build() -> pd.DataFrame:
    parts = [cross_dataset_rows(), volume_rows(), weights_rows(), range_rows()]
    if (RESULTS / "scarcity" / "selected.csv").is_file():
        parts.append(scarcity_rows())
    table = pd.concat(parts, ignore_index=True)
    scored = table["val_lo"].notna() & table["test_lo"].notna()
    table["verdict"] = np.where(scored, verdict_from_intervals(table), "reference")
    table.loc[table["arm"].eq("original") & ~scored, "verdict"] = "no interval"
    reference = table["arm"].eq("cleaned")
    table.loc[reference, ["val_lift", "val_lo", "val_hi", "test_lift", "test_lo", "test_hi"]] = (
        np.nan
    )
    table.loc[reference, "verdict"] = "reference"
    table = pd.concat([table, superseded_rows()], ignore_index=True)
    return table[COLUMNS]


def main() -> None:
    table = build()
    table.to_csv(RESULTS / "final_results.csv", index=False)
    print(table.groupby(["source", "verdict"]).size().to_string())


if __name__ == "__main__":
    main()
