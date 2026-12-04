"""Bootstrap the 3% to 7% fill runs (#155) against the cleaned arm and write their grid.

Each run folder comes from `agentic_gan.tools.training_grid` with fills 0.03 to 0.07 and 0.25
(0.25 only keeps the SMOTENC pool the size of the earlier grids). For every selected SMOTENC and
CTGAN cell this adds the paired-bootstrap lift over cleaned on validation and test (1,000
class-stratified resamples, bootstrap seed 0) and the #138 verdict.

    uv run python eda/range_3_7/bootstrap_range.py \
        --run bank_marketing:1.0=runs/range_3_7/bank_marketing_<stamp> ... \
        --out results/volume/range_3_7/grid.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agentic_gan.tools.evaluation import load_selected_scores, paired_bootstrap

SEED = 42
N_BOOT = 1000


def verdict(val_lo: float, val_hi: float, test_lo: float, test_hi: float) -> str:
    if val_lo > 0 and test_lo > 0:
        return "reliable gain"
    if val_hi < 0 and test_hi < 0:
        return "reliable loss"
    return "inconclusive"


def bootstrap_run(dataset: str, weight: float, run_folder: Path) -> list[dict]:
    models_dir = run_folder / "models"
    metrics = pd.read_csv(models_dir / "metrics.csv")
    selected = metrics[metrics["selected"].astype(bool)]
    cleaned = selected[selected["arm"].eq("cleaned")].set_index("split")
    rows = []
    for (arm, level), cell in selected[selected["arm"].isin(["smotenc", "ctgan"])].groupby(
        ["arm", "fill_level"], sort=False
    ):
        cell = cell.set_index("split")
        row = {
            "dataset": dataset,
            "synthetic_weight": weight,
            "arm": arm,
            "fill_level": level,
            "model": cell.loc["validation", "model"],
            "weight_applied": bool(cell.loc["validation", "weight_applied"])
            if weight != 1.0
            else True,
            "protocol_id": cell.loc["validation", "protocol_id"],
            "cleaned_model": cleaned.loc["validation", "model"],
            "cleaned_val_pr_auc": cleaned.loc["validation", "pr_auc"],
            "cleaned_test_pr_auc": cleaned.loc["test", "pr_auc"],
            "run_id": run_folder.name,
        }
        for split, prefix in (("validation", "val"), ("test", "test")):
            base = load_selected_scores(
                models_dir, metrics, arm="cleaned", fill_level=0.0, seed=SEED, split=split
            )
            other = load_selected_scores(
                models_dir, metrics, arm=arm, fill_level=level, seed=SEED, split=split
            )
            if not base["source_row"].equals(other["source_row"]):
                raise ValueError(f"{arm} {level} and cleaned are scored on different rows")
            result = paired_bootstrap(
                base["y_true"], base["probability"], other["probability"], n_boot=N_BOOT, seed=0
            )
            row[f"{prefix}_pr_auc"] = cell.loc[split, "pr_auc"]
            row[f"{prefix}_lift"] = result.diff
            row[f"{prefix}_lo"] = result.lo
            row[f"{prefix}_hi"] = result.hi
        row["verdict"] = verdict(row["val_lo"], row["val_hi"], row["test_lo"], row["test_hi"])
        row["in_range_3_7"] = bool(0.03 - 1e-9 <= level <= 0.07 + 1e-9)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", required=True, help="dataset:weight=run_folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows, runs = [], []
    for item in args.run:
        key, folder = item.split("=", 1)
        dataset, weight = key.split(":")
        folder = Path(folder)
        rows.extend(bootstrap_run(dataset, float(weight), folder))
        metrics = pd.read_csv(folder / "models" / "metrics.csv")
        runs.append(
            {
                "dataset": dataset,
                "synthetic_weight": float(weight),
                "run_id": folder.name,
                "successful_fits": int(metrics["status"].eq("SUCCESS").sum() // 2),
                "all_weights_applied": bool(
                    metrics.loc[metrics["n_synthetic"].gt(0), "weight_applied"].fillna(True).all()
                ),
            }
        )
    grid = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(args.out, index=False)
    (args.out.parent / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    in_range = grid[grid["in_range_3_7"]]
    print(f"{len(in_range)} settings in 3-7%:", in_range["verdict"].value_counts().to_dict())
    print("validation-positive lower bounds:", int(np.sum(in_range["val_lo"] > 0)))


if __name__ == "__main__":
    main()
