import pandas as pd

from agentic_gan.tools.final_results import COLUMNS, build, verdict_from_intervals


def test_verdict_needs_both_splits():
    table = pd.DataFrame(
        {
            "val_lo": [0.01, 0.01, -0.03, -0.01],
            "val_hi": [0.02, 0.02, -0.01, 0.01],
            "test_lo": [0.01, -0.01, -0.02, -0.02],
            "test_hi": [0.03, 0.01, -0.01, -0.01],
        }
    )
    assert verdict_from_intervals(table).tolist() == [
        "reliable gain",
        "inconclusive",
        "reliable loss",
        "inconclusive",
    ]


def test_every_row_traces_to_a_run_and_cleaned_matches_published():
    table = build()
    assert list(table.columns) == COLUMNS
    assert table["run_id"].notna().all()
    cleaned = table[table["source"].eq("cross_dataset") & table["arm"].eq("cleaned")]
    cleaned = cleaned.set_index("dataset")[["val_pr_auc", "test_pr_auc"]].round(4)
    assert cleaned.loc["bank_marketing"].tolist() == [0.45, 0.4811]
    assert cleaned.loc["default"].tolist() == [0.5318, 0.5576]
    assert (table.loc[table["source"].eq("issue_136_posted"), "verdict"] == "superseded").all()
