# Scarce positives (#155)

Does SMOTENC or positive-class weighting help when positives are rare? These runs reproduce the
Nov 29 scratch test in the repo. `eda/scarcity/run_scarcity.py` keeps every training negative and
5%, 10% or 25% of the training positives (`positives.sample(frac=share, random_state=draw)`,
draws 1, 2, 3). Validation and test are the frozen cleaned splits.

Arms: cleaned; positive-class weight 2, 4 and negatives/positives; SMOTENC at 2.5, 5, 10, 25 and
50% of the class gap (one 50% pool per draw, seed=draw, shuffled with random_state=draw, nested
prefixes). Each setting fits the frozen four-model suite (model seed 42). The model is chosen on
validation, then the setting within each arm on validation, then the result is bootstrapped
against the cleaned arm of the same draw. Selection is done twice from the same fits: over all
four models (the repo protocol) and over LightGBM and CatBoost only (the scratch protocol).

## Result

Mean test lift over cleaned across 3 draws, SMOTENC / weight:

| Positives kept | Bank, four models | Bank, LGBM + CatBoost | Scratch (Bank) | Default, four models | Default, LGBM + CatBoost | Scratch (Default) |
|---|---|---|---|---|---|---|
| 5% | +0.076 / +0.054 | −0.050 / −0.040 | −0.050 / −0.040 | +0.017 / +0.013 | −0.048 / −0.025 | −0.047 / −0.025 |
| 10% | +0.038 / +0.028 | −0.050 / −0.030 | −0.050 / −0.030 | −0.004 / +0.008 | −0.032 / −0.014 | −0.030 / −0.014 |
| 25% | +0.007 / +0.004 | −0.014 / −0.005 | −0.014 / −0.005 | −0.002 / +0.002 | −0.005 / −0.011 | −0.007 / −0.011 |

The LightGBM + CatBoost selection reproduces the scratch run. With all four models, validation
picks Gradient boosting for 33 of 36 treated cells. Rebalancing then gives reliable gains at 5% of
positives (Bank: all 3 draws for both arms; Default: 1 of 3 draws each), fewer at 10%, and none at
25%. The effect depends on the model suite, so it should be reported with both columns.

Files: `fits.csv` (all 648 fits, every weight applied), `selected.csv` (one row per dataset,
share, draw, suite and arm, with intervals), `summary.csv` (means over draws). The `run_id` is
the run folder whose verified cleaned splits were used.

```
uv run python eda/scarcity/run_scarcity.py --datasets bank_marketing default
```

Run on Linux. CatBoost and SMOTENC differ from macOS by up to 0.007, so a macOS rerun can move
individual cells slightly.
