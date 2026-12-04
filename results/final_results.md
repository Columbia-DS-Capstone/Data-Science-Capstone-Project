# Final results (#155)

`final_results.csv` is the one table the poster and paper take every number from. It is rebuilt by
`uv run python -m agentic_gan.tools.final_results`. Every row gives the model chosen on validation
PR-AUC, its lift over the cleaned arm of the same run on validation and test, the 95%
paired-bootstrap interval of each lift (1,000 class-stratified resamples, bootstrap seed 0) and the
#138 verdict: a reliable gain needs both lower bounds above 0, and a reliable loss needs both upper
bounds below 0. `run_id` names the training run. Rows read from `cross_dataset.csv`, which
predates run-id tracking, carry that file's commit instead. All runs use model seed 42 and the
frozen 60/20/20 splits. Fill levels and settings were chosen on validation only.

## Cleaned references

| Dataset | Validation PR-AUC | Test PR-AUC |
|---|---:|---:|
| Bank Marketing | 0.4500 | 0.4811 |
| Default | 0.5318 | 0.5576 |
| Polish | 0.8368 | 0.8354 |
| IEEE-CIS | 0.5492 | 0.4093 |

## What the table shows

**Full training data: no synthetic setting reliably beats cleaned** (sources `cross_dataset`,
`volume`, `weights`, `range_3_7`). Every Bank, Default and Polish CTGAN and SMOTENC cell is
inconclusive or a reliable loss. Losses appear at 25% and 50% fills. The one reliable gain is the
IEEE-CIS original (minimally processed) arm over cleaned (+0.044 test). That is a preprocessing
result, not a synthetic-data one.

**3% to 7% fills (`range_3_7`): 40 of 40 settings are inconclusive.** That is Bank with SMOTENC
and CTGAN at synthetic weights 1.0, 0.5 and 0.25, plus Default at weight 1.0. No validation lower
bound is above 0, so validation selects no fill. The largest validation lift is Bank SMOTENC 7%
at weight 0.25: +0.004 [−0.011, +0.019] validation, −0.003 [−0.016, +0.011] test. The 25% cells
in these runs exist only to size the SMOTENC pool and are labelled "pool-size check".

**Scarce positives (`scarcity`): the answer depends on the model suite.** These runs keep every
training negative and 5%, 10% or 25% of the positives, over 3 draws, with validation and test
unchanged. The table gives the mean test lift over cleaned across the 3 draws, with the number of
draws that are a reliable gain (+) or loss (−).

| Positives kept | Bank SMOTENC / weight, four models | Bank, LightGBM + CatBoost | Default SMOTENC / weight, four models | Default, LightGBM + CatBoost |
|---|---|---|---|---|
| 5% | +0.076 (3+) / +0.054 (3+) | −0.050 (3−) / −0.040 (2−) | +0.017 (1+) / +0.013 (1+) | −0.048 (3−) / −0.025 (2−) |
| 10% | +0.038 / +0.028 (1+) | −0.050 (3−) / −0.030 (1−) | −0.004 / +0.008 | −0.032 / −0.014 |
| 25% | +0.007 / +0.004 | −0.014 (1−) / −0.005 | −0.002 / +0.002 | −0.005 / −0.011 |

The LightGBM + CatBoost columns reproduce the Nov 29 scratch run to within 0.003. With the frozen
four-model suite, validation picks Gradient boosting for 33 of 36 treated cells, and rebalancing
helps it when positives are very scarce. The benefit fades by 25% of positives and is absent with
full data. The gain therefore comes from rebalancing one weak learner, not from the synthetic rows
being realistic, and it is not robust to the model suite.

## Not in the table

- **#153 (Bank CTGAN, positive rows only, 3,000 epochs)** and **#154 (Default CTGAN, log
  amounts)** reported on Dec 3 that they miss their pass criteria and are not merged. The ticket
  includes them only if merged.
- **Default CTGAN:** the numbers come from the committed PR #149 files (`volume/default_v2pipe/`).
  The table posted on #136 is included as `issue_136_posted` rows with verdict `superseded`. Its
  five CTGAN cells differ from the committed files by up to 0.007 (see
  `volume/default_v2pipe/published_result_comparison.csv`).

## Reproducibility

`range_3_7` and `scarcity` were run on Linux, while the Nov 20 runs were on macOS. Bank cleaned
matches to every digit, as does every LightGBM and Gradient-boosting fit outside the SMOTENC arm.
CatBoost fits and SMOTENC pools differ across the two platforms by up to 0.007 PR-AUC.
Because of this, **the Default `range_3_7` cleaned reference is 0.5334 / 0.5600 instead of 0.5318
/ 0.5576**. Its lifts are measured against that run's own cleaned arm, and no verdict depends on
it. Rerunning `range_3_7` and `scarcity` on macOS should make them match the published reference
(commands in `volume/range_3_7/README.md` and `scarcity/README.md`).
