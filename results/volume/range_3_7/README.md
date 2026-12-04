# 3% to 7% fills (#155)

The Nov 20 discussion raised a 3% to 7% fill range, read from the Bank test curve. This folder
reruns that range in the repo, choosing on validation. Seed 42, fixed splits, models selected on
validation PR-AUC, 95% paired-bootstrap intervals over cleaned on validation and test (1,000
class-stratified resamples, bootstrap seed 0).

**All 40 settings in 3% to 7% are inconclusive.** No validation lower bound is above 0, so no
fill is selected. The 40 settings are Bank SMOTENC and CTGAN at weights 1.0, 0.5 and 0.25, plus
Default at weight 1.0. Fill 0.25 is in every run only so the SMOTENC pool matches the earlier
grids.

`grid.csv` holds every selected cell with its intervals and verdict, `runs.json` the run ids, and
`<dataset>_w<weight>/` the full model metrics written by `training_grid`.

## Commands

```
for w in 1.0 0.5 0.25; do
  uv run python -m agentic_gan.tools.training_grid --dataset bank_marketing --seeds 42 \
    --fill-levels 0.03 0.04 0.05 0.06 0.07 0.25 \
    --ctgan-pool data/interim/bank_marketing/synthetic/bank_ctgan_v2_fill25.csv \
    --synthetic-weight $w --runs-dir runs/range_3_7 --results-dir results/volume/range_3_7/bank_w$w
done
uv run python -m agentic_gan.tools.training_grid --dataset default --seeds 42 \
  --fill-levels 0.03 0.04 0.05 0.06 0.07 0.25 \
  --ctgan-pool data/interim/default/synthetic/default_ctgan_v2pipe_fill25.csv \
  --synthetic-weight 1.0 --runs-dir runs/range_3_7 --results-dir results/volume/range_3_7/default_w1.0
uv run python eda/range_3_7/bootstrap_range.py --out results/volume/range_3_7/grid.csv --run \
  bank_marketing:1.0=runs/range_3_7/<bank w1.0 run> bank_marketing:0.5=runs/range_3_7/<bank w0.5 run> \
  bank_marketing:0.25=runs/range_3_7/<bank w0.25 run> default:1.0=runs/range_3_7/<default run>
```

## Platform note

These runs are new and do not replace any earlier Default or Bank numbers. They were made on
Linux. Bank's cleaned arm matches the published 0.4500 / 0.4811 exactly. This Default run's own
cleaned arm scores 0.5334 / 0.5600, because CatBoost fits and SMOTENC pools differ from the Nov 20
macOS runs by up to 0.007, while LightGBM, Gradient boosting and the CTGAN prefixes do not. Each
lift here is measured against the same run's cleaned arm. The published Default reference stays
0.5318 / 0.5576 (`volume/default_v2pipe/`).
