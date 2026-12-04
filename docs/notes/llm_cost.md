# LLM cost per run: before and after (issue: fewer tokens)

## Changes
- **Preprocessing** is fully rule-based. Every column branch allowed exactly one treatment, so the
  model could only echo it. The rule now picks the treatment and writes the fixed reason; the
  `column_treatment` decision and the treatment log are unchanged. 0 preprocessing LLM calls.
- **Evaluation** sends a compact context (`_compact_context` in `agents/evaluation.py`):
  comparisons for the selected arm/fill pairs and PR-AUC, ROC-AUC, F1, accuracy only; segments for
  the cleaned arm and the chosen fill with at least 30 positives; evidence with a count of
  `selection_exclusions` and only failed check names per fill from the quality report.
  `segments.csv`, `comparisons.csv`, `evidence.json` are still written in full and number
  verification still reads them.
- Reasoning budget: not tried. `VertexClient` sends no reasoning setting, so there is no existing knob.

## Measured offline (saved runs, evaluation input as JSON characters)
Saved runs predate `llm_usage.csv` (#134 is not in this tree), so tokens, cost and wall time could
not be read. These are character counts of the model input built from each run's saved tables.
The saved `comparisons.csv` has no `volume_choice` column, so the chosen-fill segments are
missing here: the "after" numbers are a slight undercount for segments.

| Run | Before (chars) | After (chars) | Ratio |
|---|---|---|---|
| bank_marketing_02a52cdb8b33 | 178,819 | 62,294 | 0.35 |
| bank_marketing_11572d0f3f94 | 259,877 | 128,462 | 0.49 |
| default_3e525355465a | 273,760 | 60,512 | 0.22 |

## Still to fill after a live run (needs Vertex and #134's `llm_usage.csv`)
| Step | Dataset | Tokens in/out before | after | Cost before | after | Wall time before | after |
|---|---|---|---|---|---|---|---|
| preprocessing | Bank | | 0 calls | | $0 | | |
| preprocessing | Default | | 0 calls | | $0 | | |
| evaluation | Bank | | | | | | |
| evaluation | Default | | | | | | |

Pass criteria still to confirm live: evaluation input tokens at most half of before on both
datasets; `report_numbers` VERIFIED with no `LLM_FALLBACK` on evaluation.
