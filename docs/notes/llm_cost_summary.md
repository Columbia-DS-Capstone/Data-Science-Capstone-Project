# LLM cost reduction: what changed and what happened

## What I did
1. **Preprocessing is rule-based.** Every column had exactly one allowed treatment, so the model
   could only echo it. The code now takes that treatment and the fixed rule text as the reason.
   The `column_treatment` log and treatment log are unchanged.
2. **Evaluation sends a compact context.** Comparisons: selected arm/fill pairs, PR-AUC, ROC-AUC,
   F1, accuracy. Segments: cleaned arm plus chosen fill, groups with at least 30 positives.
   Evidence: a count of selection exclusions and only failed check names per fill. Full tables are
   still written to disk and number verification still reads them.
3. Updated the tests that expected preprocessing model calls.

## Before and after
Before = earlier saved runs (preprocessing calls) and the full tables of the same new run
(evaluation input). After = the new live runs. Evaluation input is JSON characters, not tokens.

| | Bank before | Bank after | Default before | Default after |
|---|---|---|---|---|
| Preprocessing LLM calls | 4 | **0** | 13 | **0** |
| Evaluation input (chars) | 260,669 | 128,558 (0.49) | 160,169 | 78,843 (0.49) |
| Evaluation LLM outcome | n/a | `LLM_FALLBACK` | n/a | answered, no fallback |
| `report_numbers` | n/a | VERIFIED | n/a | VERIFIED |

Runs: `bank_marketing_bcb9c39b5a4c`, `default_861e454311dd`.

## Pass criteria
- 0 preprocessing calls on both datasets: **met**.
- Same treatments as before: not compared against a pre-change run; the code takes the same
  single allowed option, so expected to match.
- Evaluation input at most half: **borderline** (0.49 in characters; tokens not measured).
- `report_numbers` VERIFIED with no `LLM_FALLBACK`: **Default met, Bank not met.** The Bank
  narrative was rejected twice for the unverified number `05`. Suspected cause, not confirmed: the
  checker reads `05` out of values like `1.77e-05`. Older runs fell back the same way.

## Not done
- Tokens, cost and wall time per step: no `llm_usage.csv` in this tree (#134 not merged).
- Lower reasoning budget: not tried; `VertexClient` has no reasoning setting.
- Number-checker fix for scientific notation: waiting on a decision.
- One Default quality-check call hit a 429 and used its fallback; unrelated to this change.
