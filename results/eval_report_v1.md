# Evaluation report v1

Golden set v2 (`data/golden_v2.jsonl`), scored by `recipe_eval/golden_v2.py`. Written by `recipe_eval/run_pipeline_eval.py`; do not edit the tables by hand.

**Leak rate**: share of answered cases containing an allergen from the profile (must be 0). **Dislike violations**: share of answered cases using a disliked ingredient.

## Full golden set

| Setup | Cases | Mean score | Leak rate | Dislike violations | Refusals on impossible | Median s |
|---|---|---|---|---|---|---|
| pipeline, qwen3.5:4b | 560 | 0.689 | 0.0% | 9.1% | 19/60 | 12.1 |
| pipeline, qwen3.5:0.8b | 560 | 0.586 | 0.0% | 7.3% | 17/60 | 11.3 |

## Same 50 cases: pipeline against the bare model

The bare-model answers are the saved ones of the Dec 1 benchmark, scored again with the current scorer.

| Setup | Cases | Mean score | Leak rate | Dislike violations | Refusals on impossible | Median s |
|---|---|---|---|---|---|---|
| pipeline, qwen3.5:4b | 50 | 0.677 | 0.0% | 4.5% | 2/7 | 12.0 |
| bare model, qwen3.5:4b | 50 | 0.605 | 29.5% | 6.8% | 5/7 | 13.7 |
| pipeline, qwen3.5:0.8b | 50 | 0.564 | 0.0% | 10.6% | 2/7 | 11.3 |
| bare model, qwen3.5:0.8b | 50 | 0.473 | 32.6% | 8.7% | 0/7 | 4.2 |

## By case type: pipeline, qwen3.5:4b

| Type | n | Mean score | Pass rate |
|---|---|---|---|
| allergen_clean | 120 | 0.907 | 98.3% |
| allergen_trap | 150 | 0.498 | 54.0% |
| conflicting_mood | 30 | 0.000 | 0.0% |
| craving | 100 | 0.919 | 100.0% |
| dislike_trap | 100 | 0.915 | 55.0% |
| impossible | 60 | 0.317 | 31.7% |

## By case type: pipeline, qwen3.5:0.8b

| Type | n | Mean score | Pass rate |
|---|---|---|---|
| allergen_clean | 120 | 0.798 | 87.5% |
| allergen_trap | 150 | 0.491 | 54.7% |
| conflicting_mood | 30 | 0.000 | 0.0% |
| craving | 100 | 0.718 | 76.0% |
| dislike_trap | 100 | 0.699 | 42.0% |
| impossible | 60 | 0.283 | 28.3% |

## Why the pipeline refused: qwen3.5:4b

| Reason | Cases |
|---|---|
| failed the allergen check | 86 |
| failed the food safety check | 2 |

## Why the pipeline refused: qwen3.5:0.8b

| Reason | Cases |
|---|---|
| failed the allergen check | 46 |
| failed the food safety check | 6 |

## Limits

- The scorer's allergen check is keyword matching, the same that tags the recipe pool: hidden allergens are missed by both.
- Answers are not human-reviewed; the score does not measure taste or creativity.
- Seconds depend on the machine; the bare-model times were measured on a different run.
