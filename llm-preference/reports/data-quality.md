# Official Data Quality Report

Date: 2026-08-19

## Files and schema

| File | Rows | Columns | Role |
|---|---:|---:|---|
| `train.csv` | 57,477 | 9 | Training comparisons and one-hot labels |
| `test.csv` | 3 | 4 | Local submission-pipeline template |
| `sample_submission.csv` | 3 | 4 | Required submission schema |

Training columns are `id`, `model_a`, `model_b`, `prompt`, `response_a`, `response_b`, `winner_model_a`, `winner_model_b`, and `winner_tie`. The three text fields contain JSON lists of messages rather than plain strings.

## Integrity checks

- Missing values: 0 in every training column.
- Duplicate IDs: 0.
- Non-binary label rows: 0.
- Rows whose three labels do not sum to one: 0.
- Label totals: Model A 20,064; Model B 19,652; tie 17,761.
- Distinct model pairs: 2,454.

## Duplicate and grouping checks

- Unique prompts: 51,734.
- Duplicate prompt rows beyond the first occurrence: 5,743.
- Repeated-prompt groups: 3,118, covering 8,861 rows.
- Largest prompt group: 101 rows.
- Duplicate `(prompt, model_a, model_b)` rows beyond the first occurrence: 126.
- Duplicate full-input rows beyond the first occurrence: 71.
- Full-input groups with conflicting labels: 4.

Because repeated prompts are material, validation uses prompt-grouped splitting. The four conflicting full-input groups are preserved rather than silently removed; a later cleaning experiment must measure the effect before any filtering decision.
