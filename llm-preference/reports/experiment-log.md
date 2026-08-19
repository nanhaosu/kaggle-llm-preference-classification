# Experiment Log

Record one row per controlled experiment. Change one principal factor at a time and preserve the exact data version, split, seed, runtime, and conclusion.

| Experiment ID | Date | Hypothesis | Data version | Split | Model/config | Seed | Train score | Validation score | Kaggle score | Runtime | Artifact | Conclusion |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---|---|
| BOOTSTRAP-001 | 2026-08-19 | The provisional loader and validators can be tested without private data. | Synthetic fixture v1 | N/A | Not a model experiment | N/A | N/A | N/A | N/A | < 1 min | `tests/test_data_contract.py` | Seven validation cases pass with project-local dependencies; official schema remains unverified. |
| BASELINE-001 | 2026-08-19 | Direct word-level TF-IDF can establish a reproducible traditional baseline. | Official train.csv, 57,477 rows | StratifiedGroupKFold fold 0, grouped by prompt | 100k word 1–2 grams + Logistic Regression, C=2.0 | 42 | Log Loss 0.6557 | Log Loss 1.1391 | N/A | 263.831 s | `reports/baseline-metrics.json` | Pipeline is valid but strongly overfits and performs worse than uniform probabilities on grouped validation. |
