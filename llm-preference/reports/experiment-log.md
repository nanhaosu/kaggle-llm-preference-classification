# Experiment Log

Record one row per controlled experiment. Change one principal factor at a time and preserve the exact data version, split, seed, runtime, and conclusion.

| Experiment ID | Date | Hypothesis | Data version | Split | Model/config | Seed | Train score | Validation score | Kaggle score | Runtime | Artifact | Conclusion |
|---|---|---|---|---|---|---:|---:|---:|---:|---|---|---|
| BOOTSTRAP-001 | 2026-08-19 | The provisional loader and validators can be tested without private data. | Synthetic fixture v1 | N/A | Not a model experiment | N/A | N/A | N/A | N/A | < 1 min | `tests/test_data_contract.py` | Seven validation cases pass with project-local dependencies; official schema remains unverified. |
