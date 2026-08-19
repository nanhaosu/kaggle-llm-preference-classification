# Learning Notes

Use one copy of the template below for each concept.

## Entry template

- Date:
- Concept:
- Explanation in my own words:
- Minimal example:
- Common mistake:
- Acceptance question:

## 2026-08-19 — Synthetic contracts versus official data

- **Concept:** A synthetic data-contract test verifies code plumbing, not facts about unavailable competition data.
- **Explanation in my own words:** The tiny DataFrame proves that our loader and validators react correctly to a deliberately chosen shape. It cannot prove that Kaggle currently uses those filenames, columns, label encodings, or data types.
- **Minimal example:** A synthetic row may contain `prompt`, `response_a`, and three one-hot label columns. The real CSV must still be inspected before the same names are used for EDA or modeling.
- **Common mistake:** Treating a passing fixture test as evidence that the official schema has been verified.
- **Acceptance question:** If all synthetic tests pass but the official CSV uses a single categorical target column, what must change before training?
