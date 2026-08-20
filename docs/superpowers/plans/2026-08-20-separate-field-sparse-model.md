# Separate-field Sparse Model Implementation Plan

**Goal:** Improve the fixed fold-0 validation Log Loss by representing prompt,
response A, and response B in independent TF-IDF spaces, then blend its cached
probabilities with the existing structure model.

1. Add tests for field selection, A/B positional separation, and finite
   three-class probabilities.
2. Implement a `ColumnTransformer` with word 1–2 gram TF-IDF spaces capped at
   20k prompt, 40k response A, and 40k response B features; retain `min_df=3`
   and Logistic Regression `C=0.2`.
3. Train on the unchanged grouped fold and record train/validation Log Loss,
   accuracy, runtime, and ordered validation probabilities.
4. Cache those probabilities and evaluate the same fixed 0.0–1.0 structure
   blend grid.
5. Stop if validation Log Loss is below 1.02; otherwise assess the preapproved
   character-feature experiment without using Kaggle leaderboard feedback.
