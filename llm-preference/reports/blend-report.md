# Validation Probability Blend

The fixed fold-0 validation predictions from the selected TF-IDF and structure
models were cached with identical row IDs, targets, and class order. A
predeclared grid mixed structure probabilities at weights from 0.0 through 1.0
in steps of 0.1.

The best grid point uses structure weight `0.7` and TF-IDF weight `0.3`. Its
validation Log Loss is `1.062786`, improving on structure-only by `0.006920`
and TF-IDF-only by `0.019208`. The endpoint weights exactly reproduce both
source-model metrics.

The target `< 1.02000` was not reached, so this result is not promoted to a
Kaggle submission. Development proceeds to the preapproved separate-field
sparse text model.
