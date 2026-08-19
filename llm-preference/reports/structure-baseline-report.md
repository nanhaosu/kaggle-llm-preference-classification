# Length and Structure Baseline

Date: 2026-08-19

## Purpose

Measure the standalone predictive value of response length and conversation structure without using lexical content or model identity. The experiment uses the same prompt-grouped fold and random seed as the TF-IDF experiments.

## Features and model

The model uses 16 numeric features: message, character, and word counts for the prompt and both responses; signed and absolute A/B length differences; A/B length ratios; and total response characters. Features are standardized and classified with three-class Logistic Regression (`C=1.0`).

## Results

| Metric | Train | Validation |
|---|---:|---:|
| Log Loss | 1.0682 | **1.0697** |
| Accuracy | 44.48% | **44.74%** |

- Training rows: 45,983.
- Validation rows: 11,494.
- Prompt overlap: 0.
- Runtime: 0.287 seconds.
- Current text baseline validation Log Loss: 1.0820.
- Structure improvement over text baseline: 0.0123.

The nearly equal train and validation results indicate little overfitting under this split. The structure-only model is the best local standalone baseline so far.

## Coefficient interpretation

Features were standardized before fitting, so coefficient magnitudes are comparable within this model. The strongest signed signal is `char_diff_a_minus_b`: positive values favor model A and negative values favor model B. Smaller absolute length differences favor ties. This confirms a measurable response-length bias and motivates a later robustness analysis rather than treating length as an unqualified quality signal.

## Submission decision

The local improvement is large enough to justify a second Kaggle submission after the structure model is refit on all training rows and packaged in a competition Notebook. Do not submit the local three-row template file directly.
