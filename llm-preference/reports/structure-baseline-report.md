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

The structure model was refit on all training rows and submitted through `02_structure_baseline_submission.ipynb`.

- Public Log Loss: **1.07315**.
- Rank snapshot: **135 / 213** (top 63.4%) on 2026-08-19.
- Improvement over SUBMISSION-001: **0.00358** Log Loss and three rank positions.
- Local grouped-validation Log Loss: 1.06971.

The public improvement confirms useful structure signal, although it is smaller than the local advantage over TF-IDF. The next justified experiment is an offline probability blend using predictions from the same fixed validation fold; no blend should be submitted until it improves local Log Loss.
