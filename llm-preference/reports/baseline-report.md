# TF-IDF + Logistic Regression Baseline

Date: 2026-08-19

## Configuration

- Split: fold 0 of five-fold `StratifiedGroupKFold`.
- Group: exact raw prompt string.
- Random seed: 42.
- Training rows: 45,983.
- Validation rows: 11,494.
- Prompt overlap: 0.
- Features: word unigrams and bigrams, minimum document frequency 3, maximum 100,000 features, sublinear term frequency.
- Classifier: Logistic Regression, `saga` solver, `C=2.0`, maximum 300 iterations.
- Text representation: marked concatenation of parsed prompt, response A, and response B message lists.

## Results

| Metric | Train | Validation |
|---|---:|---:|
| Log Loss | 0.6557 | 1.1391 |
| Accuracy | 0.8880 | 0.3778 |

Runtime was 263.831 seconds. No convergence warning was emitted. For reference, uniform three-class probabilities have Log Loss `ln(3) ≈ 1.0986`, so this model's validation Log Loss is worse than the uniform baseline despite its high training performance.

## Interpretation

The direct word-level representation strongly overfits model-specific or sample-specific wording and does not generalize under prompt-grouped validation. This is a valid reproducible baseline and a useful negative result, but it is not a candidate final model. Its local three-row `submission.csv` was used only to verify schema and was not uploaded; the later Kaggle result below comes from the regularized `C=0.2` Notebook refit.

## Next experiment

### Regularization ablation: `C=0.2`

The first controlled ablation changed only Logistic Regression `C`, from `2.0` to `0.2`. Data, fold, random seed, text representation, vocabulary limit, and all other settings remained fixed.

| Metric | C=2.0 | C=0.2 | Change |
|---|---:|---:|---:|
| Train Log Loss | 0.6557 | 0.9850 | +0.3293 |
| Validation Log Loss | 1.1391 | 1.0820 | -0.0571 |
| Train accuracy | 0.8880 | 0.6411 | -0.2469 |
| Validation accuracy | 0.3778 | 0.3829 | +0.0051 |

The stronger regularization reduced overfitting and moved validation Log Loss below the uniform baseline of about 1.0986. Runtime was 205.879 seconds, and no convergence warning was emitted. This became the selected configuration for the first Kaggle submission.

## First Kaggle submission

The selected `C=0.2` configuration was refit on all 57,477 training rows in the Kaggle Notebook and submitted successfully.

- Public Log Loss: **1.07673**.
- Rank snapshot: **138 / 213** (top 64.8%).
- Local grouped-validation Log Loss used for selection: 1.08199.
- Difference, Kaggle minus local: -0.00526.

The close local/public scores support the grouped validation scheme, but one submission is not enough to establish long-term correlation. This is a rolling leaderboard, so the rank and denominator are a dated snapshot from 2026-08-19.

## Next experiment

Hold `C=0.2` fixed and change one new factor: either vocabulary size or a separate length/structure feature model. Do not combine both until their individual effects are measured.

### Vocabulary-size ablation: 50,000 features

The second controlled ablation kept `C=0.2`, the grouped fold, seed, tokenizer, and all preprocessing fixed. Only `max_features` changed from 100,000 to 50,000.

| Metric | 100k features | 50k features | 50k minus 100k |
|---|---:|---:|---:|
| Train Log Loss | 0.9850 | 0.9915 | +0.0065 |
| Validation Log Loss | 1.0820 | 1.0832 | +0.0012 |
| Validation accuracy | 0.3829 | 0.3815 | -0.0014 |
| Runtime | 205.879 s | 221.632 s | +15.753 s |

Reducing the vocabulary did not improve grouped validation and did not reduce observed end-to-end runtime in this run. The 100,000-feature `C=0.2` configuration remains selected. Because the local metric did not improve, this ablation is not submitted to Kaggle.

## Updated next experiment

Keep the selected 100,000-feature `C=0.2` text model fixed. Build a separate, interpretable length/structure-only baseline so its standalone contribution is measured before considering an ensemble.
