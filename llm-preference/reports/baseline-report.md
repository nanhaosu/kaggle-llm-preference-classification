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

The direct word-level representation strongly overfits model-specific or sample-specific wording and does not generalize under prompt-grouped validation. This is a valid reproducible baseline and a useful negative result, but it is not a candidate final model. A local three-row `submission.csv` was generated only to verify schema and probability sums; it has not been uploaded to Kaggle and has no Kaggle score.

## Next experiment

### Regularization ablation: `C=0.2`

The first controlled ablation changed only Logistic Regression `C`, from `2.0` to `0.2`. Data, fold, random seed, text representation, vocabulary limit, and all other settings remained fixed.

| Metric | C=2.0 | C=0.2 | Change |
|---|---:|---:|---:|
| Train Log Loss | 0.6557 | 0.9850 | +0.3293 |
| Validation Log Loss | 1.1391 | 1.0820 | -0.0571 |
| Train accuracy | 0.8880 | 0.6411 | -0.2469 |
| Validation accuracy | 0.3778 | 0.3829 | +0.0051 |

The stronger regularization reduced overfitting and moved validation Log Loss below the uniform baseline of about 1.0986. Runtime was 205.879 seconds, and no convergence warning was emitted. This becomes the current traditional-model baseline, but it still has no Kaggle score.

## Next experiment

Hold `C=0.2` fixed and change one new factor: either vocabulary size or a separate length/structure feature model. Do not combine both until their individual effects are measured.
