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

## 2026-08-19 — Why group by prompt

- **Concept:** Related examples must not cross the training/validation boundary.
- **Explanation in my own words:** If the same prompt appears on both sides, the model can benefit from wording it has already seen. That makes validation look better without proving that the model generalizes to new prompts.
- **Minimal example:** Two comparisons share the same prompt but contain different model responses. Both comparisons must be assigned to the same split.
- **Common mistake:** Using stratified random row splitting and checking only class balance.
- **Acceptance question:** Why can a split have perfect class balance and still leak information?

## 2026-08-19 — Multiclass Log Loss

- **Concept:** Log Loss evaluates the full probability distribution, not only the winning class.
- **Explanation in my own words:** A confident wrong prediction is penalized much more than an uncertain prediction. Therefore probabilities must be well ranked and reasonably calibrated.
- **Minimal example:** With three classes, always predicting one third for each class gives Log Loss `ln(3)`, about 1.0986.
- **Common mistake:** Selecting a model by accuracy even when the competition ranks submissions by Log Loss.
- **Acceptance question:** Why is the TF-IDF model's 37.78% validation accuracy not enough to accept it when its Log Loss is 1.1391?

## 2026-08-19 — Regularization as a controlled ablation

- **Concept:** Lower Logistic Regression `C` means stronger regularization and smaller fitted coefficients.
- **Explanation in my own words:** Stronger regularization prevents the classifier from becoming too confident about sparse words that may only describe the training set. Here it worsened the training score but improved unseen-prompt Log Loss.
- **Minimal example:** Changing only `C` from 2.0 to 0.2 reduced validation Log Loss from 1.1391 to 1.0820.
- **Common mistake:** Changing `C`, vocabulary size, tokenizer, and split together, then not knowing which change caused the improvement.
- **Acceptance question:** Why is worse training Log Loss compatible with a better model in this experiment?

## 2026-08-19 — Length signal versus quality

- **Concept:** A predictive feature can expose dataset bias without representing the intended concept of quality.
- **Explanation in my own words:** Longer responses are more likely to win in this dataset, so length helps prediction. That does not prove that adding words makes an answer better; evaluators may reward detail, or length may correlate with other qualities.
- **Minimal example:** The structure model uses no response words, yet reaches validation Log Loss 1.0697. Its strongest signed coefficient favors whichever response is longer in characters.
- **Common mistake:** Interpreting a useful length coefficient as a causal rule that longer answers should always win.
- **Acceptance question:** Why should we test position swapping and length subgroups before relying on this feature in a final model?
