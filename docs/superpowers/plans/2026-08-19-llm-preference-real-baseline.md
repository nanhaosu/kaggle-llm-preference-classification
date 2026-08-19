# LLM Preference Real-Data Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Inspect the official competition CSV files, create a deterministic prompt-grouped validation split, train a TF-IDF plus Logistic Regression baseline, and write a locally verifiable submission file and reports.

**Architecture:** Extend the existing `llm_preference` package with focused modules for JSON-list text parsing, deterministic grouped splitting, and baseline training. Keep official rows, split assignments, fitted artifacts, and submissions in ignored directories; commit only reusable code, synthetic tests, configuration, and aggregate reports.

**Tech Stack:** Python 3.11+, pandas 2.2+, scikit-learn 1.5+, pytest 8+

**Spec:** `superpowers/specs/2026-08-19-kaggle-dual-track-design.md`

## Global Constraints

- Use competition Log Loss as the validation metric.
- Use random seed `42` everywhere randomness is available.
- Prevent exact prompt groups from crossing the train/validation boundary.
- Parse `prompt`, `response_a`, and `response_b` as JSON lists before feature construction.
- Do not commit competition data, row-level split assignments, model artifacts, or submissions.
- Do not claim a Kaggle score or ranking from local validation.
- Train on a small deterministic sample before the full training split.

---

### Task 1: Official text parsing and schema validation

**Files:**
- Modify: `llm-preference/src/llm_preference/data_contract.py`
- Create: `llm-preference/src/llm_preference/text.py`
- Modify: `llm-preference/tests/test_data_contract.py`
- Create: `llm-preference/tests/test_text.py`

**Interfaces:**
- Produces `OFFICIAL_TRAIN_COLUMNS`, `OFFICIAL_TEST_COLUMNS`, `validate_official_training_frame(frame)`, `parse_message_list(value) -> str`, and `combine_text_fields(frame) -> pd.Series`.
- `parse_message_list` joins JSON-list messages with newlines and rejects malformed or non-list JSON.
- `combine_text_fields` prefixes the three sections with `PROMPT`, `RESPONSE A`, and `RESPONSE B`.

- [ ] Write synthetic failing tests for official model columns, malformed JSON, JSON non-lists, and deterministic combined text.
- [ ] Run the focused tests and verify failures arise from missing interfaces.
- [ ] Implement only the declared validation and parsing behavior.
- [ ] Run the focused tests and the existing seven contract cases.
- [ ] Commit with `feat: parse official preference data`.

### Task 2: Deterministic leakage-resistant split

**Files:**
- Create: `llm-preference/src/llm_preference/split.py`
- Create: `llm-preference/tests/test_split.py`

**Interfaces:**
- Produces `make_grouped_holdout(frame, n_splits=5, fold=0, random_state=42) -> tuple[np.ndarray, np.ndarray]`.
- Uses `StratifiedGroupKFold` with class names derived from the three one-hot targets and raw prompt strings as groups.
- Rejects invalid fold indices and asserts zero group overlap.

- [ ] Write failing tests proving determinism, complete row coverage, no prompt overlap, and invalid-fold rejection.
- [ ] Run tests and confirm the missing-interface failure.
- [ ] Implement the smallest grouped split function.
- [ ] Run all split and contract tests.
- [ ] Commit with `feat: add grouped validation split`.

### Task 3: Reproducible baseline training and submission

**Files:**
- Create: `llm-preference/src/llm_preference/baseline.py`
- Create: `llm-preference/tests/test_baseline.py`
- Create: `llm-preference/scripts/run_baseline.py`
- Modify: `.gitignore`

**Interfaces:**
- Produces `build_pipeline(max_features=100000) -> Pipeline`, `evaluate_pipeline(pipeline, train_text, train_y, valid_text, valid_y) -> dict`, and `make_submission(ids, probabilities) -> pd.DataFrame`.
- Pipeline uses word TF-IDF with unigrams/bigrams, `min_df=3`, `max_features=100000`, `sublinear_tf=True`, and Logistic Regression with `solver="saga"`, `C=2.0`, `max_iter=300`, `random_state=42`.
- CLI supports `--sample-size` and defaults to the full dataset; it writes aggregate JSON metrics to `reports/baseline-metrics.json`, split IDs under `data/processed/`, model artifacts under `models/`, and `submission.csv` under `submissions/`.

- [ ] Write failing synthetic tests for three-class probability shape, row sums, submission columns, and finite Log Loss.
- [ ] Run focused tests to confirm missing interfaces.
- [ ] Implement the minimal pipeline helpers and CLI.
- [ ] Add ignored entries for row-level artifacts and verify them with `git check-ignore`.
- [ ] Run a deterministic 2,000-row smoke training; require finite validation Log Loss and a valid three-row submission.
- [ ] Run full grouped-holdout training if the smoke run completes within local resource limits; otherwise preserve the smoke result and record the exact resource blocker without claiming a full baseline.
- [ ] Commit with `feat: add tfidf logistic baseline`.

### Task 4: Reports, learning notes, and final verification

**Files:**
- Create: `llm-preference/reports/data-quality.md`
- Create: `llm-preference/reports/baseline-report.md`
- Modify: `llm-preference/reports/experiment-log.md`
- Modify: `llm-preference/reports/learning-notes.md`
- Modify: `llm-preference/README.md`

**Interfaces:**
- Reports consume only aggregate outputs and contain no competition rows.
- README distinguishes local validation Log Loss from unavailable Kaggle score.

- [ ] Record the verified 57,477-row schema, label counts, missing counts, duplicate-group statistics, and four conflicting full-input groups.
- [ ] Record split sizes, zero prompt overlap, model configuration, runtime, convergence warnings, and local Log Loss from the executed run.
- [ ] Add learning notes explaining grouped validation and multiclass Log Loss.
- [ ] Run all tests, compile the package, validate submission columns/probability sums, and confirm private/generated artifacts are ignored.
- [ ] Commit with `docs: report real data baseline`.
