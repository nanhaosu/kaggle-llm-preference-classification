# Validation Prediction Cache and Blend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Save validated row-level probabilities for the selected TF-IDF and structure models, then evaluate a fixed offline blend grid on the existing prompt-grouped validation fold.

**Architecture:** Add a small prediction-cache module that owns NPZ/JSON serialization and validation. Train the two existing models through a dedicated cache script so their validation rows are identical, then let a separate blend module consume only caches and produce aggregate metrics. Keep row-level caches ignored by Git and commit only code, tests, aggregate reports, and conclusions.

**Tech Stack:** Python 3.11+, NumPy, pandas, scikit-learn, pytest

**Spec:** `docs/superpowers/specs/2026-08-20-local-loss-102-optimization-design.md`

## Global Constraints

- Validation is fold 0 of five-fold `StratifiedGroupKFold`, grouped by raw prompt, seed 42.
- The target is strict validation Log Loss `< 1.02000`.
- Do not use Kaggle Public Score to select a blend weight.
- Test only structure weights `0.00, 0.10, ..., 1.00`.
- Cache IDs, labels, and ordered probabilities for `winner_model_a`, `winner_model_b`, `winner_tie`.
- Reject mismatched IDs, labels, class order, NaN, infinity, negative probability, or rows that do not sum to one.
- Store row-level NPZ/JSON caches under ignored `llm-preference/data/processed/predictions/`.
- Do not create a Kaggle Notebook or submission decision unless validation Log Loss is below 1.02000.

---

### Task 1: Validated prediction-cache format

**Files:**
- Create: `llm-preference/src/llm_preference/prediction_cache.py`
- Create: `llm-preference/tests/test_prediction_cache.py`

**Interfaces:**
- Produces `PredictionCache(ids: np.ndarray, targets: np.ndarray, probabilities: np.ndarray, model_name: str, metadata: dict[str, object])`.
- Produces `validate_prediction_cache(cache: PredictionCache) -> None`.
- Produces `save_prediction_cache(path: str | Path, cache: PredictionCache) -> None` and `load_prediction_cache(path: str | Path) -> PredictionCache`.
- NPZ stores `ids`, `targets`, and `probabilities`; adjacent `.json` stores `model_name`, exact `label_columns`, and metadata.

- [ ] **Step 1: Write failing round-trip and validation tests**

```python
def valid_cache() -> PredictionCache:
    return PredictionCache(
        ids=np.array([10, 11]),
        targets=np.array(["winner_model_a", "winner_tie"]),
        probabilities=np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]]),
        model_name="example",
        metadata={"fold": 0, "seed": 42},
    )


def test_prediction_cache_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "predictions.npz"
    save_prediction_cache(path, valid_cache())
    loaded = load_prediction_cache(path)
    np.testing.assert_array_equal(loaded.ids, np.array([10, 11]))
    np.testing.assert_allclose(loaded.probabilities, valid_cache().probabilities)
    assert loaded.model_name == "example"


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([[np.nan, 0.5, 0.5]]),
        np.array([[-0.1, 0.5, 0.6]]),
        np.array([[0.2, 0.2, 0.2]]),
    ],
)
def test_prediction_cache_rejects_invalid_probabilities(probabilities) -> None:
    cache = PredictionCache(
        ids=np.array([1]),
        targets=np.array(["winner_model_a"]),
        probabilities=probabilities,
        model_name="bad",
        metadata={},
    )
    with pytest.raises(ValueError):
        validate_prediction_cache(cache)
```

- [ ] **Step 2: Run focused tests and confirm missing-module failure**

Run: `python -m pytest tests/test_prediction_cache.py -v`

Expected: collection fails because `llm_preference.prediction_cache` does not exist.

- [ ] **Step 3: Implement the cache dataclass, validators, and serialization**

```python
@dataclass(frozen=True)
class PredictionCache:
    ids: np.ndarray
    targets: np.ndarray
    probabilities: np.ndarray
    model_name: str
    metadata: dict[str, object]


def validate_prediction_cache(cache: PredictionCache) -> None:
    row_count = len(cache.ids)
    if cache.targets.shape != (row_count,):
        raise ValueError("Targets must have one value per id")
    if cache.probabilities.shape != (row_count, len(LABEL_COLUMNS)):
        raise ValueError("Probabilities must have shape (rows, 3)")
    if len(np.unique(cache.ids)) != row_count:
        raise ValueError("Prediction IDs must be unique")
    if not np.isin(cache.targets, LABEL_COLUMNS).all():
        raise ValueError("Targets contain an unknown label")
    if not np.isfinite(cache.probabilities).all():
        raise ValueError("Probabilities must be finite")
    if (cache.probabilities < 0).any():
        raise ValueError("Probabilities must be non-negative")
    if not np.allclose(cache.probabilities.sum(axis=1), 1.0):
        raise ValueError("Probability rows must sum to one")
```

Use `np.savez_compressed` for arrays and `json.dump` for `model_name`, `label_columns`, and metadata. Load with `allow_pickle=False`, verify metadata label order equals `LABEL_COLUMNS`, construct the dataclass, and call the same validator.

- [ ] **Step 4: Run focused tests**

Run: `python -m pytest tests/test_prediction_cache.py -v`

Expected: all cache tests pass.

- [ ] **Step 5: Commit**

```powershell
git add llm-preference/src/llm_preference/prediction_cache.py llm-preference/tests/test_prediction_cache.py
git commit -m "feat: add validated prediction cache"
```

### Task 2: Generate aligned validation caches

**Files:**
- Create: `llm-preference/scripts/cache_validation_predictions.py`
- Create: `llm-preference/tests/test_validation_alignment.py`

**Interfaces:**
- Consumes existing `make_grouped_holdout`, `build_pipeline`, `build_structure_pipeline`, text/structure feature builders, and prediction-cache API.
- Produces ignored `data/processed/predictions/tfidf-c0p2.npz/.json` and `structure.npz/.json`.
- Both caches contain validation IDs in `valid_index` order and targets from the same positional rows.

- [ ] **Step 1: Write failing alignment tests**

```python
def aligned_cache(name: str) -> PredictionCache:
    return PredictionCache(
        ids=np.array([10, 11]),
        targets=np.array(["winner_model_a", "winner_tie"]),
        probabilities=np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]]),
        model_name=name,
        metadata={"fold": 0, "seed": 42},
    )


def test_assert_aligned_caches_accepts_identical_ids_and_targets() -> None:
    left = aligned_cache("left")
    right = aligned_cache("right")
    assert_aligned_caches(left, right)


def test_assert_aligned_caches_rejects_reordered_ids() -> None:
    left = aligned_cache("left")
    right = replace(aligned_cache("right"), ids=np.array([11, 10]))
    with pytest.raises(ValueError, match="IDs"):
        assert_aligned_caches(left, right)


def test_assert_aligned_caches_rejects_different_targets() -> None:
    left = aligned_cache("left")
    right = replace(
        aligned_cache("right"),
        targets=np.array(["winner_model_b", "winner_tie"]),
    )
    with pytest.raises(ValueError, match="targets"):
        assert_aligned_caches(left, right)
```

- [ ] **Step 2: Run tests and confirm missing-interface failure**

Run: `python -m pytest tests/test_validation_alignment.py -v`

Expected: import fails because `assert_aligned_caches` is not defined.

- [ ] **Step 3: Implement `assert_aligned_caches` in `prediction_cache.py`**

```python
def assert_aligned_caches(left: PredictionCache, right: PredictionCache) -> None:
    validate_prediction_cache(left)
    validate_prediction_cache(right)
    if not np.array_equal(left.ids, right.ids):
        raise ValueError("Prediction cache IDs are not aligned")
    if not np.array_equal(left.targets, right.targets):
        raise ValueError("Prediction cache targets are not aligned")
```

- [ ] **Step 4: Implement the cache-generation script**

The script must:

```python
train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
validate_official_training_frame(train)
train_index, valid_index = make_grouped_holdout(train)
targets = train[LABEL_COLUMNS].idxmax(axis=1)
valid_ids = train.iloc[valid_index]["id"].to_numpy()
valid_targets = targets.iloc[valid_index].to_numpy()

text_pipeline = build_pipeline(max_features=100_000, regularization_c=0.2)
text_pipeline.fit(text.iloc[train_index], targets.iloc[train_index])
text_probabilities = predict_probabilities(text_pipeline, text.iloc[valid_index])

structure_pipeline = build_structure_pipeline()
structure_pipeline.fit(structure.iloc[train_index], targets.iloc[train_index])
structure_probabilities = predict_probabilities(
    structure_pipeline, structure.iloc[valid_index]
)
```

Create both `PredictionCache` instances with fold, seed, train rows, validation rows, and configuration metadata; validate alignment; save them; recompute Log Loss and require agreement within `1e-9` of the existing metric JSON files.

- [ ] **Step 5: Run the complete cache generation**

Run: `python scripts/cache_validation_predictions.py`

Expected: TF-IDF Log Loss approximately 1.081994, structure Log Loss approximately 1.069706, 11,494 aligned validation rows, zero prompt overlap.

- [ ] **Step 6: Commit**

```powershell
git add llm-preference/src/llm_preference/prediction_cache.py llm-preference/scripts/cache_validation_predictions.py llm-preference/tests/test_validation_alignment.py
git commit -m "feat: cache aligned validation predictions"
```

### Task 3: Fixed-grid blend evaluator

**Files:**
- Create: `llm-preference/src/llm_preference/blend.py`
- Create: `llm-preference/tests/test_blend.py`
- Create: `llm-preference/scripts/run_blend.py`

**Interfaces:**
- Produces `blend_probabilities(text_probabilities, structure_probabilities, structure_weight) -> np.ndarray`.
- Produces `evaluate_blend_grid(text_cache, structure_cache, weights) -> pd.DataFrame` with columns `structure_weight`, `text_weight`, and `validation_log_loss`.
- Script uses exactly `np.linspace(0.0, 1.0, 11)` and writes `reports/blend-grid.csv` plus `reports/blend-metrics.json`.

- [ ] **Step 1: Write failing endpoint, normalization, and best-row tests**

```python
TEXT_PROBABILITIES = np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]])
STRUCTURE_PROBABILITIES = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])


def test_blend_endpoints_reproduce_inputs() -> None:
    text = np.array([[0.7, 0.2, 0.1]])
    structure = np.array([[0.2, 0.3, 0.5]])
    np.testing.assert_allclose(blend_probabilities(text, structure, 0.0), text)
    np.testing.assert_allclose(blend_probabilities(text, structure, 1.0), structure)


def test_blend_probabilities_remain_normalized() -> None:
    blended = blend_probabilities(TEXT_PROBABILITIES, STRUCTURE_PROBABILITIES, 0.4)
    np.testing.assert_allclose(blended.sum(axis=1), 1.0)


def test_evaluate_blend_grid_returns_one_row_per_weight() -> None:
    text_cache = PredictionCache(
        ids=np.array([10, 11]),
        targets=np.array(["winner_model_a", "winner_tie"]),
        probabilities=TEXT_PROBABILITIES,
        model_name="text",
        metadata={},
    )
    structure_cache = PredictionCache(
        ids=np.array([10, 11]),
        targets=np.array(["winner_model_a", "winner_tie"]),
        probabilities=STRUCTURE_PROBABILITIES,
        model_name="structure",
        metadata={},
    )
    result = evaluate_blend_grid(text_cache, structure_cache, [0.0, 0.5, 1.0])
    assert result["structure_weight"].tolist() == [0.0, 0.5, 1.0]
    assert np.isfinite(result["validation_log_loss"]).all()
```

- [ ] **Step 2: Run tests and confirm missing-module failure**

Run: `python -m pytest tests/test_blend.py -v`

Expected: collection fails because `llm_preference.blend` does not exist.

- [ ] **Step 3: Implement minimal blend functions**

```python
def blend_probabilities(text_probabilities, structure_probabilities, structure_weight):
    if not 0.0 <= structure_weight <= 1.0:
        raise ValueError("structure_weight must be between 0 and 1")
    if text_probabilities.shape != structure_probabilities.shape:
        raise ValueError("Probability arrays must have matching shapes")
    blended = (
        (1.0 - structure_weight) * text_probabilities
        + structure_weight * structure_probabilities
    )
    if not np.allclose(blended.sum(axis=1), 1.0):
        raise ValueError("Blended probability rows must sum to one")
    return blended
```

`evaluate_blend_grid` first calls `assert_aligned_caches`, then computes `sklearn.metrics.log_loss` with exact `LABEL_COLUMNS` order for every supplied weight.

- [ ] **Step 4: Implement and run the fixed-grid script**

Run: `python scripts/run_blend.py`

Expected: endpoint rows reproduce the two recorded model losses within `1e-9`; JSON contains the best weight, best loss, improvement over each endpoint, threshold `1.02`, and `target_reached` boolean.

- [ ] **Step 5: Run all tests**

Run: `python -m pytest -q`

Expected: all existing and new tests pass.

- [ ] **Step 6: Commit**

```powershell
git add llm-preference/src/llm_preference/blend.py llm-preference/tests/test_blend.py llm-preference/scripts/run_blend.py llm-preference/reports/blend-grid.csv llm-preference/reports/blend-metrics.json
git commit -m "feat: evaluate fixed probability blend"
```

### Task 4: Report phase-one result and gate the next phase

**Files:**
- Create: `llm-preference/reports/blend-report.md`
- Modify: `llm-preference/reports/experiment-log.md`
- Modify: `llm-preference/reports/learning-notes.md`
- Modify: `llm-preference/README.md`

**Interfaces:**
- Consumes aggregate blend metrics only.
- Produces a documented decision: stop because `<1.02`, or proceed to the separate-field model plan.

- [ ] **Step 1: Record exact grid and best result**

The report must include all 11 weights, endpoint checks, best weight/loss, improvement over structure-only 1.069706 and text-only 1.081994, and the explicit note that weight selection used the development validation fold.

- [ ] **Step 2: Add experiment and learning records**

Add one experiment-log row named `BLEND-001`. Add a learning note explaining why endpoint reproduction is a correctness test and why choosing a weight on the validation fold introduces selection bias.

- [ ] **Step 3: Run final verification**

Run all tests, compile `src/` and `scripts/`, validate aggregate JSON against CSV, check ignored NPZ/model/submission paths, run `git diff --check`, and inspect `git status --short`.

- [ ] **Step 4: Commit**

```powershell
git add llm-preference/README.md llm-preference/reports
git commit -m "docs: report offline blend experiment"
```

- [ ] **Step 5: Apply the phase gate**

If `target_reached` is true, stop and request the user's submission decision. If false, create a new implementation plan for the separate-field sparse model described in section 3.2 of the design spec; do not create a Kaggle submission.
