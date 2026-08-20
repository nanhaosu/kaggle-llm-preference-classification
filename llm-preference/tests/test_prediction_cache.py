import numpy as np
import pytest

from llm_preference.prediction_cache import (
    PredictionCache,
    assert_aligned_caches,
    load_prediction_cache,
    save_prediction_cache,
)


def example_cache() -> PredictionCache:
    return PredictionCache(
        ids=np.array([101, 202]),
        targets=np.array(["winner_model_a", "winner_tie"]),
        probabilities=np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]),
        model_name="example-model",
        metadata={"fold": 0, "validation_log_loss": 0.9},
    )


def test_prediction_cache_round_trip_preserves_arrays_and_metadata(tmp_path) -> None:
    path = tmp_path / "predictions.npz"
    original = example_cache()

    save_prediction_cache(path, original)
    loaded = load_prediction_cache(path)

    np.testing.assert_array_equal(loaded.ids, original.ids)
    np.testing.assert_array_equal(loaded.targets, original.targets)
    np.testing.assert_allclose(loaded.probabilities, original.probabilities)
    assert loaded.model_name == "example-model"
    assert loaded.metadata == {"fold": 0, "validation_log_loss": 0.9}
    assert path.with_suffix(".json").exists()


def test_round_trip_safely_loads_object_dtype_string_targets(tmp_path) -> None:
    path = tmp_path / "pandas-targets.npz"
    cache = example_cache()
    cache.targets = np.array(["winner_model_a", "winner_tie"], dtype=object)

    save_prediction_cache(path, cache)

    loaded = load_prediction_cache(path)
    assert loaded.targets.tolist() == ["winner_model_a", "winner_tie"]


def test_save_accepts_float32_softmax_rounding(tmp_path) -> None:
    cache = example_cache()
    cache.probabilities = np.array(
        [[0.7, 0.2, 0.10000012], [0.1, 0.3, 0.6]], dtype=np.float32
    )

    save_prediction_cache(tmp_path / "float32.npz", cache)


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([[0.5, 0.5, np.nan], [0.1, 0.3, 0.6]]),
        np.array([[0.8, 0.3, -0.1], [0.1, 0.3, 0.6]]),
        np.array([[0.7, 0.2, 0.2], [0.1, 0.3, 0.6]]),
    ],
)
def test_save_rejects_invalid_probability_rows(tmp_path, probabilities) -> None:
    cache = example_cache()
    cache.probabilities = probabilities

    with pytest.raises(ValueError, match="probabil"):
        save_prediction_cache(tmp_path / "invalid.npz", cache)


def test_save_rejects_duplicate_ids(tmp_path) -> None:
    cache = example_cache()
    cache.ids = np.array([101, 101])

    with pytest.raises(ValueError, match="unique"):
        save_prediction_cache(tmp_path / "duplicate.npz", cache)


def test_aligned_caches_require_identical_id_order_and_targets() -> None:
    left = example_cache()
    right = example_cache()
    right.ids = right.ids[::-1]
    right.targets = right.targets[::-1]
    right.probabilities = right.probabilities[::-1]

    with pytest.raises(ValueError, match="IDs"):
        assert_aligned_caches(left, right)


def test_aligned_caches_accept_matching_validation_rows() -> None:
    left = example_cache()
    right = example_cache()
    right.model_name = "second-model"

    assert_aligned_caches(left, right)
