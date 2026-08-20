import numpy as np
import pytest

from llm_preference.calibration import temperature_scale


PROBABILITIES = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])


def test_temperature_one_preserves_probabilities() -> None:
    np.testing.assert_allclose(temperature_scale(PROBABILITIES, 1.0), PROBABILITIES)


def test_temperature_scaling_preserves_valid_probability_rows() -> None:
    scaled = temperature_scale(PROBABILITIES, 0.5)

    assert np.isfinite(scaled).all()
    assert (scaled >= 0).all()
    np.testing.assert_allclose(scaled.sum(axis=1), 1.0)
    assert scaled[0, 0] > PROBABILITIES[0, 0]


def test_temperature_must_be_positive() -> None:
    with pytest.raises(ValueError, match="temperature"):
        temperature_scale(PROBABILITIES, 0.0)
