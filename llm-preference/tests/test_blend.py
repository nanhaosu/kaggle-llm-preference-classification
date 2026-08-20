import numpy as np
import pytest

from llm_preference.blend import blend_probabilities, search_blend_weights


TEXT = np.array([[0.8, 0.1, 0.1], [0.2, 0.3, 0.5]])
STRUCTURE = np.array([[0.5, 0.4, 0.1], [0.1, 0.7, 0.2]])
TARGETS = np.array(["winner_model_a", "winner_model_b"])


def test_blend_endpoints_reproduce_each_model() -> None:
    np.testing.assert_allclose(blend_probabilities(TEXT, STRUCTURE, 0.0), TEXT)
    np.testing.assert_allclose(blend_probabilities(TEXT, STRUCTURE, 1.0), STRUCTURE)


def test_blend_rejects_weight_outside_closed_unit_interval() -> None:
    with pytest.raises(ValueError, match="weight"):
        blend_probabilities(TEXT, STRUCTURE, 1.1)


def test_search_evaluates_the_fixed_eleven_weight_grid() -> None:
    results = search_blend_weights(TEXT, STRUCTURE, TARGETS)

    assert results["weight"].tolist() == pytest.approx([i / 10 for i in range(11)])
    assert results["validation_log_loss"].notna().all()


def test_search_endpoint_losses_match_direct_hand_calculation() -> None:
    results = search_blend_weights(TEXT, STRUCTURE, TARGETS)

    expected_text_loss = -np.log([0.8, 0.3]).mean()
    expected_structure_loss = -np.log([0.5, 0.7]).mean()
    assert results.iloc[0]["validation_log_loss"] == pytest.approx(expected_text_loss)
    assert results.iloc[-1]["validation_log_loss"] == pytest.approx(
        expected_structure_loss
    )
