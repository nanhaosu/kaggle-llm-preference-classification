import numpy as np
import pandas as pd

from llm_preference.baseline import LABEL_COLUMNS, predict_probabilities
from llm_preference.separate_fields import (
    build_separate_field_pipeline,
    build_separate_field_word_char_pipeline,
)


def training_frame() -> pd.DataFrame:
    rows = []
    for index in range(12):
        rows.append(
            {
                "prompt": f"topic {index % 3}",
                "response_a": f"alpha answer {index % 4}",
                "response_b": f"beta reply {index % 5}",
            }
        )
    return pd.DataFrame(rows)


def test_field_vectorizers_keep_response_positions_separate() -> None:
    frame = training_frame()
    pipeline = build_separate_field_pipeline(min_df=1, max_features=(10, 10, 10))
    pipeline.named_steps["features"].fit(frame)

    names = pipeline.named_steps["features"].get_feature_names_out().tolist()
    assert "response_a__alpha" in names
    assert "response_b__beta" in names
    assert "response_b__alpha" not in names


def test_separate_field_pipeline_produces_finite_ordered_probabilities() -> None:
    frame = training_frame()
    targets = pd.Series(LABEL_COLUMNS * 4)
    pipeline = build_separate_field_pipeline(min_df=1, max_features=(10, 10, 10))

    pipeline.fit(frame, targets)
    probabilities = predict_probabilities(pipeline, frame)

    assert probabilities.shape == (12, 3)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_word_char_pipeline_adds_position_specific_character_features() -> None:
    frame = training_frame()
    pipeline = build_separate_field_word_char_pipeline(
        min_df=1,
        word_max_features=(10, 10, 10),
        char_max_features=(10, 10, 10),
    )
    pipeline.named_steps["features"].fit(frame)

    names = pipeline.named_steps["features"].get_feature_names_out().tolist()
    assert any(name.startswith("response_a_char__") for name in names)
    assert any(name.startswith("response_b_char__") for name in names)
