import numpy as np
import pandas as pd

from llm_preference.baseline import LABEL_COLUMNS, evaluate_pipeline
from llm_preference.structure import (
    build_structure_pipeline,
    extract_structure_features,
)


def example_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "prompt": ['["one prompt"]', '["another", "prompt"]'],
            "response_a": ['["short"]', '["two words"]'],
            "response_b": ['["a much longer response"]', '["one"]'],
        }
    )


def test_extract_structure_features_tracks_message_and_length_counts() -> None:
    features = extract_structure_features(example_frame())
    assert features.loc[0, "prompt_message_count"] == 1
    assert features.loc[1, "prompt_message_count"] == 2
    assert features.loc[0, "response_a_word_count"] == 1
    assert features.loc[0, "response_b_word_count"] == 4
    assert features.loc[0, "char_diff_a_minus_b"] < 0
    assert features.loc[0, "abs_char_diff"] == abs(
        features.loc[0, "char_diff_a_minus_b"]
    )


def test_swapping_responses_swaps_lengths_and_flips_signed_difference() -> None:
    frame = example_frame().iloc[[0]].copy()
    original = extract_structure_features(frame)
    swapped = frame.rename(
        columns={"response_a": "response_b", "response_b": "response_a"}
    )
    swapped_features = extract_structure_features(swapped)
    assert swapped_features.loc[0, "response_a_char_count"] == original.loc[
        0, "response_b_char_count"
    ]
    assert swapped_features.loc[0, "char_diff_a_minus_b"] == -original.loc[
        0, "char_diff_a_minus_b"
    ]
    assert swapped_features.loc[0, "abs_char_diff"] == original.loc[0, "abs_char_diff"]


def test_structure_pipeline_returns_finite_three_class_metric() -> None:
    base = extract_structure_features(example_frame())
    features = pd.concat([base] * 6, ignore_index=True)
    labels = pd.Series(LABEL_COLUMNS * 4)
    pipeline = build_structure_pipeline()
    metrics = evaluate_pipeline(pipeline, features, labels, features, labels)
    assert np.isfinite(metrics["validation_log_loss"])
