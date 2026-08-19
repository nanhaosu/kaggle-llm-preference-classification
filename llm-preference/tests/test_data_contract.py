from pathlib import Path

import pandas as pd
import pytest

from llm_preference.data_contract import (
    load_and_validate_training_csv,
    validate_official_training_frame,
    validate_training_frame,
)


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "prompt": ["p1", "p2", "p3"],
            "response_a": ["a1", "a2", "a3"],
            "response_b": ["b1", "b2", "b3"],
            "winner_model_a": [1, 0, 0],
            "winner_model_b": [0, 1, 0],
            "winner_tie": [0, 0, 1],
        }
    )


def test_validate_training_frame_accepts_one_hot_labels() -> None:
    validate_training_frame(valid_frame())


def test_validate_training_frame_reports_missing_columns() -> None:
    frame = valid_frame().drop(columns=["response_b"])
    with pytest.raises(ValueError, match="response_b"):
        validate_training_frame(frame)


def test_load_and_validate_training_csv_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_train.csv"
    valid_frame().to_csv(path, index=False)
    loaded = load_and_validate_training_csv(path)
    pd.testing.assert_frame_equal(loaded, valid_frame())


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("winner_model_a", 2, "binary"),
        ("winner_model_b", -1, "binary"),
    ],
)
def test_validate_training_frame_rejects_non_binary_labels(
    column: str, value: int, message: str
) -> None:
    frame = valid_frame()
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate_training_frame(frame)


def test_validate_training_frame_rejects_non_one_hot_rows() -> None:
    frame = valid_frame()
    frame.loc[0, ["winner_model_a", "winner_model_b", "winner_tie"]] = 0
    with pytest.raises(ValueError, match="sum to exactly 1"):
        validate_training_frame(frame)


def test_validate_training_frame_rejects_null_text() -> None:
    frame = valid_frame()
    frame.loc[0, "prompt"] = None
    with pytest.raises(ValueError, match="prompt"):
        validate_training_frame(frame)


def test_validate_official_training_frame_requires_model_columns() -> None:
    with pytest.raises(ValueError, match="model_a, model_b"):
        validate_official_training_frame(valid_frame())


def test_validate_official_training_frame_accepts_official_shape() -> None:
    frame = valid_frame().assign(model_a="alpha", model_b="beta")
    validate_official_training_frame(frame)
