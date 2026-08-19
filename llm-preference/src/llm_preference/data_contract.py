from pathlib import Path

import pandas as pd

PROVISIONAL_TRAIN_COLUMNS = (
    "id",
    "prompt",
    "response_a",
    "response_b",
    "winner_model_a",
    "winner_model_b",
    "winner_tie",
)
PROVISIONAL_LABEL_COLUMNS = (
    "winner_model_a",
    "winner_model_b",
    "winner_tie",
)
OFFICIAL_TRAIN_COLUMNS = (
    "id",
    "model_a",
    "model_b",
    "prompt",
    "response_a",
    "response_b",
    "winner_model_a",
    "winner_model_b",
    "winner_tie",
)
OFFICIAL_TEST_COLUMNS = (
    "id",
    "prompt",
    "response_a",
    "response_b",
)


def validate_training_frame(frame: pd.DataFrame) -> None:
    """Validate only the provisional synthetic training-data contract."""
    missing = sorted(set(PROVISIONAL_TRAIN_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    text_columns = ("prompt", "response_a", "response_b")
    null_text = [column for column in text_columns if frame[column].isna().any()]
    if null_text:
        raise ValueError(f"Null text found in: {', '.join(null_text)}")

    labels = frame.loc[:, PROVISIONAL_LABEL_COLUMNS]
    if not labels.isin([0, 1]).all().all():
        raise ValueError("Label columns must contain binary values only")
    if not labels.sum(axis=1).eq(1).all():
        raise ValueError("Each row's label columns must sum to exactly 1")


def load_and_validate_training_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    validate_training_frame(frame)
    return frame


def validate_official_training_frame(frame: pd.DataFrame) -> None:
    """Validate the observed official training-file schema and labels."""
    missing = sorted(set(OFFICIAL_TRAIN_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing official columns: {', '.join(missing)}")
    validate_training_frame(frame)
