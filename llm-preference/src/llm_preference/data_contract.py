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


def validate_training_frame(frame: pd.DataFrame) -> None:
    """Validate only the provisional synthetic training-data contract."""
    missing = sorted(set(PROVISIONAL_TRAIN_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def load_and_validate_training_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    validate_training_frame(frame)
    return frame
