import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from llm_preference.data_contract import PROVISIONAL_LABEL_COLUMNS


def make_grouped_holdout(
    frame: pd.DataFrame,
    n_splits: int = 5,
    fold: int = 0,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return positional indices for a stratified split grouped by prompt."""
    if fold < 0 or fold >= n_splits:
        raise ValueError(f"fold must be between 0 and {n_splits - 1}")

    labels = frame.loc[:, PROVISIONAL_LABEL_COLUMNS].idxmax(axis=1)
    groups = frame["prompt"]
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    for fold_index, (train_index, valid_index) in enumerate(
        splitter.split(frame, labels, groups)
    ):
        if fold_index == fold:
            train_groups = set(groups.iloc[train_index])
            valid_groups = set(groups.iloc[valid_index])
            if not train_groups.isdisjoint(valid_groups):
                raise RuntimeError("Prompt groups overlap across the split")
            return train_index, valid_index

    raise RuntimeError("Requested fold was not generated")
