import numpy as np
import pandas as pd
import pytest

from llm_preference.split import make_grouped_holdout


def grouped_frame() -> pd.DataFrame:
    rows = []
    for group_index in range(9):
        label = group_index % 3
        for item_index in range(2):
            rows.append(
                {
                    "prompt": f'["prompt {group_index}"]',
                    "winner_model_a": int(label == 0),
                    "winner_model_b": int(label == 1),
                    "winner_tie": int(label == 2),
                    "item": item_index,
                }
            )
    return pd.DataFrame(rows)


def test_make_grouped_holdout_is_deterministic() -> None:
    frame = grouped_frame()
    first = make_grouped_holdout(frame, n_splits=3, fold=0, random_state=42)
    second = make_grouped_holdout(frame, n_splits=3, fold=0, random_state=42)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_make_grouped_holdout_covers_rows_without_overlap() -> None:
    frame = grouped_frame()
    train_index, valid_index = make_grouped_holdout(frame, n_splits=3, fold=1)
    assert set(train_index).isdisjoint(valid_index)
    assert set(train_index) | set(valid_index) == set(range(len(frame)))


def test_make_grouped_holdout_keeps_prompts_together() -> None:
    frame = grouped_frame()
    train_index, valid_index = make_grouped_holdout(frame, n_splits=3, fold=2)
    train_prompts = set(frame.iloc[train_index]["prompt"])
    valid_prompts = set(frame.iloc[valid_index]["prompt"])
    assert train_prompts.isdisjoint(valid_prompts)


def test_make_grouped_holdout_rejects_invalid_fold() -> None:
    with pytest.raises(ValueError, match="fold"):
        make_grouped_holdout(grouped_frame(), n_splits=3, fold=3)
