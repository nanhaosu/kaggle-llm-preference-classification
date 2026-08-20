import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from llm_preference.baseline import LABEL_COLUMNS


def blend_probabilities(
    text_probabilities: np.ndarray,
    structure_probabilities: np.ndarray,
    structure_weight: float,
) -> np.ndarray:
    if not 0.0 <= structure_weight <= 1.0:
        raise ValueError("structure weight must be between 0 and 1")
    text_probabilities = np.asarray(text_probabilities, dtype=float)
    structure_probabilities = np.asarray(structure_probabilities, dtype=float)
    if text_probabilities.shape != structure_probabilities.shape:
        raise ValueError("Probability matrices must have identical shapes")
    return (
        (1.0 - structure_weight) * text_probabilities
        + structure_weight * structure_probabilities
    )


def search_blend_weights(
    text_probabilities: np.ndarray,
    structure_probabilities: np.ndarray,
    targets: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for index in range(11):
        weight = index / 10
        probabilities = blend_probabilities(
            text_probabilities, structure_probabilities, weight
        )
        rows.append(
            {
                "weight": weight,
                "validation_log_loss": float(
                    log_loss(targets, probabilities, labels=LABEL_COLUMNS)
                ),
            }
        )
    return pd.DataFrame(rows)
