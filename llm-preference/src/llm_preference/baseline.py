from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline

LABEL_COLUMNS = ["winner_model_a", "winner_model_b", "winner_tie"]


def build_pipeline(
    max_features: int = 100_000,
    regularization_c: float = 2.0,
) -> Pipeline:
    """Build the fixed TF-IDF and multinomial logistic baseline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=max_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    solver="saga",
                    C=regularization_c,
                    max_iter=300,
                    random_state=42,
                ),
            ),
        ]
    )


def predict_probabilities(pipeline: Pipeline, texts: list[str] | pd.Series) -> np.ndarray:
    """Predict probabilities ordered exactly like the competition labels."""
    raw = pipeline.predict_proba(texts)
    classes = list(pipeline.named_steps["classifier"].classes_)
    return raw[:, [classes.index(label) for label in LABEL_COLUMNS]]


def predict_probabilities_batched(
    pipeline: Pipeline,
    inputs,
    batch_size: int = 2_000,
) -> np.ndarray:
    """Predict in bounded batches while preserving row and class order."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    batches = []
    for start in range(0, len(inputs), batch_size):
        stop = min(start + batch_size, len(inputs))
        batch = inputs.iloc[start:stop] if hasattr(inputs, "iloc") else inputs[start:stop]
        batches.append(predict_probabilities(pipeline, batch))
    return np.vstack(batches)


def evaluate_pipeline(
    pipeline: Pipeline,
    train_text: list[str] | pd.Series,
    train_y: list[str] | pd.Series,
    valid_text: list[str] | pd.Series,
    valid_y: list[str] | pd.Series,
) -> dict[str, float | int]:
    """Fit a pipeline and return aggregate train/validation metrics."""
    started = perf_counter()
    pipeline.fit(train_text, train_y)
    train_probabilities = predict_probabilities(pipeline, train_text)
    valid_probabilities = predict_probabilities(pipeline, valid_text)
    return {
        "train_rows": len(train_text),
        "validation_rows": len(valid_text),
        "train_log_loss": float(log_loss(train_y, train_probabilities, labels=LABEL_COLUMNS)),
        "validation_log_loss": float(
            log_loss(valid_y, valid_probabilities, labels=LABEL_COLUMNS)
        ),
        "train_accuracy": float(
            accuracy_score(train_y, np.asarray(LABEL_COLUMNS)[train_probabilities.argmax(axis=1)])
        ),
        "validation_accuracy": float(
            accuracy_score(valid_y, np.asarray(LABEL_COLUMNS)[valid_probabilities.argmax(axis=1)])
        ),
        "runtime_seconds": round(perf_counter() - started, 3),
    }


def make_submission(ids: pd.Series, probabilities: np.ndarray) -> pd.DataFrame:
    """Build a competition-format probability submission."""
    if probabilities.shape != (len(ids), len(LABEL_COLUMNS)):
        raise ValueError("Probability matrix must have one row per id and three columns")
    submission = pd.DataFrame(probabilities, columns=LABEL_COLUMNS)
    submission.insert(0, "id", ids.to_numpy())
    return submission
