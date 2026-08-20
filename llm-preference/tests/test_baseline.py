import numpy as np
import pandas as pd

from llm_preference.baseline import (
    LABEL_COLUMNS,
    build_pipeline,
    evaluate_pipeline,
    make_submission,
    predict_probabilities,
    predict_probabilities_batched,
)


def training_example() -> tuple[list[str], list[str]]:
    texts = []
    labels = []
    for label, token in zip(LABEL_COLUMNS, ("alpha", "beta", "tie")):
        for index in range(4):
            texts.append(f"common prompt {token} {token} example {index}")
            labels.append(label)
    return texts, labels


def test_pipeline_produces_three_class_probabilities() -> None:
    texts, labels = training_example()
    pipeline = build_pipeline(max_features=100)
    pipeline.fit(texts, labels)
    probabilities = pipeline.predict_proba(texts[:2])
    assert probabilities.shape == (2, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_evaluate_pipeline_returns_finite_log_loss() -> None:
    texts, labels = training_example()
    pipeline = build_pipeline(max_features=100)
    metrics = evaluate_pipeline(
        pipeline,
        texts,
        labels,
        texts,
        labels,
    )
    assert np.isfinite(metrics["validation_log_loss"])
    assert metrics["train_rows"] == 12
    assert metrics["validation_rows"] == 12


def test_make_submission_uses_required_columns() -> None:
    probabilities = np.array([[0.2, 0.3, 0.5], [0.8, 0.1, 0.1]])
    submission = make_submission(pd.Series([10, 11]), probabilities)
    assert submission.columns.tolist() == ["id", *LABEL_COLUMNS]
    np.testing.assert_allclose(submission[LABEL_COLUMNS].sum(axis=1), 1.0)


def test_lower_c_reduces_fitted_coefficient_norm() -> None:
    texts, labels = training_example()
    weaker = build_pipeline(max_features=100, regularization_c=2.0)
    stronger = build_pipeline(max_features=100, regularization_c=0.2)
    weaker.fit(texts, labels)
    stronger.fit(texts, labels)
    weaker_norm = np.linalg.norm(weaker.named_steps["classifier"].coef_)
    stronger_norm = np.linalg.norm(stronger.named_steps["classifier"].coef_)
    assert stronger_norm < weaker_norm


def test_batched_probabilities_match_single_pass_predictions() -> None:
    texts, labels = training_example()
    pipeline = build_pipeline(max_features=100)
    pipeline.fit(texts, labels)

    expected = predict_probabilities(pipeline, texts)
    actual = predict_probabilities_batched(pipeline, texts, batch_size=5)

    np.testing.assert_allclose(actual, expected)
