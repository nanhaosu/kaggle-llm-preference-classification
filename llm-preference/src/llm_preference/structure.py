import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _message_stats(value: str) -> tuple[int, int, int]:
    try:
        messages = json.loads(value)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Message field must contain valid JSON") from exc
    if not isinstance(messages, list):
        raise ValueError("Message field must contain a JSON list")
    text = "\n".join(str(message) for message in messages)
    return len(messages), len(text), len(text.split())


def extract_structure_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract interpretable message-count and length features without lexical content."""
    prompt_stats = frame["prompt"].map(_message_stats)
    response_a_stats = frame["response_a"].map(_message_stats)
    response_b_stats = frame["response_b"].map(_message_stats)

    features = pd.DataFrame(index=frame.index)
    for prefix, values in (
        ("prompt", prompt_stats),
        ("response_a", response_a_stats),
        ("response_b", response_b_stats),
    ):
        features[f"{prefix}_message_count"] = values.map(lambda value: value[0])
        features[f"{prefix}_char_count"] = values.map(lambda value: value[1])
        features[f"{prefix}_word_count"] = values.map(lambda value: value[2])

    features["char_diff_a_minus_b"] = (
        features["response_a_char_count"] - features["response_b_char_count"]
    )
    features["abs_char_diff"] = features["char_diff_a_minus_b"].abs()
    features["char_ratio_a_to_b"] = features["response_a_char_count"] / features[
        "response_b_char_count"
    ].clip(lower=1)
    features["word_diff_a_minus_b"] = (
        features["response_a_word_count"] - features["response_b_word_count"]
    )
    features["abs_word_diff"] = features["word_diff_a_minus_b"].abs()
    features["word_ratio_a_to_b"] = features["response_a_word_count"] / features[
        "response_b_word_count"
    ].clip(lower=1)
    features["total_response_chars"] = (
        features["response_a_char_count"] + features["response_b_char_count"]
    )
    return features.reset_index(drop=True)


def build_structure_pipeline() -> Pipeline:
    """Build a standardized Logistic Regression model for structure-only features."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    solver="lbfgs",
                    C=1.0,
                    max_iter=1_000,
                    random_state=42,
                ),
            ),
        ]
    )
