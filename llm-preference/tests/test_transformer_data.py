import pandas as pd

from llm_preference.baseline import LABEL_COLUMNS
from llm_preference.transformer_data import (
    balanced_encode,
    labels_to_ids,
    prepare_transformer_text,
)


def test_transformer_text_preserves_explicit_field_markers() -> None:
    frame = pd.DataFrame(
        {
            "prompt": ['["question"]'],
            "response_a": ['["first answer"]'],
            "response_b": ['["second answer"]'],
        }
    )

    text = prepare_transformer_text(frame).iloc[0]

    assert text == (
        "PROMPT\nquestion\n\nRESPONSE A\nfirst answer"
        "\n\nRESPONSE B\nsecond answer"
    )


def test_label_ids_follow_competition_probability_order() -> None:
    targets = pd.Series(["winner_tie", "winner_model_a", "winner_model_b"])

    assert labels_to_ids(targets).tolist() == [2, 0, 1]
    assert LABEL_COLUMNS == ["winner_model_a", "winner_model_b", "winner_tie"]


def test_balanced_encoding_retains_all_three_fields_when_responses_are_long() -> None:
    class FakeTokenizer:
        cls_token_id = 101
        sep_token_id = 102

        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            prefixes = {"prompt": 10, "alpha": 20, "beta": 30}
            prefix = next(value for key, value in prefixes.items() if key in text)
            return list(range(prefix, prefix + 20))

    encoded = balanced_encode(
        FakeTokenizer(),
        '["prompt words"]',
        '["alpha answer"]',
        '["beta answer"]',
        max_length=15,
    )

    assert encoded["input_ids"][0] == 101
    assert 10 in encoded["input_ids"]
    assert 20 in encoded["input_ids"]
    assert 30 in encoded["input_ids"]
    assert len(encoded["input_ids"]) == 15
    assert encoded["attention_mask"] == [1] * 15
