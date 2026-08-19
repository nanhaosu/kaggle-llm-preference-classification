import pandas as pd
import pytest

from llm_preference.text import combine_text_fields, parse_message_list


def test_parse_message_list_joins_messages() -> None:
    assert parse_message_list('["first", "second"]') == "first\nsecond"


def test_parse_message_list_rejects_malformed_json() -> None:
    with pytest.raises(ValueError, match="valid JSON"):
        parse_message_list("[not-json]")


def test_parse_message_list_rejects_non_list_json() -> None:
    with pytest.raises(ValueError, match="JSON list"):
        parse_message_list('{"message": "hello"}')


def test_combine_text_fields_adds_section_markers() -> None:
    frame = pd.DataFrame(
        {
            "prompt": ['["question"]'],
            "response_a": ['["answer a"]'],
            "response_b": ['["answer b"]'],
        }
    )
    assert combine_text_fields(frame).iloc[0] == (
        "PROMPT\nquestion\n\nRESPONSE A\nanswer a\n\nRESPONSE B\nanswer b"
    )
