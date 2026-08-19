import json

import pandas as pd


def parse_message_list(value: str) -> str:
    """Parse a JSON list of messages and join it into plain text."""
    try:
        messages = json.loads(value)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Message field must contain valid JSON") from exc
    if not isinstance(messages, list):
        raise ValueError("Message field must contain a JSON list")
    return "\n".join(str(message) for message in messages)


def combine_text_fields(frame: pd.DataFrame) -> pd.Series:
    """Build one marked text document per preference-comparison row."""
    prompt = frame["prompt"].map(parse_message_list)
    response_a = frame["response_a"].map(parse_message_list)
    response_b = frame["response_b"].map(parse_message_list)
    return (
        "PROMPT\n"
        + prompt
        + "\n\nRESPONSE A\n"
        + response_a
        + "\n\nRESPONSE B\n"
        + response_b
    )
