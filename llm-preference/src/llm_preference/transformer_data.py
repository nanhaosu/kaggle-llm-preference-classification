import numpy as np
import pandas as pd

from llm_preference.baseline import LABEL_COLUMNS
from llm_preference.text import combine_text_fields
from llm_preference.text import parse_message_list


def prepare_transformer_text(frame: pd.DataFrame) -> pd.Series:
    """Build marked prompt/response documents for sequence classification."""
    return combine_text_fields(frame)


def labels_to_ids(targets: pd.Series) -> np.ndarray:
    """Map labels to the exact competition probability-column order."""
    mapping = {label: index for index, label in enumerate(LABEL_COLUMNS)}
    mapped = targets.map(mapping)
    if mapped.isna().any():
        raise ValueError("Targets contain an unknown competition label")
    return mapped.to_numpy(dtype=np.int64)


def balanced_encode(
    tokenizer,
    prompt: str,
    response_a: str,
    response_b: str,
    max_length: int = 384,
) -> dict[str, list[int]]:
    """Encode all three fields with fixed budgets so neither response disappears."""
    if max_length < 8:
        raise ValueError("max_length must be at least 8")
    content_budget = max_length - 4
    prompt_budget = content_budget // 4
    response_a_budget = (content_budget - prompt_budget) // 2
    response_b_budget = content_budget - prompt_budget - response_a_budget
    prompt_ids = tokenizer.encode(
        parse_message_list(prompt), add_special_tokens=False
    )[:prompt_budget]
    response_a_ids = tokenizer.encode(
        parse_message_list(response_a), add_special_tokens=False
    )[:response_a_budget]
    response_b_ids = tokenizer.encode(
        parse_message_list(response_b), add_special_tokens=False
    )[:response_b_budget]
    input_ids = (
        [tokenizer.cls_token_id]
        + prompt_ids
        + [tokenizer.sep_token_id]
        + response_a_ids
        + [tokenizer.sep_token_id]
        + response_b_ids
        + [tokenizer.sep_token_id]
    )
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}
