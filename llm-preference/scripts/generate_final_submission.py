import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_preference.baseline import LABEL_COLUMNS, make_submission, predict_probabilities  # noqa: E402
from llm_preference.blend import blend_probabilities  # noqa: E402
from llm_preference.calibration import temperature_scale  # noqa: E402
from llm_preference.structure import extract_structure_features  # noqa: E402
from llm_preference.text import combine_text_fields  # noqa: E402


def transformer_probabilities(frame: pd.DataFrame) -> np.ndarray:
    checkpoint = PROJECT_ROOT / "models" / "deberta-v3-small-finetuned"
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, use_fast=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True
    ).to("cuda")
    model.eval()
    batches = []
    with torch.no_grad():
        for text in combine_text_fields(frame):
            encoded = tokenizer(
                text,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            )
            encoded = {key: value.to("cuda") for key, value in encoded.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**encoded).logits
            batches.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(batches)


def main() -> None:
    test_frame = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    sample = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")

    word_char_model = joblib.load(
        PROJECT_ROOT / "models" / "separate-field-word-char.joblib"
    )
    structure_model = joblib.load(
        PROJECT_ROOT / "models" / "structure-baseline.joblib"
    )
    fields = test_frame[["prompt", "response_a", "response_b"]]
    sparse_probabilities = predict_probabilities(word_char_model, fields)
    structure_probabilities = predict_probabilities(
        structure_model, extract_structure_features(test_frame)
    )
    sparse_ensemble = blend_probabilities(
        sparse_probabilities, structure_probabilities, 0.4
    )
    calibrated_sparse = temperature_scale(sparse_ensemble, 0.9)
    final_probabilities = blend_probabilities(
        transformer_probabilities(test_frame), calibrated_sparse, 0.9
    )
    final_probabilities /= final_probabilities.sum(axis=1, keepdims=True)

    submission = make_submission(test_frame["id"], final_probabilities)
    if submission.columns.tolist() != sample.columns.tolist():
        raise RuntimeError("Generated submission columns do not match sample_submission.csv")
    if submission["id"].tolist() != sample["id"].tolist():
        raise RuntimeError("Generated submission IDs do not match sample_submission.csv")
    if not np.isfinite(submission[LABEL_COLUMNS].to_numpy()).all():
        raise RuntimeError("Generated submission contains non-finite probabilities")

    output_path = PROJECT_ROOT / "submissions" / "submission.csv"
    submission.to_csv(output_path, index=False)
    print(submission.to_string(index=False))
    print(f"submission={output_path}")


if __name__ == "__main__":
    main()
