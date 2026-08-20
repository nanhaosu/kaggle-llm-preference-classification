import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_preference.baseline import (  # noqa: E402
    LABEL_COLUMNS,
    build_pipeline,
    predict_probabilities,
)
from llm_preference.data_contract import validate_official_training_frame  # noqa: E402
from llm_preference.prediction_cache import (  # noqa: E402
    PredictionCache,
    assert_aligned_caches,
    save_prediction_cache,
)
from llm_preference.split import make_grouped_holdout  # noqa: E402
from llm_preference.structure import (  # noqa: E402
    build_structure_pipeline,
    extract_structure_features,
)
from llm_preference.text import combine_text_fields  # noqa: E402


def expected_loss(report_name: str) -> float:
    report_path = PROJECT_ROOT / "reports" / report_name
    return float(json.loads(report_path.read_text(encoding="utf-8"))["validation_log_loss"])


def require_reproduced_loss(name: str, actual: float, expected: float) -> None:
    if abs(actual - expected) > 1e-9:
        raise RuntimeError(
            f"{name} validation loss changed: expected {expected:.12f}, got {actual:.12f}"
        )


def main() -> None:
    frame = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    validate_official_training_frame(frame)
    train_index, valid_index = make_grouped_holdout(frame)
    targets = frame[LABEL_COLUMNS].idxmax(axis=1)
    valid_targets = targets.iloc[valid_index].to_numpy()
    valid_ids = frame["id"].iloc[valid_index].to_numpy()

    text = combine_text_fields(frame)
    text_model = build_pipeline(max_features=100_000, regularization_c=0.2)
    text_model.fit(text.iloc[train_index], targets.iloc[train_index])
    text_probabilities = predict_probabilities(text_model, text.iloc[valid_index])
    text_loss = float(log_loss(valid_targets, text_probabilities, labels=LABEL_COLUMNS))
    require_reproduced_loss(
        "tfidf-c0p2", text_loss, expected_loss("regularization-c0p2-metrics.json")
    )

    structure = extract_structure_features(frame)
    structure_model = build_structure_pipeline()
    structure_model.fit(structure.iloc[train_index], targets.iloc[train_index])
    structure_probabilities = predict_probabilities(
        structure_model, structure.iloc[valid_index]
    )
    structure_loss = float(
        log_loss(valid_targets, structure_probabilities, labels=LABEL_COLUMNS)
    )
    require_reproduced_loss(
        "structure", structure_loss, expected_loss("structure-baseline-metrics.json")
    )

    common_metadata = {
        "fold": 0,
        "n_splits": 5,
        "random_state": 42,
        "validation_rows": len(valid_index),
    }
    text_cache = PredictionCache(
        ids=valid_ids,
        targets=valid_targets,
        probabilities=text_probabilities,
        model_name="tfidf-c0p2",
        metadata={**common_metadata, "validation_log_loss": text_loss},
    )
    structure_cache = PredictionCache(
        ids=valid_ids,
        targets=valid_targets,
        probabilities=structure_probabilities,
        model_name="structure",
        metadata={**common_metadata, "validation_log_loss": structure_loss},
    )
    assert_aligned_caches(text_cache, structure_cache)

    output_dir = PROJECT_ROOT / "data" / "processed" / "predictions"
    save_prediction_cache(output_dir / "tfidf-c0p2.npz", text_cache)
    save_prediction_cache(output_dir / "structure.npz", structure_cache)
    print(f"tfidf-c0p2 validation_log_loss={text_loss:.12f}")
    print(f"structure validation_log_loss={structure_loss:.12f}")
    print(f"cached_rows={len(valid_index)}")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
