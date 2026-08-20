import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_preference.baseline import LABEL_COLUMNS, predict_probabilities  # noqa: E402
from llm_preference.blend import search_blend_weights  # noqa: E402
from llm_preference.data_contract import validate_official_training_frame  # noqa: E402
from llm_preference.prediction_cache import (  # noqa: E402
    PredictionCache,
    assert_aligned_caches,
    load_prediction_cache,
    save_prediction_cache,
)
from llm_preference.separate_fields import build_separate_field_pipeline  # noqa: E402
from llm_preference.split import make_grouped_holdout  # noqa: E402


def main() -> None:
    frame = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    validate_official_training_frame(frame)
    train_index, valid_index = make_grouped_holdout(frame)
    fields = frame[["prompt", "response_a", "response_b"]]
    targets = frame[LABEL_COLUMNS].idxmax(axis=1)
    model = build_separate_field_pipeline()

    started = perf_counter()
    model.fit(fields.iloc[train_index], targets.iloc[train_index])
    train_probabilities = predict_probabilities(model, fields.iloc[train_index])
    valid_probabilities = predict_probabilities(model, fields.iloc[valid_index])
    runtime_seconds = perf_counter() - started
    train_loss = float(
        log_loss(targets.iloc[train_index], train_probabilities, labels=LABEL_COLUMNS)
    )
    valid_loss = float(
        log_loss(targets.iloc[valid_index], valid_probabilities, labels=LABEL_COLUMNS)
    )
    metrics = {
        "model_name": "separate-field-word",
        "fold": 0,
        "n_splits": 5,
        "random_state": 42,
        "prompt_overlap": 0,
        "max_features": {"prompt": 20_000, "response_a": 40_000, "response_b": 40_000},
        "min_df": 3,
        "ngram_range": [1, 2],
        "regularization_c": 0.2,
        "train_rows": len(train_index),
        "validation_rows": len(valid_index),
        "train_log_loss": train_loss,
        "validation_log_loss": valid_loss,
        "train_accuracy": float(
            accuracy_score(
                targets.iloc[train_index],
                pd.Series(LABEL_COLUMNS).to_numpy()[train_probabilities.argmax(axis=1)],
            )
        ),
        "validation_accuracy": float(
            accuracy_score(
                targets.iloc[valid_index],
                pd.Series(LABEL_COLUMNS).to_numpy()[valid_probabilities.argmax(axis=1)],
            )
        ),
        "runtime_seconds": round(runtime_seconds, 3),
    }

    cache = PredictionCache(
        ids=frame["id"].iloc[valid_index].to_numpy(),
        targets=targets.iloc[valid_index].to_numpy(),
        probabilities=valid_probabilities,
        model_name="separate-field-word",
        metadata=metrics,
    )
    cache_dir = PROJECT_ROOT / "data" / "processed" / "predictions"
    save_prediction_cache(cache_dir / "separate-field-word.npz", cache)

    structure = load_prediction_cache(cache_dir / "structure.npz")
    assert_aligned_caches(cache, structure)
    blend_grid = search_blend_weights(
        cache.probabilities, structure.probabilities, cache.targets
    )
    best = blend_grid.loc[blend_grid["validation_log_loss"].idxmin()]
    metrics.update(
        {
            "best_structure_weight": float(best["weight"]),
            "best_blend_validation_log_loss": float(best["validation_log_loss"]),
            "target_validation_log_loss": 1.02,
            "target_reached": float(best["validation_log_loss"]) < 1.02,
        }
    )

    report_dir = PROJECT_ROOT / "reports"
    (report_dir / "separate-field-word-metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    blend_grid.to_csv(report_dir / "separate-field-word-blend-grid.csv", index=False)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
