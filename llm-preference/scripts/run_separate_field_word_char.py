import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_preference.baseline import (  # noqa: E402
    LABEL_COLUMNS,
    predict_probabilities_batched,
)
from llm_preference.blend import search_blend_weights  # noqa: E402
from llm_preference.data_contract import validate_official_training_frame  # noqa: E402
from llm_preference.prediction_cache import (  # noqa: E402
    PredictionCache,
    assert_aligned_caches,
    load_prediction_cache,
    save_prediction_cache,
)
from llm_preference.separate_fields import (  # noqa: E402
    build_separate_field_word_char_pipeline,
)
from llm_preference.split import make_grouped_holdout  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    validate_official_training_frame(frame)
    if args.sample_size is not None:
        frame = frame.sample(args.sample_size, random_state=42).sort_index()
    train_index, valid_index = make_grouped_holdout(frame)
    fields = frame[["prompt", "response_a", "response_b"]]
    targets = frame[LABEL_COLUMNS].idxmax(axis=1)
    model = build_separate_field_word_char_pipeline()

    started = perf_counter()
    model.fit(fields.iloc[train_index], targets.iloc[train_index])
    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    if args.sample_size is None:
        joblib.dump(model, model_dir / "separate-field-word-char.joblib")
    train_probabilities = predict_probabilities_batched(
        model, fields.iloc[train_index], batch_size=1_000
    )
    valid_probabilities = predict_probabilities_batched(
        model, fields.iloc[valid_index], batch_size=1_000
    )
    metrics = {
        "model_name": "separate-field-word-char",
        "sample_size": args.sample_size,
        "fold": 0,
        "n_splits": 5,
        "random_state": 42,
        "word_max_features": [20_000, 40_000, 40_000],
        "char_max_features": [20_000, 40_000, 40_000],
        "word_ngram_range": [1, 2],
        "char_ngram_range": [3, 5],
        "min_df": 3,
        "regularization_c": 0.2,
        "train_rows": len(train_index),
        "validation_rows": len(valid_index),
        "train_log_loss": float(
            log_loss(targets.iloc[train_index], train_probabilities, labels=LABEL_COLUMNS)
        ),
        "validation_log_loss": float(
            log_loss(targets.iloc[valid_index], valid_probabilities, labels=LABEL_COLUMNS)
        ),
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
        "runtime_seconds": round(perf_counter() - started, 3),
    }

    report_dir = PROJECT_ROOT / "reports"
    if args.sample_size is not None:
        output = report_dir / "separate-field-word-char-smoke-metrics.json"
        output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(metrics, indent=2, sort_keys=True))
        return

    cache = PredictionCache(
        ids=frame["id"].iloc[valid_index].to_numpy(),
        targets=targets.iloc[valid_index].to_numpy(),
        probabilities=valid_probabilities,
        model_name="separate-field-word-char",
        metadata=metrics,
    )
    cache_dir = PROJECT_ROOT / "data" / "processed" / "predictions"
    save_prediction_cache(cache_dir / "separate-field-word-char.npz", cache)
    structure = load_prediction_cache(cache_dir / "structure.npz")
    assert_aligned_caches(cache, structure)
    blend_grid = search_blend_weights(
        cache.probabilities, structure.probabilities, cache.targets
    )
    best = blend_grid.loc[blend_grid["validation_log_loss"].idxmin()]
    metrics["best_structure_weight"] = float(best["weight"])
    metrics["best_blend_validation_log_loss"] = float(best["validation_log_loss"])
    metrics["target_validation_log_loss"] = 1.02
    metrics["target_reached"] = float(best["validation_log_loss"]) < 1.02
    (report_dir / "separate-field-word-char-metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    blend_grid.to_csv(report_dir / "separate-field-word-char-blend-grid.csv", index=False)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
