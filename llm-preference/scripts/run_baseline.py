import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_preference.baseline import (  # noqa: E402
    LABEL_COLUMNS,
    build_pipeline,
    evaluate_pipeline,
    make_submission,
    predict_probabilities,
)
from llm_preference.data_contract import validate_official_training_frame  # noqa: E402
from llm_preference.split import make_grouped_holdout  # noqa: E402
from llm_preference.text import combine_text_fields  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the grouped TF-IDF baseline")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Deterministically sample this many training rows before splitting",
    )
    parser.add_argument("--max-features", type=int, default=100_000)
    parser.add_argument("--regularization-c", type=float, default=2.0)
    parser.add_argument("--run-name", default="baseline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.regularization_c <= 0:
        raise ValueError("regularization-c must be positive")
    if re.fullmatch(r"[a-z0-9-]+", args.run_name) is None:
        raise ValueError("run-name may contain only lowercase letters, digits, and hyphens")
    data_dir = PROJECT_ROOT / "data"
    train_frame = pd.read_csv(data_dir / "train.csv")
    test_frame = pd.read_csv(data_dir / "test.csv")
    validate_official_training_frame(train_frame)

    if args.sample_size is not None:
        if args.sample_size < 30 or args.sample_size > len(train_frame):
            raise ValueError("sample-size must be between 30 and the training row count")
        train_frame = train_frame.sample(args.sample_size, random_state=42).sort_index()

    train_index, valid_index = make_grouped_holdout(train_frame)
    combined_text = combine_text_fields(train_frame)
    targets = train_frame[LABEL_COLUMNS].idxmax(axis=1)
    pipeline = build_pipeline(
        max_features=args.max_features,
        regularization_c=args.regularization_c,
    )
    metrics = evaluate_pipeline(
        pipeline,
        combined_text.iloc[train_index],
        targets.iloc[train_index],
        combined_text.iloc[valid_index],
        targets.iloc[valid_index],
    )
    metrics.update(
        {
            "sample_size": args.sample_size,
            "max_features": args.max_features,
            "regularization_c": args.regularization_c,
            "random_state": 42,
            "fold": 0,
            "n_splits": 5,
            "prompt_overlap": 0,
        }
    )

    report_dir = PROJECT_ROOT / "reports"
    processed_dir = data_dir / "processed"
    model_dir = PROJECT_ROOT / "models"
    submission_dir = PROJECT_ROOT / "submissions"
    for directory in (report_dir, processed_dir, model_dir, submission_dir):
        directory.mkdir(parents=True, exist_ok=True)

    split_frame = pd.DataFrame(
        {
            "id": train_frame["id"].to_numpy(),
            "split": "train",
        }
    )
    split_frame.iloc[valid_index, split_frame.columns.get_loc("split")] = "validation"
    split_frame.to_csv(processed_dir / "split_assignments.csv", index=False)

    metrics_path = report_dir / f"{args.run_name}-metrics.json"
    model_path = model_dir / f"{args.run_name}.joblib"
    submission_path = submission_dir / f"{args.run_name}-submission.csv"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    joblib.dump(pipeline, model_path)

    test_probabilities = predict_probabilities(pipeline, combine_text_fields(test_frame))
    submission = make_submission(test_frame["id"], test_probabilities)
    submission.to_csv(submission_path, index=False)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"metrics={metrics_path}")
    print(f"model={model_path}")
    print(f"submission={submission_path}")


if __name__ == "__main__":
    main()
