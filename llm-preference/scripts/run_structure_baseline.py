import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_preference.baseline import (  # noqa: E402
    LABEL_COLUMNS,
    evaluate_pipeline,
    make_submission,
    predict_probabilities,
)
from llm_preference.data_contract import validate_official_training_frame  # noqa: E402
from llm_preference.split import make_grouped_holdout  # noqa: E402
from llm_preference.structure import (  # noqa: E402
    build_structure_pipeline,
    extract_structure_features,
)


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    train_frame = pd.read_csv(data_dir / "train.csv")
    test_frame = pd.read_csv(data_dir / "test.csv")
    validate_official_training_frame(train_frame)

    train_index, valid_index = make_grouped_holdout(train_frame)
    features = extract_structure_features(train_frame)
    test_features = extract_structure_features(test_frame)
    targets = train_frame[LABEL_COLUMNS].idxmax(axis=1)
    pipeline = build_structure_pipeline()
    metrics = evaluate_pipeline(
        pipeline,
        features.iloc[train_index],
        targets.iloc[train_index],
        features.iloc[valid_index],
        targets.iloc[valid_index],
    )
    metrics.update(
        {
            "feature_count": features.shape[1],
            "feature_names": features.columns.tolist(),
            "random_state": 42,
            "fold": 0,
            "n_splits": 5,
            "prompt_overlap": 0,
            "classifier_c": 1.0,
        }
    )

    report_dir = PROJECT_ROOT / "reports"
    model_dir = PROJECT_ROOT / "models"
    submission_dir = PROJECT_ROOT / "submissions"
    for directory in (report_dir, model_dir, submission_dir):
        directory.mkdir(parents=True, exist_ok=True)

    metrics_path = report_dir / "structure-baseline-metrics.json"
    model_path = model_dir / "structure-baseline.joblib"
    submission_path = submission_dir / "structure-baseline-submission.csv"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    joblib.dump(pipeline, model_path)

    probabilities = predict_probabilities(pipeline, test_features)
    submission = make_submission(test_frame["id"], probabilities)
    submission.to_csv(submission_path, index=False)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"metrics={metrics_path}")
    print(f"model={model_path}")
    print(f"submission={submission_path}")


if __name__ == "__main__":
    main()
