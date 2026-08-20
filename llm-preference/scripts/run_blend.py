import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_preference.blend import search_blend_weights  # noqa: E402
from llm_preference.prediction_cache import (  # noqa: E402
    assert_aligned_caches,
    load_prediction_cache,
)


def main() -> None:
    cache_dir = PROJECT_ROOT / "data" / "processed" / "predictions"
    text = load_prediction_cache(cache_dir / "tfidf-c0p2.npz")
    structure = load_prediction_cache(cache_dir / "structure.npz")
    assert_aligned_caches(text, structure)

    grid = search_blend_weights(
        text.probabilities, structure.probabilities, text.targets
    )
    text_loss = float(text.metadata["validation_log_loss"])
    structure_loss = float(structure.metadata["validation_log_loss"])
    if abs(float(grid.iloc[0]["validation_log_loss"]) - text_loss) > 1e-12:
        raise RuntimeError("Weight 0.0 does not reproduce the text-model loss")
    if abs(float(grid.iloc[-1]["validation_log_loss"]) - structure_loss) > 1e-12:
        raise RuntimeError("Weight 1.0 does not reproduce the structure-model loss")

    best = grid.loc[grid["validation_log_loss"].idxmin()]
    best_loss = float(best["validation_log_loss"])
    metrics = {
        "best_structure_weight": float(best["weight"]),
        "best_validation_log_loss": best_loss,
        "text_validation_log_loss": text_loss,
        "structure_validation_log_loss": structure_loss,
        "improvement_vs_text": text_loss - best_loss,
        "improvement_vs_structure": structure_loss - best_loss,
        "target_validation_log_loss": 1.02,
        "target_reached": best_loss < 1.02,
        "validation_rows": len(text.ids),
    }

    report_dir = PROJECT_ROOT / "reports"
    grid.to_csv(report_dir / "blend-grid.csv", index=False)
    (report_dir / "blend-metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(grid.to_string(index=False))
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
