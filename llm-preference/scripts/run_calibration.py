import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_preference.baseline import LABEL_COLUMNS  # noqa: E402
from llm_preference.blend import blend_probabilities, search_blend_weights  # noqa: E402
from llm_preference.calibration import temperature_scale  # noqa: E402
from llm_preference.prediction_cache import (  # noqa: E402
    assert_aligned_caches,
    load_prediction_cache,
)


def main() -> None:
    cache_dir = PROJECT_ROOT / "data" / "processed" / "predictions"
    transformer = load_prediction_cache(cache_dir / "deberta-v3-small.npz")
    sparse = load_prediction_cache(cache_dir / "separate-field-word-char.npz")
    structure = load_prediction_cache(cache_dir / "structure.npz")
    assert_aligned_caches(transformer, sparse)
    assert_aligned_caches(transformer, structure)

    sparse_ensemble = blend_probabilities(
        sparse.probabilities, structure.probabilities, 0.4
    )
    rows = []
    temperatures = [index / 10 for index in range(5, 16)]
    for temperature in temperatures:
        calibrated = temperature_scale(sparse_ensemble, temperature)
        rows.append(
            {
                "temperature": temperature,
                "validation_log_loss": float(
                    log_loss(
                        transformer.targets,
                        calibrated,
                        labels=LABEL_COLUMNS,
                    )
                ),
            }
        )
    temperature_grid = pd.DataFrame(rows)
    best_temperature_row = temperature_grid.loc[
        temperature_grid["validation_log_loss"].idxmin()
    ]
    calibrated_sparse = temperature_scale(
        sparse_ensemble, float(best_temperature_row["temperature"])
    )
    blend_grid = search_blend_weights(
        transformer.probabilities, calibrated_sparse, transformer.targets
    )
    best_blend = blend_grid.loc[blend_grid["validation_log_loss"].idxmin()]
    best_loss = float(best_blend["validation_log_loss"])
    metrics = {
        "best_sparse_temperature": float(best_temperature_row["temperature"]),
        "best_calibrated_sparse_validation_log_loss": float(
            best_temperature_row["validation_log_loss"]
        ),
        "best_calibrated_sparse_weight": float(best_blend["weight"]),
        "best_validation_log_loss": best_loss,
        "target_validation_log_loss": 1.02,
        "target_reached": best_loss < 1.02,
        "validation_rows": len(transformer.ids),
    }
    report_dir = PROJECT_ROOT / "reports"
    temperature_grid.to_csv(report_dir / "calibration-temperature-grid.csv", index=False)
    blend_grid.to_csv(report_dir / "calibration-blend-grid.csv", index=False)
    (report_dir / "calibration-metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(temperature_grid.to_string(index=False))
    print(blend_grid.to_string(index=False))
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
