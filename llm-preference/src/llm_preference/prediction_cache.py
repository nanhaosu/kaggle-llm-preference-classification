from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from llm_preference.baseline import LABEL_COLUMNS


@dataclass
class PredictionCache:
    ids: np.ndarray
    targets: np.ndarray
    probabilities: np.ndarray
    model_name: str
    metadata: dict[str, Any]


def _validate(cache: PredictionCache) -> None:
    ids = np.asarray(cache.ids)
    targets = np.asarray(cache.targets)
    probabilities = np.asarray(cache.probabilities, dtype=float)
    row_count = len(ids)

    if ids.ndim != 1 or len(np.unique(ids)) != row_count:
        raise ValueError("Prediction cache IDs must be one-dimensional and unique")
    if targets.shape != (row_count,):
        raise ValueError("Prediction cache targets must have one value per ID")
    if not set(targets).issubset(LABEL_COLUMNS):
        raise ValueError("Prediction cache targets contain an unknown label")
    if probabilities.shape != (row_count, len(LABEL_COLUMNS)):
        raise ValueError("Prediction probabilities must have shape (rows, 3)")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Prediction probabilities must be finite and nonnegative")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("Prediction probability rows must sum to one")


def save_prediction_cache(path: str | Path, cache: PredictionCache) -> None:
    path = Path(path)
    _validate(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ids=np.asarray(cache.ids),
        targets=np.asarray(cache.targets, dtype=str),
        probabilities=np.asarray(cache.probabilities, dtype=float),
    )
    manifest = {
        "model_name": cache.model_name,
        "label_columns": LABEL_COLUMNS,
        "metadata": cache.metadata,
    }
    path.with_suffix(".json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def load_prediction_cache(path: str | Path) -> PredictionCache:
    path = Path(path)
    with np.load(path, allow_pickle=False) as arrays:
        cache = PredictionCache(
            ids=arrays["ids"],
            targets=arrays["targets"],
            probabilities=arrays["probabilities"],
            model_name="",
            metadata={},
        )
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if manifest.get("label_columns") != LABEL_COLUMNS:
        raise ValueError("Prediction cache label order does not match competition labels")
    cache.model_name = manifest["model_name"]
    cache.metadata = manifest["metadata"]
    _validate(cache)
    return cache


def assert_aligned_caches(left: PredictionCache, right: PredictionCache) -> None:
    _validate(left)
    _validate(right)
    if not np.array_equal(left.ids, right.ids):
        raise ValueError("Prediction cache IDs are not identically aligned")
    if not np.array_equal(left.targets, right.targets):
        raise ValueError("Prediction cache targets are not identically aligned")
