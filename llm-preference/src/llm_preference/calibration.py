import numpy as np


def temperature_scale(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Apply multiclass temperature scaling to an existing probability matrix."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be a two-dimensional matrix")
    log_probabilities = np.log(np.clip(probabilities, 1e-15, 1.0)) / temperature
    log_probabilities -= log_probabilities.max(axis=1, keepdims=True)
    scaled = np.exp(log_probabilities)
    return scaled / scaled.sum(axis=1, keepdims=True)
