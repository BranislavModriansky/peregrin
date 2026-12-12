from __future__ import annotations

import numpy as np
from ...messages import log


def wrap_pi(values: np.ndarray) -> np.ndarray:
    """Wrap angles in radians to [-pi, pi]."""
    return (values + np.pi) % (2 * np.pi) - np.pi


def sem(values, **kwargs) -> float:
    """Compute standard error of the mean for finite values."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        log("Not enough finite data points to compute SEM.", class_="DataError")
        return np.nan
    return np.std(values, ddof=1) / np.sqrt(values.size)
