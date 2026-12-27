from __future__ import annotations

import numpy as np

from ...messages import log


def corrected_rolling_mean(
    x: np.ndarray,
    y: np.ndarray,
    track_uid: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    
    if not isinstance(window, int):
        log(f"<window> must be a positive integer larger than 1, got {type(window)!r}({window})", class_="TypeError")
    if window <= 1:
        log(f"<window> must be a positive integer larger than 1, got {window}", class_="ValueError")

    uids = np.asarray(track_uid)
    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)

    if x_values.ndim != 1 or y_values.ndim != 1 or uids.ndim != 1:
        log("x, y, and track_uid must be one-dimensional arrays", class_="ValueError")
        return
    if x_values.size != y_values.size or x_values.size != uids.size:
        log("x, y, and track_uid must have the same length", class_="ValueError")
        return
    if any(arr.size == 0 for arr in (x_values, y_values, uids)):
        log("x, y, and track_uid must not be empty", class_="ValueError")
        return

    coordinates = np.column_stack((x_values, y_values))
    smoothed    = np.empty_like(coordinates)  # Placeholder for smoothed coordinates

    starts = np.concatenate(([0], np.flatnonzero(uids[1:] != uids[:-1]) + 1))
    ends   = np.concatenate((starts[1:], [coordinates.shape[0]]))

    for start, end in zip(starts, ends):
        track = coordinates[start:end]
        steps = end - start

        local_indices = np.arange(steps)
        window_starts = np.maximum(0, local_indices - window + 1)

        origin = track[0]
        cumulative = np.concatenate(
            (np.zeros((1, 2)), np.cumsum(track - origin, axis=0)),
            axis=0,
        )
        means = (
            (cumulative[local_indices + 1] - cumulative[window_starts])
            / (local_indices - window_starts + 1)[:, None]
            + origin
        )

        t = (local_indices / max(steps - 1, 1))[:, None]
        corrected = (
            means
            + (track[0] - means[0]) * (1.0 - t)
            + (track[-1] - means[-1]) * t
        )
        corrected[0] = track[0]
        corrected[-1] = track[-1]
        smoothed[start:end] = corrected

    return smoothed[:, 0], smoothed[:, 1]
