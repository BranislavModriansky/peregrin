from pathlib import Path
import sys

import numpy as np
import polars as pl

lib = Path(__file__).resolve().parents[1] / "lib"
sys.path[:0] = [str(lib), str(lib / "peregrin")]

from peregrin import Calculator
from peregrin.src.computing.stats.smooth import corrected_rolling_mean


def test_rolling_mean_smooths_each_track_and_preserves_endpoints():
    x = np.array([0.0, 2.0, 4.0, 6.0, 100.0, 110.0, 120.0])
    y = np.array([10.0, 14.0, 20.0, 22.0, 200.0, 215.0, 230.0])
    track_uid = np.array([1, 1, 1, 1, 2, 2, 2])

    smoothed_x, smoothed_y = corrected_rolling_mean(x, y, track_uid, window=3)

    assert smoothed_x.size == x.size
    assert smoothed_y.size == y.size
    np.testing.assert_array_equal(smoothed_x[[0, 3, 4, 6]], x[[0, 3, 4, 6]])
    np.testing.assert_array_equal(smoothed_y[[0, 3, 4, 6]], y[[0, 3, 4, 6]])
    np.testing.assert_allclose(
        smoothed_x,
        [0.0, 5.0 / 3.0, 10.0 / 3.0, 6.0, 100.0, 110.0, 120.0],
    )
    np.testing.assert_allclose(
        smoothed_y,
        [10.0, 118.0 / 9.0, 152.0 / 9.0, 22.0, 200.0, 215.0, 230.0],
    )


def test_rolling_mean_handles_single_point_tracks_and_windows_longer_than_tracks():
    x = np.array([2.0, 0.0, 2.0, 10.0])
    y = np.array([3.0, 0.0, 2.0, 8.0])
    track_uid = np.array([1, 2, 2, 2])

    smoothed_x, smoothed_y = corrected_rolling_mean(x, y, track_uid, window=5)

    assert smoothed_x.size == x.size
    assert smoothed_y.size == y.size
    np.testing.assert_array_equal(smoothed_x[[0, 1, 3]], x[[0, 1, 3]])
    np.testing.assert_array_equal(smoothed_y[[0, 1, 3]], y[[0, 1, 3]])
    assert smoothed_x[2] == 4.0
    np.testing.assert_allclose(smoothed_y[2], 10.0 / 3.0)


def test_compute_spots_smooths_coordinates_before_calculating_metrics():
    data = pl.DataFrame(
        {
            "track_id": [1, 1, 1],
            "time_point": [0.0, 1.0, 2.0],
            "x_coordinate": [0.0, 2.0, 10.0],
            "y_coordinate": [0.0, 0.0, 0.0],
        }
    )

    unsmoothed = Calculator().spots(data)
    smoothed = Calculator().spots(data, smoothing_window=3)

    np.testing.assert_array_equal(unsmoothed["x_coordinate"].to_numpy(), [0.0, 2.0, 10.0])
    np.testing.assert_allclose(smoothed["x_coordinate"].to_numpy(), [0.0, 4.0, 10.0])
    np.testing.assert_array_equal(smoothed["y_coordinate"].to_numpy(), [0.0, 0.0, 0.0])
    assert smoothed.height == unsmoothed.height
    assert smoothed["distance"].to_list() == [None, 4.0, 6.0]
