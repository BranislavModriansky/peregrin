from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ...messages import log

import numpy as np
import polars as pl


none = lambda val: val

_min_max: tuple[callable, callable] = lambda a, min_shift=none, max_shift=none: (min_shift(np.min(a)), max_shift(np.max(a)))
zero_max: tuple[callable, callable] = lambda a, min_shift=none, max_shift=none: (min_shift(0), max_shift(np.max(a)))
zero_2pi: tuple[callable, callable] = lambda _, min_shift=none, max_shift=none: (min_shift(0), max_shift(2.0 * np.pi))
zero_one: tuple[callable, callable] = lambda _, min_shift=none, max_shift=none: (min_shift(0), max_shift(1))


@dataclass
class MetricMap:

    unknownunits: str = "?"
    angularunits: str = "rad"
    speedunits: str = "? ⋅ ?⁻¹"
    angularrateunits: str = "rad ⋅ ?⁻¹"
    
    spatialunits: str = ""
    timeunits: str = ""

    def __init__(self, metadata: dict[str, str] = {}, /, **kw):
        self.spatialunits = metadata.get("spatialunits", kw.get("spatialunits", self.unknownunits))
        self.timeunits    = metadata.get("timeunits",    kw.get("timeunits", self.unknownunits))
        self.speedunits   = f"{self.spatialunits} ⋅ {self.timeunits}⁻¹"
        self.angularunits = kw.get("angularunits", "rad")

    METRIC_MAP = {  # FIXME: Map full metric names, for example for cum_straightness exists cum_straightness_mean, or cum_straightness_sem which do not share properties
        "x_coordinate": {
            "name": "X coordinate",
            "range": zero_max,
            "units": spatialunits
        },
        "y_coordinate": {
            "name": "Y coordinate",
            "range": zero_max,
            "units": spatialunits
        },
        "time_point": {
            "name": "Time point",
            "range": zero_max,
            "units": timeunits
        },
        "frame": {
            "name": "Frame",
            "range": zero_max,
            "units": ""
        },
        "distance": {
            "name": "Distance",
            "range": zero_max,
            "units": spatialunits
        },
        "cum_track_length": {
            "name": "Cumulative track length",
            "range": zero_max,
            "units": spatialunits
        },
        "cum_track_displacement": {
            "name": "Cumulative track displacement",
            "range": zero_max,
            "units": spatialunits
        },
        "cum_greatest_distance": {
            "name": "Cumulative greatest distance",
            "range": zero_max,
            "units": spatialunits
        },
        "cum_straightness": {
            "name": "Cumulative straightness",
            "range": zero_one,
            "units": ""
        },
        "cum_straightness_mean": {
            "name": "Cumulative straightness",
            "range": zero_one,
            "units": ""
        },
        "cum_directionality": {
            "name": "Cumulative directionality",
            "range": zero_one,
            "units": ""
        },
        "cum_speed_mean": {
            "name": "Cumulative speed mean",
            "range": zero_max,
            "units": speedunits
        },
        "cum_mean_straight_line_speed": {
            "name": "Cumulative mean straight line speed",
            "range": zero_max,
            "units": speedunits
        },
        "cum_forward_progression_linearity": {
            "name": "Cumulative forward progression linearity",
            "range": zero_max,
            "units": ""
        },
        "direction": {
            "name": "Direction",
            "range": zero_2pi,
            "units": angularunits
        },
        "directional_change": {
            "name": "Directional change",
            "range": zero_2pi,
            "units": angularunits
        },
        "cum_sum_directional_change": {
            "name": "Cumulative sum directional change",
            "range": zero_2pi,
            "units": angularunits
        },
        "cum_mean_directional_change": {
            "name": "Cumulative mean directional change",
            "range": zero_2pi,
            "units": angularunits
        },
        "cum_mean_directional_change_rate": {
            "name": "Cumulative mean directional change rate",
            "range": zero_max,
            "units": ""
        },
        "cum_direction_mean": {
            "name": "Cumulative direction mean",
            "range": zero_2pi,
            "units": angularunits
        },
        "cum_direction_var": {
            "name": "Cumulative direction variance",
            "range": zero_max,
            "units": ""
        },
        "y_location": {
            "name": "Y Location",
            "range": zero_max,
            "units": ""
        },
        "x_location": {
            "name": "X Location",
            "range": zero_max,
            "units": ""
        },
        "track_length": {
            "name": "Track Length",
            "range": zero_max,
            "units": ""
        },
        "track_displacement": {
            "name": "Track Displacement",
            "range": zero_max,
            "units": ""
        },
        "directionality": {
            "name": "Directionality",
            "range": zero_one,
            "units": ""
        },
        "instantaneous_speed": {
            "name": "Instantaneous Speed",
            "range": zero_max,
            "units": ""
        },
        "speed_min": {
            "name": "Minimum Speed",
            "range": zero_max,
            "units": ""
        },
        "speed_max": {
            "name": "Maximum Speed",
            "range": zero_max,
            "units": ""
        },
        "speed_mean": {
            "name": "Mean Speed",
            "range": zero_max,
            "units": ""
        },
        "speed_sd": {
            "name": "Speed Standard Deviation",
            "range": zero_max,
            "units": ""
        },
        "speed_median": {
            "name": "Median Speed",
            "range": zero_max,
            "units": ""
        },
        "mean_straight_line_speed": {
            "name": "Mean Straight Line Speed",
            "range": zero_max,
            "units": ""
        },
        "greatest_distance": {
            "name": "Greatest Distance",
            "range": zero_max,
            "units": ""
        },
        "straightness": {
            "name": "Straightness",
            "range": zero_one,
            "units": ""
        },
        "direction_mean": {
            "name": "Direction Mean",
            "range": zero_2pi,
            "units": angularunits
        },
        "mean_directional_change": {
            "name": "Mean Directional Change",
            "range": zero_2pi,
            "units": angularunits
        },
        "mean_directional_change_rate": {
            "name": "Mean Directional Change Rate",
            "range": zero_max,
            "units": ""
        },
        "time_lag": {
            "name": "Time Lag",
            "range": zero_max,
            "units": ""
        },
        "MSD": {
            "name": "MSD",
            "range": zero_max,
            "units": ""
        },
        "msd": {
            "name": "msd",
            "range": zero_max,
            "units": ""
        },
        "directional_change_mean": {
            "name": "Directional Change Mean",
            "range": zero_2pi,
            "units": angularunits
        },
    }

    def get_readable_name(self, metric: str) -> str:
        if metric not in self.METRIC_MAP:
            log(f"Failed to recognize <metric>: '{metric}'.", class_="ValueWarning")
            return metric
        return self.METRIC_MAP[metric]["name"]

    def get_units(self, metric: str) -> str:
        if metric not in self.METRIC_MAP:
            log(f"Failed to recognize <metric>: '{metric}'.", class_="ValueWarning")
            return "?"
        return self.METRIC_MAP[metric]["units"]

    @staticmethod
    def get_range(
        series: Optional[pl.Series] = None, 
        /, 
        metric: Optional[str] = None, 
        a: Optional[np.ndarray] = None,
        *,
        shift_min: Optional[callable] = None,
        shift_max: Optional[callable] = None,
    ) -> tuple[float, float]:

        shift_max = shift_max or (lambda x: x)
        shift_min = shift_min or (lambda x: x)

        if not callable(shift_max):
            log(f"Invalid <shift_max> parameter. Expected callable, got: '{shift_max}'", class_="ValueError")
        if not callable(shift_min):
            log(f"Invalid <shift_min> parameter. Expected callable, got: '{shift_min}'", class_="ValueError")
        
        if series is not None:
            metric = series.name
            a = series.to_numpy()

        if metric not in MetricMap.METRIC_MAP:
            log(f"Failed to recognize <metric>: '{metric}'.", class_="ValueWarning")
            return _min_max(a, shift_min, shift_max)
        _range = MetricMap.METRIC_MAP[metric]["range"]
        if (
            a is not None and
            _range(a)[1] == 1 and
            np.max(a) > 1
        ):
            if np.min(a) >= 0:
                return zero_max(a, shift_min, shift_max)
            return _min_max(a, shift_min, shift_max)
        return _range(a, shift_min, shift_max)
