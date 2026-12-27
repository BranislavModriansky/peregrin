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
zero_360: tuple[callable, callable] = lambda _, min_shift=none, max_shift=none: (min_shift(0), max_shift(360))
zero_one: tuple[callable, callable] = lambda _, min_shift=none, max_shift=none: (min_shift(0), max_shift(1))


# FIXME: fix the nomenclature of metrics, its inconsistent, e.g. Cum direction mean mean / Cum mean direction mean is nonsensical

@dataclass
class MetricMap:

    unknownunits: str = "?"
    radunits: str = "rad"
    degreeunits: str = "°"
    speedunits: str = "? ⋅ ?⁻¹"
    degreerateunits: str = "° ⋅ ?⁻¹"
    
    spatialunits: str = "?"
    timeunits: str = "?"

    def __init__(self, metadata: dict[str, str] = {}, /, **kw):
        self.spatialunits = metadata.get("spatialunits", kw.get("spatialunits", self.unknownunits))
        self.timeunits    = metadata.get("timeunits",    kw.get("timeunits", self.unknownunits))

    def __post_init__(self):
        self.speedunits   = f"{self.spatialunits} ⋅ {self.timeunits}⁻¹"
        self.degreerateunits = f"{self.degreeunits} ⋅ {self.timeunits}⁻¹"

    METRIC_MAP = {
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
            "units": spatialunits,
            "agg": {
                "min": {
                    "name": "Cumulative track displacement min",
                    "range": zero_max,
                    "units": spatialunits
                },
                "max": {
                    "name": "Cumulative track displacement max",
                    "range": zero_max,
                    "units": spatialunits
                },
                "median": {
                    "name": "Cumulative track displacement median",
                    "range": zero_max,
                    "units": spatialunits
                },
                "mean": {
                    "name": "Cumulative track displacement mean",
                    "range": zero_max,
                    "units": spatialunits
                },
                "sd": {
                    "name": "Cumulative track displacement sd",
                    "range": zero_max,
                    "units": spatialunits
                }
            }
        },
        "cum_greatest_distance": {
            "name": "Cumulative greatest distance",
            "range": zero_max,
            "units": spatialunits,
            "agg": {
                "min": {
                    "name": "Cumulative greatest distance min",
                    "range": zero_max,
                    "units": spatialunits
                },
                "max": {
                    "name": "Cumulative greatest distance max",
                    "range": zero_max,
                    "units": spatialunits
                },
                "median": {
                    "name": "Cumulative greatest distance median",
                    "range": zero_max,
                    "units": spatialunits
                },
                "mean": {
                    "name": "Cumulative greatest distance mean",
                    "range": zero_max,
                    "units": spatialunits
                },
                "sd": {
                    "name": "Cumulative greatest distance sd",
                    "range": zero_max,
                    "units": spatialunits
                }
            }
        },
        "cum_straightness": {
            "name": "Cumulative straightness",
            "range": zero_one,
            "units": "",
            "agg": {
                "min" : {
                    "name": "Cumulative straightness min",
                    "range": zero_one,
                    "units": ""
                },
                "max": {
                    "name": "Cumulative straightness max",
                    "range": zero_one,
                    "units": ""
                },
                "median": {
                    "name": "Cumulative straightness median",
                    "range": zero_one,
                    "units": ""
                },
                "mean": {
                    "name": "Cumulative straightness mean",
                    "range": zero_one,
                    "units": ""
                },
                "sd": {
                    "name": "Cumulative straightness sd",
                    "range": zero_one,
                    "units": ""
                }
            }
        },
        "cum_directionality": {
            "name": "Cumulative directionality",
            "range": zero_one,
            "units": "",
            "agg": {
                "min": {
                    "name": "Cumulative directionality min",
                    "range": zero_one,
                    "units": ""
                },
                "max": {
                    "name": "Cumulative directionality max",
                    "range": zero_one,
                    "units": ""
                },
                "mean": {
                    "name": "Cumulative directionality mean",
                    "range": zero_one,
                    "units": ""
                },
                "median": {
                    "name": "Cumulative directionality median",
                    "range": zero_one,
                    "units": ""
                },
                "sd": {
                    "name": "Cumulative directionality sd",
                    "range": zero_max,
                    "units": ""
                }
            }
        },
        "instantaneous_speed": {
            "name": "Instantaneous speed",
            "range": zero_max,
            "units": speedunits,
            "agg": {
                "min": {
                    "name": "Instantaneous speed min",
                    "range": zero_max,
                    "units": speedunits
                },
                "max": {
                    "name": "Instantaneous speed max",
                    "range": zero_max,
                    "units": speedunits
                },
                "median": {
                    "name": "Instantaneous speed median",
                    "range": zero_max,
                    "units": speedunits
                },
                "mean": {
                    "name": "Instantaneous speed mean",
                    "range": zero_max,
                    "units": speedunits
                },
                "sd": {
                    "name": "Instantaneous speed sd",
                    "range": zero_max,
                    "units": speedunits
                }
            }
        },
        "cum_speed_mean": {
            "name": "Cumulative speed mean",
            "range": zero_max,
            "units": speedunits,
            "agg": {
                "min": {
                    "name": "Cumulative speed mean min",
                    "range": zero_max,
                    "units": speedunits
                },
                "max": {
                    "name": "Cumulative speed mean max",
                    "range": zero_max,
                    "units": speedunits
                },
                "median": {
                    "name": "Cumulative speed mean median",
                    "range": zero_max,
                    "units": speedunits
                },
                "mean": {
                    "name": "Cumulative speed mean mean",
                    "range": zero_max,
                    "units": speedunits
                },
                "sd": {
                    "name": "Cumulative speed mean sd",
                    "range": zero_max,
                    "units": speedunits
                }
            }
        },
        "cum_mean_straight_line_speed": {
            "name": "Cumulative mean straight line speed",
            "range": zero_max,
            "units": speedunits,
            "agg": {
                "min": {
                    "name": "Cumulative speed mean min",
                    "range": zero_max,
                    "units": speedunits
                },
                "max": {
                    "name": "Cumulative speed mean max",
                    "range": zero_max,
                    "units": speedunits
                },
                "median": {
                    "name": "Cumulative speed mean median",
                    "range": zero_max,
                    "units": speedunits
                },
                "mean": {
                    "name": "Cumulative speed mean mean",
                    "range": zero_max,
                    "units": speedunits
                },
                "sd": {
                    "name": "Cumulative speed mean sd",
                    "range": zero_max,
                    "units": speedunits
                }
            }
        },
        "cum_forward_progression_linearity": {
            "name": "Cumulative forward progression linearity",
            "range": zero_max,
            "units": "",
            "agg": {
                "min": {
                    "name": "Cumulative forward progression linearity min",
                    "range": zero_max,
                    "units": ""
                },
                "max": {
                    "name": "Cumulative forward progression linearity max",
                    "range": zero_max,
                    "units": ""
                },
                "median": {
                    "name": "Cumulative forward progression linearity median",
                    "range": zero_max,
                    "units": ""
                },
                "mean": {
                    "name": "Cumulative forward progression linearity mean",
                    "range": zero_max,
                    "units": ""
                },
                "sd": {
                    "name": "Cumulative forward progression linearity sd",
                    "range": zero_max,
                    "units": ""
                }
            }
        },
        "direction": {
            "name": "Direction",
            "range": zero_2pi,
            "units": radunits
        },
        "mean_directional_change": {
            "name": "Mean directional change",
            "range": zero_2pi,
            "units": degreeunits
        },
        "cum_sum_directional_change": {
            "name": "Cumulative sum directional change",
            "range": zero_360,
            "units": degreeunits,
            "agg": {
                "min": {
                    "name": "Cumulative sum directional change min",
                    "range": zero_360,
                    "units": degreeunits
                },
                "max": {
                    "name": "Cumulative sum directional change max",
                    "range": zero_360,
                    "units": degreeunits
                },
                "median": {
                    "name": "Cumulative sum directional change median",
                    "range": zero_360,
                    "units": degreeunits
                },
                "mean": {
                    "name": "Cumulative sum directional change mean",
                    "range": zero_360,
                    "units": degreeunits
                },
                "sd": {
                    "name": "Cumulative sum directional change sd",
                    "range": zero_360,
                    "units": degreeunits
                }
            }
        },
        "cum_mean_directional_change": {
            "name": "Cumulative mean directional change",
            "range": zero_360,
            "units": degreeunits,
            "agg": {
                "min": {
                    "name": "Cumulative mean directional change min",
                    "range": zero_360,
                    "units": degreeunits
                },
                "max": {
                    "name": "Cumulative mean directional change max",
                    "range": zero_360,
                    "units": degreeunits
                },
                "median": {
                    "name": "Cumulative mean directional change median",
                    "range": zero_360,
                    "units": degreeunits
                },
                "mean": {
                    "name": "Cumulative mean directional change mean",
                    "range": zero_360,
                    "units": degreeunits
                },
                "sd": {
                    "name": "Cumulative mean directional change sd",
                    "range": zero_360,
                    "units": degreeunits
                }
            }
        },
        "cum_mean_directional_change_rate": {  # TODO: Missing in timepoints stats
            "name": "Cumulative mean directional change rate",
            "range": zero_max,
            "units": degreerateunits
        },
        "instantaneous_direction": {
            "name": "Instantaneous Direction",
            "range": zero_2pi,
            "units": radunits,
            "agg": {
                "mean": {
                    "name": "Instantaneous direction mean",
                    "range": zero_2pi,
                    "units": radunits
                },
                "var": {
                    "name": "Instantaneous direction var",
                    "range": zero_2pi,
                    "units": radunits
                }
            }
        },
        "cum_direction_mean": {
            "name": "Cumulative mean direction",
            "range": zero_2pi,
            "units": radunits,
            "agg": {
                "mean": {
                    "name": "Cumulative mean direction mean",
                    "range": zero_2pi,
                    "units": radunits
                },
                "var": {
                    "name": "Cumulative mean direction var",
                    "range": zero_one,
                    "units": ""
                }
            }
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
            "units": radunits
        },
        "mean_directional_change": {
            "name": "Mean Directional Change",
            "range": zero_2pi,
            "units": degreeunits
        },
        "mean_directional_change_rate": {
            "name": "Mean Directional Change Rate",
            "range": zero_max,
            "units": degreerateunits
        },
        "time_lag": {
            "name": "Time Lag",
            "range": zero_max,
            "units": timeunits
        },
        "MSD": {
            "name": "MSD",
            "range": zero_max,
            "units": f"{spatialunits}²"
        },
        "msd": {
            "name": "msd",
            "range": zero_max,
            "units": f"{spatialunits}²"
        },
        "directional_change_mean": {
            "name": "Directional Change Mean",
            "range": zero_2pi,
            "units": degreeunits
        },
    }

    @staticmethod
    def get_readable_name(metric: str) -> str:
        if metric not in MetricMap.METRIC_MAP:
            log(f"Failed to recognize <metric>: '{metric}'.", class_="ValueWarning")
            return metric
        return MetricMap.METRIC_MAP[metric]["name"]

    def get_units(self, metric: str) -> str:
        if metric not in self.METRIC_MAP:
            log(f"Failed to recognize <metric>: '{metric}'.", class_="ValueWarning")
            return "?"
        return self.METRIC_MAP[metric]["units"]

    def get_label(self, metric: str) -> str:
        units = self.get_units(metric)
        if units != "":
            units = f" [{units}]"
        return self.get_readable_name(metric) + units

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
