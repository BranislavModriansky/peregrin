from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ...messages import log

import numpy as np
import polars as pl


METRIC_MAP = {
    "x_coordinate": {
        "name": "X coordinate",
        "range": "zero_max",
        "units": "spatialunits"
    },
    "y_coordinate": {
        "name": "Y coordinate",
        "range": "zero_max",
        "units": "spatialunits"
    },
    "time_point": {
        "name": "Time point",
        "range": "zero_max",
        "units": "timeunits"
    },
    "frame": {
        "name": "Frame",
        "range": "zero_max",
        "units": "none"
    },
    "distance": {
        "name": "Distance",
        "range": "zero_max",
        "units": "spatialunits"
    },
    "cum_track_length": {
        "name": "Cumulative track length",
        "range": "zero_max",
        "units": "spatialunits"
    },
    "cum_track_displacement": {
        "name": "Cumulative track displacement",
        "range": "zero_max",
        "units": "spatialunits",
        "agg": {
            "min": {
                "name": "Cumulative track displacement min",
                "range": "zero_max",
                "units": "spatialunits"
            },
            "max": {
                "name": "Cumulative track displacement max",
                "range": "zero_max",
                "units": "spatialunits"
            },
            "median": {
                "name": "Cumulative track displacement median",
                "range": "zero_max",
                "units": "spatialunits"
            },
            "mean": {
                "name": "Cumulative track displacement mean",
                "range": "zero_max",
                "units": "spatialunits"
            },
            "sd": {
                "name": "Cumulative track displacement sd",
                "range": "zero_max",
                "units": "spatialunits"
            }
        }
    },
    "cum_greatest_distance": {
        "name": "Cumulative greatest distance",
        "range": "zero_max",
        "units": "spatialunits",
        "agg": {
            "min": {
                "name": "Cumulative greatest distance min",
                "range": "zero_max",
                "units": "spatialunits"
            },
            "max": {
                "name": "Cumulative greatest distance max",
                "range": "zero_max",
                "units": "spatialunits"
            },
            "median": {
                "name": "Cumulative greatest distance median",
                "range": "zero_max",
                "units": "spatialunits"
            },
            "mean": {
                "name": "Cumulative greatest distance mean",
                "range": "zero_max",
                "units": "spatialunits"
            },
            "sd": {
                "name": "Cumulative greatest distance sd",
                "range": "zero_max",
                "units": "spatialunits"
            }
        }
    },
    "cum_straightness": {
        "name": "Cumulative straightness",
        "range": "zero_one",
        "units": "none",
        "agg": {
            "min" : {
                "name": "Cumulative straightness min",
                "range": "zero_one",
                "units": "none"
            },
            "max": {
                "name": "Cumulative straightness max",
                "range": "zero_one",
                "units": "none"
            },
            "median": {
                "name": "Cumulative straightness median",
                "range": "zero_one",
                "units": "none"
            },
            "mean": {
                "name": "Cumulative straightness mean",
                "range": "zero_one",
                "units": "none"
            },
            "sd": {
                "name": "Cumulative straightness sd",
                "range": "zero_one",
                "units": "none"
            }
        }
    },
    "cum_directionality": {
        "name": "Cumulative directionality",
        "range": "zero_one",
        "units": "none",
        "agg": {
            "min": {
                "name": "Cumulative directionality min",
                "range": "zero_one",
                "units": "none"
            },
            "max": {
                "name": "Cumulative directionality max",
                "range": "zero_one",
                "units": "none"
            },
            "mean": {
                "name": "Cumulative directionality mean",
                "range": "zero_one",
                "units": "none"
            },
            "median": {
                "name": "Cumulative directionality median",
                "range": "zero_one",
                "units": "none"
            },
            "sd": {
                "name": "Cumulative directionality sd",
                "range": "zero_max",
                "units": "none"
            }
        }
    },
    "instantaneous_speed": {
        "name": "Instantaneous speed",
        "range": "zero_max",
        "units": "speed",
        "agg": {
            "min": {
                "name": "Instantaneous speed min",
                "range": "zero_max",
                "units": "speed"
            },
            "max": {
                "name": "Instantaneous speed max",
                "range": "zero_max",
                "units": "speed"
            },
            "median": {
                "name": "Instantaneous speed median",
                "range": "zero_max",
                "units": "speed"
            },
            "mean": {
                "name": "Instantaneous speed mean",
                "range": "zero_max",
                "units": "speed"
            },
            "sd": {
                "name": "Instantaneous speed sd",
                "range": "zero_max",
                "units": "speed"
            }
        }
    },
    "cum_speed_mean": {
        "name": "Cumulative speed mean",
        "range": "zero_max",
        "units": "speed",
        "agg": {
            "min": {
                "name": "Cumulative speed mean min",
                "range": "zero_max",
                "units": "speed"
            },
            "max": {
                "name": "Cumulative speed mean max",
                "range": "zero_max",
                "units": "speed"
            },
            "median": {
                "name": "Cumulative speed mean median",
                "range": "zero_max",
                "units": "speed"
            },
            "mean": {
                "name": "Cumulative speed mean mean",
                "range": "zero_max",
                "units": "speed"
            },
            "sd": {
                "name": "Cumulative speed mean sd",
                "range": "zero_max",
                "units": "speed"
            }
        }
    },
    "cum_mean_straight_line_speed": {
        "name": "Cumulative mean straight line speed",
        "range": "zero_max",
        "units": "speed",
        "agg": {
            "min": {
                "name": "Cumulative speed mean min",
                "range": "zero_max",
                "units": "speed"
            },
            "max": {
                "name": "Cumulative speed mean max",
                "range": "zero_max",
                "units": "speed"
            },
            "median": {
                "name": "Cumulative speed mean median",
                "range": "zero_max",
                "units": "speed"
            },
            "mean": {
                "name": "Cumulative speed mean mean",
                "range": "zero_max",
                "units": "speed"
            },
            "sd": {
                "name": "Cumulative speed mean sd",
                "range": "zero_max",
                "units": "speed"
            }
        }
    },
    "cum_forward_progression_linearity": {
        "name": "Cumulative forward progression linearity",
        "range": "zero_max",
        "units": "none",
        "agg": {
            "min": {
                "name": "Cumulative forward progression linearity min",
                "range": "zero_max",
                "units": "none"
            },
            "max": {
                "name": "Cumulative forward progression linearity max",
                "range": "zero_max",
                "units": "none"
            },
            "median": {
                "name": "Cumulative forward progression linearity median",
                "range": "zero_max",
                "units": "none"
            },
            "mean": {
                "name": "Cumulative forward progression linearity mean",
                "range": "zero_max",
                "units": "none"
            },
            "sd": {
                "name": "Cumulative forward progression linearity sd",
                "range": "zero_max",
                "units": "none"
            }
        }
    },
    "direction": {
        "name": "Direction",
        "range": "zero_2pi",
        "units": "rad"
    },
    "mean_directional_change": {
        "name": "Mean directional change",
        "range": "zero_2pi",
        "units": "deg"
    },
    "cum_sum_directional_change": {
        "name": "Cumulative sum directional change",
        "range": "zero_360",
        "units": "deg",
        "agg": {
            "min": {
                "name": "Cumulative sum directional change min",
                "range": "zero_360",
                "units": "deg"
            },
            "max": {
                "name": "Cumulative sum directional change max",
                "range": "zero_360",
                "units": "deg"
            },
            "median": {
                "name": "Cumulative sum directional change median",
                "range": "zero_360",
                "units": "deg"
            },
            "mean": {
                "name": "Cumulative sum directional change mean",
                "range": "zero_360",
                "units": "deg"
            },
            "sd": {
                "name": "Cumulative sum directional change sd",
                "range": "zero_360",
                "units": "deg"
            }
        }
    },
    "cum_mean_directional_change": {
        "name": "Cumulative mean directional change",
        "range": "zero_360",
        "units": "deg",
        "agg": {
            "min": {
                "name": "Cumulative mean directional change min",
                "range": "zero_360",
                "units": "deg"
            },
            "max": {
                "name": "Cumulative mean directional change max",
                "range": "zero_360",
                "units": "deg"
            },
            "median": {
                "name": "Cumulative mean directional change median",
                "range": "zero_360",
                "units": "deg"
            },
            "mean": {
                "name": "Cumulative mean directional change mean",
                "range": "zero_360",
                "units": "deg"
            },
            "sd": {
                "name": "Cumulative mean directional change sd",
                "range": "zero_360",
                "units": "deg"
            }
        }
    },
    "cum_mean_directional_change_rate": {  # TODO: Missing in timepoints stats
        "name": "Cumulative mean directional change rate",
        "range": "zero_max",
        "units": "degrate"
    },
    "instantaneous_direction": {
        "name": "Instantaneous Direction",
        "range": "zero_2pi",
        "units": "rad",
        "agg": {
            "mean": {
                "name": "Instantaneous direction mean",
                "range": "zero_2pi",
                "units": "rad"
            },
            "var": {
                "name": "Instantaneous direction var",
                "range": "zero_2pi",
                "units": "rad"
            }
        }
    },
    "cum_direction_mean": {
        "name": "Cumulative mean direction",
        "range": "zero_2pi",
        "units": "rad",
        "agg": {
            "mean": {
                "name": "Cumulative mean direction mean",
                "range": "zero_2pi",
                "units": "rad"
            },
            "var": {
                "name": "Cumulative mean direction var",
                "range": "zero_one",
                "units": "none"
            }
        }
    },
    "cum_direction_var": {
        "name": "Cumulative direction variance",
        "range": "zero_max",
        "units": "none"
    },
    "y_location": {
        "name": "Y location",
        "range": "zero_max",
        "units": "none"
    },
    "x_location": {
        "name": "X location",
        "range": "zero_max",
        "units": "none"
    },
    "track_length": {
        "name": "Track length",
        "range": "zero_max",
        "units": "none"
    },
    "track_displacement": {
        "name": "Track displacement",
        "range": "zero_max",
        "units": "spatialunits"
    },
    "directionality": {
        "name": "Directionality",
        "range": "zero_one",
        "units": "speed"
    },
    "instantaneous_speed": {
        "name": "Instantaneous speed",
        "range": "zero_max",
        "units": "speed"
    },
    "speed_min": {
        "name": "Minimum speed",
        "range": "zero_max",
        "units": "speed"
    },
    "speed_max": {
        "name": "Maximum speed",
        "range": "zero_max",
        "units": "none"
    },
    "speed_mean": {
        "name": "Mean speed",
        "range": "zero_max",
        "units": "none"
    },
    "speed_sd": {
        "name": "Speed Standard Deviation",
        "range": "zero_max",
        "units": "none"
    },
    "speed_median": {
        "name": "Median Speed",
        "range": "zero_max",
        "units": "none"
    },
    "mean_straight_line_speed": {
        "name": "Mean Straight Line Speed",
        "range": "zero_max",
        "units": "none"
    },
    "greatest_distance": {
        "name": "Greatest Distance",
        "range": "zero_max",
        "units": "none"
    },
    "straightness": {
        "name": "Straightness",
        "range": "zero_one",
        "units": "none"
    },
    "direction_mean": {
        "name": "Direction Mean",
        "range": "zero_2pi",
        "units": "rad"
    },
    "mean_directional_change": {
        "name": "Mean Directional Change",
        "range": "zero_2pi",
        "units": "deg"
    },
    "mean_directional_change_rate": {
        "name": "Mean Directional Change Rate",
        "range": "zero_max",
        "units": "degrate"
    },
    "time_lag": {
        "name": "Time Lag",
        "range": "zero_max",
        "units": "s"
    },
    "MSD": {
        "name": "MSD",
        "range": "zero_max",
        "units": "µm²"
    },
    "msd": {
        "name": "msd",
        "range": "zero_max",
        "units": "µm²"
    },
    "directional_change_mean": {
        "name": "Directional Change Mean",
        "range": "zero_2pi",
        "units": "deg"
    },
}


none = lambda _: 0

_min_max: tuple[callable, callable] = lambda a, min_ext=none, max_ext=none: (
    np.min(a) - min_ext(a), 
    np.max(a) + max_ext(a)
)
zero_max: tuple[callable, callable] = lambda a, min_ext=none, max_ext=none: (
    0 - min_ext(a), 
    np.max(a) + max_ext(a)
)
zero_2pi: tuple[callable, callable] = lambda a, min_ext=none, max_ext=none: (
    0 - min_ext(a), 
    (2.0 * np.pi) + max_ext(a)
)
zero_360: tuple[callable, callable] = lambda a, min_ext=none, max_ext=none: (
    0 - min_ext(a), 
    360 + max_ext(a)
)
zero_one: tuple[callable, callable] = lambda a, min_ext=none, max_ext=none: (
    0 - min_ext(a), 
    1 + max_ext(a)
)


# FIXME: fix the nomenclature of metrics, its inconsistent, e.g. Cum direction mean mean / Cum mean direction mean is nonsensical
class MetricMap:

    unknown = "?"
    none = ""
    rad = "rad"
    deg = "°"

    def __init__(self, data: pl.DataFrame):
        try:
            self.spatialunits = data.spatialunits
            self.timeunits    = data.timeunits
        except AttributeError:
            log("Failed to retrieve spatial and time units metadata from the input DataFrame.", 
                class_ = "DataWarning")
            self.spatialunits = self.unknown
            self.timeunits    = self.unknown

        self.speed   = f"{self.spatialunits} ⋅ {self.timeunits}⁻¹"
        self.degrate = f"{self.deg} ⋅ {self.timeunits}⁻¹"


    @staticmethod
    def get_readable_name(metric: str) -> str:
        """ Get the human-readable name for a metric. """

        if metric not in METRIC_MAP:
            log(f"Failed to recognize <metric>: '{metric}'.", 
                class_="ValueWarning")
            return metric
        return METRIC_MAP[metric]["name"]

    def get_units(self, metric: str) -> str:
        if metric not in METRIC_MAP:
            log(f"Failed to recognize <metric>: '{metric}'.", 
                class_="ValueWarning")
            return "?"
        return getattr(self, METRIC_MAP[metric]["units"], " ?")

    def get_label(self, metric: str) -> str:
        units = self.get_units(metric)
        if units:
            units = f" [{units}]"
        return self.get_readable_name(metric) + units


    @staticmethod
    def get_range(
        a: Optional[np.ndarray] = None,
        metric: Optional[str] = None, 
        *,
        extend: Optional[callable | tuple[callable, callable]] = None,
        true_range: bool = True
    ) -> tuple[float, float]:
        
        extend = extend or none

        if isinstance(extend, tuple):
            extend_min, extend_max = extend
        else:
            extend_min = extend_max = extend

        if not callable(extend_max):
            log(f"Invalid <extend_max> parameter. Expected callable, got: '{extend_max}'", class_="ValueError")
        if not callable(extend_min):
            log(f"Invalid <extend_min> parameter. Expected callable, got: '{extend_min}'", class_="ValueError")

        if not true_range:
            return _min_max(a, extend_min, extend_max)

        if metric not in METRIC_MAP:
            log(f"Failed to recognize <metric>: '{metric}'.", class_="ValueWarning")
            return _min_max(a, extend_min, extend_max)
        
        range_calculator = METRIC_MAP.get(metric, {}).get("range")
        if (
            a is not None and
            range_calculator(a)[1] == 1 and
            np.max(a) > 1
        ):
            if np.min(a) >= 0:
                return zero_max(a, extend_min, extend_max)
            return _min_max(a, extend_min, extend_max)
        return range_calculator(a, extend_min, extend_max)
