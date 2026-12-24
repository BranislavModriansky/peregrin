from __future__ import annotations

from types import MappingProxyType
from typing import Optional

from ..messages import log
from ..utils import map_aliases


TIMEUNITS_ALIASES = {
    "ns": (
        "nanoseconds",
        "nanosecond",
        "nanosec",
        "nsec"
    ),
    "μs": (  # U+03BC
        "microseconds",
        "microsecond",
        "microsec",
        "usec",
        "µsec",
        "us",
        "µs" # U+00B5
    ),
    "ms": (
        "milliseconds",
        "millisecond",
        "millisec",
        "msec"
    ),
    "s":  (
        "seconds",
        "second", 
        "sec"
    ),
    "min": (
        "minutes",
        "minute",
        "m"
    ),
    "h": (
        "hours",
        "hour",
        "hr",
        "H"
    ),
    "D": (
        "days",
        "day",
        "d"
    )
}

SPATIALUNITS_ALIASES = {
    "pm": (
        "picometers",
        "picometer"
    ),
    "Å":  (
        "Ångströms",
        "Angstroms",
        "angstroms",
        "Ångström",
        "Angstrom",
        "angstrom",
        "A"
    ),
    "nm": (
        "nanometers",
        "nanometer"
    ),
    "μm": (  # U+03BC
        "micrometers",
        "micrometer",
        "microns",
        "micron",
        "µm" # U+00B5
    ),
    "mm": (
        "millimeters",
        "millimeter"
    ),
    "cm": (
        "centimeters",
        "centimeter"
    ),
    "m": (
        "meters",
        "meter"
    )
}

UNIT_TO_SECONDS = MappingProxyType({
    "ns":  1e-9,
    "μs":  1e-6,
    "ms":  1e-3,
    "s":   1.0,
    "min": 60.0,
    "h":   3600.0,
    "d":   86400.0,
})

UNIT_TO_MICRONS = MappingProxyType({
    "pm": 1e-6,
    "Å":  1e-4,
    "nm": 1e-3,
    "μm": 1.0,
    "mm": 1e3,
    "cm": 1e4,
    "m":  1e6,
})


def get_units(metadata: dict, *columns: str) -> tuple[str, ...] | dict[str, str]:
    """Return units for known calculation columns."""
    timeunits = metadata.get('timeunits')
    spatialunits = metadata.get('spatialunits')

    speed = f"{spatialunits} ⋅ {timeunits}⁻¹"
    units = {
        "x_coordinate": spatialunits,
        "y_coordinate": spatialunits,
        "time_point": timeunits,
        "frame": "",
        "distance": spatialunits,
        "cum_track_length": spatialunits,
        "cum_track_displacement": spatialunits,
        "cum_greatest_distance": spatialunits,
        "cum_straightness": "",
        "cum_directionality": "",
        "cum_speed_mean": speed,
        "cum_mean_straight_line_speed": speed,
        "cum_forward_progression_linearity": "",
        "direction": "rad",
        "directional_change": "rad",
        "cum_sum_directional_change": "rad",
        "cum_mean_directional_change": "rad",
        "cum_mean_directional_change_rate": f"rad ⋅ {timeunits}⁻¹",
        "cum_direction_mean": "rad",
        "cum_direction_var": "",
        "y_location": spatialunits,
        "x_location": spatialunits,
        "track_length": spatialunits,
        "track_displacement": spatialunits,
        "directionality": "",
        "instantaneous_speed": speed,
        "speed_min": speed,
        "speed_max": speed,
        "speed_mean": speed,
        "speed_sd": speed,
        "speed_median": speed,
        "mean_straight_line_speed": speed,
        "greatest_distance": spatialunits,
        "straightness": "",
        "direction_mean": "rad",
        "mean_directional_change": "rad",
        "mean_directional_change_rate": f"rad ⋅ {timeunits}⁻¹",
        "time_lag": timeunits,
        "MSD": f"{spatialunits}²",
        "msd": f"{spatialunits}²",
        "directional_change_mean": "rad",
    }
    if columns:
        units = tuple(units[col] for col in columns if col in units)
        if len(units) == 1:
            return units[0]
        return units
    return units


def convert_units(value: float, from_unit: str, to_unit: str) -> float:
    """Convert between supported time or length units."""
    from_unit = map_aliases({from_unit: from_unit}, TIMEUNITS_ALIASES).get(from_unit, from_unit)
    to_unit   = map_aliases({to_unit: to_unit}, TIMEUNITS_ALIASES).get(to_unit, to_unit)

    units = UNIT_TO_SECONDS if from_unit in UNIT_TO_SECONDS else UNIT_TO_MICRONS

    if from_unit in units and to_unit in units:
        return value * units[from_unit] / units[to_unit]
    log(f"Unsupported unit conversion from {from_unit!r} to {to_unit!r}", class_='FailedError')


def get_unit_conversion_factor(from_unit: str, to_unit: str) -> float:
    return convert_units(1, from_unit, to_unit)