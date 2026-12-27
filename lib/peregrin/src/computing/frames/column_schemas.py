from __future__ import annotations

from types import MappingProxyType

from typing import Literal, Optional

import polars as pl

from ...messages import log

CATEGORY_COLUMNS = (
    "track_uid",
    "subsubgroup",
    "subgroup",
    "group",
    "subset",
    "set"
)

_DATA_COLUMNS = MappingProxyType(
    {
        "spots": MappingProxyType(
            {
                "categorical": ["track_id"],
                "continuous": MappingProxyType(
                    {
                        "linear": [
                            "time_point",
                            "frame",
                            "x_coordinate",
                            "y_coordinate",
                            "distance",
                            'track_length',
                            'track_displacement',
                            'greatest_distance',
                            'straightness',
                            'directionality',
                            'speed',
                            'mean_straight_line_speed',
                            'forward_progression_linearity',
                            'mean_directional_change',
                            'mean_directional_change_rate',
                            'direction_var',
                            'instantaneous_speed'
                        ],
                        "circular": [
                            "instantaneous_direction",
                            "direction"
                        ]
                    }
                )
            }
        ),
        "tracks": MappingProxyType(
            {
                "categorical": ["track_id"],
                "continuous": MappingProxyType(
                    {
                        "linear": [
                            "y_location",
                            "x_location",
                            "track_length",
                            "track_displacement",
                            "directionality",
                            "speed_",
                            "mean_straight_line_speed",
                            "forward_progression_linearity",
                            "greatest_distance",
                            "straightness",
                            "track_start_frame",
                            "track_end_frame",
                            "track_points",
                            "mean_directional_change_rate"
                        ],
                        "circular": [
                            "direction_",
                            "mean_directional_change"
                        ]
                    }
                )
            }
        ),
        "timepoints": MappingProxyType(
            {
                "categorical": ["track_id", "grouping_lvl"],
                "continuous": MappingProxyType(
                    {
                        "linear": [
                            "track_length_",
                            "track_displacement_",
                            "straightness_",
                            "directionality_",
                            "instantaneous_speed_",
                            "speed_",
                            "mean_straight_line_speed_",
                            "forward_progression_linearity_",
                            # FIXME: remove "cum_sum_directional_change_" from computed metrics
                        ],
                        "circular": [
                            "mean_directional_change_",
                            "direction_",
                            "instantaneous_direction_"
                        ]
                    }
                )
            }
        ),
        "timelags": MappingProxyType(
            {
                "categorical": ["track_id", "grouping_lvl"],
                "continuous": MappingProxyType(
                    {
                        "linear": [
                            "time_lag",
                            "frame_lag",
                            "MSD_",
                            "tracks_contributing",
                            "position_pairs_contributing",
                        ],
                        "circular": [
                            "directional_change_",
                        ]
                    }
                )
            }
        )
    }
)


def _get_linear_stats(columns: list[str]) -> list[str]:
    """ Returns the expanded linear statistics columns for the given base columns. """
    result = []
    for col in columns:
        if col.endswith("_"):
            result.extend([f"{col}{suffix}" for suffix in ("min", "max", "mean", "median", "sd")])
        else:
            result.append(col)
    return result

def _get_circular_stats(columns: list[str]) -> list[str]:
    """ Returns the expanded circular statistics columns for the given base columns. """
    result = []
    for col in columns:
        if col.endswith("_"):
            result.extend([f"{col}{suffix}" for suffix in ("mean", "var")])
        else:
            result.append(col)
    return result

def _get_continuous(which: str, scale: Optional[Literal["linear", "circular"]] = None) -> list[str]:
    columns = _DATA_COLUMNS[which]["continuous"]
    if scale == "linear":
        return _get_linear_stats(columns["linear"])
    if scale == "circular":
        return _get_circular_stats(columns["circular"])
    return _get_linear_stats(columns["linear"]) + _get_circular_stats(columns["circular"])

def _get_categorical(which: str) -> list[str]:
    return list(_DATA_COLUMNS[which]["categorical"])


# def column_scheme(which: str) -> list[str]:
#     """ Returns the column scheme for the specified data frame type. """
#     name = which.lower()
#     columns = list(CATEGORY_COLUMNS)

#     if name not in _DATA_COLUMNS:
#         log(f"Unknown <which> data frame type: {which!r}", class_="ValueError")
#         return columns

#     columns.extend(_get_categorical(name))
#     columns.extend(_get_continuous(name))
    
#     return columns


def category_columns(
    data: Optional[pl.DataFrame] = None,
    *,
    inverse: bool = False,
    exclude: Optional[str | list[str]] = None,
    include: Optional[str | list[str]] = None,
) -> list[str]:
    """ Returns recognized category columns present in the DataFrame, optionally filtered or extended."""
    columns = CATEGORY_COLUMNS if data is None else [col for col in CATEGORY_COLUMNS if col in data.columns]

    exclude = [exclude] if isinstance(exclude, str) else (exclude or [])
    columns = [col for col in columns if col not in exclude]

    include = [include] if isinstance(include, str) else (include or [])
    columns.extend(
        col for col in include
        if col not in columns 
        and col in data.columns
    )

    return columns[::-1] if inverse else columns


def data_columns(
    which: str,
    data: Optional[pl.DataFrame] = None,
    *,
    dtype: Optional[Literal["categorical", "continuous"]] = None,
    scale: Optional[Literal["linear", "circular"]] = None,
    **kw
) -> list[str]:
    """ Returns columns of the given DataFrame. """
    name = which.lower()

    if name not in _DATA_COLUMNS:
        log(f"Unknown <which> data frame type: {which!r}", class_="ValueError")
        return []

    if dtype == "continuous":
        return _get_continuous(name, scale)

    categorical = _get_categorical(name)
    categorical.extend(
        category_columns(data, exclude=kw.get("exclude"), include=kw.get("include"))
    )

    if dtype == "categorical":
        return categorical
    
    categorical.extend(_get_continuous(name, scale))
    return categorical


def cast_categoricals(data: pl.DataFrame, which: str) -> pl.DataFrame:
    """Cast categorical type to categorical columns."""
    expressions = [
        pl.col(column).cast(pl.String).cast(pl.Categorical)
        for column in data_columns(which, data, dtype="categorical")
        if column in data.columns and data.schema[column] != pl.Categorical
    ]
    return data.with_columns(expressions) if expressions else data


def drop_all_null_columns(data: pl.DataFrame) -> pl.DataFrame:
    """Drop result columns that contain no non-null values."""
    keep = [
        column for column in data.columns
        if data[column].null_count() < data.height
    ]
    return data.select(keep)

__all__ = [name for name in globals() if not name.startswith("_")]