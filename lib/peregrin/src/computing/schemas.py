from __future__ import annotations

from types import MappingProxyType
from typing import Literal, Optional

import polars as pl

from ..messages import log


CATEGORY_COLUMNS = (
    "track_uid",
    "subsubgroup",
    "subgroup",
    "group",
    "subset",
    "set"
)

DATA_COLUMNS = MappingProxyType(
    {
        "spots": MappingProxyType(
            {
                "categorical": ("track_id",),
                "continuous": (
                    "time_point",
                    "frame",
                    "x_coordinate",
                    "y_coordinate",
                    "distance",
                    "direction"
                )
            }
        ),
        "tracks": MappingProxyType(
            {
                "categorical": ("track_id",),
                "continuous": (
                    "y_location",
                    "x_location",
                    "track_length",
                    "track_displacement",
                    "directionality",
                    "speed_min",
                    "speed_max",
                    "speed_mean",
                    "speed_sd",
                    "speed_median",
                    "mean_straight_line_speed",
                    "forward_progression_linearity",
                    "greatest_distance",
                    "straightness",
                    "track_start_frame",
                    "track_end_frame",
                    "track_points",
                    "direction_mean",
                    "direction_var",
                    "mean_directional_change",
                    "mean_directional_change_rate"
                )
            }
        ),
        "timepoints": MappingProxyType(
            {
                "categorical": ("grouping_level",),
                "continuous": (
                    "cum_track_length_",
                    "cum_track_displacement_",
                    "cum_greatest_distance_",
                    "cum_straightness_",
                    "cum_directionality_",
                    "instantaneous_speed_",
                    "cum_speed_",
                    "cum_mean_straight_line_speed_",
                    "cum_forward_progression_linearity_",
                    "cum_sum_directional_change_",
                    "cum_mean_directional_change_",
                    "cum_direction_mean_",
                    "instantaneous_direction_"
                )
            }
        ),
        "timelags": MappingProxyType(
            {
                "categorical": ("grouping_level",),
                "continuous": (
                    "time_lag",
                    "frame_lag",
                    "MSD",
                    "MSD_",
                    "tracks_contributing",
                    "position_pairs_contributing",
                    "directional_change_mean",
                    "directional_change_var"
                )
            }
        )
    }
)


def category_columns(
    data: Optional[pl.DataFrame] = None,
    *,
    inverse: bool = False,
    exclude: Optional[str | list[str]] = None,
    include: Optional[str | list[str]] = None,
) -> list[str]:
    """Return recognized category columns, optionally filtered or extended."""
    columns = list(CATEGORY_COLUMNS) if data is None else [
        column for column in CATEGORY_COLUMNS if column in data.columns
    ]

    exclude = [exclude] if isinstance(exclude, str) else (exclude or [])
    columns = [column for column in columns if column not in exclude]

    include = [include] if isinstance(include, str) else (include or [])
    columns.extend(
        column for column in include
        if column not in columns and (data is None or column in data.columns)
    )
    return columns[::-1] if inverse else columns


def data_columns(
    which: str,
    data: Optional[pl.DataFrame] = None,
    *,
    dtype: Optional[Literal["categorical", "continuous"]] = None,
    ignore_error: bool = False,
) -> list[str]:
    """Return the expected DataFrame-dependent columns."""
    name = which.lower()
    if name not in DATA_COLUMNS:
        log(f"Unknown <which> data frame type: {which!r}", class_="ValueError")

    if data is None and not ignore_error:
        log("<data> must be provided to determine categorical columns.", class_="ValueError")
        return []

    columns = DATA_COLUMNS[name]
    if dtype == "continuous":
        return list(columns["continuous"])

    categories = list(columns["categorical"])
    dynamic = category_columns(
        data,
        exclude="track_uid" if name in ("timepoints", "timelags") else None,
    )
    categories.extend(column for column in dynamic)
    if dtype == "categorical":
        return categories
    return categories + list(columns["continuous"])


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
