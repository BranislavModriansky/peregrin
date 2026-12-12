from __future__ import annotations

import polars as pl
import numpy as np

from ..messages import log
from .schemas import CATEGORY_COLUMNS
from typing import Optional


def assign_track_uid(data: pl.DataFrame, uid: str = "track_uid") -> pl.DataFrame:
    """Assign a dense unique identifier for each track/category combination."""
    if uid in data.columns:
        return data

    grouping = [column for column in CATEGORY_COLUMNS if column in data.columns]
    if "track_id" in data.columns:
        grouping.append("track_id")
    if not grouping:
        log(
            "No grouping columns (such as 'set', 'subset', 'group', etc.) found. "
            "'track_uid' may be assigned incorrectly.",
            fmt="error",
        )
    keys = (
        data.select(grouping)
        .unique(maintain_order=True)
        .with_row_index(uid, 1)
        .with_columns(pl.col(uid).cast(pl.Int64))
    )
    return data.join(keys, on=grouping, how="left")



def get_grouping_level(
    columns: list[str],
    grouping_level: str | int | list = "highest",
    *,
    include: str | list[str] | None = None,
    exclude: str | list[str] | None = None,
) -> list[str]:
    """Select present category columns at a requested hierarchy level."""
    includes = [include] if isinstance(include, str) else (include or [])
    excludes = [exclude] if isinstance(exclude, str) else (exclude or [])
    categories = [
        column
        for column in CATEGORY_COLUMNS
        if column in columns and column not in excludes
    ]

    if isinstance(grouping_level, int):
        if grouping_level < 0 or grouping_level >= len(categories):
            log(
                f"Grouping level index {grouping_level} is out of bounds "
                f"for available category columns: {categories}",
                class_="IndexError",
            )
        categories = categories[grouping_level:]
    elif grouping_level == "highest":
        categories = categories[-1:] if categories else []
    elif grouping_level == "lowest":
        categories = categories[1:]
    elif isinstance(grouping_level, str):
        if grouping_level not in categories:
            log(
                f"Grouping level {grouping_level!r} is not present in "
                f"the available category columns: {categories}",
                class_="ValueError",
            )
        categories = categories[categories.index(grouping_level):]
    elif not isinstance(grouping_level, list):
        log(
            f"Invalid <grouping_level> value: {grouping_level!r}. Expected "
            "a hierarchy name, integer index, list, 'highest' or 'lowest'.",
            class_="ValueError",
        )

    categories.extend(
        column for column in includes
        if column in columns and column not in categories
    )
    return categories



def resolve_timeinterval(
    data: pl.DataFrame,
    timeinterval: Optional[float] = None,
) -> float:
    """Resolve the time step from explicit metadata or observed time points."""
    if timeinterval is not None:
        return float(timeinterval)

    intervals = np.diff(np.sort(data["time_point"].unique().to_numpy()))
    if intervals.size == 0:
        return 1.0
    if np.all(intervals == intervals[0]):
        return float(intervals[0])
    return float(np.median(intervals))