from __future__ import annotations

import polars as pl
import numpy as np

from ..messages import log
from .frames.schemas import CATEGORY_COLUMNS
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



def get_grouping_lvl(
    columns: list[str],
    grouping_lvl: str | int | list = "highest",
    *,
    include: str | list[str] | None = None,
    exclude: str | list[str] | None = None,
) -> list[str]:
    """Select present category columns at a requested hierarchy level."""
    include = [include] if isinstance(include, str) else (include or [])
    exclude = [exclude] if isinstance(exclude, str) else (exclude or [])

    categories = CATEGORY_COLUMNS

    if grouping_lvl in ('none', 'track', 'track_uid'):
        pass
    elif grouping_lvl == "highest":
        categories = categories[-1:]
    elif grouping_lvl == "lowest":
        categories = categories[1:]
    elif isinstance(grouping_lvl, str):
        if grouping_lvl not in categories:
            log(
                f"Grouping level {grouping_lvl!r} is not present in "
                f"the available category columns: {categories}",
                class_="ValueError",
            )
        categories = categories[categories.index(grouping_lvl):]
    elif isinstance(grouping_lvl, int):
        if grouping_lvl < 0 or grouping_lvl >= len(categories):
            log(
                f"Grouping level index {grouping_lvl} is out of bounds "
                f"for available category columns: {categories}",
                class_="IndexError",
            )
        categories = categories[grouping_lvl:]
    elif not isinstance(grouping_lvl, list):
        log(
            f"Invalid <grouping_lvl> value: {grouping_lvl!r}. Expected "
            "a hierarchy name, integer index, list, 'highest' or 'lowest'.",
            class_="ValueError",
        )

    categories = [
        column
        for column in categories
        if column in columns and column not in exclude
    ]
    categories.extend(
        column for column in include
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