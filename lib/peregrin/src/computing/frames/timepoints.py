from __future__ import annotations

import polars as pl
from typing import Optional

from ...messages import (
    INSUFFICIENT_TIMEPOINTS,
    EMPTY_DATA_COMP, 
    log
)
from ...data_handling import PeregrinDF
from ...utils import ensure_polars, is_empty
from .spots import enrich_spots
from ..frame_utils import assign_track_uid, get_grouping_lvl, resolve_timeinterval
from ..metrics import MetricRegistry
from .column_schemas import cast_categoricals, data_columns
from ..settings import StatSettings
from ..stats import BootstrapConfig


def compute_timepoints(
    data: pl.DataFrame,
    registry: MetricRegistry,
    settings: StatSettings,
    bootstrap_config: BootstrapConfig,
    timeinterval: Optional[float],
    *,
    subset: Optional[list[str] | str] = None,
    grouping_lvl: str | int | list = "highest",
    **_
) -> pl.DataFrame:

    column_schema = data_columns("timepoints", ignore_error=True)

    if is_empty(data):
        log(EMPTY_DATA_COMP, class_="EmptyDataError")
        return PeregrinDF(pl.DataFrame(schema=column_schema))

    if data["time_point"].n_unique() < 2:
        log(INSUFFICIENT_TIMEPOINTS, class_="InsufficientDataError")
        return PeregrinDF(pl.DataFrame(schema=column_schema))

    try:
        timeunits = data.timeunits
        spatialunits = data.spatialunits
        timeinterval = timeinterval if timeinterval is not None else data.timeinterval
    except AttributeError:
        log("Failed to retrieve timeunits and spatialunits from data.", class_="AttributeError")
        timeunits = None
        spatialunits = None

    data = ensure_polars(data).clone()
    data = assign_track_uid(data)
    data = enrich_spots(data, timeinterval = resolve_timeinterval(data, timeinterval))

    grouping_lvl = grouping_lvl if isinstance(grouping_lvl, list) else [grouping_lvl]
    grouping_sets = [
        get_grouping_lvl(
            data.columns,
            level,
            exclude="track_uid",
            include=["time_point", "frame"],
        )
        for level in grouping_lvl
    ]

    requested = registry.resolve(subset)
    level_frames = []
    for grouping_lvl in grouping_sets:
        grouping_name = grouping_lvl[0]
        context = {
            "data": data,
            "group_by": grouping_lvl,
            "stat_settings": settings,
            "bootstrap_config": bootstrap_config,
        }
        level_frame = registry.compute(requested, context).with_columns(
            # Add the grouping level as a column to the computed level frame
            pl.lit(grouping_name).alias("grouping_lvl")
        )
        level_frames.append(level_frame)

    if not level_frames:
        log("No level frames were generated.", class_="EmptyDataError")
        return PeregrinDF(pl.DataFrame(schema=column_schema))

    out = pl.concat(level_frames, how="diagonal_relaxed")
    out = out.with_columns(
        [pl.when(pl.col(column).is_infinite())
           .then(None)
           .otherwise(pl.col(column))
         .alias(column)
        for column, dtype in out.schema.items()
        if dtype in (pl.Float32, pl.Float64)]
    )
    out = cast_categoricals(out, "timepoints")

    return PeregrinDF(
        out,
        timeunits=timeunits,
        spatialunits=spatialunits,
        timeinterval=timeinterval
    )
