from __future__ import annotations

import polars as pl

from ...messages import log
from ...utils import ensure_polars, is_empty
from .spots import enrich_spots
from ..grouping import assign_track_uid, get_grouping_level
from ..metadata import Metadata
from ..metrics import MetricRegistry
from ..schemas import cast_categoricals, data_columns
from ..settings import StatSettings
from ..stats import BootstrapConfig


_EMPTY_DATA_MESSAGE = "Input DataFrame is empty. No computations performed."


def compute_timepoints(
    data: pl.DataFrame,
    registry: MetricRegistry,
    settings: StatSettings,
    metadata: Metadata | dict | None,
    bootstrap_config: BootstrapConfig,
    *,
    subset: list[str] | str | None = None,
    grouping_level: str | int | list = "highest",
    **kwargs,
) -> pl.DataFrame:
    """Compute category statistics by time point."""
    empty_columns = data_columns("timepoints", ignore_error=True)
    if is_empty(data):
        log(_EMPTY_DATA_MESSAGE, class_="EmptyDataError")
        return pl.DataFrame(schema=empty_columns)
    data = ensure_polars(data)
    if data["time_point"].n_unique() < 2:
        log(
            "Not enough time points available for time point statistics "
            "computations. Returning an empty schema DataFrame.",
            class_="InsufficientDataError",
        )
        return pl.DataFrame(schema=empty_columns)

    data = assign_track_uid(data)
    data = enrich_spots(
        data,
        metadata=kwargs.get("metadata", metadata),
        uid=kwargs.get("uid", "track_uid"),
    )

    if isinstance(grouping_level, list):
        grouping_sets = [
            get_grouping_level(
                data.columns,
                level,
                exclude="track_uid",
                include=["time_point", "frame"],
            )
            for level in grouping_level
        ]
    else:
        grouping_sets = [
            get_grouping_level(
                data.columns,
                grouping_level,
                exclude="track_uid",
                include=["time_point", "frame"],
            )
        ]

    requested = registry.resolve(subset)
    level_frames = []
    for grouping_columns in grouping_sets:
        grouping_name = grouping_columns[0] if grouping_columns else "all"
        context = {
            "data": data,
            "group_by": grouping_columns,
            "stat_settings": settings,
            "bootstrap_config": bootstrap_config,
        }
        level_frame = registry.compute(requested, context).with_columns(
            pl.lit(grouping_name).alias("grouping_level")
        )
        level_frames.append(level_frame)

    if not level_frames:
        log("No level frames were generated.", class_="EmptyDataError")
        return pl.DataFrame(schema=empty_columns)

    output = pl.concat(level_frames, how="diagonal_relaxed")
    output = output.with_columns(
        [
            pl.when(pl.col(column).is_infinite())
            .then(None)
            .otherwise(pl.col(column))
            .alias(column)
            for column, dtype in output.schema.items()
            if dtype in (pl.Float32, pl.Float64)
        ]
    )
    return cast_categoricals(output, "timepoints")
