from __future__ import annotations

import polars as pl

from ...messages import log
from ...utils import ensure_polars, is_empty
from .spots import enrich_spots
from ..grouping import assign_track_uid
from ..metadata import Metadata, resolve_timeinterval
from ..metrics import MetricRegistry, build_subset
from ..schemas import cast_categoricals, data_columns
from ..settings import StatSettings
from ..stats import BootstrapConfig


_EMPTY_DATA_MESSAGE = "Input DataFrame is empty. No computations performed."


def compute_tracks(
    data: pl.DataFrame,
    registry: MetricRegistry,
    settings: StatSettings,
    metadata: Metadata | dict | None,
    bootstrap_config: BootstrapConfig,
    *,
    subset: str | list[str] | tuple[str, ...] | set[str] | None = None,
    **kwargs,
) -> pl.DataFrame:
    """Compute per-track metrics from spot-level data."""
    if is_empty(data):
        log(_EMPTY_DATA_MESSAGE, class_="EmptyDataError")
        return pl.DataFrame(schema=data_columns("tracks", ignore_error=True))

    data = ensure_polars(data).clone()
    category_columns = [
        column
        for column in data_columns("tracks", data, dtype="categorical")
        if column in data.columns
    ]
    data = assign_track_uid(data)
    data = data.sort(["track_uid", "time_point"])

    timeinterval = resolve_timeinterval(
        data,
        kwargs.get("metadata", metadata),
    )
    data = enrich_spots(
        data,
        timeinterval=timeinterval,
        metadata=kwargs.get("metadata", metadata),
        uid=kwargs.get("uid", "track_uid"),
    )

    stashed_columns = [
        column
        for column in category_columns
        if column not in ("track_id", "track_uid")
    ]
    stash = data.select(["track_uid"] + stashed_columns).unique(
        subset=["track_uid"],
        keep="first",
    )

    if subset is not None:
        subset = build_subset(
            subset,
            {
                "directionality": ["track_displacement", "track_length"],
                "straightness": ["greatest_distance", "track_length"],
            },
            {"speed": lambda item: "speed" if item.startswith("speed") else item},
        )
    requested = registry.resolve(subset)
    context = {
        "data": data,
        "group_by": ["track_uid"],
        "stat_settings": settings,
        "bootstrap_config": bootstrap_config,
        "timeinterval": timeinterval,
    }
    aggregate = registry.compute(requested, context)

    original_ids = data.group_by("track_uid", maintain_order=True).agg(
        pl.col("track_id").first()
    )
    aggregate = original_ids.join(aggregate, on="track_uid", how="right")
    output = stash.join(aggregate, on="track_uid", how="right")

    keep = [
        column
        for column in output.columns
        if column in data_columns("tracks", data)
    ]
    output = output.select(keep).unique(maintain_order=True)
    return cast_categoricals(output, "tracks")
