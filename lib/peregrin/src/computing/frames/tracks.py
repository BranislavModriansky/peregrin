from __future__ import annotations

import polars as pl
from typing import Optional

from ...messages import log, EMPTY_DATA_COMP
from ...utils import ensure_polars, is_empty
from .spots import enrich_spots
from ..frame_utils import assign_track_uid, resolve_timeinterval
from ..metrics import MetricRegistry, build_subset
from .schemas import cast_categoricals, data_columns, category_columns
from ..settings import StatSettings
from ..stats import BootstrapConfig



def compute_tracks(
    data: pl.DataFrame,
    registry: MetricRegistry,
    settings: StatSettings,
    bootstrap_config: BootstrapConfig,
    timeinterval: Optional[float],
    *,
    subset: Optional[str | list[str]],
    **_
) -> pl.DataFrame:
    
    if is_empty(data):
        log(EMPTY_DATA_COMP, class_="EmptyDataError")
        return pl.DataFrame(schema=data_columns("tracks", ignore_error=True))

    data = ensure_polars(data).clone()

    data = data.sort(["track_uid", "time_point"])

    data = enrich_spots(data, timeinterval = resolve_timeinterval(data, timeinterval))
    
    stash = data.select(category_columns(data, exclude="track_id")).unique(
        subset=["track_uid"],
        keep="first"
    )

    subset = build_subset(subset) if subset is not None else None

    requested = registry.resolve(subset)
    context = {
        "data": data,
        "group_by": ["track_uid"],
        "stat_settings": settings,
        "bootstrap_config": bootstrap_config,
        "timeinterval": timeinterval
    }
    aggregate = registry.compute(requested, context)

    original_ids = data.group_by("track_uid", maintain_order=True).agg(
        pl.col("track_id").first()
    )
    aggregate = original_ids.join(aggregate, on="track_uid", how="right")
    out = stash.join(aggregate, on="track_uid", how="right")

    out = out.select([
        col for col in out.columns
        if col in data_columns("tracks", data)]
    ).unique(maintain_order=True)

    return cast_categoricals(out, "tracks")
