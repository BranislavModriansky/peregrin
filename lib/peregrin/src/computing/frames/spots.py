from __future__ import annotations

import numpy as np
import polars as pl

from ...messages import log
from ...utils import ensure_polars, is_empty
from ..grouping import assign_track_uid
from ..schemas import cast_categoricals, data_columns
from ..metadata import Metadata, resolve_timeinterval

_EMPTY_DATA_MESSAGE = "Input DataFrame is empty. No computations performed."


import polars as pl
from scipy.spatial.distance import cdist


def cum_greatest_distance(
    x: np.ndarray,
    y: np.ndarray,
    block: int = 1024,
) -> np.ndarray:
    """Compute each prefix's greatest pairwise distance."""
    size = len(x)
    result = np.full(size, np.nan)
    if size < 2:
        return result

    points = np.column_stack((x, y))
    farthest = np.full(size, -np.inf)
    for start in range(1, size, block):
        end = min(start + block, size)
        distances = cdist(points[start:end], points[:end - 1])
        earlier = np.arange(end - 1)[None, :] < np.arange(start, end)[:, None]
        distances = np.where(earlier & np.isfinite(distances), distances, -np.inf)
        farthest[start:end] = distances.max(axis=1)

    result = np.maximum.accumulate(farthest)
    result[~np.isfinite(result)] = np.nan
    return result


def enrich_spots(
    data: pl.DataFrame,
    *,
    timeinterval: float | None = None,
    metadata: Metadata | dict | None = None,
    uid: str = "track_uid",
) -> pl.DataFrame:
    """Add cumulative per-track measures to spot-level data."""
    if "cum_track_length" in data.columns:
        return data

    if timeinterval is None:
        timeinterval = resolve_timeinterval(data, metadata)

    data = data.sort([uid, "time_point"])
    elapsed = pl.col("time_point") - pl.col("time_point").first().over(uid)

    x_values = data["x_coordinate"].to_numpy()
    y_values = data["y_coordinate"].to_numpy()
    lengths = data.group_by(uid, maintain_order=True).len()["len"].to_numpy()
    greatest_distances = np.empty(len(data))
    start = 0
    for length in lengths:
        greatest_distances[start:start + length] = cum_greatest_distance(
            x_values[start:start + length],
            y_values[start:start + length],
        )
        start += length

    data = data.with_columns(
        pl.col("time_point").cum_count().over(uid).cast(pl.Float64).alias("_cumcount"),
        pl.col("distance").cum_sum().over(uid).alias("cum_track_length"),
        (
            (pl.col("x_coordinate") - pl.col("x_coordinate").first().over(uid)).pow(2)
            + (pl.col("y_coordinate") - pl.col("y_coordinate").first().over(uid)).pow(2)
        ).sqrt().alias("cum_track_displacement"),
    ).with_columns(
        pl.when(pl.col("cum_track_displacement") == 0)
        .then(None)
        .otherwise(pl.col("cum_track_displacement"))
        .alias("cum_track_displacement")
    )
    data = data.with_columns(
        pl.Series("cum_greatest_distance", greatest_distances, dtype=pl.Float64)
    )
    data = data.with_columns(
        (
            pl.col("cum_greatest_distance")
            / pl.when(pl.col("cum_track_length") == 0)
            .then(None)
            .otherwise(pl.col("cum_track_length"))
        ).alias("cum_straightness"),
        (
            pl.col("cum_track_displacement")
            / pl.when(pl.col("cum_track_length") == 0)
            .then(None)
            .otherwise(pl.col("cum_track_length"))
        ).alias("cum_directionality"),
        (
            pl.col("cum_track_length")
            / pl.when(elapsed == 0).then(None).otherwise(elapsed)
        ).alias("cum_speed_mean"),
    ).with_columns(
        (
            pl.col("cum_track_displacement")
            / (pl.col("_cumcount") * timeinterval)
        ).alias("cum_mean_straight_line_speed")
    ).with_columns(
        (
            pl.col("cum_mean_straight_line_speed") / pl.col("cum_speed_mean")
        ).alias("cum_forward_progression_linearity")
    )

    data = data.with_columns(
        (
            (
                pl.col("direction") - pl.col("direction").shift(1)
            ).over(uid) + np.pi
        ).mod(2 * np.pi).sub(np.pi).abs().degrees().alias("directional_change")
    ).with_columns(
        pl.col("directional_change").cum_sum().over(uid).alias("cum_sum_directional_change"),
        pl.col("directional_change").is_not_null().cum_sum().over(uid)
        .cast(pl.Float64).alias("_valid_count"),
    ).with_columns(
        (
            pl.col("cum_sum_directional_change")
            / pl.when(pl.col("_valid_count") == 0)
            .then(None)
            .otherwise(pl.col("_valid_count"))
        ).alias("cum_mean_directional_change")
    ).with_columns(
        pl.when(pl.col("directional_change").is_null())
        .then(None)
        .otherwise(pl.col("cum_mean_directional_change"))
        .alias("cum_mean_directional_change")
    ).with_columns(
        (
            pl.col("cum_mean_directional_change")
            / (pl.col("_cumcount") * timeinterval)
        ).alias("cum_mean_directional_change_rate")
    )

    data = data.with_columns(
        pl.col("direction").sin().cum_sum().over(uid).alias("_cum_sin"),
        pl.col("direction").cos().cum_sum().over(uid).alias("_cum_cos"),
        (pl.col("_cumcount") - 1).alias("_n_angles"),
    ).with_columns(
        pl.arctan2(pl.col("_cum_sin"), pl.col("_cum_cos")).alias("cum_direction_mean"),
        (
            1.0
            - (pl.col("_cum_sin").pow(2) + pl.col("_cum_cos").pow(2)).sqrt()
            / pl.when(pl.col("_n_angles") == 0).then(None).otherwise(pl.col("_n_angles"))
        ).alias("cum_direction_var"),
    ).with_columns(
        pl.when(pl.col("_n_angles") <= 1)
        .then(None)
        .otherwise(pl.col("cum_direction_var"))
        .alias("cum_direction_var")
    ).with_columns(
        (pl.col("distance") / timeinterval).alias("instantaneous_speed")
    )

    return data.drop(["_cumcount", "_valid_count", "_cum_sin", "_cum_cos", "_n_angles"])



def compute_spots(data: pl.DataFrame, **kwargs) -> pl.DataFrame:
    """Compute per-trajectory-point metrics (distance, direction and frame)."""
    if is_empty(data):
        log(_EMPTY_DATA_MESSAGE, class_="EmptyDataError")
        return pl.DataFrame(schema=data_columns("spots", ignore_error=True))

    data = ensure_polars(data)
    uid = "track_uid"
    data = assign_track_uid(data, uid)
    categories = [column for column in data_columns("spots", data) if column in data.columns]
    data = data.sort(categories + ["time_point"])

    data = data.with_columns(
        (
            pl.col("time_point").rank(method="dense").over(uid) - 1
        ).cast(pl.Int64).alias("frame")
    )
    max_frames_per_time = (
        data.group_by([uid, "time_point"])
        .agg(pl.col("frame").n_unique().alias("_n"))
        .select(pl.col("_n").max())
        .item()
    )
    if max_frames_per_time and max_frames_per_time > 1:
        log(
            "Multiple frames assigned to the same track_uid × time_point "
            f"combination. Duplicate time_point values within a track. "
            f"Max frames per time point: {max_frames_per_time}.",
            class_="TimePointError",
        )

    data = data.with_columns(
        (
            pl.col("x_coordinate") - pl.col("x_coordinate").shift(1)
        ).over(uid).alias("_dx"),
        (
            pl.col("y_coordinate") - pl.col("y_coordinate").shift(1)
        ).over(uid).alias("_dy"),
    ).with_columns(
        (pl.col("_dx").pow(2) + pl.col("_dy").pow(2)).sqrt().alias("distance"),
        pl.arctan2(pl.col("_dy"), pl.col("_dx")).alias("direction"),
    ).drop(["_dx", "_dy"])

    keep = [column for column in data.columns if column in data_columns("spots", data)]
    data = data.select(keep)
    if kwargs.get("enriched", False):
        data = enrich_spots(
            data,
            timeinterval=kwargs.get("timeinterval"),
            metadata=kwargs.get("metadata"),
            uid=kwargs.get("uid", uid),
        )

    if (data["track_id"] % 1 == 0).all():
        data = data.with_columns(pl.col("track_id").cast(pl.Int64))
    return cast_categoricals(data, "spots")
