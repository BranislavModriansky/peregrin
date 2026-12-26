from __future__ import annotations
from typing import Optional
import numpy as np
import polars as pl

from ...messages import log, EMPTY_DATA_COMP
from ...utils import ensure_polars, is_empty
from ..frame_utils import assign_track_uid, resolve_timeinterval
from .schemas import cast_categoricals, data_columns, category_columns

import polars as pl
from scipy.spatial.distance import cdist


def cum_greatest_distance(x, y, /, block: int = 1024) -> np.ndarray:
    """ Greatest pairwise distance among points 0..i, for each i. """
    size = len(x)
    farthest = np.full(size, np.nan)
    points = np.column_stack((x, y))

    for start in range(1, size, block):
        end = min(start + block, size)
        d = cdist(points[start:end], points[:end - 1], "sqeuclidean")
        d[~np.tri(end - start, end - 1, start - 1, dtype=bool)] = np.nan
        farthest[start:end] = np.fmax.reduce(d, axis=1)  # ignores NaN

    return np.sqrt(np.fmax.accumulate(farthest))


def enrich_spots(
    data: pl.DataFrame,
    *, 
    timeinterval: Optional[float] = None
) -> pl.DataFrame:
    
    if all(col in data.columns for col in {"cum_track_length"}): # FIXME: make a checker for enriched spots that checks all the metrics that are in the enriched frame 
        return data

    if timeinterval is None:
        timeinterval = resolve_timeinterval(data, timeinterval)

    data = data.sort(["track_uid", "time_point"])

    elapsed = pl.col("time_point") - pl.col("time_point").first().over("track_uid")  # elapsed time per track
    spans = data.group_by("track_uid", maintain_order=True).len()["len"].to_numpy()  # number of points per track
    x_values = data["x_coordinate"].to_numpy()
    y_values = data["y_coordinate"].to_numpy()

    greatest_distances = np.empty(len(data))  # initializes an array for storing greatest distances
    start = 0  # starting track index
    for span in spans:
        greatest_distances[start:start + span] = cum_greatest_distance(
            x_values[start:start + span],
            y_values[start:start + span]
        )
        start += span

    data = data.with_columns(
        # Cumulative count of time points per track
        pl.col("time_point").cum_count().over("track_uid").cast(pl.Float64).alias("_cumcount"),
        # Cumulative sum of track length
        pl.col("distance").cum_sum().over("track_uid").alias("cum_track_length"),
        # Cumulative track displacement
        ((pl.col("x_coordinate") - pl.col("x_coordinate").first().over("track_uid")).pow(2)
         + (pl.col("y_coordinate") - pl.col("y_coordinate").first().over("track_uid")).pow(2))
         .sqrt().alias("cum_track_displacement"),
    ).with_columns(
        pl.when(pl.col("cum_track_displacement") == 0)
          .then(None)
          .otherwise(pl.col("cum_track_displacement"))
         .alias("cum_track_displacement")
    )
    data = data.with_columns(
        # Cumulative greatest distance
        pl.Series("cum_greatest_distance", greatest_distances, dtype=pl.Float64)
    )
    data = data.with_columns(
        # Cumulative straightness
        (pl.col("cum_greatest_distance")
         / pl.when(pl.col("cum_track_length") == 0)
             .then(None)
             .otherwise(pl.col("cum_track_length")))
         .alias("cum_straightness"),
        # Cumulative directionality
        (pl.col("cum_track_displacement")
         / pl.when(pl.col("cum_track_length") == 0)
             .then(None)
             .otherwise(pl.col("cum_track_length")))
         .alias("cum_directionality"),
        # Cumulative mean speed
        (pl.col("cum_track_length")
         / pl.when(elapsed == 0)
             .then(None)
             .otherwise(elapsed))
         .alias("cum_speed_mean"),
    ).with_columns(
        # Cumulative mean straight line speed
        (pl.col("cum_track_displacement") 
         / (pl.col("_cumcount") * timeinterval))
         .alias("cum_mean_straight_line_speed")
    ).with_columns(
        # Cumulative forward progression linearity
        (pl.col("cum_mean_straight_line_speed")
         / pl.col("cum_speed_mean"))
         .alias("cum_forward_progression_linearity")
    )
    data = data.with_columns(
        # Directional change in degrees
        ((pl.col("direction") - pl.col("direction").shift(1))
          .over("track_uid") + np.pi)
         .mod(2 * np.pi)
         .sub(np.pi)
         .abs()
         .degrees()
         .alias("directional_change")
    ).with_columns(
        # Cumulative sum of directional change
        pl.col("directional_change").cum_sum().over("track_uid").alias("cum_sum_directional_change"),
        # Valid count of directional changes
        pl.col("directional_change").is_not_null().cum_sum().over("track_uid").cast(pl.Float64).alias("_valid_count")
    ).with_columns(
        # Cumulative mean directional change
        (pl.col("cum_sum_directional_change")
         / pl.when(pl.col("_valid_count") == 0)
             .then(None)
             .otherwise(pl.col("_valid_count")))
         .alias("cum_mean_directional_change")
    ).with_columns(
        # Fill missing cumulative mean directional change with None if directional change is missing
        pl.when(pl.col("directional_change").is_null())
          .then(None)
          .otherwise(pl.col("cum_mean_directional_change"))
         .alias("cum_mean_directional_change")
    ).with_columns(
        # Cumulative mean directional change rate
        (pl.col("cum_mean_directional_change")
         / (pl.col("_cumcount") * timeinterval))
         .alias("cum_mean_directional_change_rate")
    )
    data = data.with_columns(
        # Cumulative sums of sine and cosine of direction, and number of angles
        pl.col("direction").sin().cum_sum().over("track_uid").alias("_cum_sin"),
        pl.col("direction").cos().cum_sum().over("track_uid").alias("_cum_cos"),
        # Number of angles = cumulative count - 1
        (pl.col("_cumcount") - 1).alias("_n_angles")
    ).with_columns(
        pl.arctan2(pl.col("_cum_sin"), pl.col("_cum_cos")).alias("cum_direction_mean"),
        # Cumulative mean direction circular variance TODO: fill in missing reference for the used formula (in bc. thesis)
        (1.0 - (pl.col("_cum_sin").pow(2) + pl.col("_cum_cos").pow(2)).sqrt()
         / pl.when(pl.col("_n_angles") == 0).then(None).otherwise(pl.col("_n_angles")))
         .alias("cum_direction_var"),
    ).with_columns(
        # Set cumulative direction variance to None if there are not enough angles
        pl.when(pl.col("_n_angles") <= 1)
          .then(None)
          .otherwise(pl.col("cum_direction_var"))
         .alias("cum_direction_var")
    ).with_columns(
        # Instantaneous speed
        (pl.col("distance") / timeinterval).alias("instantaneous_speed")
    )
    return data.drop(["_cumcount", "_valid_count", "_cum_sin", "_cum_cos", "_n_angles"])  # return data without temporary columns


def compute_spots(
    data: pl.DataFrame, 
    timeinterval: float,
    *, 
    enriched: bool = False, 
    **_
) -> pl.DataFrame:

    if is_empty(data):
        log(EMPTY_DATA_COMP, class_="EmptyDataError")
        return pl.DataFrame(schema=data_columns("spots", ignore_error=True))

    data = ensure_polars(data).clone()
    data = assign_track_uid(data)

    data = data.sort(category_columns(data) + ["time_point"])

    data = data.with_columns(  # Number frames starting from 0
        (pl.col("time_point").rank(method="dense").over("track_uid") - 1)
        .cast(pl.Int64).alias("frame")
    )

    max_frames_per_time = (
        data
        .group_by(["track_uid", "time_point"])
        .agg(pl.col("frame").n_unique().alias("_n"))
        .select(pl.col("_n").max())
        .item()
    )
    if max_frames_per_time > 1:
        log("Multiple frames assigned to the same track_uid × time_point combination;",
            "This could mean that there are time_point multiplicates within tracks.",
            f"Max frames per time point: {max_frames_per_time}.",
            class_="TimePointError")

    data = data.with_columns(
        # Temporary: differences along the x and y axes
        (pl.col("x_coordinate") - pl.col("x_coordinate").shift(1))
         .over("track_uid").alias("_dx"),
        (pl.col("y_coordinate") - pl.col("y_coordinate").shift(1))
         .over("track_uid").alias("_dy")
    ).with_columns(
        # Distance and direction computation
        (pl.col("_dx").pow(2) + pl.col("_dy").pow(2))
         .sqrt().alias("distance"),
        pl.arctan2(pl.col("_dy"), pl.col("_dx"))
         .alias("direction"),
    ).drop(["_dx", "_dy"])  # temporary drop

    keep = [column for column in data.columns if column in data_columns("spots", data)]
    data = data.select(keep)
    if enriched:
        data = enrich_spots(data, timeinterval=timeinterval)

    # DO NOT DELETE THIS COMMENT BLOCK
    # if (data["track_id"] % 1 == 0).all():
    #     data = data.with_columns(pl.col("track_id").cast(pl.Int64))

    return cast_categoricals(data, "spots")
