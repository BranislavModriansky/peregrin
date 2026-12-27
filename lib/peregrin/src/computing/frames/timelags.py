from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
from typing import Optional

from ...data_handling import PeregrinDF
from ...messages import (
    INSUFFICIENT_TIMEPOINTS,
    EMPTY_DATA_COMP,
    log
)
from ...utils import ensure_polars, is_empty
from ..stats import wrap_pi
from ..frame_utils import assign_track_uid, get_grouping_lvl, resolve_timeinterval
from ..metrics import MetricRegistry
from .column_schemas import (
    cast_categoricals,
    data_columns,
    drop_all_null_columns,
)
from ..settings import StatSettings
from ..stats import BootstrapConfig, mean_ci_levels


def compute_lag_pairs(
    data: pl.DataFrame,
    category_columns: list[str],
) -> Optional[tuple[
    pl.DataFrame,
    pl.DataFrame,
    pl.DataFrame,
    np.ndarray,
    np.ndarray,
]]:
    selected_categories = [col for col in category_columns if col != 'track_uid']
    data = (
        data
        .select(selected_categories + ["track_uid", "frame", "x_coordinate", "y_coordinate"])
        .with_columns(pl.len().over("track_uid").alias("_size"))  # Number of track points
        .filter(pl.col("_size") >= 2)  # Keep tracks with >= 2 points
        .sort(["track_uid", "frame"])
    )

    if is_empty(data) or int(data["frame"].max()) < 1:
        return None

    track_uids = data["track_uid"].to_numpy()
    x_values = data["x_coordinate"].to_numpy().astype(np.float64, copy=False)
    y_values = data["y_coordinate"].to_numpy().astype(np.float64, copy=False)

    directions = np.full(track_uids.size, np.nan)
    common_previous = track_uids[1:] == track_uids[:-1]
    directions[1:][common_previous] = np.arctan2(
        np.diff(y_values)[common_previous],
        np.diff(x_values)[common_previous],
    )

    msd_indices: list[np.ndarray] = []
    squared_displacements: list[np.ndarray] = []
    msd_lags: list[np.ndarray] = []
    turn_indices: list[np.ndarray] = []
    turn_angles: list[np.ndarray] = []
    turn_lags: list[np.ndarray] = []

    maximum_lag = int(data["frame"].max())

    for lag in range(1, maximum_lag + 1):

        same_track = track_uids[lag:] == track_uids[:-lag]
        if not same_track.any():
            break

        indices = np.flatnonzero(same_track)
        paired = indices + lag
        dx = x_values[paired] - x_values[indices]
        dy = y_values[paired] - y_values[indices]

        msd_indices.append(indices)
        squared_displacements.append(dx * dx + dy * dy)
        msd_lags.append(np.full(indices.size, lag, dtype=np.int64))

        before = directions[indices]
        after = directions[paired]
        finite = np.isfinite(before) & np.isfinite(after)

        if finite.any():
            valid_indices = indices[finite]
            turn_indices.append(valid_indices)
            turn_angles.append(wrap_pi(after[finite] - before[finite]))
            turn_lags.append(np.full(valid_indices.size, lag, dtype=np.int64))

    if not msd_indices:
        return None

    msd_rows = np.concatenate(msd_indices)
    turn_rows = (
        np.concatenate(turn_indices)
        if turn_indices
        else np.empty(0, dtype=np.int64)
    )
    msd_data = pl.DataFrame({
        "track_uid": track_uids[msd_rows],
        "sq_disp": np.concatenate(squared_displacements),
        "frame_lag": np.concatenate(msd_lags),
    })
    turn_data = pl.DataFrame({
        "track_uid": track_uids[turn_rows],
        "dtheta": (
            np.concatenate(turn_angles)
            if turn_indices
            else np.empty(0, dtype=np.float64)
        ),
        "frame_lag": (
            np.concatenate(turn_lags)
            if turn_indices
            else np.empty(0, dtype=np.int64)
        ),
    })
    return data, msd_data, turn_data, msd_rows, turn_rows


def compute_timelags(
    data: pl.DataFrame,
    registry: MetricRegistry,
    settings: StatSettings,
    bootstrap_config: BootstrapConfig,
    timeinterval: Optional[float] = None,
    *,
    subset: Optional[list[str] | str] = None,
    grouping_lvl: Optional[str | int | list] = "highest",
    **_
) -> PeregrinDF:
    column_schema = data_columns("timelags", ignore_error=True)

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

    grouping_lvl = grouping_lvl if isinstance(grouping_lvl, list) else [grouping_lvl]
    grouping_sets = [
        get_grouping_lvl(data.columns, level)
        for level in grouping_lvl
    ]

    timeinterval = resolve_timeinterval(data, timeinterval)
    requested = registry.resolve(subset)

    all_categories = sorted({cols for columns in grouping_sets for cols in columns})
    temp, all_msd, all_turn, _, turn_rows = compute_lag_pairs(data, all_categories)

    level_keys: list[tuple[pl.DataFrame, np.ndarray, pl.DataFrame]] = []

    for grouping_columns in grouping_sets:
        if grouping_columns:
            category_keys = (
                temp
                .select(grouping_columns)
                .unique(maintain_order=True)
                .with_row_index("_gcode")
                .with_columns(pl.col("_gcode").cast(pl.Int64))
            )
            group_codes = (
                temp
                .select(grouping_columns)
                .join(category_keys, on=grouping_columns, how="left")["_gcode"]
                .to_numpy()
            )
        else:
            category_keys = pl.DataFrame({"_gcode": [0]}, schema={"_gcode": pl.Int64})
            group_codes = np.zeros(temp.height, dtype=np.int64)

        track_codes = (
            temp
            .select(pl.col("track_uid").cast(pl.String))
            .with_columns(pl.Series("_gcode", group_codes))
            .unique(subset=["track_uid"], maintain_order=True)
        )
        level_keys.append((category_keys, group_codes, track_codes))

    track_lags = (
        all_msd
        .group_by(["track_uid", "frame_lag"], maintain_order=True)
        .agg(pl.col("sq_disp").mean().alias("track_msd"),
             pl.len().cast(pl.Int64).alias("position_pairs_contributing"),)
    )
    track_lags_by_level = [
        track_lags.join(track_codes, on="track_uid", how="left")
        for _, _, track_codes in level_keys
    ]

    ci_tables = None
    level_settings = settings

    if settings.bootstrap_ci and "MSD" in requested:
        ci_tables = mean_ci_levels(
            track_lags["track_msd"].to_numpy(),
            track_lags["frame_lag"].to_numpy(),
            [level_data["_gcode"].to_numpy() for level_data in track_lags_by_level],
            settings,
            out="MSD",
            config=bootstrap_config,
        )
        level_settings = replace(settings, bootstrap_ci=False)

    level_frames = []
    for level, grouping_columns in enumerate(grouping_sets):

        grouping_name = grouping_columns[0]
        lag_group_columns = ["_gcode", "frame_lag"]

        category_keys, group_codes, _ = level_keys[level]
        
        context = {
            "data": track_lags_by_level[level],
            "group_by": lag_group_columns,
            "msd_column": "track_msd",
            "stat_settings": level_settings,
            "bootstrap_config": bootstrap_config,
            "turn_src": all_turn.with_columns(pl.Series("_gcode", group_codes[turn_rows])),
            "maintain_order": False,
        }
        lags = registry.compute(requested, context)

        if ci_tables is not None:
            ci_columns = [
                col for col in ci_tables[level].columns
                if col not in lag_group_columns
            ]
            lags = lags.join(
                ci_tables[level],
                on=lag_group_columns,
                how="left",
            )
            others = [col for col in lags.columns if col not in ci_columns]
            last_msd = max(
                index
                for index, col in enumerate(others)
                if col.startswith("MSD")
            )
            lags = lags.select(
                others[:last_msd + 1] +
                ci_columns +
                others[last_msd + 1:]
            )

        lags = (
            lags
            .join(category_keys, on="_gcode", how="left")
            .with_columns(
                (pl.col("frame_lag").cast(pl.Float64) * timeinterval)
                 .alias("time_lag")
            )
            .sort(["_gcode", "frame_lag"])
            .drop("_gcode")
        )
        front = grouping_columns + ["frame_lag", "time_lag"]

        lags = lags.select(front + [col for col in lags.columns if col not in front])
        level_frame = drop_all_null_columns(lags) if not is_empty(lags) else lags

        if is_empty(level_frame):
            continue

        level_frames.append(
            level_frame.with_columns(
                pl.lit(grouping_name).alias("grouping_lvl")))

    if not level_frames:
        return pl.DataFrame(schema=column_schema)
    
    out = pl.concat(level_frames, how="diagonal_relaxed")
    out = out.with_columns(
        [pl.when(pl.col(column).is_infinite())
           .then(None)
           .otherwise(pl.col(column))
         .alias(column)
         
         for column, dtype in out.schema.items()
         if dtype in (pl.Float32, pl.Float64)]
    )
    out = cast_categoricals(out, "timelags")
    return PeregrinDF(
        out,
        timeunits=timeunits,
        spatialunits=spatialunits,
        timeinterval=timeinterval
    )
