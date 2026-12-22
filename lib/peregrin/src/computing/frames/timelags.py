from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
from typing import Optional

from ...messages import log
from ...utils import ensure_polars, is_empty
from ..stats import wrap_pi
from ..frame_utils import assign_track_uid, get_grouping_lvl, resolve_timeinterval
from ..metrics import MetricRegistry
from ..schemas import (
    cast_categoricals,
    data_columns,
    drop_all_null_columns,
)
from ..settings import StatSettings
from ..stats import BootstrapConfig, mean_ci_levels


_EMPTY_DATA_MESSAGE = "Input DataFrame is empty. No computations performed."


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
    """Build displacement and turning-angle pair tables for all frame lags."""
    selected_categories = sorted(set([col for col in category_columns if col != 'track_uid']))
    data = (
        data.select(
            selected_categories
            + ["track_uid", "time_point", "x_coordinate", "y_coordinate"]
        )
        .with_columns(
            (
                pl.col("time_point").rank("dense").over("track_uid") - 1
            ).cast(pl.Int64).alias("_frame"),
            pl.len().over("track_uid").alias("_size"),
        )
        .filter(pl.col("_size") >= 2)
        .sort(["track_uid", "_frame"])
    )
    if is_empty(data) or int(data["_frame"].max()) < 1:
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

    maximum_lag = int(data["_frame"].max())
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
    msd_data = pl.DataFrame(
        {
            "track_uid": track_uids[msd_rows],
            "sq_disp": np.concatenate(squared_displacements),
            "frame_lag": np.concatenate(msd_lags),
        }
    )
    turn_data = pl.DataFrame(
        {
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
        }
    )
    return data, msd_data, turn_data, msd_rows, turn_rows


def compute_timelags(
    registry: MetricRegistry,
    settings: StatSettings,
    bootstrap_config: BootstrapConfig,
    timeinterval: Optional[float] = None,
    *,
    data: pl.DataFrame,
    subset: list[str] | str | None = None,
    grouping_lvl: str | int | list | None = "highest",
    **_
) -> pl.DataFrame:
    """Compute MSD and directional-change statistics by time lag."""
    empty_columns = data_columns("timelags", ignore_error=True)
    if is_empty(data):
        log(_EMPTY_DATA_MESSAGE, class_="EmptyDataError")
        return pl.DataFrame(schema=empty_columns)
    data = ensure_polars(data)

    if isinstance(grouping_lvl, list):
        grouping_sets = [
            get_grouping_lvl(data.columns, level)
            for level in grouping_lvl
        ]
    else:
        grouping_sets = [
            get_grouping_lvl(
                data.columns,
                grouping_lvl if grouping_lvl is not None else "highest",
            )
        ]

    data = assign_track_uid(data)
    if data["time_point"].n_unique() < 2:
        log(
            "Not enough time points available for time interval statistics "
            "computations. No computations performed.",
            class_="InsufficientDataError",
        )
        return pl.DataFrame(schema=empty_columns)

    timeinterval = resolve_timeinterval(data, timeinterval)
    requested = registry.resolve(subset)

    all_categories = sorted(
        {column for columns in grouping_sets for column in columns}
    )
    pair_data = compute_lag_pairs(data, all_categories)
    if pair_data is None:
        return pl.DataFrame(schema=empty_columns)
    temp, all_msd, all_turn, msd_rows, turn_rows = pair_data

    level_keys: list[tuple[pl.DataFrame, np.ndarray, pl.DataFrame]] = []
    for grouping_columns in grouping_sets:
        if grouping_columns:
            category_keys = (
                temp.select(grouping_columns)
                .unique(maintain_order=True)
                .with_row_index("_gcode")
                .with_columns(pl.col("_gcode").cast(pl.Int64))
            )
            group_codes = (
                temp.select(grouping_columns)
                .join(category_keys, on=grouping_columns, how="left")["_gcode"]
                .to_numpy()
            )
        else:
            category_keys = pl.DataFrame(
                {"_gcode": [0]},
                schema={"_gcode": pl.Int64},
            )
            group_codes = np.zeros(temp.height, dtype=np.int64)
        track_codes = (
            temp.select(pl.col("track_uid").cast(pl.String))
            .with_columns(pl.Series("_gcode", group_codes))
            .unique(subset=["track_uid"], maintain_order=True)
        )
        level_keys.append((category_keys, group_codes, track_codes))

    track_lags = (
        all_msd
        .group_by(["track_uid", "frame_lag"], maintain_order=True)
        .agg(
            pl.col("sq_disp").mean().alias("track_msd"),
            pl.len().cast(pl.Int64).alias("position_pairs_contributing"),
        )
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
            hide_ci_statistic=True,
            config=bootstrap_config,
        )
        level_settings = replace(settings, bootstrap_ci=False)

    def compute_level(
        level: int,
        grouping_columns: list[str],
    ) -> pl.DataFrame:
        category_keys, group_codes, _ = level_keys[level]
        lag_group_columns = ["_gcode", "frame_lag"]
        context = {
            "data": track_lags_by_level[level],
            "group_by": lag_group_columns,
            "msd_column": "track_msd",
            "stat_settings": level_settings,
            "bootstrap_config": bootstrap_config,
            "turn_src": all_turn.with_columns(
                pl.Series("_gcode", group_codes[turn_rows])
            ),
            "maintain_order": False,
        }
        lags = registry.compute(requested, context)

        if ci_tables is not None:
            ci_columns = [
                column
                for column in ci_tables[level].columns
                if column not in lag_group_columns
            ]
            lags = lags.join(
                ci_tables[level],
                on=lag_group_columns,
                how="left",
            )
            others = [column for column in lags.columns if column not in ci_columns]
            last_msd = max(
                index
                for index, column in enumerate(others)
                if column.startswith("MSD")
            )
            lags = lags.select(
                others[:last_msd + 1]
                + ci_columns
                + others[last_msd + 1:]
            )

        lags = (
            lags.join(category_keys, on="_gcode", how="left")
            .with_columns(
                (
                    pl.col("frame_lag").cast(pl.Float64) * timeinterval
                ).alias("time_lag")
            )
            .sort(["_gcode", "frame_lag"])
            .drop("_gcode")
        )
        front = grouping_columns + ["frame_lag", "time_lag"]
        lags = lags.select(
            front + [column for column in lags.columns if column not in front]
        )
        return drop_all_null_columns(lags) if not is_empty(lags) else lags

    level_frames = []
    for level, grouping_columns in enumerate(grouping_sets):
        grouping_name = grouping_columns[0] if grouping_columns else "all"
        level_frame = compute_level(level, grouping_columns)
        if is_empty(level_frame):
            continue
        level_frames.append(
            level_frame.with_columns(
                pl.lit(grouping_name).alias("grouping_lvl")
            )
        )

    if not level_frames:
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
    return cast_categoricals(output, "timelags")
