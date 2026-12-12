from __future__ import annotations

import polars as pl

from ..registry import MetricRegistry
from ._shared import metric_stats


def build_timepoints_registry() -> MetricRegistry:
    """Build metrics aggregated by category and time point."""
    registry = MetricRegistry()
    linear_metrics = (
        "cum_track_length",
        "cum_track_displacement",
        "cum_greatest_distance",
        "cum_straightness",
        "cum_directionality",
        "instantaneous_speed",
        "cum_speed_mean",
        "cum_mean_straight_line_speed",
        "cum_forward_progression_linearity",
        "cum_sum_directional_change",
        "cum_mean_directional_change",
    )
    for metric in linear_metrics:
        registry.add(metric, metric_stats(metric))

    registry.add(
        "cum_direction_mean",
        metric_stats("cum_direction_mean", "cum_direction_mean", circ=True),
    )
    registry.add(
        "instantaneous_direction",
        metric_stats("direction", "instantaneous_direction", circ=True),
    )
    registry.add_column(
        "tracks_contributing",
        lambda context: pl.col("track_uid").n_unique().cast(pl.Int64),
    )
    return registry
