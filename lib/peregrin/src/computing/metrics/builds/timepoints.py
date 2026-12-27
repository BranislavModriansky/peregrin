from __future__ import annotations

import polars as pl

from ..registry import MetricRegistry
from ._shared import metric_stats


def build_timepoints_registry() -> MetricRegistry:
    registry = MetricRegistry()

    # TODO: potentially could use the column schemas from the column schemes script
    linear_metrics = (
        "track_length",
        "track_displacement",
        "greatest_distance",
        "straightness",
        "directionality",
        "instantaneous_speed",
        "speed",
        "mean_straight_line_speed",
        "forward_progression_linearity",
        "mean_directional_change",
        "mean_directional_change_rate",
    )
    circular_metrics = (
        "direction",
        "instantaneous_direction",
    )
    for metric in linear_metrics:
        registry.add(metric, metric_stats(metric))
    for metric in circular_metrics:
        registry.add(metric, metric_stats(metric, circ=True))
    
    registry.add_column(
        "tracks_contributing",
        lambda ctx: pl.col("track_uid").n_unique().cast(pl.Int64),
    )
    return registry
