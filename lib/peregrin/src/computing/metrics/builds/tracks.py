from __future__ import annotations

from typing import Any, Optional, Callable

import polars as pl

from ..registry import MetricRegistry


def build_subset(
    subset: str | list[str] | tuple[str, ...] | set[str],
    dependencies: Optional[dict[str, list[str]]] = None,
    substitutes: Optional[dict[str, list[str] | Callable[[str], str]]] = None,
) -> set[str]:
    """Expand requested metrics with dependencies and substitute aliases."""
    requested = {subset} if isinstance(subset, str) else set(subset)

    for metric, required in (dependencies or {}).items():
        if metric in requested:
            requested.update(required)

    for parent, replacement in (substitutes or {}).items():
        if callable(replacement):
            matches = {
                item for item in requested
                if replacement(item) != item
            }
            requested.difference_update(matches)
            requested.update(replacement(item) for item in matches)
        else:
            replaced = set(replacement)
            if requested.intersection(replaced):
                requested.difference_update(replaced)
                requested.add(parent)
    return requested



def build_tracks_registry() -> MetricRegistry:
    """Build per-track aggregation metrics."""
    registry = MetricRegistry()

    def speed(context: dict) -> dict[str, Any]:
        interval = context["timeinterval"]
        return {
            "speed_min": pl.col("distance").min() / interval,
            "speed_max": pl.col("distance").max() / interval,
            "speed_mean": pl.col("distance").mean() / interval,
            "speed_sd": pl.col("distance").std() / interval,
            "speed_median": pl.col("distance").median() / interval,
        }

    registry.add_column("track_length", lambda ctx: pl.col("distance").sum())
    registry.add_column(
        "track_displacement",
        lambda ctx: pl.col("cum_track_displacement").last(),
    )
    registry.add_column(
        "greatest_distance",
        lambda ctx: pl.col("cum_greatest_distance").last(),
    )
    registry.add_column(
        "mean_straight_line_speed",
        lambda ctx: pl.col("cum_mean_straight_line_speed").last(),
    )
    registry.add_column(
        "forward_progression_linearity",
        lambda ctx: pl.col("cum_forward_progression_linearity").last(),
    )
    registry.add_derived(
        "directionality",
        ["track_displacement", "track_length"],
        lambda data: pl.col("track_displacement") / pl.col("track_length"),
    )
    registry.add_derived(
        "straightness",
        ["greatest_distance", "track_length"],
        lambda data: pl.col("greatest_distance") / pl.col("track_length"),
    )
    registry.add_column(
        "direction_mean", lambda ctx: pl.col("cum_direction_mean").last()
    )
    registry.add_column(
        "direction_var", lambda ctx: pl.col("cum_direction_var").last()
    )
    registry.add_column(
        "mean_directional_change",
        lambda ctx: pl.col("cum_mean_directional_change").last(),
    )
    registry.add_column(
        "mean_directional_change_rate",
        lambda ctx: pl.col("cum_mean_directional_change_rate").last(),
    )
    registry.add_column("x_location", lambda ctx: pl.col("x_coordinate").mean())
    registry.add_column("y_location", lambda ctx: pl.col("y_coordinate").mean())
    registry.add_column("track_points", lambda ctx: pl.len())
    registry.add_column("track_start_frame", lambda ctx: pl.col("frame").min())
    registry.add_column("track_end_frame", lambda ctx: pl.col("frame").max())
    registry.add("speed", speed)
    return registry
