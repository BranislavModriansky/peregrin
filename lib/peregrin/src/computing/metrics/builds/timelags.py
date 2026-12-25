from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from ...stats.exprs import pl_expr_circ_mean, pl_expr_circ_var, pl_expr_sem
from ..registry import MetricRegistry
from ._shared import bootstrap_ci_post


def build_timelags_registry() -> MetricRegistry:
    """Build metrics aggregated by category and time lag."""
    registry = MetricRegistry()

    def msd(context: dict) -> dict[str, Any]:
        settings = context["stat_settings"]
        source = context.get("msd_column", "sq_disp")
        expressions: dict[str, Any] = {
            "MSD": pl.col(source).mean(),
            "MSD_min": pl.col(source).min(),
            "MSD_max": pl.col(source).max(),
            "MSD_sd": pl.col(source).std(),
        }
        if settings.inferential_error:
            expressions["MSD_sem"] = pl_expr_sem(source)
        if settings.bootstrap_ci:
            expressions["MSD_ci"] = bootstrap_ci_post(
                context,
                src=source,
                out="MSD",
                statistic=np.mean,
                hide_ci_statistic=True,
            )
        return expressions

    registry.add("MSD", msd)
    registry.add_column(
        "tracks_contributing",
        lambda context: pl.col("track_uid").n_unique().cast(pl.Int64),
    )
    registry.add_column(
        "position_pairs_contributing",
        lambda context: pl.col("position_pairs_contributing").sum().cast(pl.Int64),
    )

    def directional_change(context: dict) -> dict[str, Any]:
        def postprocess(output: pl.DataFrame, call_context: dict) -> pl.DataFrame:
            turn_source: pl.DataFrame = call_context["turn_src"]
            if turn_source.is_empty():
                return output
            statistics = (
                turn_source
                .group_by(
                    call_context["group_by"],
                    maintain_order=call_context.get("maintain_order", True),
                )
                .agg(
                    pl_expr_circ_mean("dtheta").alias("directional_change_mean"),
                    pl_expr_circ_var("dtheta").alias("directional_change_var"),
                )
            )
            return output.join(
                statistics,
                on=call_context["group_by"],
                how="left",
            )

        return {"directional_change": postprocess}

    registry.add("directional_change", directional_change)
    return registry
