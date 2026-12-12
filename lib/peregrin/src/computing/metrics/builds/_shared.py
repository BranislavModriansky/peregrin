from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
import polars as pl

from ...stats.exprs import pl_expr_circ_mean, pl_expr_circ_var, pl_expr_sem
from ...settings import StatSettings
from ...stats.bootstrap import BootstrapConfig, ci


def metric_stats(
    src: str,
    out: str | None = None,
    *,
    circ: bool = False,
) -> Callable[[dict], dict[str, object]]:
    """Build descriptive and inferential statistics for one source column."""
    output = out or src

    def linear(context: dict) -> dict[str, object]:
        settings: StatSettings = context["stat_settings"]
        expressions: dict[str, object] = {
            f"{output}_min": pl.col(src).min(),
            f"{output}_max": pl.col(src).max(),
            f"{output}_mean": pl.col(src).mean(),
            f"{output}_median": pl.col(src).median(),
            f"{output}_sd": pl.col(src).std(),
        }
        if settings.inferential_error:
            expressions[f"{output}_sem"] = pl_expr_sem(src)
        if settings.bootstrap_ci:
            expressions[f"{output}_ci"] = bootstrap_ci_post(
                context, src=src, out=output
            )
        return expressions

    def circular(context: dict) -> dict[str, object]:
        return {
            f"{output}_mean": pl_expr_circ_mean(src),
            f"{output}_var": pl_expr_circ_var(src),
        }

    return circular if circ else linear


def bootstrap_ci_post(
    context: dict,
    *,
    src: str,
    out: str,
    statistic: Callable | None = None,
    hide_ci_statistic: bool = False,
) -> Callable:
    """Create a post-aggregation step that computes one CI per group."""
    helper = f"__list_{out}_ci"
    context.setdefault("extra_exprs", {})[helper] = pl.col(src)

    def postprocess(output: pl.DataFrame, call_context: dict) -> pl.DataFrame:
        settings: StatSettings = call_context["stat_settings"]
        config: BootstrapConfig = call_context.get(
            "bootstrap_config", BootstrapConfig()
        )
        effective = settings
        if statistic is not None:
            effective = settings.with_overrides(ci_statistic=statistic)

        lists = output[helper]
        lengths = lists.list.len().fill_null(0).to_numpy().astype(np.int64, copy=False)
        flattened = lists.explode(empty_as_null=True).to_numpy().astype(
            np.float64, copy=False
        )
        if flattened.size != int(lengths.sum()):
            groups = (np.asarray(values, dtype=float) for values in lists.to_list())
        else:
            offsets = np.concatenate(([0], np.cumsum(lengths)))
            groups = (
                flattened[offsets[index]:offsets[index + 1]]
                for index in range(len(lengths))
            )

        def bounds(values: np.ndarray) -> tuple[float, float]:
            return ci(values, effective, config=config)

        if config.workers > 1 and len(lengths) > 1:
            with ThreadPoolExecutor(max_workers=config.workers) as pool:
                intervals = list(pool.map(bounds, groups))
        else:
            intervals = [bounds(values) for values in groups]

        label = settings.get_ci_label(hide_ci_statistic)
        return output.with_columns(
            pl.Series(
                f"{out}_{label}_low",
                [interval[0] for interval in intervals],
                dtype=pl.Float64,
            ),
            pl.Series(
                f"{out}_{label}_high",
                [interval[1] for interval in intervals],
                dtype=pl.Float64,
            ),
        )

    return postprocess
