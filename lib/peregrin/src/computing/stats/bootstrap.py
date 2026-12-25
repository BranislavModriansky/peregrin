from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np
import polars as pl
from scipy import stats

from ...messages import log
from ..settings import StatSettings


@dataclass(frozen=True)
class BootstrapConfig:
    """Resource limits for bootstrap computations."""

    batch_elements: int = 1 << 17
    workers: int = max(1, min(8, (os.cpu_count() or 2) // 2))


def ci(
    values,
    settings: StatSettings,
    *,
    seed: int = 42,
    config: BootstrapConfig = BootstrapConfig(),
    full_result: bool = False,
):
    """Compute a bootstrap confidence interval from finite values."""
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if data.size < 2:
        log(
            "Not enough finite data points to compute confidence interval.",
            class_="DataError",
        )
        return (np.nan, np.nan)

    confidence = settings.get_ci_confidence(fmt="fraction")
    method = settings.bootstrap_ci_method
    statistic = settings.ci_statistic

    if statistic is np.mean and method.lower() in ("bca", "percentile", "basic"):
        return bootstrap_mean_ci(
            data,
            confidence=confidence,
            n_resamples=settings.bootstrap_resamples,
            method=method,
            seed=seed,
            config=config,
        )

    batch = max(1, min(settings.bootstrap_resamples, (1 << 22) // data.size))
    try:
        result = stats.bootstrap(
            (data,),
            statistic=statistic,
            n_resamples=settings.bootstrap_resamples,
            confidence_level=confidence,
            method=method,
            batch=batch,
            random_state=seed,
        )
    except ValueError as error:
        if method.lower() == "percentile":
            raise
        log(
            f"Bootstrap method {method!r} failed ({error}); retrying with 'percentile'.",
            class_="ComputationWarning",
        )
        result = stats.bootstrap(
            (data,),
            statistic=statistic,
            n_resamples=settings.bootstrap_resamples,
            confidence_level=confidence,
            method="percentile",
            batch=batch,
            random_state=seed,
        )

    if full_result:
        return result
    return (
        float(result.confidence_interval.low),
        float(result.confidence_interval.high),
    )


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    confidence: float,
    n_resamples: int,
    method: str,
    seed: int,
    config: BootstrapConfig = BootstrapConfig(),
) -> tuple[float, float]:
    """Compute a batched bootstrap confidence interval for the sample mean."""
    size = values.size
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_resamples, dtype=np.float64)
    batch_size = max(1, min(n_resamples, config.batch_elements // size))
    done = 0
    while done < n_resamples:
        batch = min(batch_size, n_resamples - done)
        indices = rng.integers(0, size, size=(batch, size), dtype=np.int64)
        bootstrap_means[done:done + batch] = values[indices].mean(axis=1)
        done += batch

    mean = float(values.mean())
    deviations = values - mean
    return interval_from_replicates(
        bootstrap_means,
        theta=mean,
        m2=float(deviations @ deviations),
        m3=float((deviations ** 3).sum()),
        confidence=confidence,
        method=method,
    )


def interval_from_replicates(
    replicates: np.ndarray,
    *,
    theta: float,
    m2: float,
    m3: float,
    confidence: float,
    method: str,
) -> tuple[float, float]:
    """Convert bootstrap mean replicates to percentile, basic or BCa bounds."""
    alpha = (1.0 - confidence) / 2.0
    method = method.lower()
    if method == "percentile":
        low, high = np.percentile(
            replicates, [100.0 * alpha, 100.0 * (1.0 - alpha)]
        )
        return float(low), float(high)
    if method == "basic":
        low, high = np.percentile(
            replicates, [100.0 * alpha, 100.0 * (1.0 - alpha)]
        )
        return float(2.0 * theta - high), float(2.0 * theta - low)

    count = replicates.size
    fraction = (
        np.count_nonzero(replicates < theta)
        + np.count_nonzero(replicates <= theta)
    ) / (2.0 * count)
    z0 = stats.norm.ppf(fraction)
    acceleration = m3 / (6.0 * m2 ** 1.5) if m2 > 0 else np.nan
    if not (np.isfinite(z0) and np.isfinite(acceleration)):
        log(
            "BCa confidence interval cannot be computed for a degenerate "
            "bootstrap distribution; returning NaN bounds.",
            class_="FailedWarning",
        )
        return np.nan, np.nan

    z_low = stats.norm.ppf(alpha)
    z_high = stats.norm.ppf(1.0 - alpha)
    p_low = stats.norm.cdf(
        z0 + (z0 + z_low) / (1.0 - acceleration * (z0 + z_low))
    )
    p_high = stats.norm.cdf(
        z0 + (z0 + z_high) / (1.0 - acceleration * (z0 + z_high))
    )
    low, high = np.percentile(replicates, [100.0 * p_low, 100.0 * p_high])
    return float(low), float(high)


def mean_ci_levels(
    values: np.ndarray,
    frame_lag: np.ndarray,
    level_gcodes: list[np.ndarray],
    settings: StatSettings,
    *,
    out: str,
    hide_ci_statistic: bool = False,
    seed: int = 42,
    config: BootstrapConfig = BootstrapConfig(),
) -> list[pl.DataFrame]:
    """Compute mean confidence intervals for nested grouping levels in one pass."""
    resamples = settings.bootstrap_resamples
    level_count = len(level_gcodes)
    label = settings.get_ci_label(hide_ci_statistic)
    low_column = f"{out}_{label}_low"
    high_column = f"{out}_{label}_high"
    method = settings.bootstrap_ci_method
    if method.lower() not in ("bca", "percentile", "basic"):
        log(
            f"Invalid bootstrap_ci_method: {method!r}. "
            "Must be 'BCa', 'percentile' or 'basic'.",
            class_="InvalidParameterValueError",
        )

    finite = np.isfinite(values)
    values = values[finite]
    frame_lag = frame_lag[finite]
    level_gcodes = [codes[finite] for codes in level_gcodes]

    key_columns = ["frame_lag"] + [f"_g{level}" for level in range(level_count)]
    keys = pl.DataFrame(
        {
            "frame_lag": frame_lag,
            **{f"_g{level}": codes for level, codes in enumerate(level_gcodes)},
        }
    )
    strata = (
        keys.unique(maintain_order=True)
        .with_row_index("_s")
        .with_columns(pl.col("_s").cast(pl.Int64))
    )
    stratum_indices = keys.join(strata, on=key_columns, how="left")["_s"].to_numpy()
    stratum_count = strata.height

    level_groups: list[pl.DataFrame] = []
    stratum_group_ids = np.empty((level_count, stratum_count), dtype=np.int64)
    for level in range(level_count):
        group_columns = [f"_g{level}", "frame_lag"]
        groups = (
            strata.select(group_columns)
            .unique(maintain_order=True)
            .with_row_index("_group_id")
            .with_columns(pl.col("_group_id").cast(pl.Int64))
        )
        stratum_group_ids[level] = (
            strata.select(group_columns)
            .join(groups, on=group_columns, how="left")["_group_id"]
            .to_numpy()
        )
        level_groups.append(groups.rename({f"_g{level}": "_gcode"}))

    order = np.argsort(stratum_indices, kind="stable")
    values_sorted = values[order]
    stratum_sizes = np.bincount(stratum_indices, minlength=stratum_count).astype(np.int64)
    offsets = np.concatenate(([0], np.cumsum(stratum_sizes)))

    seeds = np.random.SeedSequence(seed).spawn(stratum_count + 1)
    counts_rng = np.random.default_rng(seeds[0])
    counts_by_level: list[np.ndarray] = []
    for level in range(level_count):
        counts = np.empty((stratum_count, resamples), dtype=np.int64)
        for group_id in range(level_groups[level].height):
            members = np.flatnonzero(stratum_group_ids[level] == group_id)
            total = int(stratum_sizes[members].sum())
            if members.size == 1:
                counts[members[0]] = total
            else:
                counts[members] = counts_rng.multinomial(
                    total,
                    stratum_sizes[members] / total,
                    size=resamples,
                ).T
        counts_by_level.append(counts)
    stream_lengths = np.maximum(
        stratum_sizes,
        np.max([counts.max(axis=1) for counts in counts_by_level], axis=0),
    )

    def resample_stratum(index: int) -> np.ndarray:
        values_in_stratum = values_sorted[offsets[index]:offsets[index + 1]]
        length = int(stream_lengths[index])
        rng = np.random.default_rng(seeds[index + 1])
        prefix_lengths = np.stack(
            [counts[index] for counts in counts_by_level], axis=1
        )
        sums = np.empty((level_count, resamples), dtype=np.float64)
        batch_size = max(1, min(resamples, config.batch_elements // length))
        done = 0
        while done < resamples:
            batch = min(batch_size, resamples - done)
            flat = values_in_stratum[
                rng.integers(0, values_in_stratum.size, size=batch * length)
            ]
            starts = np.arange(batch) * length
            cuts = np.concatenate(
                [
                    starts,
                    (starts[:, None] + prefix_lengths[done:done + batch]).ravel(),
                ]
            )
            cut_order = np.argsort(cuts, kind="stable")
            sorted_cuts = cuts[cut_order]
            in_range = sorted_cuts < flat.size
            valid = in_range & np.concatenate(
                ([True], np.diff(sorted_cuts) > 0)
            )
            segments = np.add.reduceat(flat, sorted_cuts[valid])
            cumulative_before_cuts = np.concatenate(
                ([0.0], np.cumsum(segments)[:-1])
            )
            cumulative_at_cuts = np.empty(sorted_cuts.size)
            cumulative_at_cuts[in_range] = cumulative_before_cuts[
                (np.cumsum(valid) - 1)[in_range]
            ]
            cumulative_at_cuts[~in_range] = flat.sum()
            unsorted_sums = np.empty_like(cumulative_at_cuts)
            unsorted_sums[cut_order] = cumulative_at_cuts
            sums[:, done:done + batch] = (
                unsorted_sums[batch:].reshape(batch, level_count)
                - unsorted_sums[:batch, None]
            ).T
            done += batch
        return sums

    if config.workers > 1 and stratum_count > 1:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            partial_sums = list(pool.map(resample_stratum, range(stratum_count)))
    else:
        partial_sums = [resample_stratum(index) for index in range(stratum_count)]

    tables: list[pl.DataFrame] = []
    for level in range(level_count):
        group_count = level_groups[level].height
        sums = np.zeros((group_count, resamples), dtype=np.float64)
        for stratum in range(stratum_count):
            sums[stratum_group_ids[level][stratum]] += partial_sums[stratum][level]

        moments = (
            pl.DataFrame(
                {
                    "_group_id": stratum_group_ids[level][stratum_indices],
                    "x": values,
                }
            )
            .group_by("_group_id")
            .agg(
                pl.len().alias("n"),
                pl.col("x").mean().alias("theta"),
                (pl.col("x") - pl.col("x").mean()).pow(2).sum().alias("m2"),
                (pl.col("x") - pl.col("x").mean()).pow(3).sum().alias("m3"),
            )
            .sort("_group_id")
        )
        counts = moments["n"].to_numpy()
        means = moments["theta"].to_numpy()
        m2_values = moments["m2"].to_numpy()
        m3_values = moments["m3"].to_numpy()

        lows = np.full(group_count, np.nan)
        highs = np.full(group_count, np.nan)
        for group_id in range(group_count):
            if counts[group_id] < 2:
                continue
            lows[group_id], highs[group_id] = interval_from_replicates(
                sums[group_id] / counts[group_id],
                theta=float(means[group_id]),
                m2=float(m2_values[group_id]),
                m3=float(m3_values[group_id]),
                confidence=settings.ci_confidence
                if settings.ci_confidence <= 1
                else settings.ci_confidence / 100,
                method=method,
            )

        tables.append(
            level_groups[level]
            .with_columns(
                pl.Series(low_column, lows, dtype=pl.Float64),
                pl.Series(high_column, highs, dtype=pl.Float64),
            )
            .drop("_group_id")
        )
    return tables
