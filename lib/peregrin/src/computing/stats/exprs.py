from __future__ import annotations

import numpy as np
import polars as pl

from ...messages import log


def pl_expr_sem(col: str) -> pl.Expr:
    """Return a Polars expression for the standard error of the mean."""
    values = pl.col(col).drop_nans().drop_nulls()
    return values.std() / values.count().cast(pl.Float64).sqrt()


def pl_expr_circ_mean(col: str) -> pl.Expr:
    """Return a Polars expression for the circular mean in radians."""
    values = pl.col(col).filter(pl.col(col).is_finite())
    return pl.arctan2(values.sin().mean(), values.cos().mean())


def pl_expr_circ_var(col: str) -> pl.Expr:
    """Return a Polars expression for circular variance (1 - resultant length)."""
    values = pl.col(col).filter(pl.col(col).is_finite())
    sin_mean = values.sin().mean()
    cos_mean = values.cos().mean()
    return 1.0 - (sin_mean.pow(2) + cos_mean.pow(2)).sqrt()
