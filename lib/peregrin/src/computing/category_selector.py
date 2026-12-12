from __future__ import annotations

from ..messages import log

import polars as pl
from typing import Optional


def _check(data: pl.DataFrame, which: dict[str, list]) -> None:
    """ Check for errors in the provided categories and their values. """
    for cat, vals in which.items():
        if cat not in data.columns:
            log(f"Column '{cat}' not found in DataFrame.", class_='CategorizerError')

        present = set(data[cat].unique().to_list())
        if not isinstance(vals, list):
            vals = [vals]
            which[cat] = vals
        for val in vals:
            if val not in present:
                log(f"Value '{val}' not found in column '{cat}'.", class_='CategorizerError')

def _filter(data: pl.DataFrame, select: dict[str, list]) -> pl.DataFrame:
    """ Filter the data categories. """
    for cat, vals in select.items():
        try:
            data = data.filter(pl.col(cat).is_in(vals))
        except Exception as e:
            log(f"Error filtering data category '{cat}': {e}", class_='CategorizerError')
    return data

def select_categories(data: pl.DataFrame, select: Optional[dict[str, list]] = None) -> pl.DataFrame:
    """
    Categorize and optionally aggregate data.

    Parameters
    ----------
    data : pl.DataFrame
        The input DataFrame to be categorized and aggregated

    select : dict[str, list], optional
        A dictionary specifying which values are to be retained for the respective columns. 
        
        *Example:*
    ```python
    { <column>: list[<values>] }
    ```
    """
    select = select if select is not None else {}

    _check(data, select)
    data = _filter(data, select)

    return data

__all__ = ['select_categories']