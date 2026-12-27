import polars as pl
from itertools import zip_longest


def _print_table(table: dict) -> None:
    headers = list(table.keys())
    values = list(table.values())

    # Compute column widths
    col_widths = [
        max(len(headers[i]), max((len(v) for v in values[i]), default=0))
        for i in range(len(headers))
    ]

    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    separator_line = "  ".join("-" * w for w in col_widths)

    print("")
    print(header_line)
    print(separator_line)

    # Values (shorter columns filled with empty strings)
    for row in zip_longest(*values, fillvalue=""):
        print("  ".join(cell.rjust(w) for cell, w in zip(row, col_widths)))

    print("")


def _get_df_details(df: pl.DataFrame) -> dict:
    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols

    # Single pass for null counts across all columns
    total_nulls = df.null_count().sum_horizontal().item() if n_cols else 0
    missing_pct = (total_nulls / total_cells * 100) if total_cells else 0.0

    # Duplicated rows (is_duplicated marks all occurrences; count extras only)
    row_duplicates = (n_rows - df.n_unique()) if n_cols else 0

    return {
        "MemoryMB": [f"{df.estimated_size('mb'):.2f}"],
        "Rows": [f"{n_rows}"],
        "Columns": [f"{n_cols}"],
        "ColumnLabels": list(df.columns),
        "ColumnTypes": [str(dt) for dt in df.dtypes],
        "MissingValues%": [f"{missing_pct:.2f}"],
        "RowDuplicates": [f"{row_duplicates}"],
        # Polars enforces unique column names
        "ColumnDuplicates": ["0"],
    }


def _get_sr_details(series: pl.Series) -> dict:
    length = series.len()
    missing_pct = (series.null_count() / length * 100) if length else 0.0

    return {
        "MemoryMB": [f"{series.estimated_size('mb'):.2f}"],
        "Label": [series.name or "<unnamed>"],
        "Type": [str(series.dtype)],
        "Length": [f"{length}"],
        "MissingValues%": [f"{missing_pct:.2f}"],
        "Duplicates": [f"{length - series.n_unique()}"],
    }


def _get_details(data: pl.DataFrame | pl.Series) -> None:
    if isinstance(data, pl.DataFrame):
        table = _get_df_details(data)
    else:
        table = _get_sr_details(data)

    _print_table(table)


def is_empty(data: pl.DataFrame | pl.Series | list | dict | str | None, *, details: bool = False) -> bool:
    """ Check if the given object is empty. """
    if data is None:
        return True

    if isinstance(data, (pl.DataFrame, pl.Series)):
        isempty = data.is_empty()
        if details and not isempty:
            _get_details(data)
        return isempty

    if isinstance(data, (list, dict, str)):
        return len(data) == 0

    return False


def ensure_polars(df) -> pl.DataFrame:
    """ Convert the :class:`InputMetadata` wrapper or a pandas DataFrame to a Polars DataFrame. """
    if isinstance(df, pl.DataFrame):
        return df
    if isinstance(df, pl.LazyFrame):
        return df.collect()
    if hasattr(df, 'df') and isinstance(getattr(df, 'df'), pl.DataFrame):
        return df.df  # loader's Input wrapper
    
    from ..messages import log
    try:
        import pandas as pd
        if isinstance(df, pd.DataFrame):
            return pl.from_pandas(df)
    except ImportError:
        log("pandas is not installed, cannot convert pandas DataFrame to polars DataFrame.", class_='ImportError')
    log(f"Cannot convert {type(df).__name__} to polars DataFrame.", class_='TypeError')
