"""Interactive, track-based filters for Polars dataframes."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
from numbers import Real
from pathlib import Path
from typing import Any, Optional, Literal

import numpy as np
import polars as pl
from matplotlib.colors import to_hex, to_rgba

from ..graph_assembly.painter import convert_color
from ..computing import calculator as calc
from ..messages import log as report
from ..utils import ensure_polars, map_aliases


def available_colormaps() -> tuple[str, ...]:
    """ Return supported continuous colormap names, including reversed variants. """
    names = sorted(_js_compatible_colormaps())
    return tuple(name for base in names for name in (base, f"{base}_r"))


@lru_cache(maxsize=1)
def _js_compatible_colormaps() -> dict[str, list[list[float]]]:
    return json.loads(Path(__file__).with_name("_cmaps.json").read_text(encoding="utf-8"))["continuous_cmaps"]


def _get_js_colormap(cmap: str) -> list[list[float]]:
    maps = _js_compatible_colormaps()
    reverse = cmap.endswith("_r")
    base    = cmap[:-2] if reverse else cmap

    if base not in maps:
        report(f"Colormap {cmap!r} not found. Available colormaps: {', '.join(available_colormaps())}.",
               class_=ValueError)

    colors = maps[base]
    return deepcopy(list(reversed(colors)) if reverse else colors)


def _polygon_mask(x: np.ndarray, y: np.ndarray, vertices: list[list[float]]) -> np.ndarray:
    """ Return membership in a polygon, including its boundary. """
    inside = np.zeros(x.size, dtype=bool)
    boundary = np.zeros(x.size, dtype=bool)
    for (x1, y1), (x2, y2) in zip(vertices, vertices[1:] + vertices[:1]):
        dx, dy = x2 - x1, y2 - y1
        cross = (x - x1) * dy - (y - y1) * dx
        boundary |= (
            (cross == 0)
            & (x >= min(x1, x2))
            & (x <= max(x1, x2))
            & (y >= min(y1, y2))
            & (y <= max(y1, y2))
        )
        if dy:
            inside ^= ((y1 > y) != (y2 > y)) & (
                x < dx * (y - y1) / dy + x1
            )
    return inside | boundary


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        report("Selection coordinates must be finite numbers.", class_=ValueError)
        return None
    return float(value)


def _validate_gate_scale(selection: dict[str, Any], log_x: bool, log_y: bool) -> bool:
    if "range" in selection and log_x and any(value <= 0 for value in selection["range"]):
        report("A logarithmic x-axis requires positive selection bounds.", 
               class_=ValueError)
        return False
    if "vertices" in selection and any(
        (log_x and x <= 0) or (log_y and y <= 0)
        for x, y in selection["vertices"]
    ):
        report("Logarithmic axes require positive vertex coordinates.",
               class_=ValueError)
        return False
    return True


class Filter:
    """ 
    Initialize the filter with the given data and configuration. 
    
    Parameters
    ----------
    data : pl.DataFrame
        The tracks data containing the columns specified by `x` (and optionally `y`).
    x : str
        The name of the column to use for the x-axis.
    y : str, optional
        The name of the column to use for the y-axis.
    auto_apply : bool, default True
        Whether to automatically apply the filter when the selection is changed.
    debounce_ms : int, default 250
        The debounce time in milliseconds for automatic application.
    """

    def __init__(
        self,
        data: pl.DataFrame,
        x: str,
        y: str | None = None,
        *,
        auto_apply: bool = True,
        debounce_ms: int = 250
    ) -> None:
        """ 
        Initialize the filter with the given data and configuration. 
        
        Parameters
        ----------
        data : pl.DataFrame
            The tracks data containing the columns specified by `x` (and optionally `y`).
        x : str
            The name of the column to use for the x-axis.
        y : str, optional
            The name of the column to use for the y-axis.
        auto_apply : bool, default True
            Whether to automatically apply the filter when the selection is changed.
        debounce_ms : int, default 250
            The debounce time in milliseconds for automatic application.
        """
        self.kw = {}
        self.hist_kw = {}
        self.scatter_kw = {}
        self._option_notices: list[str] = []
        self._valid = False
        self._widget: Any = None
        self._restoring_selection = False
        self._selection: dict[str, Any] = {}
        self._log_x = False
        self._log_y = False
        self._dirty = False
        self._all_ids = pl.Series("track_uid", [], dtype=pl.Int64)
        self._ids = self._all_ids
        self._x = np.array([], dtype=float)
        self._y = None
        self.x = ""
        self.y = None
        data = ensure_polars(data)

        if not isinstance(data, pl.DataFrame):
            report("Cannot create a filter without a valid DataFrame.", class_=ValueError)
            return

        if not isinstance(x, str) or not x or (y is not None and (not isinstance(y, str) or not y)):
            report("<x> and <y> must be non-empty column names.", class_ = ValueError)
            return

        if not isinstance(auto_apply, bool):
            message = "<auto_apply> must be a boolean. Using True."
            report(message, class_=TypeError)
            self._option_notices.append(message)
            auto_apply = True

        if not isinstance(debounce_ms, (int, float)) or not np.isfinite(debounce_ms) or debounce_ms < 0:
            message = "<debounce_ms> must be a non-negative finite number. Using 250."
            report(message, class_=ValueError)
            self._option_notices.append(message)
            debounce_ms = 250

        for column in ("track_uid", x, *([y] if y is not None else [])):
            if column not in data.columns:
                report(f"DataFrame is missing required column {column!r}.", class_ = ValueError)
                return

        for column in (x, *([y] if y is not None else [])):
            if not data.schema[column].is_numeric():
                report(f"Metric {column!r} must be numeric.", class_=TypeError)
                return

        ids = data.get_column("track_uid")
        if ids.null_count():
            report("'track_uid' must not contain null values.", class_=ValueError)
            return
        if ids.dtype.is_float() and not ids.is_finite().all():
            report("'track_uid' must contain finite values.", class_=ValueError)
            return
        if ids.n_unique() != len(ids):
            report("'track_uid' must contain unique values.", class_=ValueError)
            return

        try:
            x_values = data.get_column(x).cast(pl.Float64).to_numpy()
            y_values = data.get_column(y).cast(pl.Float64).to_numpy() if y is not None else None
        except (pl.exceptions.PolarsError, TypeError, ValueError) as exc:
            report(f"Cannot read the selected metrics: {exc}", class_=ValueError)
            return

        self.auto_apply  = auto_apply
        self.debounce_ms = debounce_ms

        self._x_metric = x
        self._y_metric = y
        self.x = calc.get_label(data, x)
        self.y = calc.get_label(data, y) if y is not None else None
        self._all_ids = ids
        self._ids     = ids
        self._x = x_values
        self._y = y_values
        self._valid = True


    def _resolve_kw(self, kw: dict[str, Any]) -> None:
        self.kw = kw
        self.hist_kw = self.kw.pop("hist_kw", {})
        self.scatter_kw = self.kw.pop("scatter_kw", {})


    @property
    def is_valid(self) -> bool:
        """Whether the input can produce an unambiguous track filter."""
        return self._valid


    @property
    def figsize(self) -> tuple[int, int]:
        """ Figure size (width, height). """
        figsize = self.kw.get("figsize")
        if figsize is not None:
            return figsize
        return figsize if figsize else (6, 3) if self.y is None else (6, 6)

    @property
    def ids(self) -> Optional[pl.Series]:
        """Selected IDs, or None if the filter could not be initialized."""
        if not self._valid:
            report("Cannot read IDs from an invalid filter.", class_=ValueError)
            return None
        if self._dirty:
            report("The selection has changed; call apply(df) first.", class_=RuntimeError)
        return self._ids

    @property
    def selection(self) -> dict[str, Any]:
        """ Current range or polygon in data coordinates, or an empty dict. """
        return deepcopy(self._selection)


    def _restore_widget_selection(self) -> None:
        if self._widget is not None and self._widget.selection != self._selection:
            self._restoring_selection = True
            try:
                self._widget.selection = self.selection
            finally:
                self._restoring_selection = False


    def set_selection(self, selection: dict[str, Any] | None) -> None:
        """ Set a gate programmatically using `range` or `vertices`. """
        if not self._valid:
            report("Cannot select data with an invalid filter.", class_=ValueError)
            return
        if selection is None:
            normalized = {}

        elif not isinstance(selection, dict):
            report("Selection must be a dictionary or None.", 
                   class_=ValueError)
            self._restore_widget_selection()
            return
            
        elif not selection:
            normalized = {}

        elif self.y is None and set(selection) == {"range"}:
            bounds = selection["range"]

            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                report("A range must contain two numeric bounds.",
                       class_=ValueError)
                self._restore_widget_selection()
                return

            lo, hi = _number(bounds[0]), _number(bounds[1])
            if lo is None or hi is None:
                self._restore_widget_selection()
                return
            normalized = {"range": sorted([lo, hi])}

        elif self.y is not None and set(selection) == {"vertices"}:
            vertices = selection["vertices"]

            if not isinstance(vertices, (list, tuple)) or len(vertices) < 3:
                report("A polygon must contain at least three vertices.",
                       class_=ValueError)
                self._restore_widget_selection()
                return
            if any(not isinstance(v, (list, tuple)) or len(v) != 2 for v in vertices):
                report("Each polygon vertex must contain two coordinates.",
                       class_=ValueError)
                self._restore_widget_selection()
                return

            coordinates = []
            for vertex in vertices:
                x, y = _number(vertex[0]), _number(vertex[1])
                if x is None or y is None:
                       self._restore_widget_selection()
                       return
                coordinates.append([x, y])
            normalized = {"vertices": coordinates}

            if len({tuple(v) for v in normalized["vertices"]}) < 3:
                report("A polygon must have at least three distinct vertices.",
                       class_=ValueError)
                self._restore_widget_selection()
                return
        else:
            report("Use {'range': [min, max]} for 1D or {'vertices': [[x, y], ...]} for 2D.",
                   class_=ValueError)
            self._restore_widget_selection()
            return

        if not _validate_gate_scale(normalized, self._log_x, self._log_y):
            self._restore_widget_selection()
            return
        self._selection = normalized
        if not normalized:
            self._ids = self._all_ids
            self._dirty = False
        else:
            self._dirty = True
        if normalized and self.auto_apply:
            self._update_ids()

        if self._widget is not None:
            if self._widget.selection != normalized:
                self._widget.selection = normalized

            self._widget.selected_count = -1 if self._dirty else len(self._ids)


    def _update_ids(self) -> None:
        if not self._selection:
            self._ids = self._all_ids
        else:
            valid = np.isfinite(self._x)
            if self._log_x:
                valid &= self._x > 0
            if self._y is None:
                lo, hi = self._selection["range"]
                mask = valid & (self._x >= lo) & (self._x <= hi)
            else:
                valid &= np.isfinite(self._y)
                if self._log_y:
                    valid &= self._y > 0
                mask = np.zeros(len(self._x), dtype=bool)
                xv = np.log10(self._x[valid]) if self._log_x else self._x[valid]
                yv = np.log10(self._y[valid]) if self._log_y else self._y[valid]
                verts = [
                    [np.log10(x) if self._log_x else x, np.log10(y) if self._log_y else y]
                    for x, y in self._selection["vertices"]
                ]
                mask[valid] = _polygon_mask(
                    xv,
                    yv,
                    verts
                )
            self._ids = self._all_ids.filter(pl.Series(mask))
        self._dirty = False


    def apply(self, df: pl.DataFrame) -> Optional[pl.DataFrame]:
        """Apply the current selection, or return None for an invalid filter."""
        if not self._valid:
            report("Cannot apply an invalid filter.", class_=ValueError)
            return None
        if not self._selection:
            return df
        if not isinstance(df, pl.DataFrame):
            df = ensure_polars(df)
            if not isinstance(df, pl.DataFrame):
                report("Cannot apply the filter without a valid DataFrame.", class_=ValueError)
                return None
        if "track_uid" not in df.columns:
            report("DataFrame is missing required column 'track_uid'.", 
                   class_ = "DataError")
            return None

        if self._dirty:
            self._update_ids()
            if self._widget is not None:
                self._widget.selected_count = len(self._ids)

        try:
            return df.filter(pl.col("track_uid").is_in(self._ids.implode()))
        except pl.exceptions.PolarsError as exc:
            report(f"Cannot apply the filter to this DataFrame: {exc}", class_="DataError")
            return None


    def _plot(
        self,
        *,
        resample_n: Optional[int] = None,
        log:  bool | Literal['x', 'y'] = False,
        seed: int = 42
    ) -> Optional[dict[str, Any]]:
        """
        Returns a resampled data chart
        
        Parameters
        ----------
        resample_n : int | None
            Number of points to resample for display. By default, histogram shows 50,000 tracks 
            while the scatter plot shows 5,000 tracks.

        log : bool or {'x', 'y'}, default False
            Whether to use a logarithmic scale for the plot. If True, both axes will be logarithmic. 
            If 'x', only the x-axis will be logarithmic. If 'y', only the y-axis will be logarithmic.
            In a histogram, only the x-axis may be logarithmic; counts remain linear.
        
        seed : int, default 42
            Random seed for resampling points. If None, no seed is set.
        
            *additional keyword arguments:*

        cmap : str, default "magma"
            Colormap to use for the plot

        figsize : tuple[float, float] | None
            Size of the plot in inches.

        hist_kw : dict
            Additional keyword arguments for the histogram plot.
            - **bins** *(int)* - number of bins for the histogram.

        scatter_kw : dict
            Additional keyword arguments for the scatter plot.
            - **size** *(float)* - size of the scatter points.
            - **alpha** *(float)* - transparency of the scatter points.
            - **marker** *(str)* - marker style for the scatter points.
            - **bw** *(float)* - multiplier for the automatic density bandwidth, default 1.

        background : str, default ...
            Background color for the plot.

        grid : bool, default True
            Whether to display a grid on the plot.

        grid_color : str, default ...
            Color of the grid lines on the plot.

        grid_width : float, default ...
            Width of the grid lines on the plot.
        """
        if not self._valid:
            report("Cannot plot an invalid filter.", class_=ValueError)
            return None
        resample_n = resample_n or (50000 if self._y is None else 5000)
        notices = list(self._option_notices)

        def use_default(message: str) -> None:
            report(message, class_=ValueError)
            notices.append(message)

        if not (isinstance(log, bool) or (isinstance(log, str) and log in ("x", "y"))):
            use_default("log must be False, True, 'x', or 'y'. Using False.")
            log = False
        if self._y is None and log == "y":
            use_default("A histogram's count axis is linear. Using log=False.")
            log = False

        log_x = log is True or log == "x"
        log_y = self._y is not None and (log is True or log == "y")
        if not _validate_gate_scale(self._selection, log_x, log_y):
            self.set_selection(None)
            message = "Selection cleared because it is incompatible with the logarithmic axes."
            report(message, class_="DataWarning")
            notices.append(message)

        hist_kw, scatter_kw = self.hist_kw, self.scatter_kw
        if not isinstance(hist_kw, dict) or set(hist_kw) - {"bins"}:
            use_default("hist_kw must be a dict containing only 'bins'. Using default histogram options.")
            hist_kw = {}
        if not isinstance(scatter_kw, dict) or set(scatter_kw) - {"size", "alpha", "marker", "bw"}:
            use_default("scatter_kw must contain only 'size', 'alpha', 'marker', and 'bw'. Using default scatter options.")
            scatter_kw = {}

        bins = hist_kw.get("bins")
        scatter_size = scatter_kw.get("size", 2)
        scatter_alpha = scatter_kw.get("alpha", 0.8)
        scatter_marker = scatter_kw.get("marker", "x")
        bw_factor = scatter_kw.get("bw", 1)
        cmap = self.kw.get("cmap", "magma")
        grid = self.kw.get("grid", True)
        grid_width = self.kw.get("grid_width", 1)

        if not isinstance(resample_n, int) or resample_n < 1:
            use_default("<resample_n> must be a positive integer. Using the default sample size.")
            resample_n = 50000 if self._y is None else 5000
        if not isinstance(seed, int) or seed < 0:
            use_default("<seed> must be a non-negative integer. Using 42.")
            seed = 42
        if not isinstance(cmap, str) or cmap not in available_colormaps():
            use_default("<cmap> must be a supported continuous colormap. Using 'magma'.")
            cmap = "magma"
        if bins is not None and (not isinstance(bins, int) or bins < 1):
            use_default("<hist_kw['bins']> must be a positive integer. Using automatic bins.")
            bins = None
        if not isinstance(scatter_size, Real) or not np.isfinite(scatter_size) or scatter_size <= 0:
            use_default("<scatter_kw['size']> must be a positive finite number. Using 2.4.")
            scatter_size = 2.4
        if not isinstance(scatter_alpha, Real) or not np.isfinite(scatter_alpha) or not 0 <= scatter_alpha <= 1:
            use_default("<scatter_kw['alpha']> must be a number between 0 and 1. Using 0.8.")
            scatter_alpha = 0.8
        if not isinstance(scatter_marker, str) or scatter_marker not in {"o", "s", "^", "v", "<", ">", "D", "d", "x", "+", ".", "*"}:
            use_default("scatter_kw['marker'] is not supported. Using 'o'.")
            scatter_marker = "o"
        if not isinstance(bw_factor, Real) or not np.isfinite(bw_factor) or bw_factor <= 0:
            use_default("<scatter_kw['bw']> must be a positive finite number. Using 1.")
            bw_factor = 1
        if not isinstance(grid, bool):
            use_default("grid must be a boolean. Using True.")
            grid = True
        if not isinstance(grid_width, Real) or not np.isfinite(grid_width) or grid_width < 0:
            use_default("grid_width must be a non-negative finite number. Using 1.")
            grid_width = 1

        def color_option(name: str, default: str) -> str:
            try:
                return convert_color(self.kw.get(name, default), "hex")
            except (TypeError, ValueError):
                use_default(f"<{name}> is not a valid color. Using {default!r}.")
                return convert_color(default, "hex")

        grid_color = color_option("grid_color", "#f9f9f9")
        background = color_option("background", "#f0f0f0")
        figsize = self.figsize
        if (not isinstance(figsize, (list, tuple))
            or len(figsize) != 2
            or any(not isinstance(value, Real) or not np.isfinite(value) or value <= 0
                   for value in figsize)):
            use_default("<figsize> must contain two positive finite numbers. Using the default size.")
            figsize = (6, 3) if self._y is None else (6, 6)
        
        valid = np.isfinite(self._x)
        if self._y is not None:
            valid &= np.isfinite(self._y)
        if log_x:
            valid &= self._x > 0
        if log_y:
            valid &= self._y > 0

        excluded = len(self._x) - int(valid.sum())
        if excluded and (log_x or log_y):
            message = f"Excluded {excluded} track(s) with nonfinite or nonpositive values from the logarithmic plot and active gates."
            report(message, class_="DataWarning")
            notices.append(message)

        if not valid.any():
            message = "No plottable values are available for the selected axes."
            report(message, class_="DataWarning")
            notices.append(message)
        
        indices = np.flatnonzero(valid)
        if len(indices) > resample_n:
            indices = np.random.default_rng(seed).choice(indices, int(resample_n), replace=False)

        def extent(values, metric, logarithmic):
            points = values[valid]
            if not len(points):
                return [1.0, 10.0] if logarithmic else [0.0, 1.0]
            scaled = np.log(points) if logarithmic else points
            with np.errstate(over="ignore", invalid="ignore"):
                lo, hi = calc.get_range(
                    scaled, 
                    metric, 
                    extend = lambda a: ((np.max(a) - np.min(a)) / 3) * 0.05,
                    true_range = False,
                )
            lo, hi = float(lo), float(hi)
            if lo == hi:
                pad = 0.5 if logarithmic else max(abs(lo) * 0.05, 0.5)
                lo, hi = lo - pad, hi + pad
            if logarithmic:
                min_exp = np.log(np.nextafter(0.0, 1.0))
                max_exp = np.log(np.finfo(float).max)
                lo, hi = np.exp(np.clip([lo, hi], min_exp, max_exp))
            return [float(lo), float(hi)]

        x_extent = extent(self._x, self._x_metric, log_x)
        y_extent = extent(self._y, self._y_metric, log_y) if self._y is not None else [0.0, 1.0]
        if not all(np.isfinite(value) for value in (*x_extent, *y_extent)) or (
            not log_x and not np.isfinite(x_extent[1] - x_extent[0])
        ) or (self._y is not None and not log_y and not np.isfinite(y_extent[1] - y_extent[0])):
            message = "Metric range is too large to display; no points are plotted."
            report(message, class_="DataWarning")
            notices.append(message)
            indices = np.array([], dtype=int)
            x_extent = [1.0, 10.0] if log_x else [0.0, 1.0]
            y_extent = [1.0, 10.0] if log_y else [0.0, 1.0]

        palette  = _get_js_colormap(cmap)
        
        if (self._log_x, self._log_y) != (log_x, log_y):
            self._log_x, self._log_y = log_x, log_y
            if self._selection:
                self._dirty = True
                if self.auto_apply:
                    self._update_ids()

        return {
            "x": self._x[indices].tolist(),
            "y": self._y[indices].tolist() if self._y is not None else [],
            "x_label": self.x,
            "y_label": self.y,
            "x_extent": x_extent,
            "y_extent": y_extent,
            "total": len(self._all_ids),
            "valid": int(valid.sum()),
            "cmap": cmap,
            "palette": palette,
            "size": [float(value) for value in figsize],
            "point_size": float(scatter_size),
            "scatter_alpha": float(scatter_alpha),
            "scatter_marker": scatter_marker,
            "bw_factor": float(bw_factor),
            "hist_bins": bins,
            "background": background,
            "grid": grid,
            "grid_color": grid_color,
            "grid_width": float(grid_width),
            "log_x": log_x,
            "log_y": log_y,
            "notice": " ".join(notices),
            "debounce_ms": self.debounce_ms,
            "auto_apply": self.auto_apply,
            "seed": seed,
        }


    def display(
        self,
        resample_n: Optional[int] = None,
        *,
        log: bool | Literal['x', 'y'] = False,
        seed: int = 42,
        show: bool = True,
        **kw
    ) -> Filter:
        """
        Display an interactive filtering widget and get a selector.

        Resampled number of data points is displayed. Filtering is applied to all tracks.
        
        Parameters
        ----------
        resample_n : int | None
            Number of points to resample for display. By default, histogram shows 50,000 tracks 
            while the scatter plot shows 5,000 tracks.

        log : bool or {'x', 'y'}, default False
            Whether to use a logarithmic scale for the plot. If True, both axes will be logarithmic. 
            If 'x', only the x-axis will be logarithmic. If 'y', only the y-axis will be logarithmic.
            In a histogram, only the x-axis may be logarithmic; counts remain linear.
        
        seed : int, default 42
            Random seed for resampling points. If None, no seed is set.

        show : bool, default True
            Whether to display the widget. If False, create it without displaying it.

        hist_kw : dict, optional
            Histogram options: ``bins`` is a positive integer.
        scatter_kw : dict, optional
            Scatter options: ``size`` (positive float), ``alpha`` (0 to 1),
            ``marker`` (o, s, ^, v, <, >, D, d, x, +, ., *), and ``bw``
            (a positive multiplier of the automatic density bandwidth).
        background : str, default '#f0f0f0'
            Plot background color.
        grid : bool, default True
            Whether to draw grid lines.
        grid_color : str, default '#f9f9f9'
            Grid line color.
        grid_width : float, default 1
            Grid line width.

            *additional keyword arguments:*

        cmap : str, default "magma"
            Colormap to use for the plot

        figsize : tuple[float, float] | None
            Size of the plot in inches.
        """
        if not self._valid:
            report("Cannot display an invalid filter.", class_=ValueError)
            return self
        self._resolve_kw(kw)
        payload = self._plot(resample_n=resample_n, log=log, seed=seed)
        if payload is None:
            return self

        try:
            from ._widget import FilterWidget
        except ModuleNotFoundError as exc:
            if exc.name == "anywidget":
                report("Interactive filtering requires anywidget; install it with 'pip install anywidget'.", 
                       class_=ModuleNotFoundError)
            else:
                report(exc, class_=ModuleNotFoundError)
            return self

        if self._widget is not None:
            self._widget.close()

        widget = FilterWidget(
            plot = payload,
            selection = self.selection,
            selected_count = -1 if self._dirty else len(self._ids)
        )
        self._widget = widget

        def selection_changed(change: dict[str, Any]) -> None:
            if self._restoring_selection:
                return
            try:
                self.set_selection(change["new"])
            except (TypeError, ValueError) as exc:
                widget.error = str(exc)
                report(str(exc), class_ = type(exc))
            widget.error = ""

        widget.observe(selection_changed, names="selection")
        if show:
            from IPython.display import display
            display(widget)
        return self


filter = Filter
