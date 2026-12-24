from __future__ import annotations

from matplotlib.colors import Normalize, Colormap
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from typing import Optional, Literal, Any

from ._stats import diffusion_coefficient_label, linear_fit, diffusion_coefficient, band_bounds, linear_model

from ...formatter import GraphFormatter
from ...painter import is_dark, paint, retrieve_cmap, Cbar

from ....messages import log as _log  # log is recognized as a parameter for the logarithmic scale
from ....utils import ensure_polars, is_empty, map_aliases, round_to_sigfigs
from ....computing import calculator as calc, select_categories


# TODO: implement into the timelags computation script:
        #
        #   # Log bins cannot hold zero or negative values
        #   positive = data["MSD"] > 0
        #   if not positive.all():
        #       print(f"Dropping {(~positive).sum()} rows with missing or non-positive MSD")
        #   df = data[positive]


        # log_scale=True: log x and y. log_scale=False: linear x and y.
        # Log axes cannot show zero or negative values (Polars treats NaN > 0 as True)
        
        
        # valid = pl.col("MSD").is_finite() & pl.col("time_lag").is_finite()
        # if log:
        #     valid &= (pl.col("MSD") > 0) & (pl.col("time_lag") > 0)

        # n_before = data.height
        # data = data.filter(valid)
        # if dropped := n_before - data.height:
        #     print(f"Dropping {dropped} rows that cannot be plotted")

        # One row per time lag, sorted (group_by does not keep order)


class _BaseMSD:

    ALIASES = {
        'grouping_lvl': ['grouping', 'grouping_level', 'groupby', 'group_by', 'group_level', 'groupby_level'],
        'figsize': ['fig_size', 'figure_size'],
        'color_by': ['colour_by', 'colorby', 'colourby', 'cby', 'c_by'],
        'color': ['colour', 'c'],
        'alpha': ['a', 'scatter_alpha', 'line_alpha', 'scatteralpha', 'linealpha'],
        'scatter_size': ['marker_size', 'scattersize', 'markersize'],
        'scatter_fill': ['marker_fill', 'fill', 'scatterfill', 'markerfill'],
        'line_style': ['linestyle', 'ls'],
        'line_width': ['linewidth', 'lw'],
        'fit_line_style': ['fit_linestyle', 'fitlinestyle', 'fit_ls', 'fitls'],
        'fit_line_width': ['fit_linewidth', 'fitlinewidth'],
        'fit_alpha': ['fit_a', 'fitalpha'],
        'legend_names': ['legendnames', 'legend_labels', 'legendlabels', 'group_labels', 'grouplabels'],
        'weights': ['weight', 'w', 'fit_weights', 'fitweights'],
        'nofigure': ['no_fig', 'no_figure']
    }

    def __init__(self):
        self.figure: Optional[plt.Figure] = None
        self.result: dict = {}
        self.kw: dict = {}

    @property
    def projection(self):
        return 'cartesian'

    def _set_ylim(self, ax: plt.Axes, y_data: np.ndarray, log: bool) -> None:
        y_min = self.kw.get('y_min', 0.1)
        y_max = self.kw.get('y_max', np.max(y_data) ** 1.05 if log else np.max(y_data) * 1.05)
        ax.set_ylim(y_min, y_max)

    def _D_coeff_annotation(self, ax: plt.Axes, text: str, color: Any, idx: int = 0) -> plt.Text:
        """Place a per-group fit annotation, stacked in the bottom-right corner.

        MSD curves increase with lag, so the lower-right region is empty and
        keeps the annotations clear of the (upper-left) legend.
        """
        y = 0.97 - idx * 0.05
        return ax.text(
            0.03, 
            y, 
            text, 
            transform=ax.transAxes, 
            color=color,
            fontsize=8, 
            fontweight='bold',
            verticalalignment='top', 
            horizontalalignment='left',
            zorder=10
        )


class ColormeshMSD(_BaseMSD):

    def __call__(
        self,
        data: pl.DataFrame,
        category: Optional[dict[str, str | list[str]]] = None,
        *,
        line: Optional[Literal["mean", "median", "min-max"] | list[Literal["mean", "median", "min-max"]]] = ["mean", "median", "min-max"],
        bins: int = 25,
        log: bool = True,
        **kw,
    ) -> Optional[GraphFormatter]:
        """
        Plot MSD distribution across time lags (optionally with aggregation statistics) together with a supplementary chart showing the number of contributing tracks per time lag.

        Parameters
        ----------
        data : pl.DataFrame
            Spots DataFrame (output of `calc.spots`).
        category : dict[str, list], optional
            Selection of a category which's tracks' MSDs are to be plotted.
        line : any of {'mean', 'median', 'min-max'}, optional
            Aggregation statistic to compute for the MSDs in the selected category curve.
        log : bool, default True
            Use log-log axes. Required for the (`linear_fit`) model.
        D_coeff : bool, default True
            Controls whether the D̃ and α are annotated. Requires `linear_fit=True`.

            *additional keyword arguments:*

        weights : str, default 'tracks_contributing'
            Column name in `data` containing per-track weights for the fit.

        Returns
        -------
        Optional[GraphFormatter]
        """
        data = ensure_polars(data).clone() if data is not None else pl.DataFrame()

        self.kw = map_aliases(kw, self.ALIASES)

        if is_empty(data):
            _log("Input DataFrame is empty.", 
                 class_='EmptyDataError')
            return None

        if category:
            data = select_categories(data, category)

        # One row per time_lag, track_uid
        data = calc.equate(
            data,
            'timelags',
            subset=['MSD'],
            grouping_lvl='track_uid',
        )

        self.figure, (ax_h, ax_n) = plt.subplots(
            2, 1,
            sharex = True,
            layout="constrained",
            figsize = self.kw.get("figsize", (7, 6)),
            height_ratios = self.kw.get("height_ratios", [4, 1])
        )

        if not isinstance(line, list):
            line = [line]
        
        normalized_line = []
        for agg_stat in line:
            if agg_stat in {"min", "max"}:
                _log("Singular 'min' or 'max' lines are not supported.",
                     "Parse 'min-max' instead of 'min' or 'max' in <line> to disable this warning.",
                     class_='ValueWarning')
                agg_stat = "min-max"
            elif agg_stat not in {"mean", "median", "min-max", None}:
                _log(f"Invalid <aggregate> parameter: {line}."
                     "Accepted values are any of: 'mean', 'median', 'min-max'.",
                     class_='ValueError')
            if agg_stat is not None and agg_stat not in normalized_line:
                normalized_line.append(agg_stat)
        line = normalized_line

        agg = [pl.len().alias("n")]

        for stat in line:
            if stat == "min-max":
                agg.append(pl.col("MSD").min().alias("min"))
                agg.append(pl.col("MSD").max().alias("max"))
            else:
                agg.append(getattr(pl.col("MSD"), stat)().alias(stat))
            
        if "mean" not in line and self.kw.get("D_coeff", True):
            agg.append(getattr(pl.col("MSD"), "mean")().alias("mean"))
        
        stats = data.group_by("time_lag").agg(agg).sort("time_lag")

        lags = stats["time_lag"].to_numpy()
        totals = stats["n"].to_numpy()

        lag_edges = self._main_chart(
            ax_h,
            stats,
            lags,
            totals,
            data,
            line,
            bins,
            log
        )
        self._sup_chart(ax_n, lag_edges, totals)

        self.figure.set_facecolor(self.kw.get("backdrop", "white"))
        return GraphFormatter(self)


    def _main_chart(
        self, 
        ax: plt.Axes,
        stats: pl.DataFrame,
        lags: np.ndarray,
        totals: np.ndarray,
        data: pl.DataFrame,
        line: list[str],
        bins: int, 
        log: bool
    ) -> np.ndarray:
        x = np.log(lags) if log else lags

        midpts = (x[:-1] + x[1:]) / 2
        lag_edges = np.concatenate((
            [2 * x[0]  - midpts[0] ], 
            midpts, 
            [2 * x[-1] - midpts[-1]]
        ))
        if log:
            lag_edges = np.exp(lag_edges)

        spacing = np.geomspace if log else np.linspace
        msd_edges = spacing(
            float(data["MSD"].min()), 
            float(data["MSD"].max()), 
            bins + 1
        )

        counts, _, _ = np.histogram2d(
            data["time_lag"].to_numpy(), 
            data["MSD"].to_numpy(), 
            bins=[lag_edges, msd_edges]
        )
        fraction = counts / totals[:, None]

        cmap = retrieve_cmap(self.kw.get("color", "grey_r"))
        main_color = cmap.reversed()(0)

        ax.pcolormesh(
            lag_edges,
            msd_edges,
            np.ma.masked_equal(fraction, 0).T,
            cmap=cmap,
            shading="auto"
        )

        background = self.kw.get(
            "background",
            "black" if is_dark(cmap(0)) else "white"
        )
        ax.set_facecolor(background)
        dark_bg = is_dark(background)

        self._draw_lines(ax, stats, line, lags = lags, main_color = main_color, dark_bg = dark_bg)
        
        if log:
            ax.set_xscale("log")  # shared with ax_n
            ax.set_yscale("log")

        ax.set_title(
            self.kw.get("title", "MSD distribution per time lag"),
            color  = self.kw.get("text_color", "white" if dark_bg else "black"),
            weight = self.kw.get("title_weight", "bold")
        )
        ax.set_ylabel(
            f"MSD [{calc.get_units("MSD")}]",
            color  = self.kw.get("text_color", "white" if dark_bg else "black"),
            weight = self.kw.get("label_weight", "normal")
        )

        if line:
            legend_kw = self.kw.get('legend_kw', {})
            ax.legend(
                frameon = legend_kw.get('frameon', False),
                facecolor = legend_kw.get('facecolor', "none"),
                labelcolor = legend_kw.get('labelcolor', "white" if dark_bg else "black"),
                loc = legend_kw.get('loc', 'lower right' if log else 'center left')
            )

        self._set_ylim(ax, msd_edges, log)

        slope, intercept, _, _ = linear_model(lags, stats["mean"].to_numpy(), totals)
        D = diffusion_coefficient(slope)
        if self.kw.get('D_coeff', True) and log:
            self._D_coeff_annotation(ax, diffusion_coefficient_label(D), main_color)

        self.result = {
            'slope': slope,
            'intercept': intercept,
            'diffusion_coefficient': D
        }

        cbar = Cbar(cmap, vmin=fraction.min(), vmax=fraction.max())
        cbar_options = {**self.kw, 'label': 'Fraction of tracks'}
        cbar.add_to_ax(
            ax,
            placement=self.kw.get('cbar_placement', 'v-righttop'),
            **cbar_options,
        )
        return lag_edges


    def _draw_lines(self, ax: plt.Axes, stats: pl.DataFrame, line: list[str] | str, **local_kw):

        line = line.copy()
        line_kw = {}

        for i, l in enumerate(line):
            line_kw = {**self.kw.get(f"{l}_kw", line_kw)}
            if l == "min-max":
                line.insert(i + 1, "min")
                line.insert(i + 2, "max")
                continue

            match l:
                case "mean":
                    #19FFB6
                    color = line_kw.get("color", local_kw["main_color"])
                    lw = line_kw.get("lw", 2.5)
                    ls = line_kw.get("ls", "-")
                    z = 8
                case "median":
                    #1DB7FF #0E9FFF
                    color = line_kw.get("color", "#2798EF")
                    lw = line_kw.get("lw", 2.5)
                    ls = line_kw.get("ls", "-")
                    z = 7
                case "min" | "max":
                    #28B700
                    color = line_kw.get("color", "lightgrey" if local_kw.get("dark_bg", False) else "#242424")
                    lw = line_kw.get("lw", 1.0)
                    ls = line_kw.get("ls", "--")
                    z = 6
            
            drawstyle = local_kw.get(
                'drawstyle', 
                self.kw.get(
                    'drawstyle', 
                    'steps-pre'
                )
            )
            lbl = l if l not in {"min", "max"} else "min-max" if l == "min" else ""

            lags = local_kw.get("lags", stats["time_lag"].to_numpy())

            ax.plot(
                lags, 
                stats[l].to_numpy(), 
                drawstyle = drawstyle,
                color = color,
                label = lbl,
                lw = lw,
                ls = ls,
                zorder = z
            )


    def _sup_chart(
        self,
        ax: plt.Axes,
        edges: np.ndarray,
        height: np.ndarray,
    ):
        sup_chart_kw = self.kw.get('sup_chart_kw', {})
        hist_bckgrnd = sup_chart_kw.get("background", "#F8F8F8") 
        if self.kw.get("sup_chart", "bar") == "bar":
            ax.bar(
                edges[:-1], 
                height, 
                width=np.diff(edges), 
                align="edge",
                color=sup_chart_kw.get("color", "#808080"),
                edgecolor=sup_chart_kw.get("edgecolor", hist_bckgrnd), 
                linewidth=sup_chart_kw.get("linewidth", 0.3)
            )
        elif self.kw.get("sup_chart", "line") == "line":
            height = np.append(height, height[-1])
            ax.plot(
                edges,
                height,
                color=sup_chart_kw.get("color", "#676767"),
                linewidth=sup_chart_kw.get("linewidth", 2),
                drawstyle=sup_chart_kw.get('drawstyle', 'steps-post'),
                zorder = 4
            )
            ax.fill_between(
                edges,
                0,
                height,
                step='post',
                facecolor=sup_chart_kw.get("facecolor", 'none'),
                edgecolor=sup_chart_kw.get("color", '#676767'),
                hatch=sup_chart_kw.get("hatch", "/" * 6),
                zorder = 0
            )
        else:
            _log(f"Unsupported <sup_chart> option: {self.kw.get('sup_chart')}"
                    "<sup_chart> must be one of: 'bar', 'line'")

        ax.set_ylim(0, max(height) * 1.05)
        ax.set_facecolor(self.kw.get("facecolor", hist_bckgrnd))
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"Time lag [{calc.get_units('time_lag')}]")
        ax.set_ylabel("Tracks\ncontributing")

class LineMSD(_BaseMSD):

    def __call__(
        self,
        data: pl.DataFrame,
        categories: Optional[dict[str, str | list[str]]] = None,
        band: Optional[Literal['sd', 'sem', 'min-max', 'ci']] = None,
        *,
        log: bool = True,
        linear_fit: bool = True,
        **kw,
    ) -> Optional[GraphFormatter]:
        """Plot MSD versus time lag, optionally with a diffusion-coefficient fit.

        Parameters
        ----------
        data : pl.DataFrame
            Spots DataFrame (output of `calc.spots`).
        categories : dict[str, list], optional
            Category gate applied before plotting.
        band : {'sd', 'sem', 'min-max', 'ci'}, optional
            Dispersion band to draw around each MSD curve.
        log : bool, default False
            Use log-log axes. Required for the anomalous (`linear_fit`) model.
        linear_fit : bool, default False
            Fit a linear model using `np.polyfit` on log-log transformed MSD data. Requires `log=True`.

            *additional keyword arguments:*

        diffusion_coefficient : bool, default True
            Controls whether the D̃ and α are annotated. Requires `linear_fit=True`.
        weights : str, default 'tracks_contributing'
            Column name in `data` containing per-track weights for the fit.

        Returns
        -------
        Optional[GraphFormatter]
        """
        data = ensure_polars(data).clone() if data is not None else pl.DataFrame()

        self.kw = map_aliases(kw, self.ALIASES)

        if is_empty(data):
            _log("Input DataFrame is empty.", class_='EmptyDataError')
            return None
        
        if categories:
            data = select_categories(data, categories)

        # ---- compute MSD on call ----------
        required_cols = self._required_cols(band)
        data = calc.equate(
            data, 
            'timelags', 
            subset=required_cols,
            inferential_error = (band == 'sem'),
            bootstrap_ci = (band == 'ci'),
            grouping_lvl = self.kw.get('grouping_lvl', 'highest')
        )

        ax = self.kw.get('ax', None)
        if ax is None:
            self.figure, ax = plt.subplots(figsize=self.figsize)
            self.figure.patch.set_gid('pg:figure')
            ax.patch.set_gid('pg:canvas')

        if linear_fit and not log:
            _log("MSD linear model requires a log scale; <log> set to <True>.", class_='ValueWarning')
            log = True

        if log:
            ax.set_xscale('log')
            ax.set_yscale('log')

        group_keys = calc.category_columns(data, inverse=True)
        color_map = self._build_color_map(data, group_keys)

        self._set_axis_labels(ax)

        groups = [ (gdata[group_keys[-1]][0], gdata)
                   for gdata in data.partition_by(group_keys, maintain_order=True) ]

        # (label, color) per group, in draw order, for the tooltip's per-category
        # color controls. Each group's line is tagged pg:msd:c{idx} accordingly.
        self._categories: list[tuple[str, Any]] = []

        for idx, (name, gdata) in enumerate(groups):

            group_stamp, group_label = self._get_group_names(gdata, name, group_keys)

            gdata = gdata.sort('time_lag')

            x_data = gdata['time_lag'].to_numpy().astype(float)
            y_data = gdata['MSD'].to_numpy().astype(float)

            color = color_map.get(group_stamp)

            # ---- error band ------------------------------------------
            band_bottom, band_top = band_bounds(gdata, y_data, band)
            if band_bottom is not None:
                mask = np.isfinite(band_bottom) & np.isfinite(band_top)
                if np.any(mask):
                    band_artist = ax.fill_between(
                        x_data[mask], 
                        band_bottom[mask], 
                        band_top[mask],
                        color=color, 
                        alpha=self.kw.get('band_alpha', 0.15), 
                        zorder=2,
                        linewidth=0,
                    )
                    band_artist.set_gid(f'pg:msd-category-{idx}-band')

            # ---- plot MSD ------------------------------------------
            line = self.kw.get('line', '-')
            scatter = self.kw.get('scatter', None)
            if self.kw.get('scatter_fill', True) in (True, ' full', 'on'): 
                scatter_fill = 'full'
            else:
                scatter_fill = 'none'
            
            msd_lines = ax.plot(
                x_data, y_data, 
                marker     = 'none' if scatter in (False, None, 'none', 'off') else scatter, 
                linestyle  = 'none' if line in (False, None, 'none', 'off') else line,
                markersize = self.kw.get('scatter_size', 6), 
                linewidth  = self.kw.get('line_width', 1.5),
                fillstyle  = scatter_fill,
                alpha      = self.kw.get('alpha', 1.0),
                label      = group_label, color=color, zorder=5,
            )
            line_color = msd_lines[0].get_color()
            msd_lines[0].set_gid(f'pg:msd-category-{idx}-series-curve')
            self._categories.append((group_label, line_color))

            # ---- linear fit ------------------------------------------ 
            if linear_fit:
                weights = self.kw.get('weights', 'tracks_contributing')
                if weights not in (False, None, 'none', 'off'):
                    weights = gdata[weights].to_numpy().astype(float)
                else:
                    weights = None

                self._add_line_fit(ax, x_data, y_data, weights, line_color, idx, group_label)

        self._set_ylim(ax, data['MSD'].to_numpy().astype(float), log)
        
        self._style_axes(ax)

        if self.kw.get('nofigure', False):
            return
        plt.close(self.figure)
        return GraphFormatter(self)


    @property
    def figsize(self):
        """ Get the figure size (width, height). """
        return self.kw.get('figsize', (7, 5))


    def _required_cols(self, band: Optional[str] = None) -> list[str]:
        """Columns the plot needs; recompute via calc if any are missing."""
        required = ['MSD', self.kw.get('weights', 'tracks_contributing')]

        match band:
            case 'sd':
                required += ['MSD_sd']
            case 'sem':
                required += ['MSD_sem']
            case 'ci':
                ci_lvl = calc.get_ci_confidence(fmt='fraction')
                required += [f'MSD_ci{ci_lvl}_low', f'MSD_ci{ci_lvl}_high']
            case 'min-max':
                required += ['MSD_min', 'MSD_max']
            case _:
                pass
        
        return required


    def _build_color_map(self, data: pl.DataFrame, group_keys: list[str]) -> dict[Any, Any]:
        """One color per group, via the painter (or a supplied color_by)."""
        colors = paint(data, color_by = group_keys, color = self.kw.get('color', 'default'))
        return colors


    def _get_group_names(self, group_data: pl.DataFrame, name: str, group_keys: list[str]) -> tuple[str, str]:
        """ Return group names and legend labels for a given group. """
        group_stamp = '.'.join(f'{group_data[i][0]}' for i in group_keys)

        match self.kw.get('legend_names', 'full'):
            case 'full' | 'complete' | 'detailed':
                return group_stamp, group_stamp
            case 'last' | 'short':
                return group_stamp, name
            case _:
                _log(f"Unrecognized legend_names option '{self.kw.get('legend_names')}', defaulting to 'full'.", class_='ValueWarning')
                return group_stamp, group_stamp


    def _set_axis_labels(self, ax: plt.Axes) -> None:
        ax.set_xlabel(
            f"Time lag [{calc.get_units('time_point')}]", fontsize=11, labelpad=15
        ).set_gid('pg:xlabel')
        ax.set_ylabel(
            f"MSD [{calc.get_units('MSD')}]", fontsize=11, labelpad=15
        ).set_gid('pg:ylabel')


    def _style_axes(self, ax: plt.Axes) -> None:
        ax.set_title(
            self.kw.get('title', 'MSD mean per time lag'),
            color=self.kw.get('text_color', 'black'),
            fontsize=self.kw.get('title_fontsize', 14),
            fontweight=self.kw.get('title_fontweight', 'bold'),
        ).set_gid('pg:title')

        if self.kw.get('grid', True):
            ax.grid(
                True,
                which='both',
                color=self.kw.get('grid_color', 'whitesmoke'),
                linewidth=self.kw.get('grid_lw', 0.8),
                zorder=0,
            )
            for grid_line in (*ax.get_xgridlines(), *ax.get_ygridlines()):
                grid_line.set_gid('pg:grid')

        handles, _ = ax.get_legend_handles_labels()
        if handles:
            legend_kw = self.kw.get(
                'legend_kw', 
                {
                    'frameon': False,
                    'loc': 'lower right' if self.kw.get('log', False) else 'center left'
                }
            )
            legend = ax.legend(
                frameon=legend_kw.get('frameon', False),
                loc=legend_kw.get('loc', 'lower right')
            )
            for idx, legend_line in enumerate(legend.get_lines()):
                legend_line.set_gid(f'pg:msd-category-{idx}-series-legend')

        if self.figure is not None:
            self.figure.set_facecolor(self.kw.get('fig_background', 'white'))


    @property
    def style_payload(self) -> dict[str, Any]:
        gids: dict[str, dict[str, Any]] = {}
        has_scatter = self.kw.get('scatter') not in (False, None, 'none', 'off')
        for idx, (label, color) in enumerate(self._categories):
            series_id = f'msd-category-{idx}-series-'
            gids[series_id] = {
                'type': 'msd_category',
                'label': f'MSD: {label}',
                'color': GraphFormatter.qualitative_colors([(label, color)], indices=[0]),
                'values': {},
            }
            matching_color = {**GraphFormatter.matching_colors(series_id), 'indices': [0]}
            gids[f'msd-category-{idx}-band'] = {
                'type': 'background',
                'label': f'MSD band: {label}',
                'color': matching_color,
            }
            gids[f'msd-category-{idx}-fit'] = {
                'type': 'msd_fit',
                'label': f'Fit: {label}',
                'color': matching_color,
                'values': {},
            }
            gids[f'msd-category-{idx}-diffusion'] = {
                'type': 'background',
                'label': f'Diffusion coefficient: {label}',
                'color': matching_color,
            }

        has_line = self.kw.get('line', '-') not in (False, None, 'none', 'off')
        line_targets = (
            [
                f'msd-category-{idx}-series-{artist}'
                for idx in range(len(self._categories))
                for artist in ('curve', 'legend')
            ]
            if has_line else []
        )
        fit_targets = [
            f'msd-category-{idx}-fit'
            for idx, (label, _) in enumerate(self._categories)
            if label in self.result
        ]
        shared_controls = []
        if line_targets:
            shared_controls.append({
                'key': 'width',
                'label': 'Line width',
                'value': float(self.kw.get('line_width', 1.5)),
                'min': 0,
                'max': 5,
                'step': 0.1,
                'targets': line_targets,
                'apply': 'line_width',
            })
        if fit_targets:
            shared_controls.append({
                'key': 'fit_width',
                'label': 'Fit line width',
                'value': float(self.kw.get('fit_line_width', 1.5)),
                'min': 0,
                'max': 5,
                'step': 0.1,
                'targets': fit_targets,
                'apply': 'line_width',
            })
        if has_scatter:
            shared_controls.append({
                'key': 'size',
                'label': 'Scatter size',
                'value': 1.0,
                'min': 0.25,
                'max': 3,
                'step': 0.25,
                'targets': [
                    f'msd-category-{idx}-series-curve'
                    for idx in range(len(self._categories))
                ],
                'apply': 'scatter_size',
            })

        gids['grid'] = {
            'type': 'grid',
            'label': 'Grid',
            'color': GraphFormatter.uniform_colors(self.kw.get('grid_color', 'whitesmoke')),
            'values': {'width': float(self.kw.get('grid_lw', 0.8))},
        }
        return {'gid': gids, 'shared_controls': shared_controls}


    def _add_line_fit(self, ax, x_data, y_data, weights, line_color, idx, group_label):

        slope, intercept, D, x_fit, y_fit = linear_fit(x_data, y_data, weights, label = group_label)

        fit_line = ax.plot(
            x_fit, y_fit, 
            linestyle = self.kw.get('fit_line_style', '-.'), 
            linewidth = self.kw.get('fit_line_width', 1.5), 
            alpha     = self.kw.get('fit_alpha', 1),
            color     = line_color,
            zorder    = 7, 
        )[0]
        fit_line.set_gid(f'pg:msd-category-{idx}-fit')

        sig_figs = self.kw.get('roundresult', 4)
        self.result[group_label] = {
            'slope': round_to_sigfigs(slope, sig_figs),
            'intercept': round_to_sigfigs(intercept, sig_figs),
            'diffusion_coefficient': round_to_sigfigs(D, sig_figs)
        }

        if self.kw.get('diffusion_coefficient', True):
            annotation = self._D_coeff_annotation(ax, diffusion_coefficient_label(D), line_color, idx)
            annotation.set_gid(f'pg:msd-category-{idx}-diffusion')



class TurningAngles:

    def __call__(
        data: pl.DataFrame,
        *,
        grouping_lvl: Literal['highest', 'lowest'] | str | int = 'highest',
        angle_range: int = 15,
        tlag_range: int = 1,
        cmap: str = "plasma",
        **kw,
    ) -> Optional[plt.Figure]:
        """Plot mean directional change (turning angle) over time lags as a colormesh.

        Directional-change statistics are computed on call via :class:`calc`.
        """
        text_color = kw.get('text_color', 'black')
        title = kw.get('title', '')

        fig, ax = plt.subplots(figsize=kw.get('figsize', (6, 6)))

        # engine = calc(cat_descr=True, cat_descr_err=True, cat_infer_err=False)
        data = calc.timelags(
            data,
            subset=['directional_change'],
            grouping_lvl=grouping_lvl,
        )

        if is_empty(data) or 'directional_change_mean' not in data.columns:
            return None

        lags = np.sort(data['time_lag'].unique().to_numpy())
        if lags.size < 2:
            return None

        tlag_range = lags[1] - lags[0]

        # One "sample" per group per lag.
        hierarchy = calc.DEFAULT_CATEGORIES
        group_key = next((c for c in reversed(hierarchy) if c in data.columns), None)
        n = data[group_key].n_unique() if group_key else 1

        xvals = data['directional_change_mean'].to_numpy().astype(float)
        yvals = data['time_lag'].to_numpy().astype(float)

        x_bins = np.arange(0, 181, angle_range)
        y_bins = np.arange(0, lags.max() + tlag_range, tlag_range)

        H, xe, ye = np.histogram2d(xvals, yvals, bins=[x_bins, y_bins])

        pcm = ax.pcolormesh(
            xe, ye, H.T / max(n, 1),
            cmap=cmap, shading='auto',
            norm=Normalize(vmin=0, vmax=np.nanmax(H / max(n, 1)) or 1.0),
        )

        ax.set_xlabel(f"Mean directional change [°]", color=text_color)
        ax.set_ylabel(f"Time lag [{calc.metadata['timeunits']}]", color=text_color)
        ax.tick_params(colors=text_color, width=0.5)
        ax.grid(False)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(text_color)
            spine.set_linewidth(0.5)

        ax.set_title(title, color=text_color)

        if kw.get('strip_background', True):
            fig.set_facecolor('none')

        cbar = plt.colorbar(pcm, ax=ax, aspect=25, pad=0.04)
        cbar.set_label('Fraction of groups', color=text_color)
        cbar.ax.tick_params(colors=text_color, width=0.5)
        for spine in cbar.ax.spines.values():
            spine.set_color(text_color)
            spine.set_linewidth(0.5)

        return fig



plot_msd = LineMSD()