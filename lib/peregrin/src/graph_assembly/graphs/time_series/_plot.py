from __future__ import annotations

from matplotlib.colors import Colormap
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from typing import Optional, Literal, Any

from ...formatter import GraphFormatter
from ...painter import paint, retrieve_cmap, is_dark, Cbar

from ....messages import log
from ....utils import ensure_polars, is_empty, map_aliases
from ....computing import calculator as calc, select_categories


class _BaseTS:

    def __init__(self):
        self.kw = {}





class ColormeshTS(_BaseTS):


    ALIASES = {
        'grouping_lvl': ['grouping', 'groupby', 'group_by'],
        'figsize': ['figsize', 'figure_size'],
        'color_by': ['colour_by', 'colorby', 'colourby'],
        'color': ['colour'],
    }


    @property
    def figsize(self):
        return self.kw.get('figsize', (6, 5))

    @property
    def dpi(self):
        return self.kw.get('dpi', 100)


    def __call__(
        self, 
        data: pl.DataFrame,
        metric: str = 'instantaneous_speed',
        stat: Literal['mean', 'median', 'min', 'max', 'sd', 'var'] = 'mean',
        category: Optional[dict[str, list[str] | str]] = None,
        *,
        line: Optional[Literal['mean', 'median', 'min-max'] | list[Literal['mean', 'median', 'min-max']]] = ['mean', 'median', 'min-max'],
        bins: int = 25,
        **kw
    ):
        data = ensure_polars(data).clone()

        self.kw = map_aliases(kw, self.ALIASES)
        self._log = self.kw.get("log", False)

        if category:
            data = select_categories(data, category)

        x_col = self.kw.get('x', 'time_point')
        y_col = f"{metric}_{stat}"
        data = calc.equate(
            data,
            'timepoints',
            subset = ['tracks_contributing', metric],
            grouping_lvl = 'none'
        )

        self.figure, (ax_h, ax_n) = plt.subplots(
            2, 1,
            sharex = True,
            dpi = self.dpi,
            figsize = self.figsize,
            layout="constrained",
            height_ratios = self.kw.get("height_ratios", [4, 1])
        )

        if not isinstance(line, list):
            line = [line]

        stats = self._get_stats(data, line, x_col, y_col)

        x = stats[x_col].to_numpy()
        sample_counts = stats["n"].to_numpy()
        track_counts = stats["tracks_contributing"].to_numpy()

        x_edges, y_edges, fraction = self._get_hist_data(data, x, sample_counts, bins, x_col, y_col)


        self._main_chart(ax_h, line, stats, x_edges, y_edges, fraction, y_col, x_col, metric)
        self._sup_chart(ax_n, x_edges, track_counts, x_col)

        self.figure.set_facecolor(self.kw.get("backdrop", "white"))
        return GraphFormatter(self)
        
        


    def _main_chart(
        self, 
        ax: plt.Axes,
        line: list[str],
        stats: pl.DataFrame,
        x_edges: np.ndarray,
        y_edges: np.ndarray,
        fraction: np.ndarray,
        y_col: str,
        x_col: str,
        metric: str
    ) -> np.ndarray:
        
        cmap = retrieve_cmap(self.kw.get("color", "grey_r"))
        main_color = cmap.reversed()(0)
        
        ax.pcolormesh(
            x_edges,
            y_edges,
            np.ma.masked_equal(fraction, 0).T,
            cmap=cmap,
            shading="auto"
        )

        colormesh_kw = self.kw.get("colormesh_kw", {})
        background = colormesh_kw.get("background", "black" if is_dark(cmap(0)) else "white")

        ax.set_facecolor(background)
        dark_bg = is_dark(background)

        if line[0]:
            self._draw_lines(ax, stats, line, main_color = main_color, dark_bg = dark_bg, x_col = x_col)
        
        if self._log:
            ax.set_xscale("log")  # shared with ax_n
            ax.set_yscale("log")

        ax.set_title(
            self.kw.get("title", f"{y_col} distribution per {x_col}"),
            color  = self.kw.get("text_color", "white" if dark_bg else "black"),
            weight = self.kw.get("title_weight", "bold")
        )
        units = calc.get_units(metric)
        ax.set_ylabel(
            f"{y_col} " + f"[{units}]" if units != "" else "",
            color  = self.kw.get("text_color", "white" if dark_bg else "black"),
            weight = self.kw.get("label_weight", "normal")
        )
        # ax.set_ylim(y_edges[0], y_edges[-1])
        ax.set_ylim(calc.get_range(metric = metric, a = y_edges, shift_max = lambda x: x * 1.05))

        self._add_cbar(ax, cmap, fraction.min(), fraction.max())

        
    def _add_cbar(
        self, 
        ax: plt.Axes, 
        cmap: Colormap, 
        min: float, 
        max: float
    ) -> None:
        cbar = Cbar(cmap, vmin=min, vmax=max)
        cbar.add_to_ax(
            ax,
            placement=self.kw.get('cbar_placement', 'v-righttop'),
            **{**self.kw.get('cbar_kw', {}), 'label': 'Fraction of tracks'},
        )


    def _sup_chart(
        self,
        ax: plt.Axes,
        x_edges: np.ndarray,
        counts: np.ndarray,
        x_col: str
    ) -> None:
        sup_chart_kw = self.kw.get('sup_chart_kw', {})

        hist_bckgrnd = sup_chart_kw.get("background", "#F8F8F8")
        ax.set_facecolor(hist_bckgrnd)

        if self.kw.get("sup_chart", "bar") == "bar":
            ax.bar(
                x_edges[:-1], 
                counts, 
                width=np.diff(x_edges), 
                align="edge",
                color=sup_chart_kw.get("color", "#808080"),
                edgecolor=sup_chart_kw.get("edgecolor", hist_bckgrnd), 
                linewidth=sup_chart_kw.get("lw", 0.3)
            )
        elif self.kw.get("sup_chart", "line") == "line":
            counts = np.append(counts, counts[-1])
            ax.plot(
                x_edges,
                counts,
                color=sup_chart_kw.get("color", "#676767"),
                linewidth=sup_chart_kw.get("lw", 2),
                drawstyle='steps-post',
                zorder = 4
            )
            ax.fill_between(
                x_edges,
                0,
                counts,
                step='post',
                facecolor=sup_chart_kw.get("facecolor", 'none'),
                edgecolor=sup_chart_kw.get("color", '#676767'),
                hatch=sup_chart_kw.get("hatch", "/" * 6),
                zorder = 0
            )
        else:
            log(f"Unsupported <sup_chart> option: {self.kw.get('sup_chart')}"
                    "<sup_chart> must be one of: 'bar', 'line'")

        ax.set_ylim(0, max(counts) * 1.05)
        ax.tick_params(axis="y", length=0)
        units = calc.get_units(x_col)
        ax.set_xlabel(f"{x_col} " + f"[{units}]" if units != "" else "")
        ax.set_ylabel("Tracks\ncontributing")


    def _draw_lines(
        self, 
        ax: plt.Axes, 
        stats: pl.DataFrame, 
        line: list[str] | str,
        x_col: str,
        **local_kw
    ) -> None:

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
            
            drawstyle =self.kw.get('drawstyle', 'steps-post')
            lbl = l if l not in {"min", "max"} else "min-max" if l == "min" else ""

            ax.plot(
                stats[x_col].to_numpy(), 
                stats[l].to_numpy(), 
                drawstyle = drawstyle,
                color = color,
                label = lbl,
                lw = lw,
                ls = ls,
                zorder = z
            )

        legend_kw = self.kw.get('legend_kw', {})
        ax.legend(
            frameon = legend_kw.get('frameon', False),
            facecolor = legend_kw.get('facecolor', "none"),
            labelcolor = legend_kw.get('labelcolor', "white" if local_kw.get("dark_bg", False) else "black"),
            loc = legend_kw.get('loc', 'best')
        )




    def _get_hist_data(
        self,
        data: pl.DataFrame,
        x: np.ndarray,
        counts: np.ndarray,
        bins: int,
        x_col: str,
        y_col: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        midpts = (x[:-1] + x[1:]) / 2
        x_edges = np.concatenate((
            [2 * x[0]  - midpts[0] ], 
            midpts, 
            [2 * x[-1] - midpts[-1]]
        ))

        y_edges = np.linspace(
            float(data[y_col].min()), 
            float(data[y_col].max()), 
            bins + 1
        )

        H, _, _ = np.histogram2d(
            data[x_col].to_numpy(), 
            data[y_col].to_numpy(), 
            bins=[x_edges, y_edges]
        )
        fraction = H / counts[:, None]

        return x_edges, y_edges, fraction


    def _get_stats(
        self,
        data: pl.DataFrame,
        line: list[str],
        x_col: str,
        y_col: str,
    ) -> pl.DataFrame:
        normalized_line = []
        for agg_stat in line:
            if agg_stat in {"min", "max"}:
                log("Singular 'min' or 'max' lines are not supported.",
                     "Parse 'min-max' instead of 'min' or 'max' in <line> to disable this warning.",
                     class_='ValueWarning')
                agg_stat = "min-max"
            elif agg_stat not in {"mean", "median", "min-max", None}:
                log(f"Invalid <aggregate> parameter: {line}."
                     "Accepted values are any of: 'mean', 'median', 'min-max'.",
                     class_='ValueError')
            if agg_stat is not None and agg_stat not in normalized_line:
                normalized_line.append(agg_stat)
        line = normalized_line

        agg = [
            pl.len().alias("n"),
            pl.col("tracks_contributing").sum().alias("tracks_contributing"),
            pl.col(y_col).mean().alias("mean"),
        ]

        for stat in line:
            if stat == "mean":
                continue
            elif stat == "min-max":
                agg.append(pl.col(y_col).min().alias("min"))
                agg.append(pl.col(y_col).max().alias("max"))
            else:
                agg.append(getattr(pl.col(y_col), stat)().alias(stat))
        
        stats = data.group_by(x_col).agg(agg).sort(x_col)
        return stats







class LineTS(_BaseTS):

    ALIASES = {
        'grouping_lvl': ['grouping', 'groupby', 'group_by'],
        'figsize': ['figsize', 'figure_size'],
        'color_by': ['colour_by', 'colorby', 'colourby'],
        'color': ['colour'],
    }


    def __init__(self):
        self._figure = None


    def plot(
        self,
        data: pl.DataFrame,
        metric: str = 'speed',
        stat: Literal['mean', 'median', 'sum', 'min', 'max'] = 'mean',
        categories: Optional[dict[str, list]] = None,
        band: Optional[Literal['sd', 'sem', 'min-max', 'ci', 'var']] = None,
        **kw,
    ) -> plt.Figure:

        data = ensure_polars(data).clone()
        if is_empty(data):
            log('Input data is empty.', class_='EmptyDataError')
            return

        self.kw = map_aliases(kw, self.ALIASES)

        if categories:
            data = select_categories(data, categories)

        x_col = self.kw.get('x', 'time_point')
        y_col = f'{metric}_{stat}'
        data = calc.equate(
            data, 
            'timepoints', 
            subset = self._required_cols(x_col, y_col, band),
            grouping_lvl = self.kw.get('grouping_lvl', 'highest'),
            inferential_error = (band == 'sem'),
            bootstrap_ci = (band == 'ci'),
            ci_confidence = self.kw.get('ci_confidence', None),
            bootstrap_resamples = self.kw.get('bootstrap_resamples', 500),
            bootstrap_ci_method = self.kw.get('bootstrap_ci_method', None),
            ci_statistic = self.kw.get('ci_statistic', None),
        )

        # If nothing could be computed, return an empty figure.
        self._figure, ax = plt.subplots(figsize=self.kw.get('figsize', (6, 5)))
        self._figure.patch.set_gid('pg:figure')
        ax.patch.set_gid('pg:canvas')

        group_keys = [c for c in calc.DEFAULT_CATEGORIES if c in data.columns][::-1]  # Reverse the order to prioritize the highest-level grouping keys first.
        color_map = self._build_color_map(data, group_keys)

        self._set_axis_labels(ax)

        groups = [ (gdata[group_keys[-1]][0], gdata)
                    for gdata in data.partition_by(group_keys, maintain_order=True) ]

        self._categories: list[tuple[str, Any]] = []
        for idx, (name, gdata) in enumerate(groups):

            group_stamp, group_label = self._get_group_names(gdata, name, group_keys)

            gdata = gdata.sort(x_col)

            x_data = gdata[x_col].to_numpy().astype(float)
            y_data = gdata[y_col].to_numpy().astype(float)

            color = color_map.get(group_stamp)

            # ---- error band ------------------------------------------
            band_bottom, band_top = self._band_bounds(gdata, y_data, metric, stat, band)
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
                    band_artist.set_gid(f'pg:ts-category-{idx}-band')

            # ---- plot Series ------------------------------------------
            line = self.kw.get('line', '-')
            scatter = self.kw.get('scatter', None)
            if self.kw.get('scatter_fill', True) in (True, ' full', 'on'): 
                scatter_fill = 'full'
            else:
                scatter_fill = 'none'
            
            series = ax.plot(
                x_data, y_data, 
                marker     = 'none' if scatter in (False, None, 'none', 'off') else scatter, 
                linestyle  = 'none' if line in (False, None, 'none', 'off') else line,
                markersize = self.kw.get('scatter_size', 6), 
                linewidth  = self.kw.get('line_width', 1.5),
                fillstyle  = scatter_fill,
                alpha      = self.kw.get('alpha', 1.0),
                label      = group_label, color=color, zorder=5,
            )
            line_color = series[0].get_color()
            series[0].set_gid(f'pg:ts-category-{idx}-series-curve')
            self._categories.append((group_label, line_color))

        self._set_ylim(ax, data[y_col].to_numpy().astype(float))
        self._style_axes(ax)

        return GraphFormatter(self)


    def _required_cols(self, x: str, y: str, band: Optional[str] = None, **kw) -> list[str]:
        """ Columns the plot needs; recompute via calc if any are missing. """
        required = [x, y]

        match band:
            case 'sd':
                required += [f'{y}_sd']
            case 'sem':
                required += [f'{y}_sem']
            case 'ci':
                ci_lvl = calc.get_ci_confidence('percent', ci_confidence=self.kw.get('ci_confidence', None))
                required += [f'{y}_ci{ci_lvl}_low', f'{y}_ci{ci_lvl}_high']
            case 'min-max':
                required += [f'{y}_min', f'{y}_max']
            case _:
                pass
        
        return required


    def _build_color_map(self, data: pl.DataFrame, group_keys: list[str]) -> dict[Any, Any]:
        """One color per group, via the painter (or a supplied color_by)."""
        colors = paint(data, color_by = group_keys, color = self.kw.get('color', 'default'))
        return colors
    
    
    def _band_bounds(self, gdata: pl.DataFrame, y_data: np.ndarray, metric: str, stat: str, band: Optional[str]):
        """ Return (bottom, top) arrays for the error band, or (None, None). """
        match band:
            case None:
                return None, None
            case 'sd':
                err = gdata[f'{metric}_sd'].to_numpy().astype(float) / 2.0
                return np.maximum(y_data - err, 0.0), y_data + err
            case 'sem':
                err = gdata[f'{metric}_sem'].to_numpy().astype(float)
                return np.maximum(y_data - err, 0.0), y_data + err
            case 'min-max':
                min = gdata[f'{metric}_min'].to_numpy().astype(float)
                max = gdata[f'{metric}_max'].to_numpy().astype(float)
                return np.maximum(min, 0.0), max
            case 'ci':
                ci_lvl = calc.get_ci_confidence("percent", ci_confidence = self.kw.get("ci_confidence", None))
                low  = gdata[f'{metric}_{stat}_ci{ci_lvl}_low'].to_numpy().astype(float)
                high = gdata[f'{metric}_{stat}_ci{ci_lvl}_high'].to_numpy().astype(float)
                return np.maximum(low, 0.0), high
            case _:
                log(f"Unrecognized band: {band}. Must be one of 'sd', 'sem', 'min-max', 'ci', or None.",
                    fmt="warning")
        



    # Styling
    # --------

    def _get_group_names(self, group_data: pl.DataFrame, name: str, group_keys: list[str]) -> tuple[str, str]:
        """ Return group names and legend labels for a given group. """
        group_stamp = '.'.join(f'{group_data[i][0]}' for i in group_keys)

        match self.kw.get('legend_names', 'full'):
            case 'full' | 'complete' | 'detailed':
                return group_stamp, group_stamp
            case 'last' | 'short':
                return group_stamp, name
            case _:
                log(f"Unrecognized legend_names option '{self.kw.get('legend_names')}', defaulting to 'full'.", fmt="warning")
                return group_stamp, group_stamp


    def _set_axis_labels(self, ax: plt.Axes) -> None:
        ax.set_xlabel(
            f"Time point [{calc.metadata['timeunits']}]", fontsize=11, labelpad=15
        ).set_gid('pg:xlabel')
        y_label = self.y_col.split('_')
        y_label[0] = y_label[0].capitalize()
        ax.set_ylabel(
            f"{' '.join(y_label)} [{calc.metadata['spatialunits']} ⋅ {calc.metadata['timeunits']}⁻¹]", fontsize=11, labelpad=15
        ).set_gid('pg:ylabel')


    def _set_ylim(self, ax: plt.Axes, y_vals: np.ndarray) -> None:
        finite = y_vals[np.isfinite(y_vals)]
        if finite.size == 0:
            return
        miny, maxy = float(np.min(finite)), float(np.max(finite))
        lower = miny - 0.5 * abs(miny)
        upper = maxy + 0.05 * abs(maxy) if maxy != 0 else 1.0
        ax.set_ylim(lower, upper)


    def _style_axes(self, ax: plt.Axes) -> None:
        ax.set_title(
            self.kw.get('title', 'Time series'),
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

        borders = self.kw.get('borders', True)
        ax.spines['top'].set_visible(borders)
        ax.spines['right'].set_visible(borders)

        handles, _ = ax.get_legend_handles_labels()
        if handles:
            legend = ax.legend(frameon=False, loc='best')
            for idx, legend_line in enumerate(legend.get_lines()):
                legend_line.set_gid(f'pg:ts-category-{idx}-series-legend')

        self._figure.set_facecolor(self.kw.get('fig_background', 'white'))


    @property
    def style_payload(self) -> dict[str, Any]:
        gids: dict[str, dict[str, Any]] = {}
        has_scatter = self.kw.get('scatter') not in (False, None, 'none', 'off')
        for idx, (label, color) in enumerate(self._categories):
            series_id = f'ts-category-{idx}-series-'
            gids[series_id] = {
                'type': 'ts_category',
                'label': f'TS: {label}',
                'color': GraphFormatter.qualitative_colors([(label, color)], indices=[0]),
                'values': {},
            }
            matching_color = {**GraphFormatter.matching_colors(series_id), 'indices': [0]}
            gids[f'ts-category-{idx}-band'] = {
                'type': 'background',
                'label': f'TS band: {label}',
                'color': matching_color,
            }
            gids[f'ts-category-{idx}-fit'] = {
                'type': 'ts_fit',
                'label': f'Fit: {label}',
                'color': matching_color,
                'values': {},
            }
            gids[f'ts-category-{idx}-diffusion'] = {
                'type': 'background',
                'label': f'Diffusion coefficient: {label}',
                'color': matching_color,
            }

        has_line = self.kw.get('line', '-') not in (False, None, 'none', 'off')
        line_targets = (
            [
                f'ts-category-{idx}-series-{artist}'
                for idx in range(len(self._categories))
                for artist in ('curve', 'legend')
            ]
            if has_line else []
        )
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
        if has_scatter:
            shared_controls.append({
                'key': 'size',
                'label': 'Scatter size',
                'value': 1.0,
                'min': 0.25,
                'max': 3,
                'step': 0.25,
                'targets': [
                    f'ts-category-{idx}-series-curve'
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


    @property
    def figure(self) -> plt.Figure:
        return self._figure


plot_timeseries = LineTS().plot