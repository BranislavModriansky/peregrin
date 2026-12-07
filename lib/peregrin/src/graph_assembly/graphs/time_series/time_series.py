from __future__ import annotations

from matplotlib import lines
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from typing import Optional, Literal, Any

from ...formatter import GraphFormatter
from ...painter import paint

from ....messages import log
from ....utils import ensure_polars, is_empty, get_aliases
from ....data_handling import filter_categories
from ....data_compute import calc

import warnings


class TimeSeries:

    ALIASES = {
        'grouping_level': ['grouping', 'groupby', 'group_by'],
        'fig_size': ['figsize', 'figure_size'],
        'color_by': ['colour_by', 'colorby', 'colourby'],
        'color': ['colour'],
    }


    def __init__(self):
        self._figure = None


    def plot(
        self,
        data: pl.DataFrame,
        metric: str = 'speed',
        stat: str = 'mean',
        categories: Optional[dict[str, list]] = None,
        band: Optional[Literal['sd', 'sem', 'min-max', 'ci']] = None,
        **kw,
    ) -> plt.Figure:

        data = ensure_polars(data).clone()
        if is_empty(data):
            log('Input data is empty.', class_='EmptyDataError')
            return

        self.kw = get_aliases(kw, self.ALIASES)

        if categories:
            data = filter_categories(data, categories)

        self.x_col = self.kw.get('x', 'time_point')
        self.y_col = f'{metric}_{stat}'
        if not all(col in data.columns for col in self._required_cols(band)):

        data = calc.equate(
            data, 
            'timepoints', 
            subset = metric,
            grouping_level = self.kw.get('grouping_level', 'highest'),
            inferative_error = (band == 'sem'),
            bootstrap_ci = (band == 'ci'),
            ci_confidence = self.kw.get('ci_confidence', None),
            bootstrap_resamples = self.kw.get('bootstrap_resamples', 500),
            bootstrap_ci_method = self.kw.get('bootstrap_ci_method', None),
            ci_statistic = self.kw.get('ci_statistic', None),
        )
            # data = self._compute_series(data, metric, band)

        # If nothing could be computed, return an empty figure.
        self._figure, ax = plt.subplots(figsize=self.kw.get('fig_size', (6, 5)))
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

            gdata = gdata.sort(self.x_col)

            x_data = gdata[self.x_col].to_numpy().astype(float)
            y_data = gdata[self.y_col].to_numpy().astype(float)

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

        self._set_ylim(ax, data[self.y_col].to_numpy().astype(float))
        self._style_axes(ax)

        return GraphFormatter(self)


    def _compute_series(self, data: pl.DataFrame, metric: str, band: str | None) -> pl.DataFrame:
        """ Compute ts (+ requested error statistics) from spot data via calc. """
        return calc.timepoints(
            data,
            subset = metric,
            grouping_level = self.kw.get('grouping_level', 'highest'),
            inferative_error = (band == 'sem'),
            bootstrap_ci = (band == 'ci'),
            ci_confidence = self.kw.get('ci_confidence', None),
            bootstrap_resamples = self.kw.get('bootstrap_resamples', 500),
            bootstrap_ci_method = self.kw.get('bootstrap_ci_method', None),
            ci_statistic = self.kw.get('ci_statistic', None),
        )


    def _required_cols(self, band: Optional[str] = None) -> list[str]:
        """ Columns the plot needs; recompute via calc if any are missing. """
        required = [self.y_col, self.x_col]

        self._ci_confidence = calc.ci_confidence
        if self._ci_confidence <= 1:
            self._ci_confidence = self._ci_confidence * 100
        self._ci_confidence = int(round(self._ci_confidence))

        match band:
            case 'sd':
                required += [f'{self.y_col}_sd']
            case 'sem':
                required += [f'{self.y_col}_sem']
            case 'ci':
                required += [f'{self.y_col}_ci{self._ci_confidence}_low', f'{self.y_col}_ci{self._ci_confidence}_high']
            case 'min-max':
                required += [f'{self.y_col}_min', f'{self.y_col}_max']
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
                low  = gdata[f'{metric}_{stat}_ci{self._ci_confidence}_low'].to_numpy().astype(float)
                high = gdata[f'{metric}_{stat}_ci{self._ci_confidence}_high'].to_numpy().astype(float)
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


plot_ts = TimeSeries().plot