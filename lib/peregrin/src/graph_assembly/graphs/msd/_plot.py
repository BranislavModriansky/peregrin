from __future__ import annotations

from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from typing import Optional, Literal, Any

from ._stats import diffusion_coefficient_label, linear_fit, diffusion_coefficient, band_bounds

from ...formatter import GraphFormatter
from ...painter import paint

from ....messages import log as _log  # log is recognized as a parameter for the logarithmic scale
from ....utils import ensure_polars, is_empty, get_aliases, round_to_sigfigs
from ....data_compute import calc
from ....data_handling import filter_categories



class MSD:

    # Constants for color adjustments in linear fits
    SATURATION_SCALE = 0.7
    SATURATION_MIN = 0.02
    SATURATION_MAX = 1.0
    BRIGHTNESS_SCALE = 0.8
    BRIGHTNESS_MIN = 0.06

    ALIASES = {
        'grouping_level': ['grouping', 'groupby', 'group_by', 'group_level', 'groupby_level'],
        'fig_size': ['figsize', 'figure_size'],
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
        'no_figure': ['no_fig']
    }

    def __init__(self):
        self.figure: Optional[plt.Figure] = None
        self.result: Optional[dict] = None

    def __call__(
        self,
        data: pl.DataFrame,
        categories: Optional[dict[str, list]] = None,
        band: Optional[Literal['sd', 'sem', 'min-max', 'ci']] = None,
        *,
        log: bool = False,
        linear_fit: bool = False,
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

        self.kw = get_aliases(kw, self.ALIASES)

        self.result = {}
        self.figure = None

        if is_empty(data):
            _log("Input DataFrame is empty.", class_='EmptyDataError')
        
        if categories:
            data = filter_categories(data, categories)

        # ---- compute MSD on call ----------
        required_cols = self._required_cols(band)
        data = calc.equate(
            data, 
            'timelags', 
            subset=required_cols,
            inferential_error = (band == 'sem'),
            bootstrap_ci = (band == 'ci')
        )

        ax = self.kw.get('ax', None)
        if ax is None:
            self.figure, ax = plt.subplots(figsize=self.kw.get('fig_size', (6, 5)))
            self.figure.patch.set_gid('pg:figure')
            ax.patch.set_gid('pg:canvas')

        if linear_fit and not log:
            _log("MSD linear model requires a log scale; <log> set to <True>.", class_='ValueWarning')
            log = True

        if log:
            ax.set_xscale('log')
            ax.set_yscale('log')

        group_keys = [c for c in calc.DEFAULT_CATEGORIES if c in data.columns][::-1]  # Reverse the order to prioritize the highest-level grouping keys first.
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

        if self.kw.get('no_figure', False):
            return
        return GraphFormatter(self)


    @property
    def projection(self):
        return 'cartesian'


    # Computation
    # ------------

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


    # Colors
    # -------

    def _build_color_map(self, data: pl.DataFrame, group_keys: list[str]) -> dict[Any, Any]:
        """One color per group, via the painter (or a supplied color_by)."""
        colors = paint(data, color_by = group_keys, color = self.kw.get('color', 'default'))
        return colors

    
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
                _log(f"Unrecognized legend_names option '{self.kw.get('legend_names')}', defaulting to 'full'.", class_='ValueWarning')
                return group_stamp, group_stamp


    def _set_axis_labels(self, ax: plt.Axes) -> None:
        ax.set_xlabel(
            f"Time lag [{calc.metadata['timeunits']}²]", fontsize=11, labelpad=15
        ).set_gid('pg:xlabel')
        ax.set_ylabel(
            f"MSD [{calc.metadata['spatialunits']}²]", fontsize=11, labelpad=15
        ).set_gid('pg:ylabel')


    def _set_ylim(self, ax: plt.Axes, y_vals: np.ndarray, log: bool) -> None:
        if log:
            return
        finite = y_vals[np.isfinite(y_vals)]
        if finite.size == 0:
            return
        miny, maxy = float(np.min(finite)), float(np.max(finite))
        lower = miny - 0.5 * abs(miny)
        upper = maxy + 0.05 * abs(maxy) if maxy != 0 else 1.0
        ax.set_ylim(lower, upper)


    def _style_axes(self, ax: plt.Axes) -> None:
        ax.set_title(
            self.kw.get('title', 'Mean squared displacement'),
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


    # Linear fit
    # -----------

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
            self._annotate_fit(ax, idx, line_color, diffusion_coefficient_label(D))


    def _annotate_fit(self, ax: plt.Axes, idx: int, color: Any, text: str) -> None:
        """Place a per-group fit annotation, stacked in the bottom-right corner.

        MSD curves increase with lag, so the lower-right region is empty and
        keeps the annotations clear of the (upper-left) legend.
        """
        y = 0.03 + idx * 0.05
        annotation = ax.text(
            0.97, y, text, transform=ax.transAxes, color=color,
            fontsize=8, fontweight='bold',
            verticalalignment='bottom', horizontalalignment='right',
            zorder=8, alpha=1,
        )
        annotation.set_gid(f'pg:msd-category-{idx}-diffusion')



class TurnAngles:

    def __call__(
        data: pl.DataFrame,
        *,
        grouping_level: Literal['highest', 'lowest'] | str | int = 'highest',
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
            grouping_level=grouping_level,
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



plot_msd = MSD()