from __future__ import annotations
from turtle import pd
from typing import *
from itertools import chain
from scipy.stats import gaussian_kde

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.lines as mlines

from .._tooltip_toolkit.formatter import GraphFormatter
from .._tooltip_toolkit.color_formats import matching, qualitative, uniform
from ..painter import paint

from ..._pckg_log import log
from ...data_handler.categorizer import categorize
from ...utils import is_empty, ensure_polars, get_aliases
from ...data_compute.data_frames import calc



class SuperPlots:

    ALIASES = {
        'fig_size': ['figsize', 'figure_size']
    }

    def __init__(self):
        self.result_ = None

    def boxplot(): ...

    def superviolins(
        self,
        data: pl.DataFrame,
        metric: str,
        stats: list[str] | str = ['median', 'iqr'],
        substats: list[str] | str = 'median',
        categories: Optional[dict[str, list]] = None,
        grouping_level: Literal['highest', 'lowest'] | str | int | list = 'highest',
        **kw
    ):
        data = ensure_polars(data).clone()
        if is_empty(data):
            log("Input DataFrame is empty.", level="error")
            return

        self.kw = get_aliases(kw, self.ALIASES)

        self.figure, ax = plt.subplots(figsize=self.kw.get('fig_size', (5, 5)))

        if categories:
            data = categorize(data, categories)

        if metric not in data.columns:
            if 'distance' not in data.columns:
                data = calc.spots(data)
            data = calc.tracks(data, subset = metric)

        group_keys = calc.get_grouping_level(data.columns, grouping_level)
        if not group_keys:
            raise ValueError("No category columns are available for superviolin grouping.")

        group_index = calc.DEFAULT_CATEGORIES.index(group_keys[0])
        subgroup_key = next(
            (key for key in reversed(calc.DEFAULT_CATEGORIES[:group_index]) if key in data.columns),
            group_keys[0],
        )
        subgroup_keys = list(dict.fromkeys([subgroup_key, *group_keys]))

        stats = (stats,) if isinstance(stats, str) else tuple(stats)
        substats = (substats,) if isinstance(substats, str) else tuple(substats)
        stats = tuple(dict.fromkeys('std' if stat.lower() == 'sd' else stat.lower() for stat in stats))
        substats = tuple(dict.fromkeys(stat.lower() for stat in substats))
        supported_stats = {'mean', 'median', 'std', 'iqr', 'sem', 'ci'}
        if unsupported := set(stats) - supported_stats:
            raise ValueError(f"Unsupported superviolin statistics: {sorted(unsupported)}.")
        if unsupported := set(substats) - {'mean', 'median'}:
            log(f"Unsupported subgroup statistics: {sorted(unsupported)}.", 
                "Only 'mean' and 'median' are supported.",
                level="error")

        group_stats, subgroup_stats = self._sv_get_statistics(
            data, metric, group_keys, subgroup_keys, stats
        )
        self.condition_stats = group_stats
        self.replicate_stats = subgroup_stats

        group_values = [
            tuple(values)
            for values in data.select(group_keys).unique(maintain_order=True).iter_rows()
        ]
        if len(group_keys) == 1 and categories and group_keys[0] in categories:
            requested_order = [(value,) for value in categories[group_keys[0]]]
            present_values = set(group_values)
            group_values = [value for value in requested_order if value in present_values] + [
                value for value in group_values if value not in requested_order
            ]

        subgroup_values = data[subgroup_key].drop_nulls().unique(maintain_order=True).to_list()
        colors = paint(data, color_by=subgroup_key, color=self.kw.get('color', 'tab10'))
        positions = [index * 1.25 for index in range(len(group_values))]
        labels = [
            str(values[0]) if len(values) == 1
            else ' / '.join(str(value) for value in values)
            for values in group_values
        ]
        orientation = self.kw.get('orient', 'v')
        legend_handles = []
        seen_legend_values = set()

        for position, values in zip(positions, group_values):
            group_data = self._sv_filter_rows(data, group_keys, values)
            y_values, densities = self._sv_compute_kde(
                group_data, metric, subgroup_key, subgroup_values, self.kw.get('bw')
            )
            if y_values is not None:
                handles = self._sv_draw_group(
                    ax,
                    position,
                    y_values,
                    densities,
                    subgroup_values,
                    subgroup_stats,
                    group_keys,
                    values,
                    subgroup_key,
                    colors,
                    substats,
                    seen_legend_values
                )
                legend_handles.extend(handles)

            self._sv_skeleton(
                group_stats, group_keys, values, ax, position, stats, self.kw
            )

        if orientation == 'v':
            ax.set_xticks(positions, labels=labels, rotation=345)
        else:
            ax.set_yticks(positions, labels=labels)

        if self.kw.get('legend', False) and legend_handles:
            ax.legend(handles=legend_handles, loc=self.kw.get('legend_loc', 'best'))

        # Cosmetics
        ax.set_title(self.kw.get('title', ''), fontsize=self.kw.get('title_fontsize', 14),
                     color=self.kw.get('text_color', 'black'), **self.kw.get('title_kwargs', {}))
        ax.set_xlabel(self.kw.get('xlabel'), fontsize=self.kw.get('label_fontsize', 12),
                      color=self.kw.get('text_color', 'black'), **self.kw.get('xlabel_kwargs', {}))
        ax.set_ylabel(self.kw.get('ylabel'), fontsize=self.kw.get('label_fontsize', 12),
                      color=self.kw.get('text_color', 'black'), **self.kw.get('ylabel_kwargs', {}))
        ax.tick_params(axis='y', **self.kw.get('ytickparams', {'length': 1, 'color': 'none'}))
        ax.tick_params(axis='x', **self.kw.get('xtickparams', {'length': 1, 'color': 'none'}))

        # ax.set_facecolor(self.kw.get('background', 'white'))
        # self.figure.set_facecolor(self.kw.get('figure_background', 'whitesmoke'))
        self.figure.tight_layout()

        if self.kw.get('grid', False):
            ax.grid(True, axis=self.kw.get('grid_axis', 'y'),
                    color=self.kw.get('grid_color', 'lightgrey'),
                    linewidth=self.kw.get('grid_linewidth', 1),
                    alpha=self.kw.get('grid_alpha', 0.25),
                    linestyle=self.kw.get('grid_linestyle', '-'))
        else:
            ax.grid(False)

        return GraphFormatter(self)

    superviolin = superviolins


    @staticmethod
    def _sv_filter_rows(data: pl.DataFrame, keys: list[str], values: tuple[Any, ...]) -> pl.DataFrame:
        condition = pl.lit(True)
        for key, value in zip(keys, values):
            condition = condition & (
                pl.col(key).is_null() if value is None else pl.col(key) == value
            )
        return data.filter(condition)


    def _sv_get_statistics(
        self,
        data: pl.DataFrame,
        metric: str,
        group_keys: list[str],
        subgroup_keys: list[str],
        stats: tuple[str, ...],
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
            exprs = (
                pl.col(metric).count().alias("count"),
                pl.col(metric).mean().alias("mean"),
                pl.col(metric).std().alias("std"),
                pl.col(metric).median().alias("median"),
                pl.col(metric).quantile(0.25).alias("q25"),
                pl.col(metric).quantile(0.75).alias("q75"),
                calc.pl_expr_sem(metric).alias("sem")
            )
            group_stats = data.group_by(group_keys, maintain_order=True).agg(*exprs)
            subgroup_stats = data.group_by(subgroup_keys, maintain_order=True).agg(*exprs)

            if 'ci' in stats:
                intervals = []
                for group in data.partition_by(group_keys, maintain_order=True):
                    intervals.append(calc.ci(
                        group[metric],
                        ci_confidence=self.kw.get('ci_confidence', calc.ci_confidence),
                        ci_statistic=self.kw.get('ci_statistic', calc.ci_statistic),
                        bootstrap_resamples=self.kw.get('bootstrap_resamples', calc.bootstrap_resamples),
                        bootstrap_ci_method=self.kw.get('bootstrap_ci_method', calc.bootstrap_ci_method),
                    ))
                group_stats = group_stats.with_columns(
                    pl.Series('ci_low', [interval[0] for interval in intervals], dtype=pl.Float64),
                    pl.Series('ci_high', [interval[1] for interval in intervals], dtype=pl.Float64),
                )

            return group_stats, subgroup_stats


    def hybrid(self, **kwargs) -> plt.Figure:

        if kwargs.get('error_type', 'sd') == 'std':
            kwargs['error_type'] = 'sd'

        fig, ax, kwargs = self._init_orientation(**kwargs)

        categories = self._spacing(kde=kwargs.get('kde', False))
        self.condition_stats, self.replicate_stats = self._get_statistics(categories, err_agg_stat=kwargs.get('error_type', 'sd'))

        palette = self._make_palette(use_stock_palette=kwargs.get('use_stock_palette', True), palette=kwargs.get('palette', 'tab10'))

        fwd_kwargs = {k: v for k, v in kwargs.items() if k not in ('palette',)}

        data_vals = self.data[self.statistic].dropna()
        if not data_vals.empty:
            data_min, data_max = data_vals.min(), data_vals.max()
            margin = (data_max - data_min) * 0.1 if data_max != data_min else 1
            if kwargs.get('orient', 'v') == 'v':
                ax.set_ylim(data_min - margin, data_max + margin)
                ax.set_xlim(-0.75, len(categories) - 0.25)
            else:
                ax.set_xlim(data_min - margin, data_max + margin)
                ax.set_ylim(-0.75, len(categories) - 0.25)
                

        if fwd_kwargs.get('scatter', True):
            if fwd_kwargs.get('scatter_style', 'sina') == 'sina':
                self._sina(ax, palette, categories, **fwd_kwargs)
            else:
                self._swarms(ax, palette, **fwd_kwargs)

        if fwd_kwargs.get('violins', True):
            self._violins(ax, **fwd_kwargs)

        if fwd_kwargs.get('kde', False):
            self._kdes(ax, palette, categories, **fwd_kwargs)

        if fwd_kwargs.get('skeleton', True):
            self._skeleton(ax, categories, **fwd_kwargs)

        if not self.monochrome:
            if fwd_kwargs.get('rep_means', True):
                self._rep_markers(ax, palette, stat='mean', **fwd_kwargs)

            if fwd_kwargs.get('rep_medians', True):
                self._rep_markers(ax, palette, stat='median', **fwd_kwargs)

        if fwd_kwargs.get('legend', True):
            self._legend(ax, palette, **fwd_kwargs)
        else:
            try:
                plt.legend().remove()
            except Exception:
                pass

        plt.title(fwd_kwargs.get('title', ''), fontsize=fwd_kwargs.get('title_fontsize', 14), color=fwd_kwargs.get('text_color', 'black'), **fwd_kwargs.get('title_kwargs', {}))
        plt.xlabel(fwd_kwargs.get('xlabel'), fontsize=fwd_kwargs.get('label_fontsize', 12), color=fwd_kwargs.get('text_color', 'black'), **fwd_kwargs.get('xlabel_kwargs', {}))
        plt.ylabel(fwd_kwargs.get('ylabel'), fontsize=fwd_kwargs.get('label_fontsize', 12), color=fwd_kwargs.get('text_color', 'black'), **fwd_kwargs.get('ylabel_kwargs', {}))
        sns.despine(top=fwd_kwargs.get('despine', True), right=fwd_kwargs.get('despine', True), bottom=False, left=False)
        plt.tick_params(axis='y', **fwd_kwargs.get('ytickparams', {}))
        plt.tick_params(axis='x', **fwd_kwargs.get('xtickparams', {}))

        ax.set_facecolor(fwd_kwargs.get('background', 'white'))
        fig.set_facecolor(fwd_kwargs.get('figure_background', 'whitesmoke'))
        fig.tight_layout()

        if fwd_kwargs.get('grid', False):
            plt.grid(True, axis=fwd_kwargs.get('grid_axis', 'y'), color=fwd_kwargs.get('grid_color', 'lightgrey'), linewidth=fwd_kwargs.get('grid_linewidth', 1), alpha=fwd_kwargs.get('grid_alpha', 0.25), linestyle=fwd_kwargs.get('grid_linestyle', '-'))
        else:
            plt.grid(False)
        
        return plt.gcf()

    def old_superviolins(self, **kwargs) -> plt.Figure:
        """
        Superviolin plot: KDE-stacked stripes per replicate within each condition,
        with skeleton summary stats overlay.

        kwargs
        ------
        orient : str
            'v' (vertical, default) or 'h' (horizontal).
        palette : str
            Stock qualitative palette name (default 'Accent').
        use_stock_palette : bool
            Use a stock palette (True) or build from assigned colors (False).
        bw : float | None
            KDE bandwidth (Scott's rule if None).
        total_width : float
            Half-width of each superviolin (default 0.8).
        outline_lw : float
            Outline linewidth of each superviolin (default 1).
        sep_lw : float
            Separating line width between replicate stripes (default 0).
        bullet_lw : float
            Replicate bullet outline width (default 0.75).
        bullet_size : int
            Replicate bullet size (default 5, internally scaled ×10).
        middle_vals : str
            Replicate central measure: 'mean' or 'median' (default 'mean').
        error_type : str
            Error bar method: 'sd', 'sem', or 'ci' (default 'sd').
        cond_mean : bool
            Show condition mean line (default True).
        cond_median : bool
            Show condition median line (default False).
        error : bool
            Show error bars (default True).
        legend : bool
            Show legend (default True).
        All other kwargs from hybrid (_init_orientation, _legend, _skeleton) are supported.
        """

        if kwargs.get('error_type', 'sd') == 'std':
            kwargs['error_type'] = 'sd'

        fig, ax, kwargs = self._init_orientation(**kwargs)

        categories = self.conditions  # no spacers for superviolins
        self.data['Condition'] = pd.Categorical(
            values=self.data['Condition'], categories=categories, ordered=True
        )

        self.condition_stats, self.replicate_stats = self._get_statistics(
            categories, err_agg_stat=kwargs.get('error_type', 'sd')
        )

        palette = self._make_palette(
            use_stock_palette=kwargs.get('use_stock_palette', True),
            palette=kwargs.get('palette', 'Accent')
        )

        # Build color list indexed by replicate order
        unique_reps = list(self.data['Replicate'].unique())
        colors = [palette.get(r, Painter().GenerateRandomColor()) for r in unique_reps]

        bw = kwargs.get('bw', None)
        total_width = kwargs.get('total_width', 0.8)
        outline_lw = kwargs.get('outline_lw', 1)
        sep_lw = kwargs.get('sep_lw', 0)
        bullet_lw = kwargs.get('bullet_lw', 0.75)
        bullet_size = kwargs.get('bullet_size', 5) * 10
        middle_vals = kwargs.get('middle_vals', 'mean').lower()
        rep_markers = kwargs.get('rep_markers', True)
        orient = kwargs.get('orient', 'v')

        # Compute KDE data for each condition
        subgroups = list(categories)
        subgroup_dict = {g: {"norm_wy": [], "px": []} for g in subgroups}
        self._sv_compute_kde(subgroups, unique_reps, subgroup_dict, bw)

        # Plot each condition's stacked stripes
        _on_legend = []
        tick_positions = []
        tick_labels = []

        for i, cond in enumerate(subgroups):
            axis_point = i * 2
            tick_positions.append(axis_point)
            tick_labels.append(cond)

            sub = self.data[self.data['Condition'] == cond]
            if sub.empty:
                continue

            mid_vals = sub.groupby('Replicate', as_index=False).agg(
                {self.statistic: middle_vals}
            )

            self._sv_single_subgroup(
                ax, cond, axis_point, mid_vals,
                unique_reps, subgroup_dict, colors,
                total_width=total_width, outline_lw=outline_lw,
                sep_lw=sep_lw, bullet_lw=bullet_lw,
                bullet_size=bullet_size, orient=orient,
                _on_legend=_on_legend, rep_markers=rep_markers
            )

        # Skeleton overlay — remap condition positions to 0,2,4,... scale
        # We build a temporary condition_stats aligned to the 0,2,4... x-axis
        self._sv_skeleton(
            ax, subgroups, tick_positions, kwargs
        )

        # Tick labels
        if orient == 'v':
            plt.xticks(tick_positions, tick_labels, rotation=345)
        else:
            plt.yticks(tick_positions, tick_labels, rotation=0)

        # Legend (reuses the shared _legend method)
        if kwargs.get('legend', True):
            kwargs_for_legend = {k: v for k, v in kwargs.items() if k != 'palette'}
            self._legend(ax, palette, **kwargs_for_legend)
        else:
            try:
                plt.legend().remove()
            except Exception:
                pass

        # Cosmetics
        plt.title(kwargs.get('title', ''), fontsize=kwargs.get('title_fontsize', 14),
                  color=kwargs.get('text_color', 'black'), **kwargs.get('title_kwargs', {}))
        plt.xlabel(kwargs.get('xlabel'), fontsize=kwargs.get('label_fontsize', 12),
                   color=kwargs.get('text_color', 'black'), **kwargs.get('xlabel_kwargs', {}))
        plt.ylabel(kwargs.get('ylabel'), fontsize=kwargs.get('label_fontsize', 12),
                   color=kwargs.get('text_color', 'black'), **kwargs.get('ylabel_kwargs', {}))
        sns.despine(top=kwargs.get('despine', True), right=kwargs.get('despine', True),
                    bottom=False, left=False)
        plt.tick_params(axis='y', **kwargs.get('ytickparams', {}))
        plt.tick_params(axis='x', **kwargs.get('xtickparams', {}))

        ax.set_facecolor(kwargs.get('background', 'white'))
        fig.set_facecolor(kwargs.get('figure_background', 'whitesmoke'))
        fig.tight_layout()

        if kwargs.get('grid', False):
            plt.grid(True, axis=kwargs.get('grid_axis', 'y'),
                     color=kwargs.get('grid_color', 'lightgrey'),
                     linewidth=kwargs.get('grid_linewidth', 1),
                     alpha=kwargs.get('grid_alpha', 0.25),
                     linestyle=kwargs.get('grid_linestyle', '-'))
        else:
            plt.grid(False)

        return plt.gcf()


    # ================================================================
    # SUPERVIOLINS — internal helpers
    # ================================================================

    def _sv_compute_kde(self, group_data, metric, subgroup_key, subgroup_values, bw):
        """Return aligned subgroup density contributions for one outer category."""
        subgroup_data = {}
        finite_values = []
        for subgroup in subgroup_values:
            values = np.asarray(
                group_data.filter(pl.col(subgroup_key) == subgroup)[metric].drop_nulls().to_list(),
                dtype=float,
            )
            values = values[np.isfinite(values)]
            if values.size:
                subgroup_data[subgroup] = values
                finite_values.extend(values.tolist())

        if not finite_values:
            return None, {}

        finite_values = np.asarray(finite_values, dtype=float)
        value_min = float(np.min(finite_values))
        value_max = float(np.max(finite_values))
        value_range = value_max - value_min
        scale = max(abs(value_min), abs(value_max), 1.0)
        margin = value_range * 0.05 if value_range else scale * 0.05
        metric_values = np.linspace(value_min - margin, value_max + margin, 256)
        bandwidth_fallback = max(value_range * 0.02, scale * 1e-3)

        weighted_densities = {}
        sample_count = sum(values.size for values in subgroup_data.values())
        for subgroup, values in subgroup_data.items():
            if values.size > 1 and np.ptp(values) > 0:
                try:
                    density = gaussian_kde(values, bw_method=bw).evaluate(metric_values)
                except np.linalg.LinAlgError:
                    density = None
            else:
                density = None

            if density is None:
                z = (metric_values[:, None] - values[None, :]) / bandwidth_fallback
                density = np.exp(-0.5 * z**2).mean(axis=1)
                density /= bandwidth_fallback * np.sqrt(2 * np.pi)

            weighted_densities[subgroup] = density * (values.size / sample_count)

        return metric_values, weighted_densities


    def _sv_draw_group(
        self,
        ax,
        position,
        metric_values,
        densities,
        subgroup_values,
        subgroup_stats,
        group_keys,
        group_values,
        subgroup_key,
        colors,
        substats,
        seen_legend_values,
    ):
        """Draw one parent violin as adjacent, colored subgroup density bands."""
        orientation = self.kw.get('orientation', 'v')
        violin_kw = self.kw.get('violin_kw', {})
        violin_lw = violin_kw.get('lw', 1)


        total_density = np.sum(list(densities.values()), axis=0)
        maximum = float(np.max(total_density))
        if not np.isfinite(maximum) or maximum <= 0:
            return []

        half_width = self.kw.get('total_width', 0.8) / 2
        left_edge = -half_width * total_density / maximum
        boundary = left_edge.copy()
        legend_handles = []

        for subgroup in subgroup_values:
            density = densities.get(subgroup)
            if density is None:
                continue

            right_edge = boundary + 2 * half_width * density / maximum
            label = str(subgroup) if subgroup not in seen_legend_values else '_nolegend_'
            artist = ax.fill_betweenx(
                metric_values,
                position + boundary,
                position + right_edge,
                facecolor=colors[subgroup],
                edgecolor='black',
                linewidth=violin_lw,
                label=label,
                zorder=2,
            )
            x_pos, y_pos = (position + right_edge, metric_values) if orientation == 'v' else (metric_values, position + right_edge)
            ax.plot(
                x_pos, 
                y_pos, 
                color='black',
                linewidth=violin_lw, 
                zorder=3
            )

            if subgroup not in seen_legend_values:
                legend_handles.append(artist)
                seen_legend_values.add(subgroup)

            if self.kw.get('rep_markers', True):
                stats_row = self._sv_filter_rows(
                    subgroup_stats,
                    [*group_keys, subgroup_key],
                    (*group_values, subgroup),
                )
                if not is_empty(stats_row):
                    for stat in substats:
                        value = stats_row[stat][0]
                        if value is None or not np.isfinite(value):
                            continue
                        index = int(np.argmin(np.abs(metric_values - value)))
                        marker_position = position + (boundary[index] + right_edge[index]) / 2
                        x_pos, y_pos = (marker_position, value) if orientation == 'v' else (value, marker_position)
                        
                        ax.scatter(
                            x_pos,
                            y_pos, 
                            facecolors="#00000020",
                            edgecolors='black', 
                            linewidth=self.kw.get('bullet_lw', 1.5), 
                            zorder=10,
                            marker={'mean': 'o', 'median': 'D'}[stat], 
                            s=self.kw.get('bullet_size', 7) * 10,
                        )

            boundary = right_edge

        outer_width = half_width * total_density / maximum
        if orientation == 'v':
            ax.plot(position - outer_width, metric_values, color='black',
                    linewidth=violin_lw, zorder=4)
            ax.plot(position + outer_width, metric_values, color='black',
                    linewidth=violin_lw, zorder=4)
        else:
            ax.plot(metric_values, position - outer_width, color='black',
                    linewidth=violin_lw, zorder=4)
            ax.plot(metric_values, position + outer_width, color='black',
                    linewidth=violin_lw, zorder=4)

        return legend_handles


    def _sv_skeleton(self, group_stats, group_keys, group_values, ax, position, stats, kwargs):
        """Draw selected parent-level summary statistics over a superviolin."""
        skeleton_kw = self.kw.get('skeleton_kw', {})
        skeleton_color = skeleton_kw.get('color', 'black')
        skeleton_lw = skeleton_kw.get('lw', 2)

        skeleton_mean_kw = skeleton_kw.get('mean', {})
        if 'color' not in skeleton_mean_kw:
            skeleton_mean_kw['color'] = skeleton_color
        if 'lw' not in skeleton_mean_kw:
            skeleton_mean_kw['lw'] = skeleton_lw
        if 'ls' not in skeleton_mean_kw:
            skeleton_mean_kw['ls'] = '-'
        if 'span' not in skeleton_mean_kw:
            skeleton_mean_kw['span'] = 4

        skeleton_median_kw = skeleton_kw.get('median', {})
        if 'color' not in skeleton_median_kw:
            skeleton_median_kw['color'] = skeleton_color
        if 'lw' not in skeleton_median_kw:
            skeleton_median_kw['lw'] = skeleton_lw
        if 'ls' not in skeleton_median_kw:
            skeleton_median_kw['ls'] = (0, (5, 1))
        if 'span' not in skeleton_median_kw:
            skeleton_median_kw['span'] = 2

        errorbar_kw = self.kw.get('errorbar_kw', {})
        if 'color' not in errorbar_kw:
            errorbar_kw['color'] = skeleton_color
        if 'lw' not in errorbar_kw:
            errorbar_kw['lw'] = skeleton_lw
        if 'span' not in errorbar_kw:
            errorbar_kw['span'] = 1
        errorbar_kw['span'] = errorbar_kw['span'] / 20

        skeleton_mean_kw['span'] = skeleton_mean_kw['span'] / 20
        skeleton_median_kw['span'] = skeleton_median_kw['span'] / 20


        row = self._sv_filter_rows(group_stats, group_keys, group_values)
        if is_empty(row):
            return

        values = row.row(0, named=True)
        orientation = kwargs.get('orientation', 'v')

        if 'mean' in stats and kwargs.get('mean', True) and np.isfinite(values['mean']):
            y_pos, l, r = (
                values['mean'], 
                position - skeleton_mean_kw['span'], 
                position + skeleton_mean_kw['span']
            )
            bullet_args = {
                'y': y_pos,
                'xmin': l,
                'xmax': r,
                'lw': skeleton_mean_kw['lw'],
                'color':  skeleton_mean_kw['color'],
                'ls': skeleton_mean_kw['ls'],
                'zorder': 20
            }
            if orientation == 'v':
                ax.hlines(
                    **bullet_args
                )
            else:
                bullet_args['x'] = bullet_args.pop('y')
                bullet_args['ymin'] = bullet_args.pop('xmin')
                bullet_args['ymax'] = bullet_args.pop('xmax')
                ax.vlines(
                    **bullet_args
                )
            
        if 'median' in stats and kwargs.get('median', True) and np.isfinite(values['median']):
            y_pos, l, r = (
                values['median'], 
                position - skeleton_median_kw['span'], 
                position + skeleton_median_kw['span']
            )
            bullet_args = {
                'y': y_pos,
                'xmin': l,
                'xmax': r,
                'lw': skeleton_median_kw['lw'],
                'color':  skeleton_median_kw['color'],
                'ls': skeleton_median_kw['ls'],
                'zorder': 20
            }
            if orientation == 'v':
                ax.hlines(
                    **bullet_args
                )
            else:
                bullet_args['x'] = bullet_args.pop('y')
                bullet_args['ymin'] = bullet_args.pop('xmin')
                bullet_args['ymax'] = bullet_args.pop('xmax')
                ax.vlines(
                    **bullet_args
                )

        interval_stats = [stat for stat in stats if stat in ('std', 'sem', 'iqr', 'ci')]
        if not kwargs.get('error', True) or not interval_stats:
            return

        if len(interval_stats) == 1:
            offsets = [0.0]
        else:
            offsets = np.linspace(-0.12, 0.12, len(interval_stats))
        cap_span = kwargs.get('errorbar_capsize_span', kwargs.get('total_width', 0.8) / 9)

        for stat, offset in zip(interval_stats, offsets):
            if stat == 'iqr':
                lower, upper = values['q25'], values['q75']
            elif stat == 'ci':
                lower, upper = values.get('ci_low', np.nan), values.get('ci_high', np.nan)
            else:
                center = values['mean']
                spread = values[stat]
                lower, upper = center - spread, center + spread

            if not np.isfinite(lower) or not np.isfinite(upper):
                continue
            err_pos = position + offset
            line_args = {
                'x': err_pos,
                'ymin': lower,
                'ymax': upper,
                'color': errorbar_kw['color'],
                'lw': errorbar_kw['lw'],
                'zorder': 20
            }
            cap_args = {
                'y': [lower, upper],
                'xmin': err_pos - cap_span,
                'xmax': err_pos + cap_span,
                'color': errorbar_kw['color'],
                'lw': errorbar_kw['lw'],
                'zorder': 20
            }
            if orientation == 'v':
                ax.vlines(
                    **line_args
                )
                ax.hlines(
                    **cap_args
                )
            else:
                ax.hlines(
                    **line_args
                )
                ax.vlines(
                    **cap_args
                )


    # ================================================================
    # SHARED INFRASTRUCTURE (unchanged from your original)
    # ================================================================

    def _init_orientation(self, **kwargs) -> tuple[plt.Figure, plt.Axes]:

        m_label = Stats().stat_units(col=self.statistic, time_unit=kwargs.get('t_unit', None))
        if m_label is not None:
            m_label = f" [{m_label}]"
        else:
            m_label = ""

        if kwargs.get('orientation', 'v') == 'v':
            height = kwargs.get('fig_height', 9)
            width = kwargs.get('fig_width', 15)
            xlabel = kwargs.get('xlabel', 'Condition')
            ylabel = kwargs.get('ylabel', f"{self.statistic}{m_label}")
            xtickparams = dict(length=7, width=1.5, direction='out', color='black', rotation=345)
            ytickparams = dict(length=5, width=1.5, direction='out', color='black')
        else:
            height = kwargs.get('fig_width', 15)
            width = kwargs.get('fig_height', 9)
            xlabel = kwargs.get('xlabel', f"{self.statistic}{m_label}")
            ylabel = kwargs.get('ylabel', 'Condition')
            xtickparams = dict(length=5, width=1.5, direction='out', color='black')
            ytickparams = dict(length=7, width=1.5, direction='out', color='black', rotation=45)

        kwargs['xlabel'] = xlabel
        kwargs['ylabel'] = ylabel
        kwargs['xtickparams'] = xtickparams
        kwargs['ytickparams'] = ytickparams

        fig, ax = plt.subplots(figsize=(width, height))
  
        return fig, ax, kwargs
  

    def _guard(self):

        if is_empty(self.data):
            Reporter(Level.warning, "Empty DataFrame.", details="The input DataFrame is empty. No plot will be generated.")
            return True
        
        if self.statistic not in self.data.columns:
            Reporter(Level.error, "Missing statistic column.", details=f"The specified statistic '{self.statistic}' is not a column in the input DataFrame.")
            return True
        
        return False
    

    def _arrange_data(self):
        
        self.data = Categorizer(self.data, self.conditions, self.replicates)()

        self.condition_stats = self.data.groupby('Condition', observed=False)[self.statistic].agg(['mean', 'median', 'count']).reset_index()

        if not self.monochrome:
            self.replicate_stats = self.data.groupby(['Condition', 'Replicate'], observed=False)[self.statistic].agg(['mean', 'median']).reset_index()

    
    def _spacing(self, kde: bool = False) -> list:

        if kde:
            categories = ["spacer_0"] + list(
                chain.from_iterable(
                    (cond, f"spacer_{i+1}") if i < len(self.conditions) - 1 else (cond,)
                     for i, cond in enumerate(self.conditions)
                ))
            
            self.data['Condition'] = pd.Categorical(values=self.data['Condition'], categories=categories, ordered=True)
            return categories
        
        else:
            self.data['Condition'] = pd.Categorical(values=self.data['Condition'], categories=self.conditions, ordered=True)
            return self.conditions
        

    def _sina(self, ax: plt.Axes, palette: dict, categories: list, **kwargs):

        condition_data = {}
        global_density_max = 0.0

        cond_counts = {}
        for cond in categories:
            group = self.data[self.data['Condition'] == cond]
            cond_counts[cond] = group[self.statistic].dropna().shape[0]
        max_count = max(cond_counts.values()) if cond_counts else 0

        def _draw_scatter(cat_pos, rep_vals, jitter, color):
            scatterx = cat_pos + jitter if kwargs.get('orient', 'v') == 'v' else rep_vals
            scattery = rep_vals if kwargs.get('orient', 'v') == 'v' else cat_pos + jitter

            ax.scatter(
                scatterx, scattery,
                s=kwargs.get('scatter_size', 1),
                color=color,
                edgecolor=kwargs.get('scatter_outline_color', 'black') if kwargs.get('swarm_outline', True) else 'none',
                linewidth=kwargs.get('scatter_outline_width', 0.5) if kwargs.get('swarm_outline', True) else 0,
                alpha=kwargs.get('scatter_alpha', 0.75),
                zorder=1,
            )

        for i, cond in enumerate(categories):
            group = self.data[self.data['Condition'] == cond]
            if group.empty or len(group) < 3:
                continue

            vals = group[self.statistic].dropna().values
            if len(vals) < 2:
                continue

            kde = gaussian_kde(vals)
            densities = kde(vals)

            scaled_densities = densities
            global_density_max = max(global_density_max, scaled_densities.max())

            local_max = scaled_densities.max()
            condition_data[i] = (vals, scaled_densities, group, local_max)

        for i, (vals, scaled_densities, group, local_max) in condition_data.items():

            if kwargs.get('density_norm', 'area') == 'area':
                scaled_densities = (scaled_densities / global_density_max)
                width_scale = 1.0
            else:
                scaled_densities = (scaled_densities / (local_max))
                cond = categories[i]
                width_scale = (cond_counts.get(cond, 0) / max_count) if max_count > 0 else 1.0

            base_width   = kwargs.get('sina_width', 0.5)
            violin_width = kwargs.get('violin_width', 1.0)
            eff_width    = base_width * width_scale * (violin_width / 1.0)
            eff_range    = kwargs.get('sina_range', 0.6) * width_scale * (violin_width / 1.0)

            if not self.monochrome:
                for rep in group['Replicate'].unique():
                    rep_mask = group['Replicate'].values == rep
                    rep_vals = vals[rep_mask[:len(vals)]]
                    rep_scaled = scaled_densities[rep_mask[:len(vals)]]

                    if len(rep_vals) == 0:
                        continue

                    jitter = np.random.uniform(-eff_width, eff_width, size=len(rep_vals)) * rep_scaled
                    jitter = np.clip(jitter, -eff_range, eff_range)

                    color = palette.get(rep, 'grey')

                    _draw_scatter(i, rep_vals, jitter, color)
            else:
                jitter = np.random.uniform(-eff_width, eff_width, size=len(vals)) * scaled_densities
                jitter = np.clip(jitter, -eff_range, eff_range)

                cond = categories[i]
                color = palette.get(cond, self.monochrome_color)

                _draw_scatter(i, vals, jitter, color)
     

    def _swarms(self, ax: plt.Axes, palette: dict, **kwargs):

        if self.monochrome:
            color = self.monochrome_color
            hue = None
            palette = None
        else:
            color = None
            hue = 'Replicate'
            palette = palette
            
        sns.swarmplot(
            data=self.data,
            x='Condition' if kwargs.get('orient', 'v') == 'v' else self.statistic,
            y=self.statistic if kwargs.get('orient', 'v') == 'v' else 'Condition',
            color=color,
            hue=hue,
            palette=palette,
            warn_thresh=0.1,
            orient=kwargs.get('orient', 'v'),
            size=kwargs.get('scatter_size', 2.5),
            edgecolor=kwargs.get('scatter_outline_color', 'black') if kwargs.get('swarm_outline', True) else None,
            alpha=kwargs.get('scatter_alpha', 0.5),
            legend=False, zorder=1, ax=ax
        )


    def _violins(self, ax: plt.Axes, **kwargs):

        sns.violinplot(
            data=self.data,
            x='Condition' if kwargs.get('orient', 'v') == 'v' else self.statistic,
            y=self.statistic if kwargs.get('orient', 'v') == 'v' else 'Condition',
            orient=kwargs.get('orient', 'v'),
            color=kwargs.get('violin_fill_color', 'whitesmoke') if kwargs.get('violin_fill', True) else 'none',
            edgecolor=kwargs.get('violin_outline_color', 'lightgrey') if kwargs.get('violin_outline', True) else None,
            linewidth=kwargs.get('violin_outline_width', 1) if kwargs.get('violin_outline', True) else 0,
            inner=None, gap=0.1, cut=kwargs.get('violin_cut', 0),
            width=kwargs.get('violin_width', 1),
            alpha=kwargs.get('violin_alpha', 0.5),
            density_norm=kwargs.get('density_norm', 'count'),
            zorder=0, ax=ax
        )

    
    def _kdes(self, ax: plt.Axes, palette: dict, categories: list, **kwargs):

        scale_ax_min, scale_ax_max = ax.get_ylim() if kwargs.get('orient', 'v') == 'v' else ax.get_xlim()

        for i, cond in enumerate(self.conditions):
            group_df = self.data[self.data['Condition'] == cond]
            if group_df.empty:
                continue

            cat_pos = 2 * i
            offset = 0.25
            inset_height = scale_ax_max - (scale_ax_max - group_df[self.statistic].max()) + abs(scale_ax_min * 2)

            if kwargs.get('orient', 'v') == 'v':
                _bounds = [cat_pos - offset, scale_ax_min, kwargs.get('kde_inset_width', 0.5), inset_height]
            else:
                _bounds = [scale_ax_min, cat_pos - offset, inset_height, kwargs.get('kde_inset_width', 0.5)]

            inset_ax = ax.inset_axes(_bounds, transform=ax.transData, zorder=0, clip_on=True)
            
            if self.monochrome:
                color = self.monochrome_color
                hue = None
                palette = None
            else:
                color = None
                hue = 'Replicate'
                palette = palette


            sns.kdeplot(
                data=group_df, 
                y=self.statistic if kwargs.get('orient', 'v') == 'v' else None,
                x=None if kwargs.get('orient', 'v') == 'v' else self.statistic,
                hue=hue, palette=palette, color=self.monochrome_color,
                fill=kwargs.get('kde_fill', False), alpha=kwargs.get('kde_alpha', 1) if kwargs.get('kde_fill', True) else 1,
                lw=kwargs.get('kde_outline_lw', 1.5) if kwargs.get('kde_outline', True) else 0,
                ax=inset_ax, legend=False, zorder=0, clip=(scale_ax_min, scale_ax_max)
            )

            inset_ax.invert_xaxis() if kwargs.get('orient', 'v') == 'v' else None
            inset_ax.set_xticks([]); inset_ax.set_yticks([])
            inset_ax.set_xlabel(''); inset_ax.set_ylabel('')
            sns.despine(ax=inset_ax, left=True, bottom=True, top=True, right=True)

        ticks = [i for i, lbl in enumerate(categories) if not str(lbl).startswith('spacer')]
        labels = [categories[i] for i in ticks]
        
        if kwargs.get('orient', 'v') == 'v': 
            plt.xticks(ticks=ticks, labels=labels)
            plt.xlim(-0.75, len(categories))
        else:
            plt.yticks(ticks=ticks, labels=labels)
            plt.ylim(-0.75, len(categories))


    def _rep_markers(self, ax: plt.Axes, palette: dict, stat: str = 'median', **kwargs):

        if self.monochrome or self.replicate_stats is None:
            return

        plot_data = self.replicate_stats.copy()
        plot_data['Replicate'] = plot_data['Replicate'].astype(str)

        palette_norm = {str(k): v for k, v in palette.items()}
        for rep in plot_data['Replicate'].unique():
            if rep not in palette_norm:
                palette_norm[rep] = 'grey'

        sns.scatterplot(
            data=plot_data,
            x='Condition' if kwargs.get('orient', 'v') == 'v' else stat,
            y=stat if kwargs.get('orient', 'v') == 'v' else 'Condition',
            hue='Replicate', palette=palette_norm,
            edgecolor=kwargs.get(f'rep_{stat}_outline_color', 'black') if kwargs.get(f'rep_{stat}_outline', True) else None,
            s=kwargs.get(f'rep_{stat}_size', 90),
            alpha=kwargs.get(f'rep_{stat}_alpha', 1),
            linewidth=kwargs.get(f'rep_{stat}_outline_width', 0.75) if kwargs.get(f'rep_{stat}_outline', True) else 0,
            legend=False, zorder=4, ax=ax
        )

        if all([not kwargs.get('kde', False), kwargs.get(f'connect_rep_{stat}', True)]):
            self._connect_rep_markers(ax, palette_norm, stat, **kwargs)


    def _connect_rep_markers(self, ax: plt.Axes, palette: dict, stat: str, **kwargs):

        if self.monochrome or self.replicate_stats is None:
            return

        rep_df = self.replicate_stats.copy()
        rep_df['Replicate'] = rep_df['Replicate'].astype(str)
        palette_norm = {str(k): v for k, v in palette.items()}

        orient = kwargs.get('orient', 'v')
        line_alpha = kwargs.get(f'connect_rep_{stat}_alpha', 0.75)
        line_width = kwargs.get(f'connect_rep_{stat}_lw', 1.0)
        line_style = kwargs.get(f'connect_rep_{stat}_ls', '-')

        ordered_conditions = [c for c in self.conditions]
        cond_to_pos = {}
        cat_codes = rep_df['Condition'].cat.categories.tolist()
        for cond in ordered_conditions:
            if cond in cat_codes:
                cond_to_pos[cond] = cat_codes.index(cond)

        for rep in rep_df['Replicate'].unique():
            rep_data = rep_df[rep_df['Replicate'] == rep].copy()
            rep_data = rep_data[rep_data['Condition'].isin(ordered_conditions)]
            rep_data = rep_data.sort_values(
                'Condition',
                key=lambda col: col.map({c: i for i, c in enumerate(ordered_conditions)})
            )

            if len(rep_data) < 2:
                continue

            positions = [cond_to_pos[c] for c in rep_data['Condition']]
            values = rep_data[stat].values
            color = palette_norm.get(str(rep), 'grey')

            for j in range(len(positions) - 1):
                if orient == 'v':
                    plotx = [positions[j], positions[j + 1]]
                    ploty = [values[j], values[j + 1]]
                else:
                    plotx = [values[j], values[j + 1]]
                    ploty = [positions[j], positions[j + 1]] 

                ax.plot(plotx, ploty, color=color, alpha=line_alpha,
                        linewidth=line_width, linestyle=line_style, zorder=3)


    def _skeleton(self, ax: plt.Axes, categories: list, **kwargs):

        n = len(categories)
        centers = np.arange(n)

        is_spacer = self.condition_stats['Condition'].astype(str).str.startswith('spacer')
        valid = ~is_spacer

        cond_mean = self.condition_stats.loc[valid, 'mean'].to_numpy()
        cond_median = self.condition_stats.loc[valid, 'median'].to_numpy()

        error_type = kwargs.get('error_type', 'sd')
        error_col_map = {'sd': 'std', 'sem': 'sem', 'ci': 'ci'}
        error_col = error_col_map.get(error_type, 'std')
        if error_col in self.condition_stats.columns:
            cond_err = self.condition_stats.loc[valid, error_col].to_numpy()
        else:
            Reporter(Level.warning, f"Requested error type '{error_type}' not found in condition statistics. Defaulting to standard deviation.", noticequeue=self.noticequeue)
            cond_err = self.condition_stats.loc[valid, 'std'].to_numpy()

        center_valid = centers[valid.to_numpy()]

        if kwargs.get('orient', 'v') == 'v':
            lines = ax.hlines
        else:
            lines = ax.vlines

        if any(cond_mean) and kwargs.get('cond_mean', True):
            span_l = center_valid - kwargs.get('mean_span', 0.16)
            span_r = center_valid + kwargs.get('mean_span', 0.16)
            lines(cond_mean, span_l, span_r,
                      colors=kwargs.get('mean_color', 'black'), linestyles=kwargs.get('mean_ls', '-'),
                      linewidths=kwargs.get('line_width', 1), zorder=3, label='mean')
            
        if any(cond_median) and kwargs.get('cond_median', True):
            span_l = center_valid - kwargs.get('median_span', 0.12)
            span_r = center_valid + kwargs.get('median_span', 0.12)
            lines(cond_median, span_l, span_r,
                      colors=kwargs.get('median_color', 'black'), linestyles=kwargs.get('median_ls', '--'),
                      linewidths=kwargs.get('line_width', 1), zorder=3, label='median')
            
        if any(cond_mean) and kwargs.get('error', True):
            if kwargs.get('orient', 'v') == 'v':
                if kwargs.get('error_type', 'sd') != 'ci' or ((kwargs.get('error_type', 'ci') == 'ci' and self.ci_statistic == 'mean')):
                    y = cond_mean
                elif kwargs.get('error_type', 'ci') == 'ci' and self.ci_statistic == 'median':
                    y = cond_median
                else:
                    y = cond_mean
                pos_args = dict(x=center_valid, y=y, yerr=cond_err)
            else:
                if kwargs.get('error_type', 'sd') != 'ci' or ((kwargs.get('error_type', 'ci') == 'ci' and self.ci_statistic == 'mean')):
                    x = cond_mean
                elif kwargs.get('error_type', 'ci') == 'ci' and self.ci_statistic == 'median':
                    x = cond_median
                else:
                    x = cond_mean
                pos_args = dict(x=x, y=center_valid, xerr=cond_err)

            ax.errorbar(
                **pos_args, fmt='none', 
                color=kwargs.get('errorbar_color', 'black'), alpha=kwargs.get('errorbar_alpha', 0.8),
                linewidth=kwargs.get('line_width', 2), capsize=kwargs.get('errorbar_capsize', 5),
                zorder=3, label=(kwargs.get('error_type', 'sd'))
            )


    def _cond_error(self, valid: pd.Series, error_type: str = 'sd') -> np.ndarray:

        match error_type:
            case 'sd':
                return self.condition_stats.loc[valid, 'std'].to_numpy()
            case 'sem':
                return self.condition_stats.loc[valid, 'sem'].to_numpy()
            case 'ci':
                return self.condition_stats.loc[valid, 'ci'].to_numpy()
            case _:
                Reporter(Level.warning, f"Unknown error type '{error_type}'. Defaulting to standard deviation.", noticequeue=self.noticequeue)
                return self.condition_stats.loc[valid, 'std'].to_numpy()


    def _legend(self, ax: plt.Axes, palette: dict, **kwargs):

        handles, labels = [], []
        err_lbl = self._error_label(**kwargs)
        palette_norm = {str(k): v for k, v in palette.items()}

        # for r in self.data['Replicate'].astype(str).unique().tolist():
        #     c = palette_norm.get(r, 'grey')
        #     handles.append(mlines.Line2D([], [], linestyle='None',
        #                                 marker='o', markersize=8,
        #                                 markerfacecolor=c,
        #                                 markeredgecolor='black',
        #                                 label=(str(r))))
        #     labels.append(str(r))

        match (kwargs.get('cond_mean', True), kwargs.get('cond_median', True), kwargs.get('error', True)):

            case (_, _, False):

                if kwargs.get('cond_mean', True):
                    handles.append(mlines.Line2D([], [], color=kwargs.get('mean_color', 'black'),
                                   linestyle=kwargs.get('mean_ls', '-'), linewidth=kwargs.get('line_width', 2),
                                   label='Mean'))
                    labels.append('Mean')

                if kwargs.get('cond_median', True):
                    handles.append(mlines.Line2D([], [], color=kwargs.get('median_color', 'black'),
                                   linestyle=kwargs.get('median_ls', '--'), linewidth=kwargs.get('line_width', 2),
                                   label='Median'))
                    labels.append('Median')

            case (_, _, True):

                match (kwargs.get('cond_mean', True), kwargs.get('cond_median', True)):

                    case (True, False):

                        if kwargs.get('error_type', 'sd') != 'ci' or (kwargs.get('error_type', 'ci') == 'ci' and self.ci_statistic == 'mean'):
                            handles.append(mlines.Line2D([], [], color=kwargs.get('errorbar_color', 'black'),
                                           linestyle='-', linewidth=kwargs.get('line_width', 2),
                                           marker='_', markersize=10,
                                           label=f'Mean ± {err_lbl}'))
                            labels.append(f'Mean ± {err_lbl}')

                        elif kwargs.get('error_type', 'ci') == 'ci' and self.ci_statistic != 'mean':
                            handles.append(mlines.Line2D([], [], color=kwargs.get('mean_color', 'black'),
                                           linestyle=kwargs.get('mean_ls', '-'), linewidth=kwargs.get('line_width', 2),
                                           label='Mean'))
                            labels.append('Mean')
                            handles.append(mlines.Line2D([], [], color=kwargs.get('errorbar_color', 'black'),
                                           linestyle='-', linewidth=kwargs.get('line_width', 2),
                                           marker='_', markersize=10,
                                           label=f'{err_lbl}'))
                            labels.append(f'{err_lbl}')
                    
                    case (False, True):

                        if kwargs.get('error_type', 'ci') == 'ci' and self.ci_statistic == 'median':
                            handles.append(mlines.Line2D([], [], color=kwargs.get('errorbar_color', 'black'),
                                           linestyle='-', linewidth=kwargs.get('line_width', 2),
                                           marker='_', markersize=10,
                                           label=f'Median ± {err_lbl}'))
                            labels.append(f'Median ± {err_lbl}')

                        else:
                            handles.append(mlines.Line2D([], [], color=kwargs.get('median_color', 'black'),
                                           linestyle=kwargs.get('median_ls', '--'), linewidth=kwargs.get('line_width', 2),
                                           label='Median'))
                            labels.append('Median')
                            handles.append(mlines.Line2D([], [], color=kwargs.get('errorbar_color', 'black'),
                                           linestyle='-', linewidth=kwargs.get('line_width', 2),
                                           marker='_', markersize=10,
                                           label=f'{err_lbl}'))
                            labels.append(f'{err_lbl}')

                    case (False, False):
                        handles.append(mlines.Line2D([], [], color=kwargs.get('errorbar_color', 'black'),
                                       linestyle='-', linewidth=kwargs.get('line_width', 2),
                                       marker='_', markersize=10,
                                       label=f'{err_lbl}'))
                        labels.append(f'{err_lbl}')

                    case (True, True):

                        if kwargs.get('error_type', 'sd') != 'ci' or ((kwargs.get('error_type', 'ci') == 'ci' and self.ci_statistic == 'mean')):
                            handles.append(mlines.Line2D([], [], color=kwargs.get('errorbar_color', 'black'),
                                           linestyle='-', linewidth=kwargs.get('line_width', 2),
                                           marker='_', markersize=10,
                                           label=f'Mean ± {err_lbl}'))
                            labels.append(f'Mean ± {err_lbl}')
                            handles.append(mlines.Line2D([], [], color=kwargs.get('median_color', 'black'),
                                           linestyle=kwargs.get('median_ls', '--'), linewidth=kwargs.get('line_width', 2),
                                           label='Median'))
                            labels.append('Median')

                        elif kwargs.get('error_type', 'ci') == 'ci' and self.ci_statistic == 'median':
                            handles.append(mlines.Line2D([], [], color=kwargs.get('errorbar_color', 'black'),
                                           linestyle='-', linewidth=kwargs.get('line_width', 2),
                                           marker='_', markersize=10,
                                           label=f'Median ± {err_lbl}'))
                            labels.append(f'Median ± {err_lbl}')
                            handles.append(mlines.Line2D([], [], color=kwargs.get('mean_color', 'black'),
                                           linestyle=kwargs.get('mean_ls', '-'), linewidth=kwargs.get('line_width', 2),
                                           label='Mean'))
                            labels.append('Mean')
                        
                    case _:
                        Reporter(Level.warning, "Unexpected combination of cond_mean and cond_median with error.", noticequeue=self.noticequeue)

        if not handles:
            return

        ax.legend(handles, labels, title='Legend', title_fontsize=kwargs.get('legend_title_fontsize', 12), fontsize=kwargs.get('legend_fontsize', 9),
                  loc='upper right', frameon=kwargs.get('legend_frame', True), framealpha=kwargs.get('legend_frame_alpha', 0.8), edgecolor=kwargs.get('legend_edge_color', 'black'),
                  facecolor=kwargs.get('legend_face_color', 'white'))
        
        try:
            if plt.gca().get_legend() is not None:
                sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))
        except Exception:
            try:
                ax = plt.gca()
                if plt.gca().get_legend() is not None:
                    sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))
            except Exception:
                pass


    def _error_label(self, **kwargs):
        if kwargs.get('error', True):
            error_label = None
            if kwargs.get('error_type', 'sd') != 'ci':
                error_label = f"{kwargs.get('error_type', 'sd').upper()}"
            else:
                match (self.ci_statistic, kwargs.get('cond_mean', True), kwargs.get('cond_median', True)):
                    case ('mean', True, _):
                        error_label = f"CI{self.confidence_level}%"
                    case ('median', _, True):
                        error_label = f"CI{self.confidence_level}%"
                    case (a, _, _):
                        error_label = f"{a.capitalize()} CI{self.confidence_level}%"

            return error_label


superviolins = SuperPlots().superviolins