import numpy as np
import polars as pl
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from typing import Any, Literal, Optional
from scipy.special import i0
from scipy.stats import vonmises
from scipy.special import i0

from .stats import (
    vonmises_pdf_density, 
    vonmises_pdf_bounds,
    get_bins
)

from ...painter import (
    paint,
    retrieve_cmap,
    determine_color_type
)
from ...params import GraphParams as GP
from ....utils import get_aliases, ensure_polars, is_empty
from ...._pckg_log import log
from ..._tooltip_toolkit import GraphFormatter
from ..._tooltip_toolkit.color_formats import (
    uniform, 
    random, 
    qualitative, 
    quantitative, 
    matching
)
from ....data_handler.categorizer import categorize
from ....data_compute.data_frames import calc




class DirectionalDistributionDensity:

    THETA_LINESPACE = 1440
    KAPPA = 25

    def __init__(self):
        self.figure = None

    def plot_colormesh(
        self,
        data: pl.DataFrame,
        categories: Optional[dict[str, list[Any]]] = None,
        **kw
    ) -> 'GraphFormatter':
        self.kw = kw

        angles, theta, kappa = self._graph_primer(data, categories)

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})

        density = vonmises_pdf_density(angles, theta, kappa)
        bounds = vonmises_pdf_bounds(kappa)

        if kw.get('normalize', True):
            bounds = (float(density.min()), float(density.max()))

        bounds = (
            kw.get('vmin', bounds[0]),
            kw.get('vmax', bounds[1]),
        )
        
        rmax = kw.get('rmax', 2.0)
        rmin = kw.get('rmin', 1.135)

        cmap = retrieve_cmap(kw.get('cmap', 'default'))
        
        theta_edges = 2 * np.pi / theta.size
        theta_space = (
            theta[0] - theta_edges / 2
            + np.arange(theta.size + 1) * theta_edges
        )
        colormesh_norm = Normalize(*bounds)
        ax.pcolormesh(
            theta_space,
            [rmin, rmax],
            density[np.newaxis, :],
            cmap=cmap,
            norm=colormesh_norm
        )

        # Hack: Draw a black circle at the inner radius to visually separate the colormesh 
        #       from the center as the original line is not visible for some reason.
        theta_line = np.linspace(0, 2 * np.pi, 500)
        ax.plot(
            theta_line,
            np.full_like(theta_line, rmin),
            color='black',
            linewidth=0.9,
            zorder=2
        )

        # if self.kw.get('label_theta', False):
        #     for angle in range(0, 360, 45):
        #         ax.text(
        #             np.deg2rad(angle),
        #             rmax + 0.1,
        #             f"{angle}°",
        #             ha='center',
        #             va='center',
        #             fontsize=10,
        #             color=self.kw.get('text_color', 'black'),
        #             fontweight='medium',
        #             zorder=500
        #         )
        # else:
        #     ax.set_xticklabels([])

        if kw.get('title', None) is not None:
            ax.set_title(kw.get('title', ''), color=kw.get('text_color', 'black'), fontsize=14, pad=20)

        ax.grid(False)
        ax.tick_params(labelleft=False, labelbottom=False)

        sm = plt.cm.ScalarMappable(norm=colormesh_norm, cmap=cmap)
        cbar = fig.colorbar(sm, ax=ax, orientation='horizontal', pad=0.115, fraction=0.045)
        cbar.set_ticks([])

        for i, value in enumerate(bounds):
            cbar.ax.text(0.015 if i == 0 else 0.985, -0.75, f'{value:.2f}', va='center', ha='center', color=kw.get('text_color', 'black'), transform=cbar.ax.transAxes, fontsize=9, fontstyle='italic')

        cbar.set_label("Density", labelpad=10, color=kw.get('text_color', 'black'))
        
        fig.set_facecolor(kw.get('facecolor', 'none'))

        self.figure = fig 
        plt.close(fig)
        return GraphFormatter(self)
        


    def plot_line(
        self,
        data: pl.DataFrame,
        categories: Optional[dict[str, list[Any]]] = None,
        **kw
    ) -> 'GraphFormatter':
        self.kw = kw
        angles, theta, kappa = self._graph_primer(data, categories)

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})

        density = vonmises_pdf_density(angles, theta, kappa)
        bounds  = vonmises_pdf_bounds(kappa)

        if self.kw.get('normalize', True):
            bounds = (float(density.min()), float(density.max()))

        bounds = (
            self.kw.get('vmin', bounds[0]),
            self.kw.get('vmax', bounds[1]),
        )

        line = self.kw.get('line', False)
        outline_color = self.kw.get('outline_color', 'blend in')
        if outline_color == 'blend in':
            outline_color = self.kw.get('background', 'white')
        outline_width = self.kw.get('outline_width', 0)
        kde_fill = self.kw.get('kde_fill', True)
        kde_fill_color = self.kw.get('kde_fill_color', 'blue')
        kde_fill_alpha = self.kw.get('kde_fill_alpha', 0.4)

        if line:
            ax.plot(
                theta, 
                density, 
                color=outline_color,
                linewidth=outline_width,
                zorder=9 
            )
        
        if kde_fill:
            ax.fill_between(
                theta, 
                0, 
                density, 
                color=kde_fill_color, 
                alpha=kde_fill_alpha,
                zorder=5,
                linewidth=0
            )

        self._mean_dir_dial(ax, angles, density, theta)
        self._annotate_theta_axis(ax)
        self._annotate_dens_r_axis(ax, density.max())
        ax.set_facecolor(self.kw.get('background', 'white'))
        fig.set_facecolor(self.kw.get('facecolor', 'none'))

        if self.kw.get('title', None) is not None:
            ax.set_title(self.kw.get('title', ''), color=self.kw.get('text_color', 'black'), fontsize=14, pad=20)

        return GraphFormatter(self)
        

    def _graph_primer(self, data: pl.DataFrame, categories: Optional[dict[str, list[Any]]] = None) -> np.ndarray:
        data = ensure_polars(data).clone()

        if is_empty(data):
            return GraphFormatter(self)
        
        if categories:
            data = categorize(data, categories)

        data = self._check_df(data)

        angles  = self._get_angles(data)
        if angles.size < 2:
            log(f"Input array has less than 2 valid data points: {angles.size}", class_="InsufficientDataError")
            return None
        
        theta_linespace = self.kw.get('theta_linespace', self.THETA_LINESPACE)
        theta = np.linspace(0, 2 * np.pi, theta_linespace, endpoint=False)
        kappa = self.kw.get('kappa', self.KAPPA)

        return angles, theta, kappa


    def _check_df(self, data: pl.DataFrame) -> pl.DataFrame:
        if 'direction_mean' not in data.columns:
            return calc.tracks(data, subset=['direction_mean'])
        return data


    def _get_angles(self, data) -> np.ndarray:
        angles = data['direction_mean'].to_numpy()
        angles = angles % (2 * np.pi) if self.kw.get('wrap', True) else angles

        valid_angles = np.isfinite(angles)
        if not np.all(valid_angles):
            dropped = int((~valid_angles).sum())
            data = data[valid_angles]
            angles = angles[valid_angles]
            log(f"Ignored {dropped} rows with invalid angle values.", class_='DataWarning')

        return angles


    def _mean_dir_dial(self, ax, angles, density, theta) -> None:
        show_abs_average = self.kw.get('show_abs_average', True)
        mean_angle_color = self.kw.get('mean_angle_color', 'black')
        mean_angle_width = self.kw.get('mean_angle_width', 3)
        peak_direction_trend = self.kw.get('peak_direction_trend', False)
        peak_direction_trend_color = self.kw.get('peak_direction_trend_color', 'red')
        peak_direction_trend_width = self.kw.get('peak_direction_trend_width', 1)

        if show_abs_average:
            sin_sum = np.sum(np.sin(angles))
            cos_sum = np.sum(np.cos(angles))

            prominent_angle = np.arctan2(sin_sum, cos_sum)

            length = np.interp(prominent_angle, theta, density)

            ax.vlines(prominent_angle, 0, length, color=mean_angle_color, linewidth=mean_angle_width, zorder=7)
        
        if peak_direction_trend:
            peak_angle = theta[np.argmax(density)]

            ax.vlines(peak_angle, 0, density[np.argmax(density)], color=peak_direction_trend_color, linewidth=peak_direction_trend_width, zorder=6)

    def _annotate_theta_axis(self, ax, create: bool = False) -> None:

        if self.kw.get('label_theta', True):
            if create:
                for angle in range(0, 360, 45):
                    ax.text(np.deg2rad(angle), self.OUTER_RADIUS + 0.1, f"{angle}°", 
                            ha='center', va='center', fontsize=10, color=self.kw.get('text_color', 'black'), fontweight="medium", zorder=500)
            else:
                ax.tick_params(axis="x", labelcolor=self.kw.get('text_color', 'black'))
        elif not self.kw.get('label_theta', True):
            ax.set_xticklabels([])
        
    def _annotate_dens_r_axis(self, ax, max) -> None:
        r_loc = self.kw.get('r_loc', 75)

        if self.kw.get('label_r', True):
            ax.tick_params(axis="y", labelcolor=self.kw.get('text_color', 'black'))

            # if self.normalization in ['locally', 'globally']:
            if True:  # Placeholder for actual condition, currently always True
                # Global: r-axis always 0 to 1.0; weaker subsets don't reach the top
                ax.set_ylim(0, max * 1.1)
                ax.set_yticks(np.linspace(0, max, 5))

            else:
                # No normalization: density is divided by global max,
                # but r-axis zooms to the local subset's peak.
                # Labels show the actual normalized density values.
                max = 1
                ax.set_ylim(0, 1.1)
                ax.set_yticks(np.linspace(0, 1, 5))
            
            ax.set_yticklabels(['', f'{max * 0.25:.2f}', f'{max * 0.50:.2f}', f'{max * 0.75:.2f}', f'{max:.2f}'])
            ax.set_rlabel_position(r_loc)
            ax.yaxis.label.set_color(self.kw.get('label_r_color', 'lightgrey'))
            ax.yaxis.label.set_fontweight("medium")
        else:
            ax.set_yticklabels([])




















class DirectionalDistributionHist:

    def __init__(self):
        self.figure = None

    def rosechart(
        self, 
        data: pl.DataFrame, 
        categories: Optional[dict[str, list[Any]]] = None,
        **kw
    ) -> 'GraphFormatter':
        data = ensure_polars(data).clone()
        self.kw = kw

        if is_empty(data):
            return GraphFormatter(self)
        
        if categories:
            data = categorize(data, categories)

        data = self._check_df(data)

        angles  = self._get_angles(data)
        if angles.size < 2:
            log(f"Input array has less than 2 valid data points: {angles.size}", class_="InsufficientDataError")
            return None
        
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"})

        bins = self.kw.get('bins', 16)
        gap = self.kw.get('gap', 0.1)

        bin_edges, bin_widths, bin_locs, bin_counts = get_bins(angles, bins, gap)

        self._polar_hist(ax, bin_counts)
        self._annotate_theta_axis(ax)
        self._annotate_hist_r_axis(ax)
        ax.set_facecolor(self.kw.get('background', 'white'))
        fig.set_facecolor(self.kw.get('facecolor', 'none'))
        if self.kw.get('title', None) is not None:
            ax.set_title(self.kw.get('title', ''), color=self.kw.get('text_color', 'black'), fontsize=14, pad=20)

        return plt.gcf()


    def _check_df(self, data: pl.DataFrame) -> pl.DataFrame:

        weight = self.kw.get('weight', None)

        subset = []
        if ('direction_mean' not in data.columns):
            subset.append('direction_mean')
        if weight is not None and weight not in data.columns:
            subset.append(weight)
        if subset:
            return calc.tracks(data, subset=subset)
    
        return data



    def _polar_hist(self, data, ax, bin_counts) -> None:

        bins = self.kw.get('bins', 16)
        color = self.kw.get('color', 'default')
        ntiles = self.kw.get('ntiles', 6)
        discretize_by = self.kw.get('discretize_by', None)
        outline = self.kw.get('outline', False)

        if discretize_by is not None:
            if discretize_by not in data.columns:
                log(f"<discretize_by> column: {discretize_by} not found in data.", class_='ValueError')
            discretize_vals = data[discretize_by]
            
            if type(discretize_vals) == pl.Categorical:
                unique_members, member_idxs = np.unique(discretize_vals, return_inverse=True)
                ntiles = len(unique_members)

                colors = paint(data, color, discretize_by)
                
                bin_idx = np.digitize(self.angles, self.bin_edges, right=False) - 1
                bin_idx = np.clip(bin_idx, 0, bins - 1)

                cond_score = [
                    np.bincount(member_idxs[bin_idx == b], minlength=unique_members.size).astype(float)
                    for b in range(bins)
                ]

                heights = [
                    [cond_score[b][c]
                        for c in range(len(unique_members))]
                    for b in range(bins)
                ]
                bottoms = [
                    [sum(cond_score[b][0:c])
                        for c in range(len(unique_members))]
                    for b in range(bins)
                ]

                handles = [mpl.patches.Patch(color=colors[member], label=member) for member in unique_members]
                
                # self._plot_legend(ax, handles)

            else:
                colors = paint(data, color, discretize_by)

                bin_idx = np.digitize(self.angles, self.bin_edges, right=False) - 1
                bin_idx = np.clip(bin_idx, 0, bins - 1)

                qs = np.linspace(0.0, 1.0, ntiles + 1)
                tile_spans = np.zeros(self.angles.size, dtype=int)

                if discretize_by is None or discretize_by not in self.data.columns:
                    global_edges = np.linspace(0.0, 1.0, ntiles + 1)
                    if self.noticequeue is not None:
                        log(f"Missing/invalid <discretize_by> column: {discretize_by}", class_='ValueError')
                else:
                    finite_mask = np.isfinite(discretize_vals)

                    if not np.any(finite_mask):
                        global_edges = np.linspace(0.0, 1.0, ntiles + 1)
                        if self.noticequeue is not None:
                            log(f"<discretize_by> contains only NaN/invalid values after coercion", class_='ValueError')  # TODO: improve this error message 
                    else:
                        global_edges = np.quantile(discretize_vals[finite_mask], qs)

                        if np.allclose(global_edges, global_edges[0]):
                            if self.noticequeue is not None:
                                Reporter(Level.warning, "All values in the discretization column are identical. All data points will be assigned to the first tile.", noticequeue=self.noticequeue)
                        else:
                            tile_spans[finite_mask] = np.digitize(discretize_vals[finite_mask], global_edges[1:-1], right=False)

                        if np.any(~finite_mask) and self.noticequeue is not None:
                            Reporter(Level.warning, "NaN/invalid discretization values were assigned to the first tile.", noticequeue=self.noticequeue)

                tile_counts = [
                    np.bincount(tile_spans[bin_idx == b], minlength=ntiles).astype(float)
                    for b in range(bins)
                ]

                heights = [
                    [tile_counts[b][n]
                        for n in range(ntiles)]
                    for b in range(bins)
                ]
                bottoms = [
                    [sum(tile_counts[b][0:n])
                        for n in range(ntiles)]
                    for b in range(bins)
                ]

                # self._plot_cbar(fig, ax, colors, global_edges)

        elif determine_color_type(color) != 'single':
            cmap = retrieve_cmap(self.kw.get('cmap', 'default'))
            colors = cmap(np.linspace(0.05, 0.95, ntiles))
            
            level_height = max(bin_counts) / ntiles
            heights = [
                [min((lvl + 1) * level_height, float(bin_counts[b])) - lvl * level_height 
                    for lvl in range(ntiles)] 
                for b in range(bins)
            ]
            bottoms = [
                [lvl * level_height 
                    for lvl in range(ntiles)] 
                for _ in range(bins)
            ]

            bin_idx = None
            

        else:
            # Computations are light, so performance should be acceptable
            # even with this amount of for cycles and clarity can be prioritized

            ntiles = 1
            colors = [color]
            heights = [[float(bin_counts[b])] for b in range(bins)]
            bottoms = [[0.0] for _ in range(bins)]

            bin_idx = None

        for b in range(bins):

            try:
                if not bin_idx:
                    pass
            except Exception:
                if not np.any(bin_idx == b):
                    continue

            for tile in range(ntiles):

                if heights[b][tile] <= 0:
                    continue

                self._plot_tiles(
                    ax,
                    data = self.bin_locs[b],
                    height = heights[b][tile],
                    widths = self.bin_widths[b],
                    color = colors[tile],
                    bottom = bottoms[b][tile],
                    zorder = 10
                )
    

    def _plot_tiles(self, ax, data: np.ndarray, height: np.ndarray, widths: np.ndarray, 
                    bottom: float = 0.0, color: Any = None, **kwargs) -> None:
        
        alignment = self.kwargs.get('alignment', 'edge')
        outline = self.kwargs.get('outline', False)
        outline_color = self.kwargs.get('outline_color', 'blend in')
        if outline_color == 'blend in':
            outline_color = self.kwargs.get('background', 'white')
        outline_width = self.kwargs.get('outline_width', 0)

        ax.bar(
            data,
            height,
            width=widths,
            bottom=bottom,
            color=color,
            align=alignment,
            edgecolor=outline_color if outline else 'none',
            linewidth=outline_width if outline else 0,
            **kwargs
        )


    # def _plot_legend(self, ax, handles: list) -> None:

    #     ax.legend(
    #         handles=handles,
    #         loc="lower center",
    #         bbox_to_anchor=(0.5, -0.2),
    #         ncol=len(handles),
    #         frameon=False,
    #         fontsize=9,
    #         labelcolor=self.kw.get('text_color', 'black'),
    #         handlelength=1.2,
    #         handletextpad=0.5,
    #         columnspacing=1.0
    #     )

    # def _plot_cbar(self, fig, ax, colors, global_edges) -> None:
    #     """
    #     Discrete horizontal colorbar for n-tiles.

    #     IMPORTANT: Uses fig.colorbar(..., ax=ax) instead of fig.add_axes(...)
    #     to avoid Shiny coordmap crashing on Axes without SubplotSpec.
    #     """
    #     if fig is None:
    #         fig = ax.figure

    #     ntiles = self.kw.get('ntiles', 10)
    #     outline = self.kw.get('outline', False)
    #     outline_color = self.kw.get('outline_color', 'blend in')
    #     if outline_color == 'blend in':
    #         outline_color = self.kw.get('background', 'white')
    #     outline_width = self.kw.get('outline_width', 0)
    #     discretize_col = self.kw.get('discretize', None)

    #     n = int(ntiles)
    #     if n < 1:
    #         return

    #     edges = np.asarray(global_edges, dtype=float)
    #     if edges.size != (n + 1):
    #         edges = np.linspace(0.0, 1.0, n + 1)

    #     # Discrete mapping: bins [0..n] with n colors
    #     cmap = mpl.colors.ListedColormap(list(colors))
    #     boundaries = np.arange(n + 1)
    #     norm = mpl.colors.BoundaryNorm(boundaries, cmap.N)

    #     sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    #     sm.set_array([])

    #     cbar = fig.colorbar(
    #         sm,
    #         ax=ax,
    #         orientation="horizontal",
    #         pad=0.10,
    #         fraction=0.045,
    #         ticks=boundaries,
    #         spacing="uniform",
    #         drawedges=bool(outline),
    #     )

    #     cbar.ax.tick_params(axis="x", length=0, pad=4, colors=self.kw.get('text_color', 'black'))
    #     units = Stats().stat_units(discretize_col)
    #     units = "" if units is None else f' [{units}]'
    #     cbar.set_label(f'{discretize_col}{units}', color=self.kw.get('text_color', 'black'), fontsize=10, labelpad=10)

    #     finite_edges = edges[np.isfinite(edges)]
    #     span = float(finite_edges.max() - finite_edges.min()) if finite_edges.size >= 2 else 0.0

    #     def fmt_val(v):
    #         if not np.isfinite(v):
    #             return "NA"
    #         if not np.isfinite(span) or span < 10:
    #             return f"{v:.2g}"
    #         return f"{int(np.rint(v))}"

    #     cbar.ax.set_xticklabels([fmt_val(v) for v in edges], fontsize=9, color=self.kw.get('text_color', 'black'))

    #     if not outline:
    #         cbar.outline.set_visible(False)
    #     else:
    #         cbar.outline.set_edgecolor(outline_color)
    #         cbar.outline.set_linewidth(outline_width)

    def _annotate_theta_axis(self, ax, create: bool = False) -> None:

        if self.kw.get('label_theta', True):
            if create:
                for angle in range(0, 360, 45):
                    ax.text(np.deg2rad(angle), self.OUTER_RADIUS + 0.1, f"{angle}°", 
                            ha='center', va='center', fontsize=10, color=self.kw.get('text_color', 'black'), fontweight="medium", zorder=500)
            else:
                ax.tick_params(axis="x", labelcolor=self.kw.get('text_color', 'black'))
        elif not self.kw.get('label_theta', True):
            ax.set_xticklabels([])
        
    def _annotate_hist_r_axis(self, ax) -> None:
        r_loc = self.kwargs.get('r_loc', 75)

        peak = float(np.nanmax(self.bin_counts)) if np.size(self.bin_counts) else 0.0
        if not np.isfinite(peak) or peak <= 0:
            ax.set_ylim(0, 1.0)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.set_yticklabels([])
            return

        ax.set_ylim(0, peak * 1.05)
        ax.set_yticks(np.linspace(0, peak, 6))
        ax.set_yticklabels([])

        if self.kwargs.get('label_r', True):
            max_val = int(np.ceil(peak))
            step = max(1, int(np.ceil(max_val / 5)))
            for r in range(step, max_val + 1, step):
                ax.text(
                    np.deg2rad(r_loc),
                    r,
                    str(r),
                    ha="center",
                    va="center",
                    fontsize=10,
                    zorder=100,
                    color=self.kwargs.get('label_r_color', 'black'),
                    fontweight="medium",
                )



plot_directional_distribution_colormesh = DirectionalDistributionDensity().plot_colormesh
plot_directional_distribution_line = DirectionalDistributionDensity().plot_line

plot_directional_distribution_hist = DirectionalDistributionHist().plot_hist