import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from typing import Any, Literal, Optional
from scipy.special import i0
from scipy.stats import vonmises
from scipy.special import i0

from ._stats import (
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
from ...formatter import GraphFormatter
from ....utils import map_aliases, ensure_polars, is_empty
from ....messages import log
from ....computing import calculator as calc, select_categories



def _get_angles(data: pl.DataFrame, wrap: bool = True, **kw) -> np.ndarray:
    """
    Extract and optionally wrap angle values from the DataFrame.

    Parameters
    ----------
    data : pl.DataFrame
        Input DataFrame.
    wrap : bool, default True
        Whether to wrap angles in radians to the range [0, 2π).

        *Additional keyword arguments:*

    column : str, default 'direction_mean'
        Name of the column containing angle values in the DataFrame.

    Returns
    -------
    np.ndarray
        Array of valid angle values.
    """
    column = kw.get('column', 'direction_mean')
    angles = data[column].to_numpy()
    angles = angles % (2 * np.pi) if wrap else angles

    valid_angles = np.isfinite(angles)
    if not np.all(valid_angles):
        dropped = int((~valid_angles).sum())
        data = data[valid_angles]
        angles = angles[valid_angles]
        log(f"Ignored {dropped} rows with invalid angle values.", class_='DataWarning')

    return angles


def _get_weights(data: pl.DataFrame, weights: str) -> np.ndarray:
    """
    Extract and validate weight values from the DataFrame.

    Parameters
    ----------
    data : pl.DataFrame
        Input DataFrame.
    weights : str
        Name of the column containing weight values in the DataFrame.

    Returns
    -------
    np.ndarray
        Array of valid weight values.
    """
    if weights is None:
        return None
    
    if weights not in data.columns:
        log(f"<weights> column: '{weights}' not found in the DataFrame.", class_="ValueError")

    weights = data[weights].cast(pl.Float64, strict=False).to_numpy()

    if np.any(weights[np.isfinite(weights)] < 0):
        log(f"<weights> values contain negative entries -> shifting values by {abs(weights.min())}.", class_="DataWarning")
        weights = weights + abs(weights.min())

    if not np.all(np.isfinite(weights)):
        log(f"Invalid <weights> parameter: '{weights}'. Contains non-finite values. -> Ignoring weight.", class_="DataError")
        return None

    return weights


class _DensMutual:

    THETA_LINESPACE = 1440
    KAPPA = 25  

    ALIASES = {
        'figsize': ['fig_size', 'figure_size']
    }

    @property
    def projection(self):
        return 'polar'

    @property
    def figsize(self):
        return (6, 6)


    def _graph_primer(self, data: pl.DataFrame, categories: Optional[dict[str, list[Any]]] = None) -> np.ndarray:
        data = ensure_polars(data).clone()

        if is_empty(data):
            return GraphFormatter(self)
        
        if categories:
            data = select_categories(data, categories)

        data = calc.equate(data, 'tracks', 'direction_mean')

        angles  = _get_angles(data, **self.kw)
        if angles.size < 2:
            log(f"Input array has less than 2 valid data points: {angles.size}", class_="InsufficientDataError")
            return None
        
        theta_linespace = self.kw.get('theta_linespace', self.THETA_LINESPACE)
        theta = np.linspace(0, 2 * np.pi, theta_linespace, endpoint=False)
        kappa = self.kw.get('kappa', self.KAPPA)

        return angles, theta, kappa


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

        
    def _annotate_dens_r_axis(self, ax, rmax) -> None:
        r_loc = self.kw.get('r_loc', 165)

        if self.kw.get('label_r', True):
            ax.tick_params(axis="y", labelcolor=self.kw.get('text_color', 'black'))

            ax.set_ylim(0, rmax * 1.1)
            ax.set_yticks(np.linspace(0, rmax, 5))
            
            ax.set_yticklabels(['', f'{rmax * 0.25:.2f}', f'{rmax * 0.50:.2f}', f'{rmax * 0.75:.2f}', f'{rmax:.2f}'])
            ax.set_rlabel_position(r_loc)
            ax.yaxis.label.set_color(self.kw.get('label_r_color', 'lightgrey'))
            ax.yaxis.label.set_fontweight("medium")
        else:
            ax.set_yticklabels([])



class Line(_DensMutual):

    def __init__(self):
        self.figure: Optional[plt.Figure] = None
        self.kw: dict = {}

    def __call__(
        self,
        data: pl.DataFrame,
        categories: Optional[dict[str, list[Any]]] = None,
        **kw
    ) -> GraphFormatter:
        self.kw = map_aliases(kw, self.ALIASES)
        angles, theta, kappa = self._graph_primer(data, categories)

        ax = self.kw.get('ax', None)
        if ax is None:
            self.figure, ax = plt.subplots(figsize=kw.get('figsize', (6, 6)), subplot_kw={'projection': 'polar'})

        density = vonmises_pdf_density(angles, theta, kappa)
        bounds  = vonmises_pdf_bounds(kappa)

        if self.kw.get('normalize', True):
            bounds = (float(density.min()), float(density.max()))

        bounds = (
            self.kw.get('vmin', bounds[0]),
            self.kw.get('vmax', bounds[1]),
        )

        line = self.kw.get('line', True)
        fill = self.kw.get('fill', True)
        line_color = self.kw.get('color', 'royalblue')
        fill_color = self.kw.get('fill_color', 'match')
        if fill_color == 'match':
            fill_color = line_color
        line_width = self.kw.get('line_width', 2)
        fill_alpha = self.kw.get('fill_alpha', 0.4)

        if line:
            ax.plot(
                theta, 
                density, 
                color=line_color,
                linewidth=line_width,
                zorder=9 
            )
        
        if fill:
            ax.fill_between(
                theta, 
                0, 
                density, 
                color=fill_color, 
                alpha=fill_alpha,
                zorder=5,
                linewidth=0
            )

        self._dials(ax, angles, density, theta)
        self._annotate_theta_axis(ax)
        self._annotate_dens_r_axis(ax, bounds[1])

        ax.grid(self.kw.get('grid', True), which='both', color=self.kw.get('grid_color', 'whitesmoke'))
        ax.set_facecolor(self.kw.get('background', 'white'))
        self.figure.set_facecolor(self.kw.get('facecolor', 'none'))

        ax.set_xlabel(self.kw.get('xlabel', 'Direction'), color=self.kw.get('text_color', 'black'))
        ax.set_ylabel(self.kw.get('ylabel', 'von Mises PDF'), color=self.kw.get('text_color', 'black'))

        if self.kw.get('title', None) is not None:
            ax.set_title(self.kw.get('title', ''), color=self.kw.get('text_color', 'black'), fontsize=14, pad=20)

        if self.kw.get('no_figure', False):
            return
        plt.close(self.figure)
        return GraphFormatter(self)


    def _dials(self, ax, angles, density, theta) -> None:
            mean = self.kw.get('mean', True)
            peak = self.kw.get('peak', True)
            mean_color = self.kw.get('mean_color', 'black')
            mean_width = self.kw.get('mean_width', 3)
            peak_color = self.kw.get('peak_color', self.kw.get('color', 'royalblue'))
            peak_width = self.kw.get('peak_width', 2)
    
            if mean:
                sin_sum = np.sum(np.sin(angles))
                cos_sum = np.sum(np.cos(angles))
    
                prominent_angle = np.arctan2(sin_sum, cos_sum)
    
                length = np.interp(prominent_angle, theta, density)
    
                ax.vlines(prominent_angle, 0, length, color=mean_color, linewidth=mean_width, zorder=7)
            
            if peak:
                peak_angle = theta[np.argmax(density)]
    
                ax.vlines(peak_angle, 0, density[np.argmax(density)], color=peak_color, linewidth=peak_width, zorder=6)
    


class Colormesh(_DensMutual):

    def __init__(self):
        self.figure: Optional[plt.Figure] = None 
        self.kw: dict = {}

    def __call__(
        self,
        data: pl.DataFrame,
        categories: Optional[dict[str, list[Any]]] = None,
        **kw
    ) -> Optional[GraphFormatter]:
        self.kw = map_aliases(kw, self.ALIASES)

        angles, theta, kappa = self._graph_primer(data, categories)

        ax = self.kw.get('ax', None)
        if ax is None:
            self.figure, ax = plt.subplots(figsize=kw.get('figsize', (6, 6)), subplot_kw={'projection': 'polar'})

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
        if self.figure is not None:
            self.figure.set_facecolor(kw.get('facecolor', 'none'))
            cbar = self.figure.colorbar(sm, ax=ax, orientation='horizontal', pad=0.115, fraction=0.045)
            cbar.set_ticks([])
        else:
            cbar = plt.colorbar(sm, ax=ax, orientation='horizontal', pad=0.115, fraction=0.045)
            cbar.set_ticks([])

        for i, value in enumerate(bounds):
            cbar.ax.text(0.015 if i == 0 else 0.985, -0.75, f'{value:.2f}', va='center', ha='center', color=kw.get('text_color', 'black'), transform=cbar.ax.transAxes, fontsize=9, fontstyle='italic')

        cbar.set_label("Density", labelpad=10, color=kw.get('text_color', 'black'))

        plt.close(self.figure)

        if kw.get('no_figure', False):
            return
        return GraphFormatter(self)


class RoseChart:

    def __init__(self):
        self.figure: Optional[plt.Figure] = None
        self.kw: dict = {}

    def __call__(
        self, 
        data: pl.DataFrame, 
        categories: Optional[dict[str, list[Any]]] = None,
        **kw
    ) -> Optional[GraphFormatter]:
        self.figure = None
        data = ensure_polars(data).clone()
        # self.kw = map_aliases(kw, self.ALIASES)
        self.kw = kw

        if is_empty(data):
            return GraphFormatter(self)
        
        if categories:
            data = select_categories(data, categories)

        weights = self.kw.get('weights', None)
        discretize = self.kw.get('discretize', None)
        
        columns = ['direction_mean']

        if weights is not None:
            columns.append(weights)
        if discretize is not None:
            columns.append(discretize)

        data = calc.equate(data, 'tracks', columns, **self.kw)

        angles = _get_angles(data, **self.kw)
        if weights is not None:
            weights = _get_weights(data, weights)

        if angles.size < 2:
            log(f"Input array has less than 2 valid data points: {angles.size}", class_="InsufficientDataError")
            return GraphFormatter(self)

        bins = self.kw.get('bins', 16)
        if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
            raise ValueError("<bins> must be a positive integer.")

        gap = self.kw.get('gap', 0)
        try:
            gap = float(gap)
        except (TypeError, ValueError):
            raise ValueError("<gap> must be in the range [0, 1).") from None
        if not np.isfinite(gap) or not 0 <= gap < 1:
            raise ValueError("<gap> must be in the range [0, 1).")

        ax = self.kw.get('ax', None)
        if ax is None:
            self.figure, ax = plt.subplots(figsize=self.figsize, subplot_kw={"projection": "polar"})

        self.bin_edges, self.bin_widths, self.bin_locs, self.bin_counts = get_bins(angles, bins, gap)
        self.angles = angles
        if weights is not None:
            self.bin_counts, _ = np.histogram(angles, bins=self.bin_edges, weights=weights)

        self._polar_hist(data, ax, weights)
        self._annotate_theta_axis(ax)
        self._annotate_hist_r_axis(ax)

        ax.grid(visible=self.kw.get('grid', True), which='both', color=self.kw.get('grid_color', 'lightgray'))
        ax.set_facecolor(self.kw.get('background', 'white'))
        self.figure.set_facecolor(self.kw.get('facecolor', 'none'))

        if self.kw.get('title', None) is not None:
            ax.set_title(self.kw.get('title', ''), color=self.kw.get('text_color', 'black'), fontsize=14, pad=20)

        plt.close(self.figure)

        if self.kw.get('no_figure', False):
            return None
        return GraphFormatter(self)


    @property
    def projection(self):
        return 'polar'

    @property
    def figsize(self):
        """ Get the figure size (width, height). """
        return self.kw.get('figsize', (6, 6))

    def _polar_hist(
        self,
        data: pl.DataFrame,
        ax,
        weights: Optional[np.ndarray]
    ) -> None:
        bins = self.bin_counts.size
        color = self.kw.get('color', 'default')
        discretize = self.kw.get('discretize')

        if discretize is not None:
            if discretize not in data.columns:
                raise ValueError(f"<discretize> column '{discretize}' not found in data.")

            values = data[discretize]
            if values.dtype.is_numeric():
                ntiles = self.kw.get('ntiles', 6)
                if isinstance(ntiles, bool) or not isinstance(ntiles, (int, np.integer)) or ntiles < 1:
                    raise ValueError("<ntiles> must be a positive integer.")

                numeric_values = values.cast(pl.Float64, strict=False).to_numpy()
                finite = np.isfinite(numeric_values)
                tile_spans = np.zeros(numeric_values.size, dtype=int)
                if np.any(finite):
                    quantiles = np.quantile(numeric_values[finite], np.linspace(0.0, 1.0, ntiles + 1))
                    if not np.allclose(quantiles, quantiles[0]):
                        tile_spans[finite] = np.digitize(numeric_values[finite], quantiles[1:-1])

                cmap = retrieve_cmap(self.kw.get('cmap', 'default'))
                colors = cmap(np.linspace(0.05, 0.95, ntiles))
                groups = [tile_spans == tile for tile in range(ntiles)]
            else:
                members = values.to_list()
                unique_members = list(dict.fromkeys(members)) or [None]
                groups = [
                    np.asarray([member == category for member in members], dtype=bool)
                    for category in unique_members
                ]
                member_colors = paint(data, color_by=discretize, color=color)
                colors = [member_colors.get(member, 'black') for member in unique_members]

            counts = np.asarray([
                np.histogram(
                    self.angles[group],
                    bins=self.bin_edges,
                    weights=None if weights is None else weights[group]
                )[0]
                for group in groups
            ], dtype=float)
            bottoms = np.vstack([
                np.sum(counts[:tile], axis=0)
                for tile in range(len(groups))
            ])

        elif determine_color_type(color) != 'single':
            ntiles = self.kw.get('ntiles', 6)
            if isinstance(ntiles, bool) or not isinstance(ntiles, (int, np.integer)) or ntiles < 1:
                raise ValueError("<ntiles> must be a positive integer.")

            cmap = retrieve_cmap(self.kw.get('cmap', color if color != 'default' else 'default'))
            colors = cmap(np.linspace(0.05, 0.95, ntiles))
            layer_height = float(np.max(self.bin_counts)) / ntiles if self.bin_counts.size else 0.0
            counts = np.asarray([
                np.clip(self.bin_counts - tile * layer_height, 0.0, layer_height)
                for tile in range(ntiles)
            ])
            bottoms = np.asarray([
                np.full(bins, tile * layer_height)
                for tile in range(ntiles)
            ])

        else:
            colors = [color]
            counts = self.bin_counts[np.newaxis, :].astype(float)
            bottoms = np.zeros_like(counts)

        for tile, (height, bottom) in enumerate(zip(counts, bottoms)):
            self._plot_tiles(
                ax,
                data=self.bin_locs,
                height=height,
                widths=self.bin_widths,
                color=colors[tile],
                bottom=bottom,
                zorder=10
            )
    

    def _plot_tiles(self, ax, data: np.ndarray, height: np.ndarray, widths: np.ndarray, 
                    bottom: float = 0.0, color: Any = None, **kwargs) -> None:
        
        alignment = self.kw.get('alignment', 'edge')
        outline = self.kw.get('outline', True)
        outline_color = self.kw.get('outline_color', 'background')
        if outline_color == 'background':
            outline_color = self.kw.get('background', 'white')
        outline_width = self.kw.get('outline_width', 2.5)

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

    # def _plot_cbar(self, self.figure, ax, colors, global_edges) -> None:
    #     """
    #     Discrete horizontal colorbar for n-tiles.

    #     IMPORTANT: Uses self.figure.colorbar(..., ax=ax) instead of self.figure.add_axes(...)
    #     to avoid Shiny coordmap crashing on Axes without SubplotSpec.
    #     """
    #     if self.figure is None:
    #         self.figure = ax.figure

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

    #     cbar = self.figure.colorbar(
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
        r_loc = self.kw.get('r_loc', 75)

        peak = float(np.nanmax(self.bin_counts)) if np.size(self.bin_counts) else 0.0
        if not np.isfinite(peak) or peak <= 0:
            ax.set_ylim(0, 1.0)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.set_yticklabels([])
            return

        ax.set_ylim(0, peak * 1.07)
        ax.set_yticks(np.linspace(0, peak, 6))
        ax.set_yticklabels([])

        if self.kw.get('label_r', True):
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
                    color=self.kw.get('label_r_color', 'black'),
                    fontweight="medium",
                )



plot_line = Line()
plot_colormesh = Colormesh()
plot_rosechart = RoseChart()