import numpy as np
import polars as pl
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from typing import Any, Literal, Optional
from scipy.special import i0
from scipy.stats import vonmises
from scipy.special import i0

from ...painter import retrieve_cmap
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


class VonmisesPDF:

    THETA_LINESPACE = 1440
    KAPPA = 25

    def plot_colormesh(
        self,
        data: pl.DataFrame,
        categories: Optional[dict[str, list[Any]]] = None,
        **kw
    ) -> 'GraphFormatter':
        self.kw = kw
        theta = self._graph_primer(data, categories)

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
        
        values = self.result['function']
        bounds = self.result['theoretical_bounds']

        if self.kw.get('normalize', True):
            bounds = (float(values.min()), float(values.max()))

        bounds = (
            self.kw.get('vmin', bounds[0]),
            self.kw.get('vmax', bounds[1]),
        )
        
        rmax = self.kw.get('rmax', 2.0)
        rmin = self.kw.get('rmin', 1.135)

        cmap = retrieve_cmap(self.kw.get('cmap', 'default'))
        
        theta_slots = 2 * np.pi / theta.size
        theta_space = (
            theta[0] - theta_slots / 2
            + np.arange(theta.size + 1) * theta_slots
        )
        colormesh_norm = Normalize(*bounds)
        ax.pcolormesh(
            theta_space,
            [rmin, rmax],
            values[np.newaxis, :],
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

        if self.kw.get('title', None) is not None:
            ax.set_title(self.kw.get('title', ''), color=self.kw.get('text_color', 'black'), fontsize=14, pad=20)

        ax.grid(False)
        ax.tick_params(labelleft=False, labelbottom=False)

        sm = plt.cm.ScalarMappable(norm=colormesh_norm, cmap=cmap)
        cbar = fig.colorbar(sm, ax=ax, orientation='horizontal', pad=0.115, fraction=0.045)
        cbar.set_ticks([])

        for i, value in enumerate(bounds):
            cbar.ax.text(0.015 if i == 0 else 0.985, -0.75, f'{value:.2f}', va='center', ha='center', color=self.kw.get('text_color', 'black'), transform=cbar.ax.transAxes, fontsize=9, fontstyle='italic')

        cbar.set_label("Density", labelpad=10, color=self.kw.get('text_color', 'black'))
        
        fig.set_facecolor(self.kw.get('facecolor', 'none'))

        self.figure = fig 
        plt.close(fig)
        return GraphFormatter(self)
        


    def plot_area(
        self,
        data: pl.DataFrame,
        categories: Optional[dict[str, list[Any]]] = None,
        **kw
    ) -> 'GraphFormatter':
        self.kw = kw
        theta = self._graph_primer(data, categories)

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})

        values = self.result['function']
        bounds = self.result['theoretical_bounds']

        if self.kw.get('normalize', True):
            bounds = (float(values.min()), float(values.max()))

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
                values, 
                color=outline_color,
                linewidth=outline_width,
                zorder=9 
            )
        
        if kde_fill:
            ax.fill_between(
                theta, 
                0, 
                values, 
                color=kde_fill_color, 
                alpha=kde_fill_alpha,
                zorder=5,
                linewidth=0
            )

        self._mean_dir_dial(ax, theta, values)
        self._annotate_theta_axis(ax)
        self._annotate_dens_r_axis(ax, values.max())
        ax.set_facecolor(self.kw.get('background', 'white'))
        fig.set_facecolor(self.kw.get('facecolor', 'none'))

        if self.kw.get('title', None) is not None:
            ax.set_title(self.kw.get('title', ''), color=self.kw.get('text_color', 'black'), fontsize=14, pad=20)

        return GraphFormatter(self)
        

    def compute_vonmises_pdf(self, angles: np.ndarray, theta: np.ndarray, kappa: int) -> dict:
        if not (0 <= kappa <= 700):
            log(f"Invalid <kappa = {kappa}> value. Must be between 0 and 700.", class_="ValueWarning")

        denom = 2 * np.pi * i0(kappa)
        theoretical_min = np.exp(-kappa) / denom  # Minimum at x = mu +/- pi
        theoretical_max = np.exp(kappa) / denom   # Maximum at x = mu

        # diff = theta[:, None] - angles[None, :]
        # kernel = np.exp(kappa * (np.cos(diff) - 1)) / (2 * np.pi * i0e(kappa))
        # return np.mean(kernel, axis=1)
        #
        function = np.mean(
            vonmises.pdf(theta[:, None], kappa, loc=angles),
            axis=1
        )
        
        return {
            'theoretical_bounds': (theoretical_min, theoretical_max),
            'function': function
        }

    def _graph_primer(self, data: pl.DataFrame, categories: Optional[dict[str, list[Any]]] = None) -> np.ndarray:
        data = ensure_polars(data).clone()

        if is_empty(data):
            return GraphFormatter(self)
        
        if categories:
            data = categorize(data, categories)

        data = self._check_df(data)

        self.angles  = self._get_angles(data)
        if self.angles.size < 2:
            log(f"Input array has less than 2 valid data points: {self.angles.size}", class_="InsufficientDataError")
            return None
        
        theta_linespace = self.kw.get('theta_linespace', self.THETA_LINESPACE)
        theta = np.linspace(0, 2 * np.pi, theta_linespace, endpoint=False)
        kappa = self.kw.get('kappa', self.KAPPA)

        self.result = self.compute_vonmises_pdf(self.angles, theta, kappa)

        return theta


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
            self.data = self.data.iloc[valid_angles].copy()
            angles = angles[valid_angles]
            log(f"Ignored {dropped} rows with invalid angle values.", class_='DataWarning')

        return angles
    
    
    def _mean_dir_dial(self, ax, theta, values) -> None:
        show_abs_average = self.kw.get('show_abs_average', True)
        mean_angle_color = self.kw.get('mean_angle_color', 'black')
        mean_angle_width = self.kw.get('mean_angle_width', 3)
        peak_direction_trend = self.kw.get('peak_direction_trend', False)
        peak_direction_trend_color = self.kw.get('peak_direction_trend_color', 'red')
        peak_direction_trend_width = self.kw.get('peak_direction_trend_width', 1)

        if show_abs_average:
            sin_sum = np.sum(np.sin(self.angles))
            cos_sum = np.sum(np.cos(self.angles))

            prominent_angle = np.arctan2(sin_sum, cos_sum)

            length = np.interp(prominent_angle, theta, values)

            ax.vlines(prominent_angle, 0, length, color=mean_angle_color, linewidth=mean_angle_width, zorder=7)
        
        if peak_direction_trend:
            peak_angle = theta[np.argmax(values)]

            ax.vlines(peak_angle, 0, values[np.argmax(values)], color=peak_direction_trend_color, linewidth=peak_direction_trend_width, zorder=6)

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



















