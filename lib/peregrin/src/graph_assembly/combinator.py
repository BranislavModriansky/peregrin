from .formatter import GraphFormatter
from ..messages import log
from ..utils import get_aliases, is_empty, ensure_polars
from ..data_handler import filter_categories
from typing import Literal, Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import polars as pl


class Report:


    BUILDERS = {
        ...
    }

    ALIASES = {}

    def __call__(
        self,
        data: pl.DataFrame,
        *builders: list[Callable, dict], 
        categories: Optional[dict[str, list]] = None,
        layout: Literal['grid', 'horizontal', 'vertical'] | list[list[int]] | np.ndarray = 'grid',
        **kw
    ) -> plt.Figure:
        """
        Combine multiple graph builders into a single report figure.

        Parameters
        ----------
        data : pl.DataFrame
            Input data for the report.
        *builders : list[Callable, dict]
            Lists containing the Graph builder and its keyword arguments that are to be included in the report chart.
        categories : dict[str, list], optional
            Included categories.
        layout : Literal['grid', 'horizontal', 'vertical'] | list[list[int]] | np.ndarray, default 'grid'
            Layout of the report.
    
            *Additional keyword arguments:*

        figsize : tuple, optional
            Figure size for the report figure.
        dpi : int, default 150
            Dots per inch (resolution) for the report figure.
        transpose : bool, default False
            Whether to transpose the layout of the report figure.
        """
        data = ensure_polars(data).clone() if data is not None else pl.DataFrame()
        self.kw = get_aliases(kw, self.ALIASES)

        if is_empty(data):
            log("Input DataFrame is empty.", class_='EmptyDataError')
        
        if categories:
            data = filter_categories(data, categories)

        builders = list(builders)
        for i, builder in enumerate(builders):
            if isinstance(builder, (Callable, str)):
                builders[i] = [builder, {}]

        layout = self._get_layout(len(builders), layout)
        if not builders:
            return plt.figure(figsize=kw.get('figsize', (8, 6)), dpi=kw.get('dpi', 150))

        ids = sorted(i for i in set(layout.flatten()) if i >= 0)

        builder_sizes = []
        for builder, builder_kw in builders:

            builder_size = builder_kw.get('figsize')
            if builder_size is None:
                builder_size = builder.figsize

            try:
                size = np.asarray(builder_size, dtype=float)
            except (TypeError, ValueError) as e:
                log(f"Invalid subplot <figsize> parameter: {builder_size}", class_=e)

            builder_sizes.append((float(size[0]), float(size[1])))

        max_width = max(size[0] for size in builder_sizes)
        max_height = max(size[1] for size in builder_sizes)
        
        col_widths = [
            max((builder_sizes[i][0] for i in ids if np.any(layout[:, column] == i)),
                default=max_width) for column in range(layout.shape[1])
        ]
        row_heights = [
            max((builder_sizes[i][1] for i in ids if np.any(layout[row] == i)),
                default=max_height) for row in range(layout.shape[0])
        ]

        figsize = kw.get('figsize')
        if figsize is None:
            figsize = (sum(col_widths), sum(row_heights))

        fig = plt.figure(figsize=figsize, dpi=kw.get('dpi', 150))
        gridspec = fig.add_gridspec(
            *layout.shape,
            width_ratios=col_widths,
            height_ratios=row_heights,
        )

        axes = {}
        for i in ids:
            builder, builder_kw = builders[i]

            position = np.argwhere(layout == i)[0]
            
            projection = builder[0].projection if hasattr(builder[0], 'projection') else None
            polar = projection == 'polar' or builder_kw.get('align_start', False)

            axes[i] = fig.add_subplot(gridspec[position[0], position[1]], polar=polar)
            builder(data, categories, ax = axes[i], no_figure = True, **builder_kw)
            
            if not polar:
                axes[i].set_box_aspect(builder_sizes[i][1] / builder_sizes[i][0])

        return fig


    def _get_layout(self, n: int, layout: Literal['grid', 'horizontal', 'vertical'] | list[list[int]] | np.ndarray = 'grid'):
        if n == 0:
            return np.empty((0, 0), dtype=int)

        match layout:
            case 'grid':
                d = int(np.ceil(np.sqrt(n)))
                layout = np.full((d, d), -1, dtype=int)
                layout.flat[:n] = np.arange(n)
            case 'horizontal':
                layout = np.array([[i for i in range(n)]])
            case 'vertical':
                layout = np.array([[i] for i in range(n)])
            case _:
                if isinstance(layout, list):
                    layout = np.array(layout)
                elif not isinstance(layout, np.ndarray):
                    log(f"Unsupported layout format: {layout}")

        if 0 not in layout:
            layout -= 1

        if self.kw.get('transpose', False):
            return layout.T
        return layout


report = Report()