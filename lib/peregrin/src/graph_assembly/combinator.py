from .formatter import GraphFormatter
from ..messages import log
from ..utils import get_aliases, is_empty, ensure_polars
from ..data_handling import filter_categories
from typing import Literal, Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# class Combinator:

#     def _collect_figures(self, *objects: 'GraphFormatter' | plt.Figure):
#         """
#         Combine multiple graph figures into a single figure.
#         """

#         graph_objects = []
#         for i, obj in enumerate(objects):
#             if isinstance(obj, plt.Figure):
#                 graph_objects.append(obj)
#             elif isinstance(obj, GraphFormatter):
#                 graph_objects.append(obj.figure)
#             else:
#                 log(f"Unsupported graph ({i+1}) type: {type(obj)}")

#         return graph_objects
    

#     def combine(self, *graphs: 'GraphFormatter' | plt.Figure, layout: Literal['grid', 'horizontal', 'vertical'] | list[list[int]] | np.ndarray = 'grid', **kw):

#         transpose = kw.get('transpose', False)
#         figsize = kw.get('figsize', (8, 6))


#         graphs = self._collect_figures(*graphs)

#         match layout:
#             case 'grid':
#                 d = int(np.ceil(np.sqrt(len(graphs))))
#                 layout = np.array([[cell + row * d for cell in range(d)] for row in range(d)])
#             case 'horizontal':
#                 layout = np.array([[i for i in range(len(graphs))]])
#             case 'vertical':
#                 layout = np.array([[i] for i in range(len(graphs))])
#             case _:
#                 if isinstance(layout, list):
#                     layout = np.array(layout)
#                 elif not isinstance(layout, np.ndarray):
#                     log(f"Unsupported layout format: {layout}")

#         if 0 not in layout:
#             layout -= 1

#         ids = sorted(set(layout.flatten()))
#         fig = plt.figure(figsize=figsize)
#         gs = fig.add_gridspec(*layout.shape)


class Combinator:


    BUILDERS = {
        ...
    }

    ALIASES = {}

    def report(
        self,
        data: pl.DataFrame,
        *builders: list[Callable, dict], 
        categories: Optional[dict[str, list]] = None,
        layout: Literal['grid', 'horizontal', 'vertical'] | list[list[int]] | np.ndarray = 'grid',
        **kw
    ):
        """
        Combine multiple graph builders into a single report figure.
        """
        data = ensure_polars(data).clone() if data is not None else pl.DataFrame()
        self.kw = get_aliases(kw, self.ALIASES)

        if is_empty(data):
            log("Input DataFrame is empty.", class_='EmptyDataError')
        
        if categories:
            data = filter_categories(data, categories)

        for i, builder in enumerate(builders):
            if isinstance(builder, (Callable, str)):
                builders[i] = (builder, {})

        layout = self._get_layout(len(builders), layout)

        figsize = kw.get('figsize', None)
        if figsize is None:
            figsize = (layout.shape[1] * 6, layout.shape[0] * 5)

        fig = plt.figure(figsize = figsize)
        if not builders:
            return fig

        ids = sorted(i for i in set(layout.flatten()) if i >= 0)
        gridspec = fig.add_gridspec(*layout.shape)

        axes = {}
        for i in ids:
            position = np.argwhere(layout == i)[0]

            projection = builders[i][0].projection if hasattr(builders[i][0], 'projection') else None
            polar = projection == 'polar'

            axes[i] = fig.add_subplot(gridspec[position[0], position[1]], polar = polar)
            builder, builder_kw = builders[i]
            builder(data, categories, ax = axes[i], no_figure = True, **builder_kw)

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


report = Combinator().report