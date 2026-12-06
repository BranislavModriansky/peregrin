from functools import lru_cache
from src.messages import logger, exceptions

from src.data_handling import load_data, make_tree
from src.object_interface import create_object


from src.graph_assembly.graphs.directional_distribution import (
    plot_directional_distribution_colormesh,
    plot_directional_distribution_line,
    plot_directional_distribution_rosechart
)


@lru_cache(maxsize=1)
def _get_computers():
    from src.data_compute import Calc
    _calc = Calc()
    return _calc.spots, _calc.tracks, _calc.timepoints, _calc.timelags

compute_spots, compute_tracks, compute_timepoints, compute_timelags = _get_computers()


__all__ = [name for name in globals() if not name.startswith("_")]