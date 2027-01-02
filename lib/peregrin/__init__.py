from functools import lru_cache
from .src.messages import logger, exceptions

from .src.data_handling import PeregrinDF, load_data, make_tree
from .src.filtering import Filter, filter
from .src.object_interface import create_object
from .src.computing import (
    Calculator,
    calculator,
    compute_spots,
    compute_tracks,
    compute_timepoints,
    compute_timelags,
    select_categories,
    category_columns,
    data_columns,
)


from .src.graph_assembly.graphs import (
    directional_distribution,
    msd,
)


@lru_cache(maxsize=1)
def _get_calculator():
    from .src.computing import calculator
    return calculator

calc = _get_calculator()


__all__ = [name for name in globals() if not name.startswith("_")]