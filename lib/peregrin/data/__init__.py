from ..src.data_handling import make_tree, load_data

from typing import Literal
import polars as pl


EXEMPLARY_DATA = {
    'b_cells': {'source': r'https://github.com/BranislavModriansky/peregrin/tree/main/cell-tracking-data/01'}
}


def exemplary_metadata(exemplary: Literal['b_cells']) -> dict:
    match exemplary:
        case 'b_cells':
            return EXEMPLARY_DATA['b_cells']

def load_exemplary(exemplary: Literal['b_cells']) -> pl.DataFrame:
    """
    Load exemplary data.

    Choose any of `'b_cells'`, ...
    """
    match exemplary:
        case 'b_cells':
            exemplary_data = load_data(make_tree(EXEMPLARY_DATA['b_cells']['source']))

    return exemplary_data


__all__ = ['load_exemplary', 'exemplary_metadata']