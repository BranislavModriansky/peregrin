from math import ceil
from typing import Literal, Optional

from ..computing import calculator as calc
from .input import PeregrinInputDF, InputMetadata
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from .preprocessor import balance_data




def _assess_duration(data: pl.DataFrame) -> dict:
    metadata = data.metadata
    nframes = metadata.get('nframes')

    tracks = data.group_by('track_id').len()

    max_exp_points = nframes
    mean_points  = tracks.mean()
    median_points = tracks.median()

    return {
        'max_expected_track_points': max_exp_points,
        'average_track_npoints': mean_points,
        'median_track_npoints': median_points,
        'average_track_quality': mean_points / max_exp_points,
        'median_track_quality': median_points / max_exp_points,
    }

def _plot_duration_distributions(data: pl.DataFrame, categories: list[str]) -> plt.Figure:
    d = ceil(len(categories) ** 0.5)
    fig, ax = plt.subplots(d, d, figsize=(d*6, d*6), squeeze=False)
    ax = ax.flatten()

    data = data.with_columns([
        (pl.col('track_uid').len().over('track_uid')).alias('npoints')
    ])

    for i, cat in enumerate(categories):
        for group_key, group in data.group_by(categories[i:]):
            label = '.'.join(map(str, group_key))
            sns.kdeplot(x=group['npoints'].to_numpy(), ax=ax[i], label=label, clip=[0, group['npoints'].max()])
        ax[i].set_xlim(0, group['npoints'].max())
        ax[i].set_yticks([round(v, 2) for v in np.linspace(0, ax[i].get_ylim()[1], 5)])
        ax[i].tick_params(axis='both', length=0)
        ax[i].set_title(f'{cat}s', fontweight='bold')
        ax[i].set_xlabel('Track points', fontweight='bold')
        ax[i].set_ylabel('Density', fontweight='bold')
        ax[i].legend(edgecolor='none', fontsize='small')

    for j in range(i + 1, d * d):
        fig.delaxes(ax[j])

    plt.close(fig)
    return fig



def assess_data_quality(
    data: pl.DataFrame,
    *,
    balance: bool = True, 
    target_categories: Literal['highest', 'all'] | list[str] = 'all',
    **kw
):
    metadata = InputMetadata()
    if hasattr(data, 'metadata'):
        metadata = data.metadata
    result, data = balance_data(data, target_categories=target_categories, **kw)

    if not balance:
        return result
    return result, PeregrinInputDF(data, metadata=metadata)


def assess_track_quality(data: pl.DataFrame):
    """
    Evaluate the quality of the given data.

    Parameters
    ----------
    data : pl.DataFrame
        The loaded data frame <- result of the `load_data(...)` function.
    **kw
        Additional keyword arguments for evaluation.

    Returns
    -------
    dict
        A dictionary containing quality control metrics and suggestions.
    """
    return
    categories = [col for col in calc.DEFAULT_CATEGORIES if col in data.columns and col != 'track_uid'][::-1]

    figure = _plot_duration_distributions(data, categories)
    durations = _assess_duration(data)
    return {
        'stats': durations,
        'figure': figure
    }

