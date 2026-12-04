import matplotlib
import polars as pl

matplotlib.use('Agg')

import pytest
from matplotlib.collections import PolyCollection

from src.visualization._tooltip_toolkit import GraphFormatter
from src.visualization.graphs.categories import SuperPlots


def test_superviolin_uses_category_hierarchy_and_polars_statistics():
    data = pl.DataFrame({
        'set': ['A'] * 4 + ['B'] * 4,
        'subset': ['r1', 'r1', 'r2', 'r2'] * 2,
        'track_uid': list(range(8)),
        'score': [1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 5.0, 5.0],
    })

    graph = SuperPlots().superviolin(
        data,
        'score',
        categories={'set': ['B', 'A']},
    )

    assert isinstance(graph, GraphFormatter)
    assert [tick.get_text() for tick in graph.builder.figure.axes[0].get_xticklabels()] == [
        'B', 'A',
    ]
    assert isinstance(graph.builder.condition_stats, pl.DataFrame)
    assert dict(zip(
        graph.builder.condition_stats['set'].to_list(),
        graph.builder.condition_stats['mean'].to_list(),
    )) == {'A': 1.5, 'B': 4.5}
    assert len(graph.builder.figure.axes[0].collections) >= 4


def test_superviolin_computes_track_metric_from_raw_spots():
    spots = pl.DataFrame({
        'set': ['control'] * 6,
        'subset': ['r1'] * 3 + ['r2'] * 3,
        'track_id': [1] * 3 + [2] * 3,
        'time_point': [0, 1, 2] * 2,
        'x_coordinate': [0.0, 1.0, 3.0, 0.0, 2.0, 6.0],
        'y_coordinate': [0.0] * 6,
    })

    graph = SuperPlots().superviolin(
        spots,
        'track_length',
        categories={'set': ['control']},
    )

    assert isinstance(graph, GraphFormatter)
    assert graph.builder.replicate_stats['mean'].to_list() == [3.0, 6.0]


def test_superviolin_reuses_subgroup_colors_across_groups_and_supports_group_stats():
    data = pl.DataFrame({
        'set': ['A'] * 4 + ['B'] * 4,
        'subset': ['r1', 'r1', 'r2', 'r2'] * 2,
        'track_uid': list(range(8)),
        'score': [1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0],
    })

    graph = SuperPlots().superviolin(
        data,
        'score',
        stats=['mean', 'median', 'sd', 'ci'],
        substats=['mean', 'median'],
        bootstrap_resamples=100,
    )

    ax = graph.builder.figure.axes[0]
    violins = [collection for collection in ax.collections
               if isinstance(collection, PolyCollection)]
    colors = [tuple(collection.get_facecolor()[0]) for collection in violins]

    assert len(violins) == 4
    assert colors[0] == colors[2]
    assert colors[1] == colors[3]
    assert colors[0] != colors[1]
    assert {'ci_low', 'ci_high'} <= set(graph.builder.condition_stats.columns)
    assert graph.builder.condition_stats['std'].to_list() == pytest.approx([1.2909944487, 1.2909944487])


def test_superviolin_rejects_non_mean_or_median_subgroup_stats():
    data = pl.DataFrame({
        'set': ['A', 'A'],
        'subset': ['r1', 'r1'],
        'score': [1.0, 2.0],
    })

    with pytest.raises(ValueError, match="Only 'mean' and 'median' are supported"):
        SuperPlots().superviolin(data, 'score', substats='std')
