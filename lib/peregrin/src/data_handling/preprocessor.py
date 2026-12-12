import polars as pl
from typing import Literal, Optional

from ..utils import ensure_polars
from ..computing import calculator as calc
from ..messages import log


def _sample_group(
    group: pl.DataFrame, 
    method: Literal['frac', 'abs'], 
    n: int | float, 
    sample_options: dict
) -> pl.DataFrame:
    
    if method == 'frac':
        return group.sample(fraction=n, **sample_options)
    if method == 'abs':
        return group.sample(n=int(n), **sample_options)
    log(f"Unknown resampling method: {method}", class_="ValueError")


def resample(
    data: pl.DataFrame,
    group_key: tuple[str, ...],
    n: int | float,
    method: Literal['frac', 'abs'] = 'frac',
    uid: str = 'track_uid',
    **kw
):
    """
    Resample complete tracks within each group.

    Parameters
    ----------
    data : pl.DataFrame
        The input data to be resampled.
    n : int | float
        Number or fraction of unique tracks to retain in each group.
    method : Literal['abs', 'frac'], optional
        Whether `n` is an absolute track count or a fraction of tracks.
    uid : str, default='track_uid'
        Column identifying complete tracks.
    """
    data = ensure_polars(data)
    uid = kw.get('uid', uid)

    if uid not in data.columns:
        log(f"Track identifier column {uid!r} is missing from the data.", class_="MissingDatError")
    if data[uid].null_count():
        log(f"Track identifier column {uid!r} cannot contain null values.", class_="MissingDatError")

    track_columns = list(dict.fromkeys((*group_key, uid)))
    tracks = data.select(track_columns).unique(maintain_order=True)
    sample_options = {
        'shuffle': kw.get('shuffle', True),
        'seed': kw.get('seed', 42),
    }

    if group_key:
        sampled_tracks = tracks.group_by(list(group_key)).map_groups(lambda g: _sample_group(g, method, n, sample_options))
    else:
        sampled_tracks = _sample_group(tracks, method, n, sample_options)

    return data.join(sampled_tracks.select(uid), on=uid, how='semi')
    


def balance_data(
    data: pl.DataFrame,
    target_categories: Literal['highest', 'all'] | list[str] = 'all',
    **kw
):
    """
    Downsample tracks to balance the target categories using the smallest group as the target to equal to.

    Parameters
    ----------
    data : pl.DataFrame
        The input data to be balanced.

    target_categories : list[str] | Literal['highest', 'all'], default 'all'
        Category columns defining groups to balance - 'highest' uses the highest 
        available category in the data; 'all' balances all available categories.

    **kw
        Additional keyword arguments for balancing.
    """
    data = ensure_polars(data)

    uid = kw.get('uid', 'track_uid')
    if uid not in data.columns:
        log(f"Track identifier column {uid!r} was not found in the data.", class_="MissingDatError")

    categories = calc.category_columns(data, exclude = uid
                                       )

    if target_categories == 'highest':
        target_categories = [categories[-1]]
    elif target_categories == 'all':
        target_categories = categories
    else:
        target_categories = list(target_categories)

    if not target_categories:
        log("No target categories specified.", class_="MissingDatError")

    missing = [col for col in target_categories if col not in data.columns]
    if missing:
        log(f"Target category columns are missing from the data: {missing}", class_="MissingDatError")

    result = {
        'value_counts': {},
        'ratios': {},
        'sample_frac': {}
    }

    groups = [
        (key, group, group[uid].n_unique())
        for key, group in data.group_by(target_categories, maintain_order=True)
    ]

    total_tracks = sum(track_count for _, _, track_count in groups)
    target_track_count = min(track_count for _, _, track_count in groups)
    summary_category = (
        target_categories[0]
        if len(target_categories) == 1
        else ', '.join(target_categories)
    )
    result['value_counts'][summary_category] = {}
    result['ratios'][summary_category] = {}
    result['sample_frac'][summary_category] = {}

    balanced_groups = []
    for group_key, group, track_count in groups:
        key_values = group_key if isinstance(group_key, tuple) else (group_key,)
        dict_key = ', '.join(map(str, key_values))
        result['value_counts'][summary_category][dict_key] = track_count
        result['ratios'][summary_category][dict_key] = track_count / total_tracks
        result['sample_frac'][summary_category][dict_key] = target_track_count / track_count
        balanced_groups.append(
            resample(group, (), target_track_count, method='abs', **kw)
        )

    return result, pl.concat(balanced_groups)
