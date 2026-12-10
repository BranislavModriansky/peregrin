from __future__ import annotations
import os
import traceback
import numpy as np
import polars as pl

from polars.exceptions import ComputeError
from dataclasses import dataclass, replace
from concurrent.futures import ThreadPoolExecutor
from scipy import stats
from scipy.spatial.distance import cdist
from typing import Any, Callable, Literal, Optional, Dict, List

from ..messages import log
from ..utils import is_empty, get_aliases
from ..utils import ensure_polars


_empty_data_message = "Input DataFrame is empty. No computations performed."


def pl_expr_sem(col: str) -> pl.Expr:
    """ Polars expression for the standard error of the mean. """
    c = pl.col(col).drop_nans().drop_nulls()
    return c.std() / c.count().cast(pl.Float64).sqrt()

def pl_expr_circ_mean(col: str) -> pl.Expr:
    """ Polars expression for the circular mean (radians). """
    c = pl.col(col).filter(pl.col(col).is_finite())
    return pl.arctan2(c.sin().mean(), c.cos().mean())

def pl_expr_circ_var(col: str) -> pl.Expr:
    """ Polars expression for the circular variance defined as 1 - R. """
    c = pl.col(col).filter(pl.col(col).is_finite())
    sin_ = c.sin().mean()
    cos_ = c.cos().mean()
    return 1.0 - (sin_.pow(2) + cos_.pow(2)).sqrt()

def wrap_pi(a: np.ndarray) -> np.ndarray:
    """ Wrap angles in radians to the range [-π, π]. """
    return (a + np.pi) % (2 * np.pi) - np.pi

def sem(a, **kw) -> float:
    """ Standard error of the mean. """
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        log("Not enough finite data points to compute SEM.", class_='DataError')  # TODO: Improve this exception
        return np.nan
    return np.std(a, ddof=1) / np.sqrt(a.size)



@dataclass(frozen=True)
class StatSettings:
    """ 
    Statistical settings first set by :class:`Calc` during initialization
    and later fetched as defaults during :class:`Calc` computations.

    This dataclass encapsulates and stores statistical configuration for
    computations including inferential error (sem) and bootstrap confidence intervals.

    Note
    ----
        Keyword arguments passed directly to :class:`Calc` methods (e.g. :meth:`Calc.timelags`) 
        take priority over the :class:`StatSettings` instance-level defaults set during :class:`Calc` 
        initialization - always resolved by :meth:`Calc._stats_configuration` on call.
    """

    inferential_error: bool
    bootstrap_ci: bool
    ci_confidence: float
    bootstrap_resamples: int
    bootstrap_ci_method: str
    ci_statistic: Callable[[np.ndarray], float]

    def ci_label(self, hide_ci_statistic: bool = False) -> str:
        """ Convert confidence level to a string percentage value for naming columns. """
        cl = int(round(self.ci_confidence, 2)) if self.ci_confidence > 1 else int(round(self.ci_confidence * 100, 2))
        stat = self.ci_statistic.__name__ if hasattr(self.ci_statistic, '__name__') else str(self.ci_statistic)
        return f'{stat}_ci{cl}' if not hide_ci_statistic else f'ci{cl}'


class MetricRegistry:
    """
    Maps metrics to *builders*.

    A *builder* is a callable `(ctx: dict) -> dict[str, pl.Expr | Callable]`.

    One metric may be linked to several related output columns *(e.g. requesting `'speed'` 
    during track data computation yields `'speed_mean'`, `'speed_sd'`, `'speed_max'`, ...)*. 
    """

    def __init__(self) -> None:
        self._builders: Dict[str, Callable[[dict], Dict[str, Any]]] = {}
        self._order: List[str] = []
        self._derived: Dict[str, dict] = {}

    def add(self, metric: str, builder: Callable[[dict], Dict[str, Any]]) -> None:
        """
        Register a metric that may produce several output columns.

        Parameters
        ----------
        metric : str
            Name of the metric.
        builder : Callable[[dict], Dict[str, Any]]
            Function that computes one or more output columns from the ctx dictionary.
        """
        if metric not in self._builders:
            self._order.append(metric)
        self._builders[metric] = builder

    def add_column(self, metric: str, polars_expression: Callable[[dict], pl.Expr]) -> None:
        """ 
        Register a metric producing a single column named after itself
        
        Parameters
        ----------
        metric : str
            Name of the metric and the column it produces.
        polars_expression : Callable[[dict], pl.Expr]
            Function that computes the column from the ctx dictionary.
        """
        self.add(metric, lambda ctx, m=metric, f=polars_expression: {m: f(ctx)})

    def add_derived(
        self,
        metric: str,
        dependencies: List[str],
        polars_expression: Callable[[pl.DataFrame], pl.Expr],
    ) -> None:
        """
        Register a metric *derived* from other metrics' output columns.

        Parameters
        ----------
        metric : str
            Name of the derived metric.
        dependencies : List[str]
            Metrics whose aggregated columns are required to compute this derived metric.
            Dependencies not included in the optional `subset` are dropped from the result.
        polars_expression : Callable[[pl.DataFrame], pl.Expr]
            Function that computes the derived column from the already-aggregated frame.
        """
        self.add(metric, lambda ctx: {})  # no agg/post output of its own
        self._derived[metric] = {'dependencies': list(dependencies), 'polars_expression': polars_expression}

    @property
    def metrics(self) -> List[str]:
        """ All registered metric names, in registration order. """
        return list(self._order)

    def resolve(self, subset: Optional[str | List[str]] = None) -> List[str]:
        """
        Validate `subset` and return the metric names to compute.

        Parameters
        ----------
        subset : Optional[str | List[str]], default=None
            If `None`, all registered metrics are returned.
            If `str | list[str]`, only the specified metrics are returned (in the order they were registered).
        """
        if subset is None:
            return self.metrics
        if isinstance(subset, str):
            subset = [subset]

        unknown_metrics = [m for m in subset if m not in self._builders]
        if unknown_metrics:
            log(self._unknown_metrics_message(unknown_metrics), class_="ValueError")

        requested = set(subset)
        return [m for m in self._order if m in requested]

    def _unknown_metrics_message(self, unknown_metrics: List[str]) -> str:
        """ Construct an informative message for unknown metrics. """
        lines = [f"Unknown metric(s): {unknown_metrics}. Available metrics: {self.metrics}."]
        for unknown in unknown_metrics:
            base = next(
                (m for m in sorted(self._order, key=len, reverse=True) if unknown.startswith(m)),
                None,
            )
            if base is not None:
                lines.append(
                    f"'{unknown}' looks like a statistic derived from '{base}' -> request '{base}' instead. "
                    "Descriptive statistics (min/max/mean/median/sd) are always included; "
                    "add 'sem' with inferential_error=True and bootstrap CI bounds with bootstrap_ci=True."
                )
        return ' '.join(lines)
        

    def compute(self, requested: List[str], ctx: dict) -> pl.DataFrame:
        """
        Run the requested metric builders against the given ctx.

        Parameters
        ----------
        requested : List[str]
            The list of metrics to compute.
        ctx : dict
            The ctx dictionary containing the input DataFrame, grouping columns, 
            statistical settings and optionally other context information.

        ```python
        ctx['data']    # the source pl.DataFrame
        ctx['group_by']       # grouping column names (list)
        ctx['stat_settings']  # per-call :class:`StatSettings`
        ```
        """
        aggregation_funcs: List[pl.Expr] = []
        callable_funcs: List[Callable] = []

        # Registry order keeps base/post metrics ahead of the derived metrics
        # that read their columns.
        compute_order = [m for m in self._order if m in requested]

        for metric in compute_order:
            for column, item in self._builders[metric](ctx).items():
                if isinstance(item, pl.Expr):
                    aggregation_funcs.append(item.alias(column))
                elif callable(item):
                    callable_funcs.append(item)

        # List-aggregation helpers requested by post-processors (e.g. the raw
        # per-group values a bootstrap CI resamples from).
        for name, e in ctx.get('extra_exprs', {}).items():
            aggregation_funcs.append(e.alias(name))

        output = (
            ctx['data']
            .group_by(ctx['group_by'], maintain_order=ctx.get('maintain_order', True))
            .agg(aggregation_funcs)
        )

        for func in callable_funcs:
            output = func(output, ctx)

        # Derived metrics: cheap arithmetic on the already-aggregated (one row
        # per group) frame, reusing the base columns computed above.
        for metric in compute_order:
            spec = self._derived.get(metric)
            if spec is not None:
                output = output.with_columns(spec['polars_expression'](output).alias(metric))

        # Drop helper list columns
        helpers = [c for c in output.columns if c.startswith('__list_')]
        if helpers:
            output = output.drop(helpers)

        return output


class Calc:
    """
    A class encapsulating methods for all tracking data metric computations from the loaded data:
    :meth:`spots` (per-trajectory-point), :meth:`tracks` (per-whole-trajectory), :meth:`timepoints` (per-time-point),
    :meth:`timelags` (per-time-lag).

    The parameters below set the *instance defaults* - statistical settings. See :class:`StatSettings`. Each of 
    the parameters can be also passed as a keyword argument directly to the called method (e.g. :meth:`timelags`), 
    in which case the keyword argument value takes priority over the instance default for that call only.

    Parameters
    ----------
    inferential_error: bool, default False
        If True, sem will be computed for category statistics in the :meth:`timepoints` and :meth:`timelags` result DataFrames.

    bootstrap_ci: bool, default False
        If True, bootstrap confidence intervals will be computed for category statistics in the :meth:`timepoints` and :meth:`timelags` result DataFrames.

    ci_confidence: float, default 0.95
        The confidence level for the confidence intervals.

    bootstrap_resamples: int, default 1000
        The number of bootstrap resamples to use when computing bootstrap confidence intervals.

    bootstrap_ci_method: str, default 'BCa'
        The method to use for computing bootstrap confidence intervals.

    ci_statistic: 'mean' | 'median' | Callable, default 'mean'
        The statistic to use for computing confidence intervals.

    Attributes
    ----------
    metadata : dict, optional
        Metadata associated with the calculation. Set during data loading.
    """

    metadata: Optional[dict] = None

    _ci_method_used: str = 'BCa'

    #: Number of resampled values (resamples x sample size) processed per
    #: bootstrap batch. ~1 MB of indices: keeps the working set in L2 cache,
    #: which measured ~2x faster than larger batches, and bounds memory.
    BOOTSTRAP_BATCH_ELEMENTS: int = 1 << 17

    #: Threads used to bootstrap independent groups concurrently (numpy releases
    #: the GIL in the resampling kernels). Results are seed-deterministic per group.
    BOOTSTRAP_WORKERS: int = max(1, min(8, (os.cpu_count() or 2) // 2))

    DEFAULT_CATEGORIES = ['track_uid', 'subsubgroup', 'subgroup', 'group', 'subset', 'set']

    #: Keyword arguments recognized as per-call statistics options by
    #: :meth:`tracks`, :meth:`timepoints` and :meth:`timelags`.
    STAT_OPTIONS = (
        'inferential_error', 'bootstrap_ci', 'ci_confidence',
        'bootstrap_resamples', 'bootstrap_ci_method', 'ci_statistic',
    )

    COLUMNS = {
        'spots': {
            'categorical': ['track_id'],
            'continuous':  ['time_point', 'frame', 'x_coordinate', 'y_coordinate', 'distance', 'direction']
        },
        'tracks': {
            'categorical': ['track_id', 'track_uid'],
            'continuous': [
                'y_location', 'x_location',
                'track_length', 'track_displacement', 'directionality',
                'speed_min', 'speed_max', 'speed_mean', 'speed_sd', 'speed_median',
                'mean_straight_line_speed', 'forward_progression_linearity',
                'greatest_distance', 'straightness',
                'track_start_frame', 'track_end_frame',
                'track_points', 'direction_mean', 'direction_var', 
                'mean_directional_change', 'mean_directional_change_rate'
            ]
        },
        'timepoints': {
            'categorical': ['grouping_level'],
            'continuous': [
                'cum_track_length_', 'cum_track_displacement_', 'cum_greatest_distance_', 'cum_straightness_', 
                'cum_directionality_', 'instantaneous_speed_', 'cum_speed_', 'cum_mean_straight_line_speed_', 
                'cum_forward_progression_linearity_', 'cum_sum_directional_change_', 'cum_mean_directional_change_', 
                'cum_direction_mean_', 'instantaneous_direction_'
            ]
        },
        'timelags': {
            'categorical': ['grouping_level'],
            'continuous': [
                'time_lag', 'frame_lag', 'MSD', 'MSD_', 
                'tracks_contributing', 'position_pairs_contributing', 
                'directional_change_mean', 'directional_change_var',
            ]
        }
    }

    UNIT_TO_SECONDS = {
        "ms": 1e-3,
        "s": 1.0,
        "min": 60.0,
        "h": 3600.0,
        "d": 86400.0,
    }

    UNIT_TO_MICRONS = {
        "nm": 1e-3,
        "μm": 1.0,   # U+03BC (matches InputMetadata.UNIT_ALIASES)
        "µm": 1.0,   # U+00B5 (micro sign, kept for safety)
        "mm": 1e3,
        "cm": 1e4,
        "m": 1e6,
    }

    ALIASES = {
        'inferential_error': (
            'sem', 'infer_err', 'inferative_err', 'infer_error', 'standard_error', 
            'standard_err', 'mean_error', 'standard_error_mean', 'standard_mean_error'
        ),
        'ci_confidence':       ('confidence', 'ci_level', 'ci_lvl', 'confidence_level'),
        'bootstrap_ci':        ('ci', 'confidence_intervals'),
        'bootstrap_resamples': ('ci_resamples', 'bootstraps', 'resamples'),
        'bootstrap_ci_method': ('ci_method', 'confidence_interval_method', 'bootstrap_method'),
        'ci_statistic':        ('ci_stat', 'bootstrap_statistic'),

    }

    def __init__(
        self,
        *,
        inferential_error: bool = False,
        bootstrap_ci: bool = False,
        ci_confidence: float = 0.95,
        ci_statistic: Literal['mean', 'median', 'min', 'max'] | Callable[[np.ndarray], float] = 'mean',
        bootstrap_resamples: int = 1000,
        bootstrap_ci_method: str = 'BCa'
    ) -> None:

        self.inferential_error   = inferential_error
        self.bootstrap_ci        = bootstrap_ci
        self.ci_confidence       = ci_confidence
        self.bootstrap_resamples = bootstrap_resamples
        self.bootstrap_ci_method = bootstrap_ci_method
        self.ci_statistic        = self._validate_ci_statistic(ci_statistic)

        # Build registries for tracks, timepoints, and timelags
        self._tracks_registry     = self._build_tracks_registry()
        self._timepoints_registry = self._build_timepoints_registry()
        self._timelags_registry   = self._build_timelags_registry()


    @staticmethod
    def _validate_ci_statistic(statistic: Any) -> Callable[[np.ndarray], float]:
        """ Ensure that the `ci_statistic` object is a callable function. """
        match statistic:
            case _ if callable(statistic):
                return statistic
            case 'mean':
                return np.mean
            case 'median':
                return np.median
            case 'min':
                return np.min
            case 'max':
                return np.max
            case _:
                log(f"Invalid <ci_statistic> provided: {statistic}. Must be 'mean', 'median', 'min', 'max', or a callable.", class_='ValueError')

    def _stats_configuration(self, **overrides) -> StatSettings:
        """
        Resolve the inferential error (sem) and confidence interval (ci) settings for method calls.

        Passed keywords - explicitly provided - override the corresponding 
        instance defaults (`self.inferential_error`, `self.bootstrap_ci`, ...). 
        
        See :class:`StatSettings`.
        """
        def configure(key: str) -> Any:
            value = overrides.get(key, None)
            if value is None:
                return getattr(self, key)
            return value

        return StatSettings(
            inferential_error   = configure('inferential_error'),
            bootstrap_ci        = configure('bootstrap_ci'),
            ci_confidence       = configure('ci_confidence'),
            bootstrap_resamples = configure('bootstrap_resamples'),
            bootstrap_ci_method = configure('bootstrap_ci_method'),
            ci_statistic        = self._validate_ci_statistic(configure('ci_statistic'))
        )

    def columns(self, which: str, dtype: Optional[Literal['categorical', 'continuous']] = None) -> list[str]:
        """
        Get columns for a given data frame from (`'spots'`, `'tracks'`, `'timepoints'`, `'timelags'`), 
        optionally filtered by a specific type (`'categorical'` or `'continuous'`).

        Parameters
        ----------
        which : str
            One of `'spots'`, `'tracks'`, `'timepoints'`, `'timelags'`.
        dtype : Optional[Literal['categorical', 'continuous']]
            If specified, only return columns of this data type (`'categorical'` or `'continuous'`).

        Returns
        -------
        list[str]
            List of column names matching the criteria.
        """
        df_columns = self.COLUMNS[which.lower()]

        if dtype == 'continuous':  
            return df_columns['continuous']
        
        columns = self.DEFAULT_CATEGORIES

        if which.lower() in ('timepoints', 'timelags'):
            columns = [col for col in columns if col not in ('track_id', 'track_uid')]
                    
        columns = columns + df_columns['categorical']
        if dtype is None:
            return columns + df_columns['continuous']

        return columns
        

    def spots(
        self,
        df: pl.DataFrame,
        **kw
    ) -> pl.DataFrame:
        """
        Compute per-trajectory-point metrics (previous -> current position).

        Parameters
        ----------
        df : pl.DataFrame
            Input DataFrame <- `load_data(...)` result.

            *Additional keyword arguments:*

        enriched : bool, default False
            Whether to enrich the DataFrame with cumulative per-trajectory-point metrics.

        Returns
        -------
        pl.DataFrame
            - *category columns*: Any of `set`, `subset`, `group`, `subgroup`, `subsubgroup`.
            - `track_id`: Native track identifier included in the input DataFrame.
            - `track_uid`: Unique track identifier (unique for each combination of `track_id` and other *category columns*).
            - `frame`: Frame number within the track (first frame is 0).
            - `time_point`: Time point of the trajectory point.
            - `x_coordinate`: X coordinate of the trajectory point.
            - `y_coordinate`: Y coordinate of the trajectory point.
            - `distance`: Euclidean distance between the previous and the current position.
            - `direction`: Direction of movement between the previous and the current position.
        """
        if is_empty(df):
            log(_empty_data_message, class_='EmptyDataError')
            return pl.DataFrame(schema = {c: pl.Float64 for c in self.columns('spots')})

        df = self._guard_df(df)

        uid = 'track_uid'
        df = self.assign_track_uid(df, uid)
        
        self.DEFAULT_CATEGORIES = [col for col in self.DEFAULT_CATEGORIES if col in df.columns]
        grouping_cols = self.DEFAULT_CATEGORIES

        df = df.sort(grouping_cols + ['time_point'])

        # frame: dense rank of time_point per track (0-based)
        df = df.with_columns(
            (pl.col('time_point')
               .rank(method='dense')
               .over(uid) - 1).cast(pl.Int64).alias('frame')
        )

        # Validate per TRACK: one time_point -> exactly one frame within a track.
        impossible_duplicates = (
            df.group_by([uid, 'time_point'])
              .agg(pl.col('frame').n_unique().alias('_n'))
              .select(pl.col('_n').max())
              .item()
        )
        if impossible_duplicates and impossible_duplicates > 1:
            log("Multiple frames assigned to the same track_uid × time_point",
                "combination. Duplicate time_point values within a track.",
                f"Max frames per time point: {impossible_duplicates}.",
                lvl='error', class_='TimePointError')

        # Step deltas, distance and direction
        df = df.with_columns(
            ( pl.col('x_coordinate') - pl.col('x_coordinate').shift(1) ).over(uid).alias('_dx'),
            ( pl.col('y_coordinate') - pl.col('y_coordinate').shift(1) ).over(uid).alias('_dy'),
        ).with_columns(
            ( pl.col('_dx').pow(2) + pl.col('_dy').pow(2) ).sqrt().alias('distance'),
            pl.arctan2( pl.col('_dy'), pl.col('_dx') ).alias('direction'),
        ).drop(['_dx', '_dy'])
        
        keep = [c for c in df.columns
                if c in self.columns('spots')
                or c in grouping_cols]
        df = df.select(keep)

        if kw.get('enriched', False):
            df = self._enrich_spots(df, **kw)
        
        if (df['track_id'] % 1 == 0).all():
            df = df.with_columns(
                pl.col('track_id').cast(pl.Int64)
            )

        try:
            df = df.with_columns(
                *[pl.col(col).cast(pl.String).cast(pl.Categorical) for col in self.columns('spots', 'categorical')]
            )
        except ComputeError:
            for col in self.columns('spots', 'categorical'):
                df = df.with_columns(
                    pl.col(col).cast(pl.String).cast(pl.Categorical)
                )

        return df

    
    def tracks(
        self,
        df: pl.DataFrame,
        subset: Optional[str | list[str] | tuple[str, ...] | set[str]] = None,
        **kw
    ) -> pl.DataFrame:
        """
        Compute per-trajectory metrics.

        Parameters
        ----------
        df : pl.DataFrame
            Input DataFrame <- `compute_spots(...)` result.
            
        subset : list[str], optional
            List of given metrics (their names) that are to be computed. If None, all track metrics are computed. 
            Speed metrics are an exception to this rule and are all acquired by simply passing `speed`.
            Lastly, some metric names may expand to several output columns. See exceptions below:
            - `'speed'` **:** `speed_min`, `speed_max`, `speed_mean`, `speed_sd`, `speed_median`
            - `'directionality'` **:** `track_length`, `track_displacement`, `directionality`
            - `'straightness'` **:** `track_length`, `greatest_distance`, `straightness`

        **kw : dict
            Additional keyword arguments.
        
        Returns
        -------
        pl.DataFrame
            - *category columns*: Any of `set`, `subset`, `group`, `subgroup`, `subsubgroup`.
            - `track_id`: Native track identifier.
            - `track_uid`: Unique track identifier (unique for each combination of `track_id` and other *category columns*).
            - `y_location`: Mean value of the y-coordinates in the track.
            - `x_location`: Mean value of the x-coordinates in the track.
            - `track_length`: Total length of the track.
            - `track_displacement`: Straight-line distance between the start and end points of the track.
            - `directionality`: `track_displacement`/`track_length` *(TrackMate equivalent = confinement ratio)*.
            - `speed_min`: Minimum speed along the track.
            - `speed_max`: Maximum speed along the track.
            - `speed_mean`: Mean speed along the track.
            - `speed_sd`: Standard deviation of the speed along the track.
            - `speed_median`: Median speed along the track.
            - `mean_straight_line_speed`: `track_displacement`/`track_duration`. Measures the average speed along 
                the straight line connecting the start and end points of the track.
            - `forward_progression_linearity`: `mean_straight_line_speed`/`speed_mean`. 
                Measures how linearly the track progresses forward.
            - `greatest_distance`: Largest Euclidean distance between any two points of the track.
            - `straightness`: `greatest_distance`/`track_length`.
            - `track_start_frame`: Frame at which the track starts.
            - `track_end_frame`: Frame at which the track ends.
            - `track_points`: Number of points in the track.
            - `direction_mean`: Mean direction of movement along the track.
            - `direction_var`: Variance of the direction of movement along the track.
            - `mean_directional_change`: Mean change in direction between consecutive points along the track.
            - `mean_directional_change_rate`: Mean directional change divided by the time interval. 
                Mean rate of change in direction along the track.
        """
        if is_empty(df):
            log(_empty_data_message, class_='EmptyDataError')
            return pl.DataFrame(schema={c: pl.Float64 for c in self.columns('tracks')})
        
        df = ensure_polars(df)
        df = df.clone()

        cat_cols = [col for col in self.columns('tracks', 'categorical') if col in df.columns]

        df = self.assign_track_uid(df)
        df = df.sort(['track_uid', 'time_point'])

        timeinterval = self._resolve_timeinterval(df, metadata = kw.get('metadata', None))

        # Derive cumulative per-spot metrics needed by the aggregations
        df = self._enrich_spots(df, timeinterval = timeinterval, **kw)

        # Stash categorical identifiers to merge them back into the result
        stash = [col for col in cat_cols if col not in ('track_id', 'track_uid')]
        stash = df.select(['track_uid'] + stash).unique(subset=['track_uid'], keep='first')

        if subset is not None:
            subset = self._build_subset(
                subset, 
                {'directionality': ['track_displacement', 'track_length'], 'straightness': ['greatest_distance', 'track_length']},
                {'speed': lambda item: 'speed' if item.startswith('speed') else item}    
            )
        requested = self._tracks_registry.resolve(subset)

        ctx = {
            'data': df,
            'group_by': ['track_uid'],
            'stat_settings': self._stats_configuration(),
            'timeinterval': timeinterval,
        }
        agg = self._tracks_registry.compute(requested, ctx)

        # Carry over track_id (first per track)
        original_ids = df.group_by('track_uid', maintain_order=True).agg([pl.col('track_id').first()])
        agg = original_ids.join(agg, on='track_uid', how='right')

        out = stash.join(agg, on='track_uid', how='right')

        # Drop spot-level columns that leaked through
        keep = [col for col in out.columns if col in self.columns('tracks')]
        
        out = out.select(keep).unique(maintain_order=True)

        try:
            out = out.with_columns(
                *((pl.col(col).cast(pl.String).cast(pl.Categorical) for col in self.columns('tracks', 'categorical') if type(out[col]) != pl.Categorical),)
            )
        except ComputeError:
            for col in self.columns('tracks', 'categorical'):
                if type(df[col]) != pl.Categorical:
                    df = df.with_columns(
                        pl.col(col).cast(pl.String).cast(pl.Categorical)
                    )

        return out


    def timepoints(
        self,
        df: pl.DataFrame,
        subset: Optional[list[str]] = None,
        *,
        grouping_level: Literal['highest', 'lowest'] | str | int | list = 'highest',
        **kw
    ) -> pl.DataFrame:
        """
        Compute time-point statistics across categories (any of `set`, `subset`, `group`, etc.).

        Parameters
        ----------
        df : pl.DataFrame
            Input DataFrame <- `compute_spots(...)` result.

        subset : list[str], optional
            List of metric names that are to be computed. If None, all available metrics are computed. 
            Valid base metric names: `'cum_track_length'`, `'cum_track_displacement'`, `'cum_greatest_distance'`,
            `'cum_straightness'`, `'cum_directionality'`, `'instantaneous_speed'`, `'cum_speed_mean'`, 
            `'cum_mean_straight_line_speed'`, `'cum_forward_progression_linearity'`, `'cum_sum_directional_change'`, 
            `'cum_mean_directional_change'`, `'cum_direction_mean'`, `'instantaneous_direction'`, `'tracks_contributing'`
            
            Each passed metric expands into its descriptive statistics: `*_min`, `*_max`, `*_mean`, `*_median`, `*_sd`,
            and optionally inferential error: `*_sem`, or confidence intervals: `*_ci<level>_low`, `*_ci<level>_high`.

        grouping_level : Literal['highest', 'lowest'] | str | int | list, default='highest'
            Level(s) at which the data is grouped during time-point statistics computation.

            *Additional keyword arguments:*

        inferential_error : bool, optional
            Whether to compute inferential error statistics (e.g., `*_sem`).

        bootstrap_ci : bool, optional
            Whether to compute bootstrap confidence intervals (e.g., `*_ci<level>_low`, `*_ci<level>_high`).

        ci_confidence : float, optional
            Confidence level for the bootstrap confidence intervals (e.g., 0.95 for 95% CI).

        bootstrap_resamples : int, optional
            Number of bootstrap resamples to use for computing bootstrap confidence intervals.

        bootstrap_ci_method : str, optional
            Method to use for bootstrap resampling (e.g., 'percentile', 'basic', 'bca').

        ci_statistic : str, optional
            Statistic to use for computing confidence intervals (e.g., 'mean', 'median').

        Returns
        -------
        pl.DataFrame
            - *category columns*: Any of `set`, `subset`, `group`, `subgroup`, `subsubgroup`.
            - `grouping_level`: The level at which the data was grouped during time-point statistics computation.
            - `time_point`: Time point of the observation.
            - `frame`: Frame number of the observation.

            followed by the descriptive (and, if enabled, error) statistics for the metrics
            - `cum_track_length_*`: Cumulative track length up to the current time point.
            - `cum_track_displacement_*`: Cumulative track displacement up to the current time point.
            - `cum_greatest_distance_*`: Cumulative greatest distance up to the current time point.
            - `cum_straightness_*`: Cumulative straightness up to the current time point.
            - `cum_directionality_*`: Cumulative straightness ratio up to the current time point.
            - `instantaneous_speed_*`: Instantaneous speed at the current time point.
            - `cum_speed_*`: Cumulative mean speed up to the current time point.
            - `cum_mean_straight_line_speed_*`: Cumulative mean straight line speed up to the current time point.
            - `cum_forward_progression_linearity_*`: Cumulative forward progression linearity up to the current time point.
            - `cum_sum_directional_change_*`: Cumulative sum of directional changes up to the current time point.
            - `cum_mean_directional_change_*`: Cumulative mean of directional changes up to the current time point.
            - `cum_direction_mean_*`: Cumulative mean of directional changes up to the current time point.
            - `instantaneous_direction_*`: Instantaneous direction at the current time point.
            - `tracks_contributing`: Number of tracks contributing to the observation at the current time point.
        """
        if is_empty(df):
            log(_empty_data_message, class_='EmptyDataError')
            return pl.DataFrame(schema={c: pl.Float64 for c in self.columns('timepoints')})
        if df['time_point'].n_unique() < 2:
            log("Not enough time points available for time point statistics computations. Returning an empty schema DataFrame.", class_='InsufficientDataError')
            return pl.DataFrame(schema={c: pl.Float64 for c in self.columns('timepoints')})

        kw = get_aliases(kw, self.ALIASES)

        stat_settings = self._stats_configuration(
            inferential_error   = kw.get('inferential_error', None),
            bootstrap_ci        = kw.get('bootstrap_ci', None),
            ci_confidence       = kw.get('ci_confidence', None),
            bootstrap_resamples = kw.get('bootstrap_resamples', None),
            bootstrap_ci_method = kw.get('bootstrap_ci_method', None),
            ci_statistic        = kw.get('ci_statistic', None),
        )

        df = self.assign_track_uid(df)
        df = self._enrich_spots(df, **kw)

        grouping_set = []

        if isinstance(grouping_level, list):
            for g in grouping_level:
                grouping_set.append(self.get_grouping_level(df.columns, g, exclude='track_uid', include=['time_point', 'frame']))
        else:
            grouping_cols = self.get_grouping_level(df.columns, grouping_level, exclude='track_uid', include=['time_point', 'frame'])
            grouping_set = [grouping_cols]

        requested = self._timepoints_registry.resolve(subset)

        level_frames = []
        for group_cols in grouping_set:
            group_lvl = group_cols[0]

            ctx = {
                'data': df,
                'group_by': group_cols,
                'stat_settings': stat_settings,
            }
            level_df = self._timepoints_registry.compute(requested, ctx)

            level_df = level_df.with_columns(
                pl.lit(group_lvl).alias('grouping_level')
            )

            level_frames.append(level_df)

        if not level_frames:
            log("No level frames were generated.", class_='EmptyDataError')
            return pl.DataFrame(schema={c: pl.Float64 for c in self.columns('timepoints')})

        out = pl.concat(level_frames, how='diagonal_relaxed')

        # JSON-safe cleanup (no Inf in strict JSON)
        out = out.with_columns([
            pl.when(pl.col(c).is_infinite()).then(None).otherwise(pl.col(c)).alias(c)
            for c, dt in out.schema.items() if dt in (pl.Float32, pl.Float64)
        ])

        try:
            out = out.with_columns(
                *((pl.col(col).cast(pl.String).cast(pl.Categorical) for col in self.columns('timepoints', 'categorical') if (col in out.columns and type(out[col]) != pl.Categorical)),)
            )
        except ComputeError:
            for col in self.columns('timepoints', 'categorical'):
                if col in out.columns and type(out[col]) != pl.Categorical:
                    out[col] = out[col].cast(pl.String).cast(pl.Categorical)

        return out


    def timelags(
        self,
        df: pl.DataFrame,
        subset: Optional[list[str]] = None,
        *,
        grouping_level: Literal['highest', 'lowest'] | str | int | list | None = 'highest',
        **kw
    ) -> pl.DataFrame:
        """
        Compute time-point statistics across categories (any of `set`, `subset`, `group`, etc.).

        Parameters
        ----------
        df : pl.DataFrame
            Input DataFrame <- `compute_spots(...)` result.

        subset : list[str], optional
            List of metric names that are to be computed. If None, all available metrics are computed. 
            Valid base metric names: `'MSD'`, `'tracks_contributing'`, `'position_pairs_contributing'` and `'directional_change'`.
            - `'MSD'` **:** `MSD`, `MSD_min`, `MSD_max`, `MSD_sd`, optionally inferential error 
            `MSD_sem`, or confidence intervals `MSD_ciXX_low`, `MSD_ciXX_high`
            - `'directional_change'` **:** `directional_change_mean`, `directional_change_var`.

        grouping_level : Literal['highest', 'lowest'] | str | int | list | None, optional
            Level at which to group the data.

            *Additional keyword arguments:*

        inferential_error : bool, optional
            Whether to compute inferential error statistics (e.g., `*_sem`).

        bootstrap_ci : bool, optional
            Whether to compute bootstrap confidence intervals (e.g., `*_ci<level>_low`, `*_ci<level>_high`).

        ci_confidence : float, optional
            Confidence level for the bootstrap confidence intervals (e.g., 0.95 for 95% CI).

        bootstrap_resamples : int, optional
            Number of bootstrap resamples to use for computing bootstrap confidence intervals.

        bootstrap_ci_method : str, optional
            Method to use for bootstrap resampling (e.g., 'percentile', 'basic', 'bca').

        ci_statistic : str, optional
            Statistic to use for computing confidence intervals (e.g., 'mean', 'median').
        
        Returns
        -------
        pl.DataFrame
            - `time_lag`: The time interval between observations.
            - `frame_lag`: The frame interval between observations.
            - `MSD`: Mean squared displacement for the given time lag.
            - `MSD_sd`: Standard deviation of the mean squared displacement for the given time lag.
            - `MSD_min`: Minimum value of the mean squared displacement for the given time lag.
            - `MSD_max`: Maximum value of the mean squared displacement for the given time lag.
            - `MSD_sem`: Standard error of the mean squared displacement for the given time lag (with `inferential_error`).
            - `MSD_ciXX_low`: Lower bound of the confidence interval for the mean squared displacement for the given time lag, where `XX` represents the confidence level (with `bootstrap_ci`).
            - `MSD_ciXX_high`: Upper bound of the confidence interval for the mean squared displacement for the given time lag, where `XX` represents the confidence level (with `bootstrap_ci`).
            - `tracks_contributing`: Number of tracks contributing to the given time lag.
            - `position_pairs_contributing`: Number of position pairs contributing to the given time lag.
            - `directional_change_mean`: Mean directional change for the given time lag.
            - `directional_change_var`: Variance of the directional change for the given time lag.
        
        Pair-building stays numpy-vectorized, all aggregation runs through a
        single polars `group_by().agg()` per grouping level.
        """
        timelags_cols = self.columns('timelags')

        if is_empty(df):
            log(_empty_data_message, class_='EmptyDataError')
            return pl.DataFrame(schema={c: pl.Float64 for c in timelags_cols})

        kw = get_aliases(kw, self.ALIASES)

        stat_settings = self._stats_configuration(
            inferential_error   = kw.get('inferential_error', None),
            bootstrap_ci        = kw.get('bootstrap_ci', None),
            ci_confidence       = kw.get('ci_confidence', None),
            bootstrap_resamples = kw.get('bootstrap_resamples', None),
            bootstrap_ci_method = kw.get('bootstrap_ci_method', None),
            ci_statistic        = kw.get('ci_statistic', None),
        )

        grouping_set = []

        if isinstance(grouping_level, list):
            for g in grouping_level:
                grouping_set.append(self.get_grouping_level(df.columns, g, exclude='track_uid'))
        else:
            grouping_cols = self.get_grouping_level(df.columns, grouping_level, exclude='track_uid')
            grouping_set = [grouping_cols]

        df = self.assign_track_uid(df)

        # Unique time points
        if df['time_point'].n_unique() < 2:
            log("Not enough time points available for time interval statistics computations. No computations performed.", class_='InsufficientDataError')
            return pl.DataFrame(schema={c: pl.Float64 for c in timelags_cols})

        timeinterval = self._resolve_timeinterval(df, metadata = kw.get('metadata', None))

        requested = self._timelags_registry.resolve(subset)

        # Position pairs do not depend on the grouping level -> build them once.
        all_cat_cols = sorted({c for cols in grouping_set for c in cols})

        temp = (
            df.select(
                all_cat_cols + ['track_uid', 'time_point', 'x_coordinate', 'y_coordinate']
            ).with_columns(
              ( pl.col('time_point').rank('dense').over('track_uid') - 1 ).cast(pl.Int64).alias('_frame'),  # Frame index within each track.
                pl.len().over('track_uid').alias('_size')
            ).filter(
                pl.col('_size') >= 2  # Only keep tracks with at least 2 frames.
            ).sort(['track_uid', '_frame'])
        )

        if is_empty(temp) or int(temp['_frame'].max()) < 1:
            return pl.DataFrame(schema={c: pl.Float64 for c in timelags_cols})

        max_lag = int(temp['_frame'].max())

        uid_arr = temp['track_uid'].to_numpy()
        x_arr   = temp['x_coordinate'].to_numpy().astype(np.float64, copy=False)
        y_arr   = temp['y_coordinate'].to_numpy().astype(np.float64, copy=False)

        # Step heading (previous -> current); NaN at the first point of each track.
        theta_arr = np.full(uid_arr.size, np.nan)
        common_previous = uid_arr[1:] == uid_arr[:-1]
        theta_arr[1:][common_previous] = np.arctan2(np.diff(y_arr)[common_previous], np.diff(x_arr)[common_previous])

        msd_idx:  List[np.ndarray] = []
        msd_sq:   List[np.ndarray] = []
        msd_lag:  List[np.ndarray] = []
        turn_idx: List[np.ndarray] = []
        turn_dth: List[np.ndarray] = []
        turn_lag: List[np.ndarray] = []

        # Frames are dense (0..n-1) and rows sorted by (track_uid, frame), so the
        # partner of row i at `lag` is row i+lag whenever it belongs to the same track.
        for lag in range(1, max_lag + 1):
            common = uid_arr[lag:] == uid_arr[:-lag]
            if not common.any():
                break  # no track is longer than `lag` -> no larger lag can pair either

            idx = np.flatnonzero(common)
            jdx = idx + lag

            dx = x_arr[jdx] - x_arr[idx]
            dy = y_arr[jdx] - y_arr[idx]

            msd_idx.append(idx)
            msd_sq.append(dx * dx + dy * dy)
            msd_lag.append(np.full(idx.size, lag, dtype=np.int64))

            th0 = theta_arr[idx]
            th1 = theta_arr[jdx]
            tv = np.isfinite(th0) & np.isfinite(th1)
            if tv.any():
                ti = idx[tv]
                turn_idx.append(ti)
                turn_dth.append(wrap_pi(th1[tv] - th0[tv]))
                turn_lag.append(np.full(ti.size, lag, dtype=np.int64))

        if not msd_idx:
            return pl.DataFrame(schema={c: pl.Float64 for c in timelags_cols})

        # Row positions (into `temp`) of the first point of every pair; used per
        # level to look up the group code without rebuilding the pairs.
        msd_rows  = np.concatenate(msd_idx)
        turn_rows = np.concatenate(turn_idx) if turn_idx else np.empty(0, dtype=np.int64)

        all_msd = pl.DataFrame({
            'track_uid': uid_arr[msd_rows],
            'sq_disp':   np.concatenate(msd_sq),
            'frame_lag': np.concatenate(msd_lag),
        })
        all_turn = pl.DataFrame({
            'track_uid': uid_arr[turn_rows],
            'dtheta':    np.concatenate(turn_dth) if turn_idx else np.empty(0, dtype=np.float64),
            'frame_lag': np.concatenate(turn_lag) if turn_idx else np.empty(0, dtype=np.int64),
        })

        # Categories are constant per track -> aggregate on a compact integer group
        # code per level and attach the category labels once to the (small) aggregated table.
        level_keys: List[tuple[pl.DataFrame, np.ndarray]] = []
        for grouping_cols in grouping_set:
            if grouping_cols:
                cat_keys = (
                    temp.select(grouping_cols)
                        .unique(maintain_order=True)
                        .with_row_index('_gcode')
                        .with_columns(pl.col('_gcode').cast(pl.Int64))
                )
                gcode_arr = temp.select(grouping_cols).join(cat_keys, on=grouping_cols, how='left')['_gcode'].to_numpy()
            else:
                cat_keys = pl.DataFrame({'_gcode': [0]}, schema={'_gcode': pl.Int64})
                gcode_arr = np.zeros(uid_arr.size, dtype=np.int64)
            level_keys.append((cat_keys, gcode_arr))

        # Bootstrap MSD confidence intervals for all levels in one pass over
        # shared per-stratum resampling streams (see `_bootstrap_mean_ci_levels`).
        ci_tables: Optional[List[pl.DataFrame]] = None
        level_settings = stat_settings
        if stat_settings.bootstrap_ci and 'MSD' in requested:
            ci_tables = self._bootstrap_mean_ci_levels(
                all_msd['sq_disp'].to_numpy(),
                all_msd['frame_lag'].to_numpy(),
                [gcode_arr[msd_rows] for _, gcode_arr in level_keys],
                stat_settings,
                out='MSD',
                hide_ci_statistic=True,
            )
            level_settings = replace(stat_settings, bootstrap_ci=False)
            
        def _compute_level(level: int, grouping_cols: list[str]) -> pl.DataFrame:
            """ Aggregate the shared pair tables for a single grouping level. """

            cat_keys, gcode_arr = level_keys[level]

            lag_group_cols = ['_gcode', 'frame_lag']
            ctx = {
                'data': all_msd.with_columns(pl.Series('_gcode', gcode_arr[msd_rows])),
                'group_by': lag_group_cols,
                'stat_settings': level_settings,
                'turn_src': all_turn.with_columns(pl.Series('_gcode', gcode_arr[turn_rows])),
                'maintain_order': False,  # result is sorted explicitly below
            }

            lags = self._timelags_registry.compute(requested, ctx)

            if ci_tables is not None:
                ci_cols = [c for c in ci_tables[level].columns if c not in lag_group_cols]
                lags = lags.join(ci_tables[level], on=lag_group_cols, how='left')
                # Keep the CI bounds next to the other MSD statistics
                others = [c for c in lags.columns if c not in ci_cols]
                last_msd = max(i for i, c in enumerate(others) if c.startswith('MSD'))
                lags = lags.select(others[:last_msd + 1] + ci_cols + others[last_msd + 1:])

            lags = (
                lags.join(cat_keys, on='_gcode', how='left')
                    .with_columns((pl.col('frame_lag').cast(pl.Float64) * timeinterval).alias('time_lag'))
                    .sort(['_gcode', 'frame_lag'])
                    .drop('_gcode')
            )
            front = grouping_cols + ['frame_lag', 'time_lag']
            lags = lags.select(front + [c for c in lags.columns if c not in front])

            # Drop columns that produced no data
            return self._drop_all_null_columns(lags) if not is_empty(lags) else lags

        level_frames = []

        for level, group_cols in enumerate(grouping_set):
            group_lvl = group_cols[0]

            level_df = _compute_level(level, group_cols)

            if is_empty(level_df):
                continue

            level_df = level_df.with_columns(
                pl.lit(group_lvl).alias('grouping_level')
            )

            level_frames.append(level_df)

        if not level_frames:
            return pl.DataFrame(schema={c: pl.Float64 for c in self.COLUMNS['TIMELAGS']})

        out = pl.concat(level_frames, how='diagonal_relaxed')

        # JSON-safe cleanup
        out = out.with_columns([
            pl.when(pl.col(c).is_infinite()).then(None).otherwise(pl.col(c)).alias(c)
            for c, dt in out.schema.items() if dt in (pl.Float32, pl.Float64)
        ])

        try:
            out = out.with_columns(
                *((pl.col(col).cast(pl.String).cast(pl.Categorical) for col in self.columns('timelags', 'categorical') if (col in out.columns and type(out[col]) != pl.Categorical)),)
            )
        except ComputeError:
            for col in self.columns('timelags', 'categorical'):
                if col in out.columns and type(out[col]) != pl.Categorical:
                    out = out.with_columns(
                        pl.col(col).cast(pl.String).cast(pl.Categorical)
                    )

        return out


    def equate(self, df: pl.DataFrame, to: str, subset: Optional[str | list[str]] = None, **kw) -> pl.DataFrame:
        """
        Equate the specified columns in the DataFrame to the target type.

        Parameters
        ----------
        df : pl.DataFrame
            pl.DataFrame that is to be equated.
        to : str
            Target data frame type to equate to. Options are `'tracks'`, `'timepoints'`, `'timelags'`.
        subset : str | list[str], optional
            List of columns to check if present. If None, all columns of the target data frame are checked.
        
            *Additional keyword arguments:*

        grouping_level : Any
            Grouping level to be used when equating the DataFrame.
        inferential_error : bool, optional
            Whether to compute inferential error (SEM).
        bootstrap_ci : bool, optional
            Whether to compute bootstrap confidence intervals..
        ci_confidence : float, optional
            Confidence level for the confidence interval.
        bootstrap_resamples : int, optional
            Number of bootstrap resamples.
        bootstrap_ci_method : str, optional
            Method for bootstrap confidence intervals.
        ci_statistic : str, optional
            Statistic to use for confidence intervals.

        Returns
        -------
        pl.DataFrame
            DataFrame with the specified columns equated to the target type.
        """
        if isinstance(subset, str):
            subset = [subset]

        match to: 
            case 'timelags':
                if subset is None:
                    subset = self.columns('timelags')
                if any(col for col in subset if col not in df.columns):
                    df = self.timelags(df, subset=subset, **kw)
            case 'timepoints':
                if subset is None:
                    subset = self.columns('timepoints')
                if any(col for col in subset if col not in df.columns):
                    df = self.timepoints(df, subset=subset, **kw)
            case 'tracks':
                if subset is None:
                    subset = self.columns('tracks')
                if any(col for col in subset if col not in df.columns):
                    df = self.tracks(df, subset=subset, **kw)
            case 'spots':
                if any(col for col in self.columns('spots') if col not in df.columns):
                    log(f"Missing spots columns: {', '.join(col for col in self.columns('spots') if col not in df.columns)} -> process will most likely fail.", class_='DataWarning')
            case _:
                log(f"Unrecognized <to> target values: {to}", class_='ValueError')

        return df


    def _enrich_spots(self, df: pl.DataFrame, **kw) -> pl.DataFrame:
        """
        Derive cumulative per-trajectory-point metrics from the base columns of the :meth:`spots` result.
        
        Used internally by `tracks` and `timepoints`. Idempotent: returns the DataFrame unchanged if the derived columns are already present.

        Parameters
        ----------
        df : pl.DataFrame
            Input DataFrame containing trajectory points.

            *Additional keyword arguments, including:*
            
        timeinterval : float
            Time step between consecutive frames.
        metadata : dict, optional
            Metadata dictionary that may contain additional information such as time interval.
        uid : str, default 'track_uid'
            Column name for the unique trajectory identifier.

        Returns
        -------
        pl.DataFrame
            - `cum_track_length`: Cumulative track length for each trajectory point.
            - `cum_track_displacement`: Cumulative track displacement for each trajectory point.
            - `cum_directionality`: Ratio of cumulative displacement to cumulative track length.
            - `cum_speed_mean`: Mean cumulative speed for each trajectory point.
            - `cum_mean_straight_line_speed`: Mean straight-line speed for each trajectory point.
            - `cum_forward_progression_linearity`: Linearity of forward progression for each trajectory point.

        Returns
        -------
        pl.DataFrame
            DataFrame enriched with cumulative per-trajectory-point metrics.
        """
        # Guard if spots already were enriched (useful when used by the timepoints and timelags methods)
        if 'cum_track_length' in df.columns:
            return df

        uid = kw.get('uid', 'track_uid')
        timeinterval = kw.get('timeinterval', self._resolve_timeinterval(df, metadata = kw.get('metadata', None)))

        df = df.sort([uid, 'time_point'])
        elapsed = (pl.col('time_point') - pl.col('time_point').first().over(uid))
        
        x = df['x_coordinate'].to_numpy()
        y = df['y_coordinate'].to_numpy()
        lengths = df.group_by(uid, maintain_order=True).len()['len'].to_numpy()

        cum_gd = np.empty(len(df))
        start = 0
        for n in lengths:
            cum_gd[start:start + n] = self._cum_greatest_distance(x[start:start + n], y[start:start + n])
            start += n

        # cum_track_length, cum_track_displacement, cum_track_displacement
        df = df.with_columns(
            pl.col('time_point').cum_count().over(uid).cast(pl.Float64).alias('_cumcount'),
            pl.col('distance').cum_sum().over(uid).alias('cum_track_length'), 
            (   (pl.col('x_coordinate') - pl.col('x_coordinate').first().over(uid)).pow(2) 
              + (pl.col('y_coordinate') - pl.col('y_coordinate').first().over(uid)).pow(2)
            ).sqrt().alias('cum_track_displacement')
        ).with_columns(
            pl.when(
                pl.col('cum_track_displacement') == 0
            ).then(None).otherwise(
                pl.col('cum_track_displacement')
            ).alias('cum_track_displacement')
        )

        # cum_greatest_distance
        df = df.with_columns(pl.Series('cum_greatest_distance', cum_gd, dtype=pl.Float64))

        # cum_straightness, cum_directionality, cum_speed_mean, cum_mean_straight_line_speed, cum_forward_progression_linearity
        df = df.with_columns(
            (   pl.col('cum_greatest_distance')
                / pl.when(pl.col('cum_track_length') == 0).then(None).otherwise(pl.col('cum_track_length'))
            ).alias('cum_straightness'),
            (   pl.col('cum_track_displacement')
                / pl.when(pl.col('cum_track_length') == 0).then(None).otherwise(pl.col('cum_track_length'))
            ).alias('cum_directionality'),
            (   pl.col('cum_track_length')
                / pl.when(elapsed == 0).then(None).otherwise(elapsed)
            ).alias('cum_speed_mean')
        ).with_columns(
            (   pl.col('cum_track_displacement') 
                / (pl.col('_cumcount') * timeinterval)
            ).alias('cum_mean_straight_line_speed'),
        ).with_columns(
            (   pl.col('cum_mean_straight_line_speed') 
                / pl.col('cum_speed_mean')
            ).alias('cum_forward_progression_linearity'),
        )
        # directional_change, cum_mean_directional_change, cum_sum_directional_change, cum_mean_directional_change_rate
        df = df.with_columns((((
                        pl.col('direction') - pl.col('direction').shift(1)
                    ).over(uid) + np.pi
                ).mod(2 * np.pi) - np.pi
            ).abs().degrees().alias('directional_change')
        ).with_columns(
            pl.col('directional_change').cum_sum().over(uid).alias('cum_sum_directional_change'),
            pl.col('directional_change').is_not_null().cum_sum().over(uid).cast(pl.Float64).alias('_valid_count'),
        ).with_columns(
            (   pl.col('cum_sum_directional_change')
                / pl.when(pl.col('_valid_count') == 0).then(None).otherwise(pl.col('_valid_count'))
            ).alias('cum_mean_directional_change')
        ).with_columns(
            pl.when(
                pl.col('directional_change').is_null()
            ).then(None).otherwise(
                pl.col('cum_mean_directional_change')
            ).alias('cum_mean_directional_change'),
        ).with_columns(
            (   pl.col('cum_mean_directional_change') 
                / (pl.col('_cumcount') * timeinterval)
            ).alias('cum_mean_directional_change_rate'),
        )
        # Ccum_direction_var
        df = df.with_columns(
            pl.col('direction').sin().cum_sum().over(uid).alias('_cum_sin'),
            pl.col('direction').cos().cum_sum().over(uid).alias('_cum_cos'),
            (pl.col('_cumcount') - 1).alias('_n_angles'),
        ).with_columns(
            pl.arctan2(pl.col('_cum_sin'), pl.col('_cum_cos')).alias('cum_direction_mean'),
            (   1.0 - (pl.col('_cum_sin').pow(2) + pl.col('_cum_cos').pow(2)).sqrt()
                / pl.when(pl.col('_n_angles') == 0).then(None).otherwise(pl.col('_n_angles'))
            ).alias('cum_direction_var'),
        ).with_columns(
            pl.when(
                pl.col('_n_angles') <= 1
            ).then(None).otherwise(
                pl.col('cum_direction_var')
            ).alias('cum_direction_var'),
        )
        df = df.with_columns(
            (pl.col('distance') / timeinterval).alias('instantaneous_speed')
        )

        return df.drop(['_cumcount', '_valid_count', '_cum_sin', '_cum_cos', '_n_angles'])



    # Metrics registry builders
    # --------------------------

    def _metric_stats(self, src: str, out: str = None, *, circ: bool = False) -> Callable[[dict], Dict[str, Any]]:
        """
        Get a distribution statistics calculator for the given linear or circular metrics.

        Emits descriptive statistics for the given column using applicable polars aggregations: 
        `_min`, `_max`, `_mean`, `_median`, `_sd`, `_var`, `_sem`, `_ciXX_low`, `_ciXX_high` - 
        depending on the statistical settings in the given context, see :class:`StatSettings` for details.

        Parameters
        ----------
        src : str
            The name of the source column to compute statistics for.
        out : str, optional
            The prefix for the output columns. If not provided, defaults to `src`.
        circ : bool, optional
            Whether to compute circular statistics. Defaults to False.

        Returns
        -------
        Callable[[dict], Dict[str, Any]]
            A function that takes a context dictionary and returns a dictionary of Polars expressions for the requested statistics.
        """
        if out is None:
            out = src
        
        def _linear_stats_calculator(ctx: dict) -> Dict[str, Any]:
            stat_settings: StatSettings = ctx['stat_settings']
            cols = {
                f'{out}_min':    pl.col(src).min(),
                f'{out}_max':    pl.col(src).max(),
                f'{out}_mean':   pl.col(src).mean(),
                f'{out}_median': pl.col(src).median(),
                f'{out}_sd':     pl.col(src).std(),
            }
            if stat_settings.inferential_error:
                cols[f'{out}_sem'] = pl_expr_sem(src)
            if stat_settings.bootstrap_ci:
                cols[f'{out}_ci'] = self._bootstrap_ci_post(ctx, src=src, out=out)
            return cols
        
        def _circular_stats_calculator(ctx: dict) -> Dict[str, Any]:
            return {
                f'{out}_mean': pl_expr_circ_mean(src),
                f'{out}_var': pl_expr_circ_var(src),
            }

        return _circular_stats_calculator if circ else _linear_stats_calculator


    def _bootstrap_ci_post(
        self,
        ctx: dict,
        *,
        src: str,
        out: str,
        statistic: Optional[Callable[[np.ndarray], float]] = None,
        **kwargs
    ) -> Callable:
        """
        Schedule a per-group bootstrap confidence interval of `src`, emitted
        as the `{out}_ci<level>_low` / `{out}_ci<level>_high` columns.

        The raw group values are collected as a temporary list column during
        the single aggregation pass; the bootstrap itself then runs once per
        group as a post-processing step.
        """
        hide_ci_statistic = kwargs.get('hide_ci_statistic', False)
        helper = f'__list_{out}_ci'
        ctx.setdefault('extra_exprs', {})[helper] = pl.col(src)

        def _post(out_df: pl.DataFrame, ctx: dict) -> pl.DataFrame:
            stat_settings: StatSettings = ctx['stat_settings']
            ci_statistic = statistic if statistic is not None else stat_settings.ci_statistic

            # Flatten the list column once; slice per group by offsets instead of
            # materialising every group as a Python list.
            lists = out_df[helper]
            lens = lists.list.len().fill_null(0).to_numpy().astype(np.int64, copy=False)
            flat = lists.explode(empty_as_null=True).to_numpy().astype(np.float64, copy=False)
            if flat.size != int(lens.sum()):
                groups = (np.asarray(v, dtype=float) for v in lists.to_list())
            else:
                offsets = np.concatenate(([0], np.cumsum(lens)))
                groups = (flat[offsets[i]:offsets[i + 1]] for i in range(len(lens)))

            bounds_of = lambda values: self.ci(
                values,
                ci_confidence=stat_settings.ci_confidence,
                bootstrap_resamples=stat_settings.bootstrap_resamples,
                bootstrap_ci_method=stat_settings.bootstrap_ci_method,
                ci_statistic=ci_statistic,
            )
            if self.BOOTSTRAP_WORKERS > 1 and len(lens) > 1:
                with ThreadPoolExecutor(max_workers=self.BOOTSTRAP_WORKERS) as pool:
                    bounds = list(pool.map(bounds_of, groups))
            else:
                bounds = [bounds_of(values) for values in groups]
            return out_df.with_columns(
                pl.Series(f'{out}_{stat_settings.ci_label(hide_ci_statistic)}_low',  [b[0] for b in bounds], dtype=pl.Float64),
                pl.Series(f'{out}_{stat_settings.ci_label(hide_ci_statistic)}_high', [b[1] for b in bounds], dtype=pl.Float64),
            )
        return _post


    @staticmethod
    def _cum_greatest_distance(x: np.ndarray, y: np.ndarray, block: int = 1024) -> np.ndarray:
        """Greatest pairwise distance among points 0..k, for every k (NaN for k=0)."""
        n = len(x)
        out = np.full(n, np.nan)
        if n < 2:
            return out

        pts = np.column_stack((x, y))
        far = np.full(n, -np.inf)          # farthest distance from point k to any earlier point

        for s in range(1, n, block):
            e = min(s + block, n)
            d = cdist(pts[s:e], pts[:e - 1])                         # (rows, e-1)
            earlier = np.arange(e - 1)[None, :] < np.arange(s, e)[:, None]   # only i < k
            d = np.where(earlier & np.isfinite(d), d, -np.inf)       # ignore later points / NaN coords
            far[s:e] = d.max(axis=1)

        out = np.maximum.accumulate(far)
        out[~np.isfinite(out)] = np.nan
        return out


    def _build_subset(self, subset: str | list[str] | tuple[str, ...] | set[str], dependencies: dict[str, list[str]] = None, substitute: dict[str, list[str] | Callable] = None):
        if not isinstance(subset, set):
            if isinstance(subset, str):
                subset = {subset}
            subset = set(subset)

        if dependencies is not None:
            for param, deps in dependencies.items():
                if param in subset:
                    subset |= {dep for dep in deps if dep not in subset}
        if substitute is not None:
            for parent, substitute in substitute.items():
                if callable(substitute):
                    subset = {substitute(param) for param in subset}
                elif any(param in subset for param in substitute):
                    subset -= set(substitute)
                    subset |= {parent}
        return subset


    def _build_tracks_registry(self) -> MetricRegistry:
        """
        Per-trajectory metrics registry.

        Representions of all the trajectory metrics are either polars aggregation expressions or post-processing functions.

        `ctx['timeinterval']` -> the resolved time step
        """ 

        reg = MetricRegistry()  # get a metric registry instance

        def speed(ctx: dict) -> Dict[str, Any]:
            timeinterval = ctx['timeinterval']
            return {'speed_min':    pl.col('distance').min()    / timeinterval,
                    'speed_max':    pl.col('distance').max()    / timeinterval,
                    'speed_mean':   pl.col('distance').mean()   / timeinterval,
                    'speed_sd':     pl.col('distance').std()    / timeinterval,
                    'speed_median': pl.col('distance').median() / timeinterval}

        reg.add_column('track_length', lambda ctx: pl.col('distance').sum())
        reg.add_column('track_displacement', lambda ctx: pl.col('cum_track_displacement').last())
        reg.add_column('greatest_distance', lambda ctx: pl.col('cum_greatest_distance').last())

        reg.add_column('mean_straight_line_speed', lambda ctx: pl.col('cum_mean_straight_line_speed').last())
        reg.add_column('forward_progression_linearity', lambda ctx: pl.col('cum_forward_progression_linearity').last())

        reg.add_derived(
            'directionality', 
            ['track_displacement', 'track_length'], 
            lambda d: pl.col('track_displacement') / pl.col('track_length')
        )
        reg.add_derived(
            'straightness', 
            ['greatest_distance', 'track_length'],
            lambda d: pl.col('greatest_distance') / pl.col('track_length')
        )

        reg.add_column('direction_mean', lambda ctx: pl.col('cum_direction_mean').last())
        reg.add_column('direction_var',  lambda ctx: pl.col('cum_direction_var').last())

        reg.add_column('mean_directional_change',      lambda ctx: pl.col('cum_mean_directional_change').last())
        reg.add_column('mean_directional_change_rate', lambda ctx: pl.col('cum_mean_directional_change_rate').last())

        reg.add_column('x_location', lambda ctx: pl.col('x_coordinate').mean())
        reg.add_column('y_location', lambda ctx: pl.col('y_coordinate').mean())

        reg.add_column('track_points', lambda ctx: pl.len())

        reg.add_column('track_start_frame', lambda ctx: pl.col('frame').min())
        reg.add_column('track_end_frame',   lambda ctx: pl.col('frame').max())

        reg.add('speed', speed)
        
        return reg
    

    def _build_timepoints_registry(self) -> MetricRegistry:
        """Per-time-point metrics, grouped by category."""
        reg = MetricRegistry()

        # metric name (user-facing) -> source column it is computed from
        linear_metrics = [
            'cum_track_length',
            'cum_track_displacement',
            'cum_greatest_distance',
            'cum_straightness',
            'cum_directionality',
            'instantaneous_speed',
            'cum_speed_mean',
            'cum_mean_straight_line_speed',
            'cum_forward_progression_linearity',
            'cum_sum_directional_change',
            'cum_mean_directional_change'
        ]
        circular_metrics = {
            'cum_direction_mean': 'cum_direction_mean',
            'instantaneous_direction': 'direction'
        }
        for metric in linear_metrics:
            reg.add(metric, self._metric_stats(metric))
        for metric, src in circular_metrics.items():
            reg.add(metric, self._metric_stats(src, metric, circ=True))

        reg.add_column('tracks_contributing', lambda ctx: pl.col('track_uid').n_unique().cast(pl.Int64))

        return reg
    

    def _build_timelags_registry(self) -> MetricRegistry:
        """Per-time-lag metrics."""
        reg = MetricRegistry()

        def msd(ctx: dict) -> Dict[str, Any]:
            stat_settings: StatSettings = ctx['stat_settings']
            cols: Dict[str, Any] = {
                'MSD':     pl.col('sq_disp').mean(),
                'MSD_min': pl.col('sq_disp').min(),
                'MSD_max': pl.col('sq_disp').max(),
                'MSD_sd':  pl.col('sq_disp').std(),
            }
            if stat_settings.inferential_error:
                cols['MSD_sem'] = pl_expr_sem('sq_disp')
            if stat_settings.bootstrap_ci:
                # The MSD is a mean, so its CI is always a CI of the mean.
                cols['MSD_ci'] = self._bootstrap_ci_post(ctx, src='sq_disp', out='MSD', statistic=np.mean, hide_ci_statistic=True)
            return cols
        reg.add('MSD', msd)

        reg.add_column('tracks_contributing',         lambda ctx: pl.col('track_uid').n_unique().cast(pl.Int64))
        reg.add_column('position_pairs_contributing', lambda ctx: pl.len().cast(pl.Int64))

        def directional_change(ctx: dict) -> Dict[str, Any]:
            """Circular mean/variance of the turning angles (`ctx['turn_src']`),
            joined onto the lag table as a post-processing step."""
            def _post(out_df: pl.DataFrame, _ctx: dict) -> pl.DataFrame:
                turn_src: pl.DataFrame = _ctx['turn_src']
                if is_empty(turn_src):
                    return out_df
                stat = (
                    turn_src
                    .group_by(_ctx['group_by'], maintain_order=_ctx.get('maintain_order', True))
                    .agg(
                        pl_expr_circ_mean('dtheta').alias('directional_change_mean'),
                        pl_expr_circ_var('dtheta').alias('directional_change_var'),
                    )
                )
                return out_df.join(stat, on=_ctx['group_by'], how='left')
            return {'directional_change': _post}
        reg.add('directional_change', directional_change)

        return reg



    @staticmethod
    def _drop_all_null_columns(df: pl.DataFrame) -> pl.DataFrame:
        keep = [c for c in df.columns if df[c].null_count() < df.height]
        return df.select(keep)
    
    def _capture_metadata(self, df) -> pl.DataFrame:
        """ 
        Carry over an Input wrapper's `.metadata` onto `self.metadata` (instance), `Calc.metadata` 
        and, if applicable, `DataObject.metadata`, then return the DataFrame.
        """
        try:
            meta = df.metadata.get()
            captured = meta.copy() if meta is not None else None
            captured.pop('columns', None)

        except Exception:
            captured = None

        # instance attribute (covers DataObject instances via inheritance)
        self.metadata = captured

        # class-level "constants"
        Calc.metadata = captured
        type(self).metadata = captured  # e.g. DataObject.metadata when called on a DataObject

        return df

    def _guard_df(self, df) -> pl.DataFrame:
        """ Ensure the DataFrame is a polars DataFrame and capture its metadata. """
        return ensure_polars(self._capture_metadata(df))


    def _resolve_timeinterval(self, df: pl.DataFrame, *, metadata: Optional[dict] = None) -> float:
        """Resolve the time step from data (or self.timeinterval if set)."""
        if metadata is not None:
            return metadata['timeinterval']
        
        if self.metadata is not None:
            return self.metadata['timeinterval']

        timeintervals = np.diff(np.sort(df['time_point'].unique().to_numpy()))

        if timeintervals.size == 0:
            return 1.0
        if np.all(timeintervals == timeintervals[0]):
            return float(timeintervals[0])

        timeinterval = float(np.median(timeintervals))
        
        return timeinterval
    

    def assign_track_uid(self, df: pl.DataFrame, uid: str = 'track_uid') -> pl.DataFrame:
        """ Creates a unique track identifier `track_uid` by combining the category columns present 
            in the DataFrame with `track_id` -> each existing track gets its own unique identifier. """

        if uid in df.columns:
            return df

        grouping_cols = [col for col in self.DEFAULT_CATEGORIES if col != uid and col in df.columns]

        if 'track_id' in df.columns:
            grouping_cols = grouping_cols + ['track_id']

        if not grouping_cols:
            log("No grouping columns (such as 'set', 'subset', 'group', etc.) found. 'track_uid' will most likely be assigned incorrectly.", fmt='error')  # TODO: improve this exception

        keys = (
            df.select(grouping_cols)
              .unique(maintain_order=True)
              .with_row_index(uid, 1)
              .with_columns(pl.col(uid).cast(pl.Int64))
        )
        return df.join(keys, on=grouping_cols, how='left')


    def get_grouping_level(
        self,
        df_cols: list[str],
        grouping_level: Literal['highest', 'lowest'] | str | int | list = 'highest',
        *,
        include: str | list[str] | None = None,
        exclude: str | list[str] | None = None,
    ) -> list[str]:
        """ 
        Determine the appropriate grouping columns based on the specified grouping level, inclusion, and exclusion criteria. 
        
        Parameters
        ----------
        df_cols : list
            The columns of the DataFrame to consider for grouping.
        grouping_level : Literal['highest', 'lowest'] | str | int | None, optional
            The desired grouping level. Can be 'highest', 'lowest', a specific column name, an integer index, a list of levels, or None. Default is 'highest'.
        include : str | list[str] | None, optional
            Columns to explicitly include in the grouping, even if not part of the default categories. Default is None.
        exclude : str | list[str] | None, optional
            Columns to explicitly exclude from the grouping. Default is None.

        Returns
        -------
        list[str]
            The determined grouping columns based on the specified criteria.
        
        """

        if not isinstance(include, list):
            include = [include] if include is not None else []
        if not isinstance(exclude, list):
            exclude = [exclude] if exclude is not None else []

        cat_group_cols = self.DEFAULT_CATEGORIES

        if not is_empty(exclude):
            cat_group_cols = [col for col in cat_group_cols if col not in exclude]
            if len(cat_group_cols) == 0:
                # raise ColumnsNotFoundError(f"All grouping columns have been excluded making data grouping impossible.")
                pass

        if is_empty(cat_group_cols):
            # raise ColumnsNotFoundError(f"No grouping columns found in DataFrame columns: {df_cols}")
            pass

        if isinstance(grouping_level, int):
            if grouping_level < 0 or grouping_level >= len(cat_group_cols):
                log(f"Grouping level index {grouping_level} is out of bounds for DataFrame columns: {cat_group_cols}", class_='IndexError')
            cat_group_cols = cat_group_cols[grouping_level:]
        elif grouping_level == 'highest':
            cat_group_cols = [cat_group_cols[-1]]
        elif grouping_level == 'lowest':
            cat_group_cols = cat_group_cols[1:]
        
        elif isinstance(grouping_level, str):
            idx = cat_group_cols.index(grouping_level)
            cat_group_cols = cat_group_cols[idx:]
        elif not isinstance(grouping_level, list):
            log(f"Invalid <grouping_level> value: {grouping_level}. Must be either a list of column names, an integer index, literal expression such as 'highest' or 'lowest', or None.", class_='ValueError')

        if isinstance(include, str):
            include = [include]
        for col in include:
            if col not in cat_group_cols:
                cat_group_cols.append(col)

        return cat_group_cols


    def get_ci_confidence(self, fmt: Literal['fraction', 'percent'] = 'percent', **kw):
        ci_lvl = kw.get('ci_confidence', self.ci_confidence)
        decimals = kw.get('decimals', 2)
        if fmt == 'percent':
            return round(ci_lvl, decimals) if ci_lvl >  1 else round(ci_lvl * 100, decimals)
        else:
            return round(ci_lvl, decimals) if ci_lvl <= 1 else round(ci_lvl / 100, decimals)

    def get_ci_statistic(self, fmt: Literal['callable', 'str'] = 'str', **kw):
        ci_stat = kw.get('ci_statistic', self.ci_statistic)
        if fmt == 'str':
            return ci_stat.__name__ if callable(ci_stat) else str(ci_stat)
        elif fmt == 'callable':
            if callable(ci_stat):
                return ci_stat
            try:
                np_func = getattr(np, str(ci_stat), None)
                if callable(np_func):
                    return np_func
            except Exception:
                log(f"Cannot convert <ci_statistic> to a callable.", class_='ValueError')


    def ci(self, a, **kw) -> tuple[float, float] | object:
        """
        Confidence interval via bootstrap. 

        Parameters
        ----------
        a : array-like
            Input data for which the confidence interval is computed.
        
            *Additional keyword arguments:*

        seed : int, default 42
            Random seed for reproducibility.

        ci_confidence : float, default self.ci_confidence
            Confidence level for the interval (e.g., 0.95 for 95% confidence).

        ci_statistic : callable, default self.ci_statistic
            Statistic function to compute the confidence interval (e.g., np.mean).

        bootstrap_resamples : int, default self.bootstrap_resamples
            Number of bootstrap resamples.

        bootstrap_ci_method : str, default self.bootstrap_ci_method
            Method for bootstrap confidence interval ('bca', 'percentile', 'basic').

        full_result : bool, default False
            Whether to return the full result object from the bootstrap computation, including additional details beyond the confidence interval.
        
        Returns
        -------
        tuple[float, float] | object
            A tuple containing the lower and upper `<low, high>` bounds of the confidence interval.
        """
        kw = get_aliases(kw, self.ALIASES)
        seed = kw.get('seed', 42)  # Fixed seed for reproducibility

        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]

        if a.size < 2:
            log("Not enough finite data points to compute confidence interval.", class_='DataError')  # TODO: Improve this exception
            return (np.nan, np.nan)

        ci_lvl    = kw.get('ci_confidence', self.ci_confidence)
        ci_stat   = kw.get('ci_statistic', self.ci_statistic)
        resamples = kw.get('bootstrap_resamples', self.bootstrap_resamples)
        method    = kw.get('bootstrap_ci_method', self.bootstrap_ci_method)

        if ci_lvl > 1:
            ci_lvl = self.get_ci_confidence(fmt='fraction', ci_confidence=ci_lvl)
        if not callable(ci_stat):
            ci_stat = self.get_ci_statistic(fmt='callable', ci_statistic=ci_stat)

        if  ci_stat is np.mean and method.lower() in ('bca', 'percentile', 'basic'):
            self._ci_method_used = method
            return self._bootstrap_mean_ci(
                a, confidence=ci_lvl, n_resamples=resamples, method=method, seed=seed
            )

        # Bound memory of scipy's vectorised resampling (and BCa jackknife): O(batch * n).
        batch = max(1, min(resamples, (1 << 22) // a.size))

        try:
            result = stats.bootstrap(
                (a,),
                statistic=ci_stat,
                n_resamples=resamples,
                confidence_level=ci_lvl,
                method=method,
                batch=batch,
                random_state=seed
            )
            self._ci_method_used = method

        except Exception:
            try:
                result = stats.bootstrap(
                    (a,),
                    statistic=ci_stat,
                    n_resamples=resamples,
                    confidence_level=ci_lvl,
                    method='percentile',
                    batch=batch,
                    random_state=seed
                )
                self._ci_method_used = 'percentile'

            except Exception as e:
                log(f"Bootstrap confidence interval computation failed for both '{method}' and fallback 'percentile' methods: {e}.",
                    f"Traceback:\n{traceback.format_exc()}",
                    class_='FailedWarning')
                return (np.nan, np.nan)

        if self._ci_method_used != method:
            log(f"Requested method ('{method}') cannot be used; falling back to '{self._ci_method_used}'.",
                class_='ComputationWarning')
            pass

        if kw.get('full_result', False):
            return result
        return (float(result.confidence_interval.low), float(result.confidence_interval.high))


    def _bootstrap_mean_ci(
        self,
        a: np.ndarray,
        *,
        confidence: float,
        n_resamples: int,
        method: str,
        seed: int,
    ) -> tuple[float, float]:
        """
        Bootstrap confidence interval of the sample mean (`percentile`, `basic` or `BCa`),
        following the same definitions as :func:`scipy.stats.bootstrap`.

        Resampling is batched so memory stays below `BOOTSTRAP_BATCH_ELEMENTS` values,
        and the BCa jackknife uses the closed form for leave-one-out means
        (O(n) instead of scipy's O(n^2) leave-one-out matrix).
        """
        n = a.size
        rng = np.random.default_rng(seed)

        boot = np.empty(n_resamples, dtype=np.float64)
        batch = max(1, min(n_resamples, self.BOOTSTRAP_BATCH_ELEMENTS // n))
        done = 0
        while done < n_resamples:
            b = min(batch, n_resamples - done)
            idx = rng.integers(0, n, size=(b, n), dtype=np.int64)
            boot[done:done + b] = a[idx].mean(axis=1)
            done += b

        theta = float(a.mean())
        d = a - theta
        return self._interval_from_replicates(
            boot, theta=theta, m2=float(d @ d), m3=float((d ** 3).sum()),
            confidence=confidence, method=method,
        )


    def _interval_from_replicates(
        self,
        boot: np.ndarray,
        *,
        theta: float,
        m2: float,
        m3: float,
        confidence: float,
        method: str,
    ) -> tuple[float, float]:
        """
        Turn bootstrap replicates of a sample mean into a confidence interval
        (`percentile`, `basic` or `BCa`), following :func:`scipy.stats.bootstrap`.

        `theta` is the observed mean, `m2`/`m3` the second/third central moments
        (sums of powers of deviations) of the sample. For the mean the jackknife
        acceleration reduces exactly to `a_hat = m3 / (6 * m2 ** 1.5)`, since the
        leave-one-out means are `(sum - x_i) / (n - 1)`.
        """
        alpha = (1.0 - confidence) / 2.0
        method = method.lower()

        if method == 'percentile':
            lo, hi = np.percentile(boot, [100.0 * alpha, 100.0 * (1.0 - alpha)])
            return (float(lo), float(hi))

        if method == 'basic':
            p_lo, p_hi = np.percentile(boot, [100.0 * alpha, 100.0 * (1.0 - alpha)])
            return (float(2.0 * theta - p_hi), float(2.0 * theta - p_lo))

        # BCa: bias correction z0 from the bootstrap distribution, acceleration a_hat from the jackknife.
        n_resamples = boot.size
        frac = (np.count_nonzero(boot < theta) + np.count_nonzero(boot <= theta)) / (2.0 * n_resamples)
        z0 = stats.norm.ppf(frac)
        a_hat = m3 / (6.0 * m2 ** 1.5) if m2 > 0 else np.nan

        if not (np.isfinite(z0) and np.isfinite(a_hat)):
            log("BCa confidence interval cannot be computed: the bootstrap distribution is degenerate. Returning (np.nan, np.nan).",
                class_='FailedWarning')
            return (np.nan, np.nan)

        z_lo = stats.norm.ppf(alpha)
        z_hi = stats.norm.ppf(1.0 - alpha)
        a1 = stats.norm.cdf(z0 + (z0 + z_lo) / (1.0 - a_hat * (z0 + z_lo)))
        a2 = stats.norm.cdf(z0 + (z0 + z_hi) / (1.0 - a_hat * (z0 + z_hi)))
        lo, hi = np.percentile(boot, [100.0 * a1, 100.0 * a2])
        return (float(lo), float(hi))


    def _bootstrap_mean_ci_levels(
        self,
        values: np.ndarray,
        frame_lag: np.ndarray,
        level_gcodes: List[np.ndarray],
        stat_settings: StatSettings,
        *,
        out: str,
        hide_ci_statistic: bool = False,
        seed: int = 42,
    ) -> List[pl.DataFrame]:
        """
        Bootstrap confidence intervals of per-group means for several nested
        grouping levels at once, resampling each observation stream only once.

        The observations are partitioned into *strata* -- the groups of the
        finest partition induced by all levels together (x `frame_lag`). Every
        group at every level is a union of strata. For each stratum one i.i.d.
        with-replacement stream is drawn per resample; a bootstrap sample of a
        group of size `N` is then obtained exactly by drawing the per-stratum
        counts `m ~ Multinomial(N, n_s / N)` and taking the first `m_s` values of
        each stratum's stream (a prefix of an i.i.d. stream is an i.i.d. sample).
        For a group made of a single stratum, `m_s = n_s` and this is the plain
        bootstrap. Cost is therefore ~`resamples x total observations` once,
        independent of the number of levels, instead of once per level.

        Returns, per level, a DataFrame with `_gcode`, `frame_lag` and the
        `{out}_ci<level>_low` / `_high` columns.
        """
        B = stat_settings.bootstrap_resamples
        L = len(level_gcodes)
        label = stat_settings.ci_label(hide_ci_statistic)
        col_lo, col_hi = f'{out}_{label}_low', f'{out}_{label}_high'
        method = stat_settings.bootstrap_ci_method
        if method.lower() not in ('bca', 'percentile', 'basic'):
            log(f"Invalid bootstrap_ci_method: {method!r}. Must be 'BCa', 'percentile' or 'basic'.", 
                lvl='error', class_='InvalidParameterValueError')
        self._ci_method_used = method

        finite = np.isfinite(values)
        values = values[finite]
        frame_lag = frame_lag[finite]
        level_gcodes = [g[finite] for g in level_gcodes]

        key_cols = ['frame_lag'] + [f'_g{l}' for l in range(L)]
        keys = pl.DataFrame({'frame_lag': frame_lag, **{f'_g{l}': g for l, g in enumerate(level_gcodes)}})
        strata = (
            keys.unique(maintain_order=True)
                .with_row_index('_s').with_columns(pl.col('_s').cast(pl.Int64))
        )
        s_arr = keys.join(strata, on=key_cols, how='left')['_s'].to_numpy()
        S = strata.height

        # Dense group id per level, for strata and for observations
        level_groups: List[pl.DataFrame] = []
        strata_group_id = np.empty((L, S), dtype=np.int64)
        for l in range(L):
            gcols = [f'_g{l}', 'frame_lag']
            groups = (
                strata.select(gcols).unique(maintain_order=True)
                      .with_row_index('_group_id').with_columns(pl.col('_group_id').cast(pl.Int64))
            )
            strata_group_id[l] = strata.select(gcols).join(groups, on=gcols, how='left')['_group_id'].to_numpy()
            level_groups.append(groups.rename({f'_g{l}': '_gcode'}))

        # Observations sorted by stratum -> contiguous slices
        order = np.argsort(s_arr, kind='stable')
        vals_sorted = values[order]
        n_s = np.bincount(s_arr, minlength=S).astype(np.int64)
        offsets = np.concatenate(([0], np.cumsum(n_s)))

        seeds = np.random.SeedSequence(seed).spawn(S + 1)
        rng_counts = np.random.default_rng(seeds[0])

        # Per level: resampled count of each stratum in every resample, shape (S, B)
        counts: List[np.ndarray] = []
        for l in range(L):
            m = np.empty((S, B), dtype=np.int64)
            for gid in range(level_groups[l].height):
                members = np.flatnonzero(strata_group_id[l] == gid)
                N = int(n_s[members].sum())
                if members.size == 1:
                    m[members[0]] = N
                else:
                    m[members] = rng_counts.multinomial(N, n_s[members] / N, size=B).T
            counts.append(m)
        stream_len = np.maximum(n_s, np.max([m.max(axis=1) for m in counts], axis=0))

        def _stratum(s: int) -> np.ndarray:
            """Prefix sums of this stratum's streams at every level's counts -> (L, B)."""
            v = vals_sorted[offsets[s]:offsets[s + 1]]
            n, length = v.size, int(stream_len[s])
            rng = np.random.default_rng(seeds[s + 1])
            P_all = np.stack([c[s] for c in counts], axis=1)  # (B, L) prefix lengths
            res = np.empty((L, B), dtype=np.float64)
            batch = max(1, min(B, self.BOOTSTRAP_BATCH_ELEMENTS // length))
            done = 0
            while done < B:
                b = min(batch, B - done)
                flat = v[rng.integers(0, n, size=b * length, dtype=np.int64)]

                # Prefix sums at the requested cut points via segment sums
                # (np.add.reduceat), avoiding a full cumsum pass over the batch.
                starts = np.arange(b) * length
                cuts = np.concatenate([starts, (starts[:, None] + P_all[done:done + b]).ravel()])
                order = np.argsort(cuts, kind='stable')
                sc = cuts[order]
                inrange = sc < flat.size
                valid = inrange & np.concatenate(([True], np.diff(sc) > 0))
                seg = np.add.reduceat(flat, sc[valid])
                g_valid = np.concatenate(([0.0], np.cumsum(seg)[:-1]))
                g_sorted = np.empty(sc.size)
                g_sorted[inrange] = g_valid[(np.cumsum(valid) - 1)[inrange]]
                g_sorted[~inrange] = flat.sum()
                g = np.empty_like(g_sorted)
                g[order] = g_sorted

                res[:, done:done + b] = (g[b:].reshape(b, L) - g[:b, None]).T
                done += b
            return res

        if self.BOOTSTRAP_WORKERS > 1 and S > 1:
            with ThreadPoolExecutor(max_workers=self.BOOTSTRAP_WORKERS) as pool:
                partials = list(pool.map(_stratum, range(S)))
        else:
            partials = [_stratum(s) for s in range(S)]

        tables: List[pl.DataFrame] = []
        for l in range(L):
            n_groups = level_groups[l].height
            sums = np.zeros((n_groups, B), dtype=np.float64)
            for s in range(S):
                sums[strata_group_id[l][s]] += partials[s][l]

            moments = (
                pl.DataFrame({'_group_id': strata_group_id[l][s_arr], 'x': values})
                  .group_by('_group_id')
                  .agg(
                      pl.len().alias('n'),
                      pl.col('x').mean().alias('theta'),
                      (pl.col('x') - pl.col('x').mean()).pow(2).sum().alias('m2'),
                      (pl.col('x') - pl.col('x').mean()).pow(3).sum().alias('m3'),
                  )
                  .sort('_group_id')
            )
            n_g   = moments['n'].to_numpy()
            theta = moments['theta'].to_numpy()
            m2    = moments['m2'].to_numpy()
            m3    = moments['m3'].to_numpy()

            lows  = np.full(n_groups, np.nan)
            highs = np.full(n_groups, np.nan)
            for gid in range(n_groups):
                if n_g[gid] < 2:
                    continue
                lows[gid], highs[gid] = self._interval_from_replicates(
                    sums[gid] / n_g[gid], theta=float(theta[gid]), m2=float(m2[gid]), m3=float(m3[gid]),
                    confidence=stat_settings.ci_confidence, method=method,
                )

            tables.append(
                level_groups[l].with_columns(
                    pl.Series(col_lo, lows, dtype=pl.Float64),
                    pl.Series(col_hi, highs, dtype=pl.Float64),
                ).drop('_group_id')
            )
        return tables


    def units(self, col: str = None) -> dict[str, str] | str:
        """ Returns a dictionary of columns with their corresponding units or the corresponding units to the specified column. """

        if self.metadata is not None:
            if 'timeunits' in self.metadata:
                timeunits = self.metadata['timeunits']
            else:
                timeunits = '<timeunits not found>'
            if 'spatialunits' in self.metadata:
                spatialunits = self.metadata['spatialunits']
            else:
                spatialunits = '<spatialunits not found>'
        else:
            timeunits = '<timeunits not found>'
            spatialunits = '<spatialunits not found>'

        units = {
            'x_coordinate': f'{spatialunits}',
            'y_coordinate': f'{spatialunits}',
            'time_point': f'{timeunits}',
            'frame': '',
            'distance': f'{spatialunits}',
            'cum_track_length': f'{spatialunits}',
            'cum_track_displacement': f'{spatialunits}',
            'cum_straightness': '',
            'cum_directionality': '',
            'cum_speed_mean': f'{spatialunits} ⋅ {timeunits}⁻¹',
            'cum_mean_straight_line_speed': f'{spatialunits} ⋅ {timeunits}⁻¹',
            'cum_forward_progression_linearity': f'{spatialunits}',
            'direction': 'rad',
            'directional_change': 'rad',
            'cum_sum_directional_change': 'rad',
            'cum_mean_directional_change': 'rad',
            'cum_mean_directional_change_rate': f'rad ⋅ {timeunits}⁻¹',
            'cum_direction_mean': 'rad',
            'cum_direction_var': '',
            'y_location': f'{spatialunits}',
            'x_location': f'{spatialunits}',
            'track_length': f'{spatialunits}',
            'track_displacement': f'{spatialunits}',
            'directionality': '',
            'instantaneous_speed': f'{spatialunits} ⋅ {timeunits}⁻¹',
            'speed_min': f'{spatialunits} ⋅ {timeunits}⁻¹',
            'speed_max': f'{spatialunits} ⋅ {timeunits}⁻¹',
            'speed_mean': f'{spatialunits} ⋅ {timeunits}⁻¹',
            'speed_sd': f'{spatialunits} ⋅ {timeunits}⁻¹',
            'speed_median': f'{spatialunits} ⋅ {timeunits}⁻¹',
            'mean_straight_line_speed': f'{spatialunits} ⋅ {timeunits}⁻¹',
            'greatest_distance': f'{spatialunits}',
            'straightness': '',
            'direction_mean': 'rad',
            'mean_directional_change': 'rad',
            'mean_directional_change_rate': f'rad ⋅ {timeunits}⁻¹',
            'time_lag': f'{timeunits}',
            'msd': f'{spatialunits}²',
            'directional_change_mean': 'rad',
        }

        if col is not None:
            if col not in units.keys():
                # warnings.warn(f"Column '{col}' not found in units dictionary.", category=FailedWarning, stacklevel=2)
                return ''
            return units[col]
        return units



calc = Calc()