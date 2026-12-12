from __future__ import annotations

import gc
import sys
from .utils import is_empty
from .messages import log
from .computing import Calculator

import polars as pl
from typing import Any, Callable, Literal, Optional


from collections import deque
from types import (
    BuiltinFunctionType,
    CellType,
    CodeType,
    FunctionType,
    MemberDescriptorType,
    MethodType,
    ModuleType,
)


def getsizeof(obj: Any, seen: Optional[set[int]] = None) -> int:
    """Measure unique reachable object storage, excluding module globals."""
    if seen is None:
        seen = set()

    object_id = id(obj)
    if object_id in seen:
        return 0
    seen.add(object_id)

    size = sys.getsizeof(obj)

    if isinstance(obj, (ModuleType, type)):
        return size

    if isinstance(obj, FunctionType):
        function_references = (
            obj.__code__,
            obj.__defaults__,
            obj.__kwdefaults__,
            obj.__annotations__,
            obj.__closure__,
            obj.__dict__,
            obj.__name__,
            obj.__qualname__,
            obj.__module__,
            obj.__doc__,
            getattr(obj, "__type_params__", None),
        )
        return size + sum(
            getsizeof(reference, seen)
            for reference in function_references
            if reference is not None
        )

    if isinstance(obj, MethodType):
        return (
            size
            + getsizeof(obj.__func__, seen)
            + getsizeof(obj.__self__, seen)
        )

    if isinstance(obj, BuiltinFunctionType):
        references = (
            getattr(obj, "__self__", None),
            getattr(obj, "__name__", None),
            getattr(obj, "__qualname__", None),
            getattr(obj, "__doc__", None),
        )
        return size + sum(
            getsizeof(reference, seen)
            for reference in references
            if reference is not None and not isinstance(reference, ModuleType)
        )

    if isinstance(obj, CellType):
        try:
            return size + getsizeof(obj.cell_contents, seen)
        except ValueError:
            return size

    if isinstance(obj, CodeType):
        code_references = (
            "co_code",
            "co_consts",
            "co_names",
            "co_varnames",
            "co_freevars",
            "co_cellvars",
            "co_filename",
            "co_name",
            "co_qualname",
            "co_linetable",
            "co_exceptiontable",
            "co_lnotab",
        )
        return size + sum(
            getsizeof(reference, seen)
            for reference in (
                getattr(obj, name, None) for name in code_references
            )
            if reference is not None
        )

    if isinstance(obj, dict):
        for k, v in obj.items():
            size += getsizeof(k, seen)
            size += getsizeof(v, seen)

    elif isinstance(obj, (list, tuple, set, frozenset, deque)):
        for item in obj:
            size += getsizeof(item, seen)

    else:
        try:
            attributes = vars(obj)
        except TypeError:
            attributes = None
        if attributes is not None:
            size += getsizeof(attributes, seen)

        for cls in type(obj).__mro__:
            if cls.__module__ != "builtins":
                size += getsizeof(vars(cls), seen)

            for descriptor in vars(cls).values():
                if isinstance(descriptor, MemberDescriptorType):
                    try:
                        value = descriptor.__get__(obj, type(obj))
                    except AttributeError:
                        continue
                    size += getsizeof(value, seen)

    if isinstance(obj, (pl.DataFrame, pl.Series)):
        size += obj.estimated_size()

    for referent in gc.get_referents(obj):
        if isinstance(referent, (ModuleType, type)):
            continue
        size += getsizeof(referent, seen)

    return size




class DataObject(Calculator):
    """ An intuitive interface built over :class:`Calculator`. """

    def __init__(self) -> None:
        super().__init__()
        self.spots_df: Optional[pl.DataFrame] = None
        self.tracks_df: Optional[pl.DataFrame] = None
        self.timepoints_df: Optional[pl.DataFrame] = None
        self.timelags_df: Optional[pl.DataFrame] = None


    # Creates a DataObject instance with pre-computed spot data for intuitive method chaining.
    def __call__(self, df: pl.DataFrame, **kw) -> "DataObject":
        """
        Compute data from the input DataFrame and store it in the instance.

        Parameters
        ----------
        df : pl.DataFrame
            Input DataFrame acquired with :func:`load_data`.

        inferential_error : bool, optional, default False
            If True, enables inferative error (sem) computation for group statistics in
            :meth:`compute_timepoints` and :meth:`compute_timelags` result DataFrames.

        bootstrap_ci : bool, optional, default False
            If True, enables bootstrap confidence interval computation for group statistics in
            :meth:`compute_timepoints` and :meth:`compute_timelags` result DataFrames.

        bootstrap_ci_method : str, optional, default "BCa"
            Method for bootstrap confidence interval computation.

        ci_confidence : float, optional, default 0.95
            Confidence level for the confidence interval.

        bootstrap_resamples : int, optional, default 1000
            Number of bootstrap resamples.

        ci_statistic : str, optional, default "mean"
            Statistic for confidence interval computation. E.g. "mean", "median".

        Returns
        -------
        self : DataObject
            An instance of :class:`DataObject` allowing method chaining.

        Usage
        -----
        >>> loaded_data_object = create_object(df)
    
        >>> spots_df = loaded_data_object.compute_spots()             # per-trajectory-point statistics
        >>> tracks_df = loaded_data_object.compute_tracks()           # per-whole-trajectory statistics
        >>> timepoints_df = loaded_data_object.compute_timepoints()   # per-time-point statistics
        >>> timelags_df = loaded_data_object.compute_timelags()       # per-time-interval statistics
    
        >>> loaded_data_object.plot_tracks()                          # reconstruct trajectories
        >>> loaded_data_object.plot_msd(band='sem')                   # MSD plot

        Documentation
        -------------
        Please refer to the official documentation for usage examples and more detailed explanations at the official peregrin website: https://peregrin-documentation-url 
        """

        super().__init__(
            inferential_error=kw.get("inferential_error", self.inferential_error),
            bootstrap_ci=kw.get("bootstrap_ci", self.bootstrap_ci),
            ci_confidence=kw.get("ci_confidence", self.ci_confidence),
            ci_statistic=kw.get("ci_statistic", self.ci_statistic),
            bootstrap_ci_method=kw.get("bootstrap_ci_method", self.bootstrap_ci_method),
            bootstrap_resamples=kw.get("bootstrap_resamples", self.bootstrap_resamples)
        )

        self.spots_df: Optional[pl.DataFrame] = None
        self.tracks_df: Optional[pl.DataFrame] = None
        self.timepoints_df: Optional[pl.DataFrame] = None
        self.timelags_df: Optional[pl.DataFrame] = None

        try:
            self.spots_df = self.spots(df, **kw)
        except AttributeError:
            log("Could not find expected attributes, please make sure <df> is a result of load_data(...).", class_="AttributeError")
        except Exception as e:
            log(f"Failed to initiate the object instance at spots computation: {e}. Please make sure <df> is a result of load_data(...).", class_="FailedError")

        self.spots_df = self.spots(df, **kw)

        # Invalidate downstream caches on new input.
        self.tracks_df = None
        self.timepoints_df = None
        self.timelags_df = None

        return self


    # Representation of the DataObject instance
    def __repr__(self) -> str:
        if self.spots_df is None:
            return f"<DataObject: empty, (inferential_error={self.inferential_error}, bootstrap_ci={self.bootstrap_ci}, bootstrap_ci_method={self.bootstrap_ci_method}, ci_confidence={self.ci_confidence}, bootstrap_resamples={self.bootstrap_resamples})>"
        else:
            from .computing import calculator as calc
            categories = calc.category_columns(self.spots_df)
            return f"<DataObject: bytes={getsizeof(self)}, category_counts={ {cat: self.spots_df.select(cat).unique().height for cat in categories} }, (inferential_error={self.inferential_error}, bootstrap_ci={self.bootstrap_ci}, bootstrap_ci_method={self.bootstrap_ci_method}, ci_confidence={self.ci_confidence}, bootstrap_resamples={self.bootstrap_resamples}, metadata={self.metadata})>"


    def _resolve_spots(self, df: Optional[pl.DataFrame]) -> pl.DataFrame:
        source = df if df is not None else self.spots_df
        return source

    def compute_spots(self, df: Optional[pl.DataFrame] = None, **kw) -> pl.DataFrame:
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
        if not is_empty(self.spots_df):
            if (kw.get('enriched', False) 
                and 'cum_track_length' not in self.spots_df.columns):
                self.spots_df = self.spots(df, **kw)
            return self.spots_df
        return self.spots(df, **kw)

    def compute_tracks(self, df: Optional[pl.DataFrame] = None, subset: Optional[list[str]] = None, **kw) -> pl.DataFrame:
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
        source = self._resolve_spots(df)
        self.tracks_df = self.tracks(source, subset=subset, **kw)
        return self.tracks_df

    def compute_timepoints(self, df: Optional[pl.DataFrame] = None, subset: Optional[list[str]] = None, *, grouping_level: Any = 'highest', **kw) -> pl.DataFrame:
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
        source = self._resolve_spots(df)
        self.timepoints_df = self.timepoints(source, subset=subset, grouping_level=grouping_level, **kw)
        return self.timepoints_df

    def compute_timelags(self, df: Optional[pl.DataFrame] = None, subset: Optional[list[str]] = None, *, grouping_level: Any = 'highest', **kw) -> pl.DataFrame:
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
        single polars group aggregation per grouping level.
        """
        source = self._resolve_spots(df)
        self.timelags_df = self.timelags(source, subset=subset, grouping_level=grouping_level, **kw)
        return self.timelags_df


    def time_series(
            self,
            metric: str = 'speed',
            stat: str = 'mean',
            categories: Optional[dict[str, list]] = None,
            band: Optional[Literal['sd', 'sem', 'min-max', 'ci']] = None,
            timepoints_data: pl.DataFrame = None,
            **kw,
        ):
            from .graph_assembly.graphs.time_series import plot_timeseries
            data = timepoints_data if timepoints_data is not None else self.spots_df
            return plot_timeseries(data, metric, stat, categories, band, **kw)


    def plot_tracks(self, **kw):
        """Reconstruct and plot trajectories from the stored Spots_df."""
        from .graph_assembly.graphs.tracks_reconstruction import plot_tracks

        get_func = kw.pop('get_func', False)
        if get_func:
            return plot_tracks
        
        return plot_tracks(self.spots_df, **kw)

    def plot_msd(
        self,
        band: Optional[Literal['sd', 'sem', 'min-max', 'ci']] = None,
        categories: Optional[dict[str, list]] = None,
        *,
        log: bool = False,
        linear_fit: bool = False,
        timelags_data: pl.DataFrame = None,
        **kw
    ):
        from .graph_assembly.graphs.msd._plot import plot_msd

        get_func = kw.pop('get_func', False)
        if get_func:
            return plot_msd

        data = timelags_data if timelags_data is not None else self.spots_df
        return plot_msd(data, categories, band, log=log, linear_fit=linear_fit, **kw)


    # def plot_turn_angles(self, *, grouping_level: Any = 'highest', **kw):
    #     """Plot the turning-angle heatmap from the stored Spots_df."""
    #     from .graph_assembly.graphs.msd._plot import turn_angles
    #     return turn_angles(self.spots_df, grouping_level=grouping_level, **kw)


    def plot_directional_distribution_line(self, track_data: pl.DataFrame = None, **kw):
        """Plot the von Mises PDF as an area plot from the stored Spots_df."""
        from .graph_assembly.graphs.directional_distribution import plot_line

        get_func = kw.pop('get_func', False)
        if get_func:
            return plot_line

        data = track_data or self.spots_df
        return plot_line(data, **kw)
    

    def plot_directional_distribution_colormesh(self, track_data: pl.DataFrame = None, **kw):
        """Plot von Mises PDF from the stored Spots_df."""
        from .graph_assembly.graphs.directional_distribution import plot_colormesh

        get_func = kw.pop('get_func', False)
        if get_func:
            return plot_colormesh

        data = track_data or self.spots_df
        return plot_colormesh(data, **kw)


    def plot_directional_distribution_hist(self, track_data: pl.DataFrame = None, **kw):
        """Plot the directional distribution histogram from the stored Spots_df."""
        from .graph_assembly.graphs.directional_distribution import plot_rosechart

        get_func = kw.pop('get_func', False)
        if get_func:
            return plot_rosechart

        data = track_data or self.spots_df
        return plot_rosechart(data, **kw)


    def report(self, *builders: list[Callable | str, dict], categories: Optional[dict[str, list]] = None, layout: Literal['grid', 'horizontal', 'vertical'] | list[list[int]] | np.ndarray = 'grid', **kw):
        from .graph_assembly.combinator import report
        builders = list(builders)

        for i, builder in enumerate(builders):
            if isinstance(builder, (Callable, str)):
                builders[i] = [builder, {}]

        for i, (builder, _) in enumerate(builders):
            if not callable(builder) and isinstance(builder, str):
                builders[i][0] = getattr(self, builder)(get_func=True)

        return report(self.spots_df, *builders, categories = categories, layout = layout, **kw)
    

    # def plot_angular_distribution(self, track_data: pl.DataFrame = None, **kw):
    #     """Plot the angular distribution from the stored Spots_df."""
    #     from .graphs.visualize.polar_distribution.polar_distribution import polar_distribution

    #     data = track_data if track_data is not None else self.spots_df
    #     return polar_distribution(data, **kw)

    def superviolins(
        self,
        metric: str,
        stats: list[str] | str = ['median', 'iqr'],
        substats: list[str] | str = 'median',
        categories: Optional[dict[str, list]] = None,
        track_data: pl.DataFrame = None,
        **kw
    ):
        from .graph_assembly.graphs.categories import superviolins
        data = track_data or self.spots_df
        return superviolins(data, metric, stats, substats, categories, **kw)

create_object = DataObject()

