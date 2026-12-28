from __future__ import annotations

from typing import Callable, Literal, Optional

import numpy as np
import polars as pl

from ..messages import log
from .frames import (
    compute_spots,
    compute_timelags,
    compute_timepoints,
    compute_tracks
)
from .frame_utils import assign_track_uid, resolve_timeinterval
from .metrics import (
    build_timepoints_registry,
    build_timelags_registry,
    build_tracks_registry
)
from .frames.column_schemas import (
    CATEGORY_COLUMNS,
    category_columns,
    data_columns
)
from .settings import (
    StatSettings
)
from .stats import (
    wrap_pi,
    sem,
    ci,
    BootstrapConfig
)
from .metrics.unit_converter import convert_units, get_unit_conversion_factor
from .metrics.mappings import MetricMap


class Calculator:
    """Stateful facade for the pure tracking-data calculation functions."""

    def __init__(
        self,
        *,
        inferential_error: bool = False,
        bootstrap_ci: bool = False,
        ci_confidence: float = 0.95,
        ci_statistic: Literal["mean", "median", "min", "max"] | Callable = "mean",
        bootstrap_resamples: int = 1000,
        bootstrap_ci_method: str = "BCa",
        bootstrap_config: BootstrapConfig | None = None,
    ) -> None:
        self.settings = StatSettings(
            inferential_error=inferential_error,
            bootstrap_ci=bootstrap_ci,
            ci_confidence=ci_confidence,
            ci_statistic=ci_statistic,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_ci_method=bootstrap_ci_method,
        )
        self.bootstrap_config = bootstrap_config or BootstrapConfig()
        self._tracks_registry = build_tracks_registry()
        self._timepoints_registry = build_timepoints_registry()
        self._timelags_registry = build_timelags_registry()
        self._timeinterval = None
        self._nframes = 0
        self._timeunits = "<unresolved>"
        self._spatialunits = "<unresolved>"


    def _catch_metadata(self, data):
        try:
            timeinterval = getattr(data, "timeinterval", None)
            inferred_timeinterval = resolve_timeinterval(data)  # Compute the time interval from the data

            if (inferred_timeinterval is not None and
                inferred_timeinterval != timeinterval):
                
                log(f"Timeinterval stored in the metadata attribute <data.timeinterval> of the given DataFrame: {timeinterval}",
                    f"differs from the timeinterval inferred from 'time_point' data: {inferred_timeinterval}", 
                    f"Using inferred timeinterval: {inferred_timeinterval}.")
                timeinterval = inferred_timeinterval

            self._timeinterval = timeinterval

            self._timeunits = data.timeunits
            self._spatialunits = data.spatialunits
            self._nframes = getattr(data, "nframes", self._nframes)
        except AttributeError:
            if (
                self._timeunits != "<unresolved>" and
                self._spatialunits != "<unresolved>" and
                self._timeinterval is not None
            ):
                pass
            else:
                log("Missing expected attributes.", class_="AttributeError")

    @property
    def metadata(self):
        return {
            "timeinterval": self._timeinterval,
            "nframes": self._nframes,
            "timeunits": self._timeunits,
            "spatialunits": self._spatialunits,
        }

    @property
    def spatialunits(self) -> str:
        return self._spatialunits

    @property
    def timeunits(self) -> str:
        return self._timeunits

    @property
    def timeinterval(self) -> Optional[float]:
        return self._timeinterval
    
    @property
    def nframes(self) -> int:
        return self._nframes
    
    @staticmethod
    def convert_units(value: float, from_unit: str, to_unit: str) -> float:
        return convert_units(value, from_unit, to_unit)

    def get_unit_conversion_factor(self, from_unit: str, to_unit: str) -> float:
        return get_unit_conversion_factor(from_unit, to_unit)

    def get_units(self, column: str) -> str:
        return MetricMap(metadata=self.metadata).get_units(column)

    def get_readable_name(self, column: str) -> str:
        return MetricMap.get_readable_name(column)

    def get_range(
        self, 
        series: Optional[pl.Series] = None, 
        /, 
        metric: Optional[str] = None, 
        a: Optional[np.ndarray] = None,
        *,
        shift_max: Optional[callable] = None,
        shift_min: Optional[callable] = None
    ) -> tuple[float, float]:
        return MetricMap.get_range(series, metric, a, shift_max=shift_max, shift_min=shift_min)

    def get_label(self, column: str) -> str:
        return MetricMap(metadata=self.metadata).get_label(column)
    

    @property
    def default_categories(self) -> tuple[str, ...]:
        """Get all the default category columns in their hierarchical order."""
        return CATEGORY_COLUMNS

    @property
    def inferential_error(self) -> bool:
        return self.settings.inferential_error

    @inferential_error.setter
    def inferential_error(self, value: bool) -> None:
        self.settings = self.settings.with_overrides(inferential_error=value)

    @property
    def bootstrap_ci(self) -> bool:
        return self.settings.bootstrap_ci

    @bootstrap_ci.setter
    def bootstrap_ci(self, value: bool) -> None:
        self.settings = self.settings.with_overrides(bootstrap_ci=value)

    @property
    def ci_confidence(self) -> float:
        return self.settings.ci_confidence

    @ci_confidence.setter
    def ci_confidence(self, value: float) -> None:
        self.settings = self.settings.with_overrides(ci_confidence=value)

    @property
    def ci_statistic(self) -> Callable:
        return self.settings.ci_statistic

    @ci_statistic.setter
    def ci_statistic(self, value: Callable | str) -> None:
        self.settings = self.settings.with_overrides(ci_statistic=value)

    @property
    def bootstrap_resamples(self) -> int:
        return self.settings.bootstrap_resamples

    @bootstrap_resamples.setter
    def bootstrap_resamples(self, value: int) -> None:
        self.settings = self.settings.with_overrides(bootstrap_resamples=value)

    @property
    def bootstrap_ci_method(self) -> str:
        return self.settings.bootstrap_ci_method

    @bootstrap_ci_method.setter
    def bootstrap_ci_method(self, value: str) -> None:
        self.settings = self.settings.with_overrides(bootstrap_ci_method=value)

    def get_ci_confidence(self, fmt: Literal["fraction", "percent"] = "percent", **kw):
        return self.settings.get_ci_confidence(fmt, **kw)

    def get_ci_statistic(self, fmt: Literal["callable", "str"] = "str", **kw):
        return self.settings.get_ci_statistic(fmt, **kw)

    def ci(self, values, **kw):
        seed = kw.pop("seed", 42)
        full_result = kw.pop("full_result", False)
        settings = self.settings.with_overrides(**kw)
        return ci(
            values,
            settings,
            seed=seed,
            config=self.bootstrap_config,
            full_result=full_result,
        )

    @classmethod
    def sem(cls, values, **kw):
        return sem(values, **kw)

    @classmethod
    def wrap_pi(cls, values, **kw):
        return wrap_pi(values, **kw)


    def spots(self, data: pl.DataFrame, **kw) -> pl.DataFrame:
        """
        Compute per-trajectory-point metrics (previous -> current position).

        Parameters
        ----------
        data : pl.DataFrame
            Input DataFrame <- `load_data(...)` result.

            *Additional keyword arguments:*

        enriched : bool, default False
            Whether to enrich the DataFrame with cumulative per-trajectory-point metrics.

        smoothing_window : int, optional
            Trailing rolling-mean window applied independently to each track before
            calculating metrics. The first and last coordinates of every track are
            preserved; smoothing is disabled by default.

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
        self._catch_metadata(data)
        return compute_spots(data, self.timeinterval, **kw)

    def tracks(
        self,
        data: pl.DataFrame,
        subset: str | list[str] | tuple[str, ...] | set[str] | None = None,
        **kw,
    ) -> pl.DataFrame:
        """
        Compute per-trajectory metrics.

        Parameters
        ----------
        data : pl.DataFrame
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
        return compute_tracks(
            data,
            self._tracks_registry,
            self.settings.with_overrides(**kw),
            self.bootstrap_config,
            self.timeinterval,
            subset = subset,
            **kw,
        )

    def timepoints(
        self,
        data: pl.DataFrame,
        subset: list[str] | str | None = None,
        *,
        grouping_lvl: str | int | list = "highest",
        **kw,
    ) -> pl.DataFrame:
        """
        Compute time-point statistics across categories (any of `set`, `subset`, `group`, etc.).

        Parameters
        ----------
        data : pl.DataFrame
            Input DataFrame <- `compute_spots(...)` result.

        subset : list[str], optional
            List of metric names that are to be computed. If None, all available metrics are computed. 
            Valid base metric names: `'cum_track_length'`, `'cum_track_displacement'`, `'cum_greatest_distance'`,
            `'cum_straightness'`, `'cum_directionality'`, `'instantaneous_speed'`, `'cum_speed_mean'`, 
            `'cum_mean_straight_line_speed'`, `'cum_forward_progression_linearity'`, `'cum_sum_directional_change'`, 
            `'cum_mean_directional_change'`, `'cum_direction_mean'`, `'instantaneous_direction'`, `'tracks_contributing'`
            
            Each passed metric expands into its descriptive statistics: `*_min`, `*_max`, `*_mean`, `*_median`, `*_sd`,
            and optionally inferential error: `*_sem`, or confidence intervals: `*_ci<level>_low`, `*_ci<level>_high`.

        grouping_lvl : Literal['highest', 'lowest'] | str | int | list, default='highest'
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
            - `grouping_lvl`: The level at which the data was grouped during time-point statistics computation.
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
        return compute_timepoints(
            data,
            self._timepoints_registry,
            self.settings.with_overrides(**kw),
            self.bootstrap_config,
            self.timeinterval,
            subset = subset,
            grouping_lvl = grouping_lvl,
            **kw,
        )

    def timelags(
        self,
        data: pl.DataFrame,
        subset: list[str] | str | None = None,
        *,
        grouping_lvl: str | int | list | None = "highest",
        **kw,
    ) -> pl.DataFrame:
        """
        Compute time-point statistics across categories (any of `set`, `subset`, `group`, etc.).

        Parameters
        ----------
        data : pl.DataFrame
            Input DataFrame <- `compute_spots(...)` result.

        subset : list[str], optional
            List of metric names that are to be computed. If None, all available metrics are computed. 
            Valid base metric names: `'MSD'`, `'tracks_contributing'`, `'position_pairs_contributing'` and `'directional_change'`.
            - `'MSD'` **:** `MSD`, `MSD_min`, `MSD_max`, `MSD_sd`, optionally inferential error 
            `MSD_sem`, or confidence intervals `MSD_ciXX_low`, `MSD_ciXX_high`
            - `'directional_change'` **:** `directional_change_mean`, `directional_change_var`.

        grouping_lvl : Literal['highest', 'lowest'] | str | int | list | None, optional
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
        return compute_timelags(
            data,
            self._timelags_registry,
            self.settings.with_overrides(**kw),
            self.bootstrap_config,
            self.timeinterval,
            subset = subset,
            grouping_lvl = grouping_lvl,
            **kw,
        )
    
    def equate(
        self, 
        df: pl.DataFrame,
        to: str,
        subset: Optional[str | list[str]] = None,
        **kw
    ) -> pl.DataFrame:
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

        grouping_lvl : Any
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
            case 'timelags' | 'timepoints' | 'tracks':
                if subset is None:
                    subset = data_columns('timelags', df)
                if any(col for col in subset if col not in df.columns):
                    try:
                        df = getattr(self, to)(df, subset=subset, **kw)
                    except Exception:
                        try:
                            df = self.spots(df)
                            df = getattr(self, to)(df, subset=subset, **kw)
                        except Exception as e:
                            log(f"Failed to equate DataFrame to {to} after processing spots: {e}", class_='FailedError')
            case 'spots':
                # if any(col for col in data_columns('spots', df) if col not in df.columns):
                #     df = self.spots(df, enriched=True)
                if any(col for col in data_columns('spots', df) if col not in df.columns):
                    log(f"Missing spots columns: {', '.join(col for col in data_columns('spots', df) if col not in df.columns)} -> process will most likely fail.", class_='DataWarning')
            case _:
                log(f"Unrecognized <to> target values: {to}", class_='ValueError')

        return df


    def category_columns(
        self,
        df: Optional[pl.DataFrame] = None, 
        *, 
        inverse: bool = False, 
        exclude: Optional[list[str]] = None, 
        include: Optional[list[str]] = None
    ) -> list[str]:
        """Return recognized category columns, optionally filtered or extended."""
        return category_columns(df, inverse=inverse, exclude=exclude, include=include)

    def data_columns(
        self,
        which: str,
        data: Optional[pl.DataFrame] = None,
        *,
        dtype: Optional[Literal['categorical', 'continuous']] = None,
        ignore_error: bool = False
    ) -> list[str]:
        """Return the expected DataFrame-dependent columns."""
        return data_columns(which, data, dtype=dtype, ignore_error=ignore_error)

    def assign_track_uid(self, data: pl.DataFrame, **kw) -> pl.DataFrame:
        return assign_track_uid(data, **kw)


calculator = Calculator()