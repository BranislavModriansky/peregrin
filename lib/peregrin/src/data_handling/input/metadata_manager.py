from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import wraps
from types import MemberDescriptorType, MethodType
from typing import Optional
from ...messages import log

import polars as pl
from polars.dataframe.group_by import DynamicGroupBy, GroupBy, RollingGroupBy
from polars.lazyframe.group_by import LazyGroupBy
from ...utils import get_alias
from ...unit_aliases import SPATIALUNITS_ALIASES, TIMEUNITS_ALIASES


@dataclass
class InputMetadata:
    """
    Input metadata container.

    Attributes
    ----------
    spatialunits: Optional[str]
        The spatial units of the input data.
    timeunits: Optional[str]
        The time units of the input data.
    timeinterval: Optional[float]
        The time interval of the input data.
    nframes: Optional[int]
        The number of frames in the input data.
    columns: set[str]
        The set of columns in the input data.
    file_metadata: dict[str, FileMetadata]
        A dictionary mapping file names to their respective metadata.
    """
    
    spatialunits: Optional[str] = None
    timeunits: Optional[str] = None
    timeinterval: Optional[float] = None
    nframes: Optional[int] = None
    columns: set[str] = field(default_factory=set)
    file_metadata: dict[str, InputMetadata] = field(default_factory=dict)

    def __setattr__(self, name, value):
        if value is not None:
            if name == "spatialunits":
                value = get_alias(value, SPATIALUNITS_ALIASES)
            elif name == "timeunits":
                value = get_alias(value, TIMEUNITS_ALIASES)
            elif name == "columns":
                value = set(value)
        super().__setattr__(name, value)

    def __post_init__(self):
        if not self.file_metadata:
            return  # nothing to reconcile; keep whatever was passed in

        metas = list(self.file_metadata.values())
        first = metas[0]

        all_timeunits = {m.timeunits for m in metas}
        all_spatialunits = {m.spatialunits for m in metas}
        all_nframes = {m.nframes for m in metas}
        all_timeintervals = {m.timeinterval for m in metas}
        all_columns = {frozenset(m.columns) for m in metas}  # sets aren't hashable

        # Start from the first file's values
        self.timeunits = first.timeunits
        self.spatialunits = first.spatialunits
        self.nframes = first.nframes
        self.timeinterval = first.timeinterval
        self.columns = first.columns

        # Missing units
        if self.timeunits in (None, "", "<unresolved>"):
            log(
                "No time units found in input files. Please specify the time units "
                "using <load_data result>.metadata.timeunits(<'unit'>)",
                class_="DataLoaderWarning",
            )
            self.timeunits = "<unresolved>"
        if self.spatialunits in (None, "", "<unresolved>"):
            log(
                "No spatial units found in input files. Please specify the spatial units "
                "using <load_data result>.metadata.spatialunits(<'unit'>)",
                class_="DataLoaderWarning",
            )
            self.spatialunits = "<unresolved>"

        # Inconsistencies across files
        if len(all_timeunits) > 1:
            self.timeunits = "<unresolved>"
            log(f"Inconsistent time units across input files -> found {all_timeunits}.",
                "Set the time units manually using load_data(time_units='<unit>') to resolve this warning,",
                "or manually change the current metadata value using <load_data result>.timeunits(<'unit'>).",
                class_="DataLoaderWarning")
        if len(all_spatialunits) > 1:
            self.spatialunits = "<unresolved>"
            log(f"Inconsistent spatial units across input files -> found {all_spatialunits}.",
                "Set the spatial units manually using load_data(spatial_units='<unit>') to resolve this warning,",
                "or manually change the current metadata value using <load_data result>.spatialunits(<'unit'>).",
                class_="DataLoaderWarning")
        if len(all_nframes) > 1:
            self.nframes = max(all_nframes)
            log(f"Inconsistent number of frames across input files -> found {all_nframes} -> selecting maximal value {self.nframes}.",
                class_="DataLoaderWarning")
        if len(all_timeintervals) > 1:
            self.timeinterval = min(all_timeintervals)
            # kept as the first file's value, as in your original
            log(f"Inconsistent time intervals across input files -> found {all_timeintervals} -> selecting minimal value {self.timeinterval}.",
                class_="DataLoaderWarning")
        if len(all_columns) > 1:
            self.columns = set()
            log(f"Inconsistent columns across input files -> found {len(all_columns)} distinct schemas.",
                class_="DataLoaderWarning")


class _GroupResult:
    """Keep the originating metadata on results of Polars group operations."""

    def __init__(self, group, source):
        self._group = group
        self._source = source

    def __getattr__(self, name):
        value = getattr(self._group, name)
        if not callable(value):
            return value

        @wraps(value)
        def call(*args, **kwargs):
            return self._source._wrap_result(value(*args, **kwargs))

        return call

    def __iter__(self):
        return (self._source._wrap_result(item) for item in self._group)


class _plWrapper(pl.DataFrame):
    """A Polars dataframe that carries its subclass's metadata through operations.

    Frame-valued results retain the left/originating frame's metadata; scalar,
    Series, and other non-frame results keep their normal Polars types.
    """

    @property
    def df(self) -> _plWrapper:
        return self

    def _copy_metadata(self, result):
        for name, value in vars(self).items():
            if name != "_df":
                object.__setattr__(result, name, value)
        for cls in type(self).__mro__:
            for name, descriptor in vars(cls).items():
                if isinstance(descriptor, MemberDescriptorType):
                    try:
                        value = descriptor.__get__(self, type(self))
                    except AttributeError:
                        continue
                    object.__setattr__(result, name, value)

    def _wrap_result(self, value):
        if isinstance(value, pl.DataFrame):
            result = type(self).__new__(type(self))
            object.__setattr__(result, "_df", value._df)
            self._copy_metadata(result)
            return result
        if isinstance(value, pl.LazyFrame):
            return _plLazyWrapper(value, self)
        if isinstance(value, (GroupBy, RollingGroupBy, DynamicGroupBy, LazyGroupBy)):
            return _GroupResult(value, self)
        if isinstance(value, list):
            return [self._wrap_result(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._wrap_result(item) for item in value)
        if isinstance(value, dict):
            return {key: self._wrap_result(item) for key, item in value.items()}
        if isinstance(value, Iterator):
            return (self._wrap_result(item) for item in value)
        return value

    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        if name.startswith("_") or not isinstance(value, MethodType):
            return value
        if getattr(pl.DataFrame, name, None) is not value.__func__:
            return value

        @wraps(value)
        def call(*args, **kwargs):
            # Run Polars internals on a plain frame: their private constructors
            # do not initialize subclass metadata.
            raw = pl.DataFrame._from_pydf(self._df)
            result = getattr(raw, name)(*args, **kwargs)
            self._df = raw._df
            if result is raw:
                return self
            return self._wrap_result(result)

        return call

    def __getitem__(self, key):
        raw = pl.DataFrame._from_pydf(self._df)
        return self._wrap_result(raw[key])

    def pipe(self, function, *args, **kwargs):
        result = function(self, *args, **kwargs)
        return self if result is self else self._wrap_result(result)


def _polars_operator(name):
    method = getattr(pl.DataFrame, name)

    @wraps(method)
    def call(self, other):
        raw = pl.DataFrame._from_pydf(self._df)
        return self._wrap_result(getattr(raw, name)(other))

    return call


for _operator in (
    "__add__", "__radd__", "__sub__", "__mul__", "__rmul__",
    "__truediv__", "__floordiv__", "__mod__",
    "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
):
    setattr(_plWrapper, _operator, _polars_operator(_operator))


class _plLazyWrapper(pl.LazyFrame):
    """Lazy Polars query that restores the originating eager frame type."""

    def __init__(self, frame: pl.LazyFrame, source: _plWrapper):
        self._ldf = frame._ldf
        self._source = source

    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        if name.startswith("_") or not isinstance(value, MethodType):
            return value
        if getattr(pl.LazyFrame, name, None) is not value.__func__:
            return value

        @wraps(value)
        def call(*args, **kwargs):
            raw = pl.LazyFrame._from_pyldf(self._ldf)
            result = getattr(raw, name)(*args, **kwargs)
            self._ldf = raw._ldf
            if result is raw:
                return self
            return self._source._wrap_result(result)

        return call

    def __getattr__(self, name):
        if not name.startswith("_") and not hasattr(pl.DataFrame, name):
            return getattr(self._source, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def pipe(self, function, *args, **kwargs):
        result = function(self, *args, **kwargs)
        return self if result is self else self._source._wrap_result(result)


class PeregrinInputDF(_plWrapper):
    """Polars DataFrame carrying shared input metadata."""

    def __init__(self, df: pl.DataFrame, metadata: InputMetadata):
        super().__init__(df)
        self._metadata = metadata if metadata is not None else InputMetadata()

    @property
    def metadata(self) -> InputMetadata:
        return self._metadata

    @property
    def timeunits(self) -> Optional[str]:
        return self._metadata.timeunits

    @timeunits.setter
    def timeunits(self, value: str):
        self._metadata.timeunits = get_alias(value, TIMEUNITS_ALIASES)

    @property
    def spatialunits(self) -> Optional[str]:
        return self._metadata.spatialunits

    @spatialunits.setter
    def spatialunits(self, value: str):
        self._metadata.spatialunits = get_alias(value, SPATIALUNITS_ALIASES)

    @property
    def timeinterval(self) -> Optional[float]:
        return self._metadata.timeinterval

    @timeinterval.setter
    def timeinterval(self, value: float):
        self._metadata.timeinterval = value

    @property
    def nframes(self) -> Optional[int]:
        return self._metadata.nframes

    @property
    def input_columns(self) -> set:
        return self._metadata.columns

class PeregrinDF(_plWrapper):
    """Polars DataFrame carrying immutable Peregrin metadata."""

    __slots__ = ("_timeunits", "_spatialunits", "_timeinterval", "_nframes")
    _METADATA_ATTRIBUTES = frozenset({
        "timeunits", 
        "spatialunits", 
        "timeinterval", 
        "nframes",
        "_timeunits", 
        "_spatialunits", 
        "_timeinterval",
        "_nframes"
    })

    def __init__(
        self,
        df: pl.DataFrame | PeregrinInputDF,
        /,
        nframes: int = None,
        timeunits: str = None,
        spatialunits: str = None,
        timeinterval: float = None
    ):
        _nframes = nframes if nframes is not None else getattr(df, "nframes", None)
        _timeunits = timeunits if timeunits is not None else getattr(df, "timeunits", None)
        _spatialunits = spatialunits if spatialunits is not None else getattr(df, "spatialunits", None)
        _timeinterval = timeinterval if timeinterval is not None else getattr(df, "timeinterval", None)
        
        if not isinstance(df, pl.DataFrame):
            log("PeregrinDF requires a Polars DataFrame or a compatible input.", class_=TypeError)

        super().__init__(df)
        object.__setattr__(self, "_nframes", _nframes)
        object.__setattr__(
            self,
            "_timeunits",
            get_alias(_timeunits, TIMEUNITS_ALIASES)
        )
        object.__setattr__(
            self,
            "_spatialunits",
            get_alias(_spatialunits, SPATIALUNITS_ALIASES)
        )
        object.__setattr__(
            self,
            "_timeinterval",
            _timeinterval
        )

    def __setattr__(self, name, value):
        if name in self._METADATA_ATTRIBUTES:
            raise AttributeError(f"{name} is immutable on PeregrinDF.")
        super().__setattr__(name, value)

    @property
    def nframes(self) -> Optional[int]:
        return self._nframes

    @nframes.setter
    def nframes(self, value: int):
        object.__setattr__(self, "_nframes", value)

    @property
    def timeunits(self) -> Optional[str]:
        return self._timeunits

    @timeunits.setter
    def timeunits(self, value: str):
        object.__setattr__(self, "_timeunits", get_alias(value, TIMEUNITS_ALIASES))

    @property
    def spatialunits(self) -> Optional[str]:
        return self._spatialunits

    @spatialunits.setter
    def spatialunits(self, value: str):
        object.__setattr__(self, "_spatialunits", get_alias(value, SPATIALUNITS_ALIASES))

    @property
    def timeinterval(self) -> Optional[float]:
        return self._timeinterval

    @timeinterval.setter
    def timeinterval(self, value: float):
        object.__setattr__(self, "_timeinterval", value)
