from __future__ import annotations

from typing import Optional
from dataclasses import dataclass, field
from ...messages import log

import polars as pl
from typing import Optional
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


class PeregrinInputDF:
    """ Wrapper around a polars DataFrame for carrying a `.metadata` (InputMetadata) attribute. """

    def __init__(self, df: pl.DataFrame, metadata: InputMetadata):
        self._df = df
        self._metadata = metadata or InputMetadata()

    # Property for accessing the underlying polars DataFrame
    @property
    def df(self) -> pl.DataFrame:
        return self._df

    # Property for accessing the metadata
    @property
    def metadata(self) -> InputMetadata:
        return self._metadata

    @property
    def timeunits(self) -> str:
        return self._metadata.timeunits

    @timeunits.setter
    def timeunits(self, value: str):
        self._metadata.timeunits = get_alias(value, TIMEUNITS_ALIASES)

    @property
    def spatialunits(self) -> str:
        return self._metadata.spatialunits

    @spatialunits.setter
    def spatialunits(self, value: str):
        self._metadata.spatialunits = get_alias(value, SPATIALUNITS_ALIASES)

    @property
    def nframes(self) -> int:
        return self._metadata.nframes

    @property
    def timeinterval(self) -> str:
        return self._metadata.timeinterval

    @property
    def input_columns(self) -> set:
        return self._metadata.columns

    # Delegate attribute access to the underlying polars DataFrame for all other attributes
    def __getattr__(self, name):
        return getattr(self._df, name)

    # Delegate item access to the underlying polars DataFrame for indexing operations
    def __getitem__(self, key):
        return self._df[key]

    # Delegate length access to the underlying polars DataFrame
    def __len__(self):
        return len(self._df)

    # Delegate representation to the underlying polars DataFrame
    def __repr__(self):
        return repr(self._df)


class PeregrinDF(pl.DataFrame):
    """Polars DataFrame carrying immutable Peregrin metadata."""

    __slots__ = ("_timeunits", "_spatialunits", "_timeinterval")
    _METADATA_ATTRIBUTES = frozenset({
        "timeunits", 
        "spatialunits", 
        "timeinterval", 
        "_timeunits", 
        "_spatialunits", 
        "_timeinterval"
    })

    def __init__(
        self,
        df: pl.DataFrame | PeregrinInputDF,
        /,
        timeunits: str = None,
        spatialunits: str = None,
        timeinterval: float = None
    ):
        _timeunits    = getattr(df, "timeunits", timeunits)
        _spatialunits = getattr(df, "spatialunits", spatialunits)
        _timeinterval = getattr(df, "timeinterval", timeinterval)
        
        if not isinstance(df, pl.DataFrame):
            log("PeregrinDF requires a Polars DataFrame or a compatible input.", class_=TypeError)

        super().__init__(df)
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
    def df(self) -> PeregrinDF:
        return self

    @property
    def timeunits(self) -> Optional[str]:
        return self._timeunits

    @property
    def spatialunits(self) -> Optional[str]:
        return self._spatialunits

    @property
    def timeinterval(self) -> Optional[float]:
        return self._timeinterval

    def clone(self) -> PeregrinDF:
        return PeregrinDF(
            super().clone(),
            timeunits=self.timeunits,
            spatialunits=self.spatialunits,
            timeinterval=self.timeinterval,
        )
