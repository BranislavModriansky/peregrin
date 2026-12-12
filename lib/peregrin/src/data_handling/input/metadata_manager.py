from __future__ import annotations

from typing import Optional
from dataclasses import dataclass, field
from ...messages import log

import polars as pl
from typing import Optional
from ...utils import get_alias
from ...computing import TIME_UNIT_ALIASES, SPATIAL_UNIT_ALIASES


@dataclass
class FileMetadata:

    spatialunits: Optional[str] = None
    timeunits: Optional[str] = None
    timeinterval: Optional[float] = None
    nframes: Optional[int] = None
    columns: set[str] = field(default_factory=set)

    def __setattr__(self, name, value):
        if value is not None:
            if name == "spatialunits":
                value = get_alias(value, SPATIAL_UNIT_ALIASES)
            elif name == "timeunits":
                value = get_alias(value, TIME_UNIT_ALIASES)
        super().__setattr__(name, value)


from dataclasses import dataclass, field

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
    file_metadata: dict[str, FileMetadata] = field(default_factory=dict)

    def __setattr__(self, name, value):
        if value is not None:
            if name == "spatialunits":
                value = get_alias(value, SPATIAL_UNIT_ALIASES)
            elif name == "timeunits":
                value = get_alias(value, TIME_UNIT_ALIASES)
            elif name == "columns":
                value = set(value)
        super().__setattr__(name, value)

    def __post_init__(self):
        if not self.file_metadata:
            return  # nothing to reconcile; keep whatever was passed in

        metas = list(self.file_metadata.values())
        first = metas[0]

        all_time_units = {m.timeunits for m in metas}
        all_spatial_units = {m.spatialunits for m in metas}
        all_n_frames = {m.nframes for m in metas}
        all_time_intervals = {m.timeinterval for m in metas}
        all_columns = {frozenset(m.columns) for m in metas}  # sets aren't hashable

        # Start from the first file's values
        self.timeunits = first.timeunits
        self.spatialunits = first.spatialunits
        self.nframes = first.nframes
        self.timeinterval = first.timeinterval
        self.columns = first.columns

        # Missing units
        if self.timeunits in (None, "", "_"):
            log(
                "No time units found in input files. Please specify the time units "
                "using <load_data result>.metadata.set_timeunits(<'unit'>)",
                class_="DataLoaderWarning",
            )
            self.timeunits = "_"
        if self.spatialunits in (None, "", "_"):
            log(
                "No spatial units found in input files. Please specify the spatial units "
                "using <load_data result>.metadata.set_spatialunits(<'unit'>)",
                class_="DataLoaderWarning",
            )
            self.spatialunits = "_"

        # Inconsistencies across files
        if len(all_time_units) > 1:
            self.timeunits = "_"
            log(f"Inconsistent time units across input files -> found {all_time_units}.",
                class_="DataLoaderWarning")
        if len(all_spatial_units) > 1:
            self.spatialunits = "_"
            log(f"Inconsistent spatial units across input files -> found {all_spatial_units}.",
                class_="DataLoaderWarning")
        if len(all_n_frames) > 1:
            self.nframes = None
            log(f"Inconsistent number of frames across input files -> found {all_n_frames}.",
                class_="DataLoaderWarning")
        if len(all_time_intervals) > 1:
            self.timeinterval = None
            log(f"Inconsistent time intervals across input files -> found {all_time_intervals}.",
                class_="DataLoaderWarning")
            # kept as the first file's value, as in your original
            log(f"Inconsistent time intervals across input files -> found {all_time_intervals}.",
                class_="DataLoaderWarning")
        if len(all_columns) > 1:
            self.columns = set()
            log(f"Inconsistent columns across input files -> found {len(all_columns)} distinct schemas.",
                class_="DataLoaderWarning")


class Input:
    """ Wrapper around a polars DataFrame for carrying a `.metadata` (InputMetadata) attribute. """

    def __init__(self, df: pl.DataFrame, metadata: InputMetadata = None):
        self._df = df
        self.metadata = metadata

    # Property for accessing the underlying polars DataFrame
    @property
    def df(self) -> pl.DataFrame:
        return self._df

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
