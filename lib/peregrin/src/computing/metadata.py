from __future__ import annotations

import numpy as np
import polars as pl

from dataclasses import dataclass
from typing import Optional

from ..utils import get_alias

@dataclass(frozen=True)
class Metadata:
    """Immutable tracking metadata captured from an input wrapper."""

    timeinterval: Optional[float] = None
    nframes: Optional[int] = None
    timeunits: str = "<timeunits not found>"
    spatialunits: str = "<spatialunits not found>"

    @property
    def get(self) -> dict:
        return {
            "timeinterval": self.timeinterval,
            "nframes": self.nframes,
            "timeunits": self.timeunits,
            "spatialunits": self.spatialunits,
        }

    @classmethod
    def from_input(cls, data) -> Optional[Metadata]:
        metadata = getattr(data, "metadata", None)
        if metadata is None:
            return None

        if isinstance(metadata, dict):
            values = metadata
        else:
            getter = getattr(metadata, "get", None)
            if callable(getter):
                values = getter()
            elif isinstance(getter, dict):
                values = getter
            else:
                values = {
                    key: getattr(metadata, key, None)
                    for key in ("timeinterval", "nframes", "timeunits", "spatialunits")
                }
        if not isinstance(values, dict):
            return None
        return cls.from_mapping(values)

    @classmethod
    def from_mapping(cls, values: dict) -> Optional[Metadata]:
        timeinterval = values.get("timeinterval")
        nframes = values.get("nframes")
        kwargs = {
            key: values[key]
            for key in ("timeunits", "spatialunits")
            if values.get(key) is not None
        }
        if timeinterval is not None:
            kwargs["timeinterval"] = float(timeinterval)
        if nframes is not None:
            kwargs["nframes"] = int(nframes)
        if not kwargs:
            return None
        return cls(**kwargs)


def resolve_timeinterval(
    data: pl.DataFrame,
    metadata: Optional[Metadata | dict] = None,
) -> float:
    """Resolve the time step from explicit metadata or observed time points."""
    if isinstance(metadata, dict):
        explicit = metadata.get("timeinterval")
    else:
        explicit = metadata.timeinterval if metadata is not None else None
    if explicit is not None:
        return float(explicit)

    intervals = np.diff(np.sort(data["time_point"].unique().to_numpy()))
    if intervals.size == 0:
        return 1.0
    if np.all(intervals == intervals[0]):
        return float(intervals[0])
    return float(np.median(intervals))