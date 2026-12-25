from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Callable

import numpy as np

from ..messages import log
from ..utils import map_aliases


ALIASES = MappingProxyType({
    "inferential_error": (
        "sem",
        "infer_err",
        "infer_error",
        "inferential_error",
        "mean_err",
        "mean_error",
        "standard_mean_error",
        "standard_error_of_mean",
        "standard_error_of_the_mean",
    ),
    "ci_confidence": (
        "confidence_level",
        "confidence",
        "ci_level",
        "ci_lvl"
    ),
    "bootstrap_ci": (
        "confidence_intervals",
        "ci"
    ),
    "bootstrap_resamples": (
        "ci_resamples", 
        "bootstraps", 
        "resamples"
    ),
    "bootstrap_ci_method": (
        "confidence_interval_method",
        "bootstrap_method",
        "ci_method"
    ),
    "ci_statistic": (
        "bootstrap_statistic",
        "ci_stat"
    )
})

STAT_OPTIONS = (
    "inferential_error",
    "bootstrap_ci",
    "ci_confidence",
    "bootstrap_resamples",
    "bootstrap_ci_method",
    "ci_statistic",
)

CI_STATISTIC_FUNCTIONS = {
    "mean": np.mean,
    "median": np.median,
    "min": np.min,
    "max": np.max
}


def resolve_ci_statistic(statistic: Any) -> Callable:
    """Resolve a supported statistic name to a callable."""
    if callable(statistic):
        return statistic
    
    if statistic in CI_STATISTIC_FUNCTIONS:
        return CI_STATISTIC_FUNCTIONS[statistic]
    log(f"Invalid <ci_statistic> provided: {statistic}. Must be 'mean', 'median', 'min', 'max', or a callable.", 
        class_="ValueError")


@dataclass(frozen=True)
class StatSettings:
    """Immutable statistical options shared by computation calls."""

    inferential_error: bool = False
    bootstrap_ci: bool = False
    ci_confidence: float = 0.95
    bootstrap_resamples: int = 1000
    bootstrap_ci_method: str = "BCa"
    ci_statistic: Callable = np.mean

    def __post_init__(self) -> None:
        object.__setattr__(self, "ci_statistic", resolve_ci_statistic(self.ci_statistic))

    def with_overrides(self, **kw) -> "StatSettings":
        """Return settings with recognized non-None options overridden."""
        normalized = map_aliases(kw, ALIASES)
        overrides = {
            key: value
            for key, value in normalized.items()
            if key in STAT_OPTIONS and value is not None
        }
        return replace(self, **overrides)


    def get_ci_label(self, hide_ci_statistic: bool = False) -> str:
        level = (
            int(round(self.ci_confidence, 2))
            if self.ci_confidence > 1
            else int(round(self.ci_confidence * 100, 2))
        )
        statistic = getattr(self.ci_statistic, "__name__", str(self.ci_statistic))
        return f"ci{level}" if hide_ci_statistic else f"{statistic}_ci{level}"


    def get_ci_confidence(self, fmt: str = "percent", **kw) -> float:
        level = kw.get("ci_confidence", self.ci_confidence)
        decimals = kw.get("decimals", 2)
        if fmt == "percent":
            return round(level, decimals) if level > 1 else round(level * 100, decimals)
        return round(level, decimals) if level <= 1 else round(level / 100, decimals)


    def get_ci_statistic(self, fmt: str = "str", **kw):
        statistic = kw.get("ci_statistic", self.ci_statistic)
        if fmt == "str":
            return getattr(statistic, "__name__", str(statistic))
        return resolve_ci_statistic(statistic)
