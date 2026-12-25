import numpy as np
import polars as pl
from traitlets import Any

from typing import Optional

from ....messages import log
from ....computing import calculator as calc


def diffusion_coefficient(slope: float) -> float:
    """ Diffusion coefficient D̃ = 10^slope / (2 · spatial_dimensions) from the log-log slope. """
    spatial_dimensions = 2  # 2D diffusion. TODO: insert the reference on which this is based
    return (10.0 ** slope) / (2.0 * spatial_dimensions)


def diffusion_coefficient_label(D: float) -> str:
    return rf"$\tilde{{D}}$ = {D:.3g}"


def linear_model(x_data: np.ndarray, y_data: np.ndarray, weights: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """ Return the slope (a) and intercept (b) of the log-log linear fit, along with the log-transformed x and y data.

    Non-finite and non-positive points are dropped jointly across both
    arrays so that each retained log-log point comes from a matching
    `(t, MSD)` pair.

    Parameters
    ----------
    x_data : np.ndarray
        Original x data (time lags).
    y_data : np.ndarray
        Original y data (MSD values).
    weights : np.ndarray
        Weights for the linear fit.

    Returns
    -------
    a : float
        Slope of the log-log linear fit.
    b : float
        Intercept of the log-log linear fit.
    lxv : np.ndarray
        Log-transformed x data.
    lyv : np.ndarray
        Log-transformed y data.
    """
    mask = (
        np.isfinite(x_data) & np.isfinite(y_data)
        & (x_data > 0) & (y_data > 0)
    )
    xv, yv = x_data[mask], y_data[mask]

    if xv.size < 2:
        return 0.0, 0.0, np.array([]), np.array([])

    lxv, lyv = np.log10(xv), np.log10(yv)
    slope, intercept = np.polyfit(lxv, lyv, 1, w=weights)
    return slope, intercept, lxv, lyv


def linear_fit(
    x_data: np.ndarray,
    y_data: np.ndarray,
    weights: Optional[np.ndarray],
    label: str
) -> None:
    """
    Perform a linear fit on the log-log transformed data and calculate the diffusion coefficient.

    Parameters
    ----------
    x_data : np.ndarray
        Original x data (time lags).
    y_data : np.ndarray
        Original y data (MSD values).
    weights : Optional[np.ndarray]
        Weights for the linear fit.
    label : str
        Label for the data group.
    
    Returns
    -------
    slope : float
        Slope of the log-log linear fit.
    intercept : float
        Intercept of the log-log linear fit.
    D : float
        Diffusion coefficient.
    x_fit : np.ndarray
        X values for the fitted line.
    y_fit : np.ndarray
        Y values for the fitted line.
    """
    
    weights = weights / np.max(weights) if weights is not None else np.ones(y_data.size)

    slope, intercept, lxv, _ = linear_model(x_data, y_data, weights)

    if lxv.size < 2:
        log(f"Insufficient number of time lags in the data for group '{label}': {lxv.size}. Need at least 2.", class_='InsufficientDataError')
        return

    D = diffusion_coefficient(slope)

    x_fit = np.logspace(lxv.min(), lxv.max(), 200)
    y_fit = (10.0 ** intercept) * (x_fit ** slope)

    return slope, intercept, D, x_fit, y_fit


def band_bounds(gdata: pl.DataFrame, y_data: np.ndarray, band: Optional[str]):
    """ Return (bottom, top) arrays for the error band, or (None, None). """
    match band:
        case None:
            return None, None
        case 'sd':
            err = gdata['MSD_sd'].to_numpy().astype(float) / 2.0
            return np.max(y_data - err, 0.0), y_data + err
        case 'sem':
            err = gdata['MSD_sem'].to_numpy().astype(float)
            return np.max(y_data - err, 0.0), y_data + err
        case 'min-max':
            _min = gdata['MSD_min'].to_numpy().astype(float)
            _max = gdata['MSD_max'].to_numpy().astype(float)
            return np.max(_min, 0.0), _max
        case 'ci':
            ci_lvl = calc.get_ci_confidence(fmt='fraction')
            _low  = gdata[f'MSD_ci{ci_lvl}_low'].to_numpy().astype(float)
            _high = gdata[f'MSD_ci{ci_lvl}_high'].to_numpy().astype(float)
            return np.max(_low, 0.0), _high
        case _:
            log(f"<band> parameter '{band}' was not recognized -> ignoring error band. <band> must be one of 'sd', 'sem', 'min-max', 'ci', or None.",
                class_='ValueWarning')
            return None, None