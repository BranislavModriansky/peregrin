import numpy as np
from typing import Any, Literal, Optional
from scipy.special import i0
from scipy.stats import vonmises

from ...._pckg_log import log



def vonmises_pdf_density(angles: np.ndarray, theta: np.ndarray, kappa: int) -> np.ndarray:
    """Compute the mean of the von Mises PDF evaluated at given angles in theta.

    Parameters
    ----------
    angles : np.ndarray
        Array of angles in radians.
    theta : np.ndarray
        Array of angles at which to evaluate the PDF.
    kappa : int
        Concentration parameter of the von Mises distribution.

    Returns
    -------
    np.ndarray
        Mean of the von Mises PDF evaluated at each angle in theta.
    """
    # Mean of the von Mises PDF evaluated at given angles in theta.
    #
    #  diff = theta[:, None] - angles[None, :]
    #  pdf = np.exp(kappa * (np.cos(diff) - 1)) / (2 * np.pi * i0e(kappa))
    #  return np.mean(pdf, axis=1)
    #
    return np.mean(
        vonmises.pdf(theta[:, None], kappa, loc=angles),
        axis=1
    )

def vonmises_pdf_bounds(kappa: int) -> tuple[float, float]:
    """Compute theoretical minimum and maximum of the von Mises PDF for a given kappa.

    Parameters
    ----------
    kappa : int
        Concentration parameter of the von Mises distribution.

    Returns
    -------
    tuple[float, float]
        Theoretical minimum and maximum of the von Mises PDF.
    """
    if not (0 <= kappa <= 700):
        log(f"Invalid <kappa = {kappa}> value. Must be between 0 and 700.", class_="ValueWarning")

    # Theoretical minimum and maximum in von Mises PDF for given kappa.
    denom = 2 * np.pi * i0(kappa)
    theo_min = np.exp(-kappa) / denom  # Minimum at x = mu +/- pi
    theo_max = np.exp(kappa) / denom   # Maximum at x = mu

    return (theo_min, theo_max)


def get_bins(angles: np.ndarray, n: int, gap: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute bin edges, widths, locations, and counts for a polar histogram.

    Parameters
    ----------
    angles : np.ndarray
        Array of angles in radians.
    n : int
        Number of bins.
    gap : float
        Fractional gap between bins.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] 
        Bin edges, bin widths, bin locations, and bin counts.
    """
    # Bin edges
    bin_edges = np.linspace(0.0, 2 * np.pi, n + 1)
    bin_width = np.diff(bin_edges)

    # Gaps between bars
    bin_locs = bin_edges[:-1] + (bin_width * gap / 2.0)
    bin_widths = bin_width * (1.0 - gap)

    # Bin counts for each bin
    bin_counts, _ = np.histogram(angles, bins=bin_edges)

    return bin_edges, bin_widths, bin_locs, bin_counts
