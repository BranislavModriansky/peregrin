import numpy as np
from scipy.stats import vonmises
from scipy.special import i0
from ...._pckg_log import log


def _pdf(angles: np.ndarray, theta: np.ndarray, kappa: int) -> np.ndarray:
    return np.mean(
        vonmises.pdf(theta[:, None], kappa, loc=angles),
        axis=1
    )
    # diff = theta[:, None] - angles[None, :]
    # kernel = np.exp(kappa * (np.cos(diff) - 1)) / (2 * np.pi * i0e(kappa))
    # return np.mean(kernel, axis=1)


def _bounds(kappa: int) -> dict[str, tuple[float, float]]:
    """Return the single-kernel PDF extrema, which bound any mixture."""
    if not (0 <= kappa <= 700):
        log(f"Invalid <kappa = {kappa}> value. Must be between 0 and 700.", class_="ValueWarning")

    denom = 2 * np.pi * i0(kappa)
    pdf_min = np.exp(-kappa) / denom  # Minimum at x = mu +/- pi
    pdf_max = np.exp(kappa) / denom   # Maximum at x = mu

    return {
        "pdf": (float(pdf_min), float(pdf_max))
    }


def vonmises_pdf(angles: np.ndarray, theta: np.ndarray, kappa: int) -> dict[str, np.ndarray]:
    return {
        'bounds': _bounds(kappa)['pdf'],
        'function': _pdf(angles, theta, kappa)
    }
