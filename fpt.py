"""
First Predicting Time (FPT) detection — Section 4.1.

FPT is the first index where ASH-HI exceeds μ + 3σ, where μ and σ are
computed from the first 200 ASH-HI samples.
"""

from __future__ import annotations

import numpy as np

from config import FPT_BASELINE_POINTS, FPT_SIGMA_MULTIPLIER


def detect_fpt(
    ash_hi: np.ndarray,
    baseline_points: int = FPT_BASELINE_POINTS,
    sigma_multiplier: float = FPT_SIGMA_MULTIPLIER,
) -> int:
    """
    Detect First Predicting Time index.

    Returns
    -------
    fpt_index : int
        Index of first crossing; len(ash_hi)-1 if never crossed.
    """
    ash_hi = np.asarray(ash_hi, dtype=np.float64)
    n = min(baseline_points, len(ash_hi))
    mu = np.mean(ash_hi[:n])
    sigma = np.std(ash_hi[:n])
    threshold = mu + sigma_multiplier * sigma

    for i in range(n, len(ash_hi)):
        if ash_hi[i] > threshold:
            return i

    return len(ash_hi) - 1


def fpt_threshold(ash_hi: np.ndarray, baseline_points: int = FPT_BASELINE_POINTS) -> float:
    """Return μ + 3σ threshold for visualization."""
    n = min(baseline_points, len(ash_hi))
    mu = np.mean(ash_hi[:n])
    sigma = np.std(ash_hi[:n])
    return float(mu + FPT_SIGMA_MULTIPLIER * sigma)
