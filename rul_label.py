"""
RUL label generation — Section 4.1, Figure 5.

Before FPT: RUL = 1 (stable operation).
After FPT: linear decrease from 1 to 0 until end-of-life (last sample).
"""

from __future__ import annotations

import numpy as np


def generate_rul_labels(length: int, fpt_index: int) -> np.ndarray:
    """
    Generate normalized RUL labels in [0, 1].

    Parameters
    ----------
    length : total number of time steps
    fpt_index : index where degradation begins in earnest

    Returns
    -------
    rul : array of shape (length,)
    """
    rul = np.ones(length, dtype=np.float64)
    if fpt_index >= length - 1:
        return rul

    degrade_len = length - fpt_index
    for i, t in enumerate(range(fpt_index, length)):
        rul[t] = 1.0 - (i / max(degrade_len - 1, 1))

    return rul


def build_encoder_features(
    ash_hi: np.ndarray,
    baseline_points: int = 200,
) -> np.ndarray:
    """
    Build (T, 3) encoder input: current, z-score, min-max ASH-HI.

    Normalization statistics are computed from the first `baseline_points`
    samples only (Section 4.2).
    """
    ash_hi = np.asarray(ash_hi, dtype=np.float64)
    T = len(ash_hi)
    n = min(baseline_points, T)

    mu = np.mean(ash_hi[:n])
    sigma = np.std(ash_hi[:n]) + 1e-8
    hi_min = np.min(ash_hi[:n])
    hi_max = np.max(ash_hi[:n])
    denom = hi_max - hi_min + 1e-8

    current = ash_hi
    zscore = (ash_hi - mu) / sigma
    minmax = (ash_hi - hi_min) / denom

    return np.stack([current, zscore, minmax], axis=-1)


def build_system_hi(
    ash_hi: np.ndarray,
    fpt_index: int,
    system_length: int = 200,
) -> np.ndarray:
    """
    System HI of shape (system_length, 2): initial curve + FPT curve.

    Each column is a resampled segment of ASH-HI around initial state and FPT.
    """
    ash_hi = np.asarray(ash_hi, dtype=np.float64)
    T = len(ash_hi)

    def _resample_segment(center: int, length: int) -> np.ndarray:
        half = length // 2
        start = max(0, center - half)
        end = min(T, start + length)
        start = max(0, end - length)
        seg = ash_hi[start:end]
        if len(seg) < length:
            pad = length - len(seg)
            seg = np.pad(seg, (0, pad), mode="edge")
        return seg[:length]

    initial = _resample_segment(0, system_length)
    fpt = _resample_segment(fpt_index, system_length)
    return np.stack([initial, fpt], axis=-1)
