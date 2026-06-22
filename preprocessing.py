"""
Signal preprocessing pipeline for bearing vibration data.

Paper Section 3: raw time-domain signals are converted to a consistent
representation before FFT-based PSD computation (Eq. 2).

Steps per signal window:
  1. Remove DC offset
  2. Detrend (remove linear trend)
  3. Amplitude normalization (zero-mean unit-variance)
  4. Handle missing / NaN values
  5. Reject corrupted segments (near-zero variance)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal


@dataclass
class PreprocessConfig:
    min_std: float = 1e-8
    fill_value: float = 0.0


def remove_dc_offset(x: np.ndarray) -> np.ndarray:
    """Subtract mean to remove DC component."""
    return x - np.mean(x)


def detrend_signal(x: np.ndarray) -> np.ndarray:
    """Remove linear trend via scipy.signal.detrend."""
    return sp_signal.detrend(x, type="linear")


def normalize_amplitude(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Zero-mean, unit-variance normalization."""
    std = np.std(x)
    if std < eps:
        return x - np.mean(x)
    return (x - np.mean(x)) / std


def handle_missing_values(x: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Replace NaN/Inf with fill value."""
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x)
    if np.any(bad):
        x = x.copy()
        x[bad] = fill
    return x


def is_corrupted(x: np.ndarray, min_std: float = 1e-8) -> bool:
    """Flag segments with negligible variation."""
    return float(np.std(x)) < min_std


def preprocess_signal(
    x: np.ndarray,
    cfg: Optional[PreprocessConfig] = None,
) -> Tuple[np.ndarray, bool]:
    """
    Full preprocessing pipeline for one vibration segment.

    Returns
    -------
    processed : np.ndarray
    valid : bool
        False if segment is corrupted and should be discarded.
    """
    cfg = cfg or PreprocessConfig()
    x = handle_missing_values(x, cfg.fill_value)
    x = remove_dc_offset(x)
    x = detrend_signal(x)
    if is_corrupted(x, cfg.min_std):
        return x, False
    x = normalize_amplitude(x)
    return x, True


def preprocess_batch(
    signals: Iterable[np.ndarray],
    cfg: Optional[PreprocessConfig] = None,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Preprocess a sequence of signals, dropping corrupted samples.

    Returns processed signals and indices of kept samples.
    """
    processed: List[np.ndarray] = []
    kept_idx: List[int] = []
    for i, sig in enumerate(signals):
        out, valid = preprocess_signal(sig, cfg)
        if valid:
            processed.append(out)
            kept_idx.append(i)
    return processed, kept_idx
