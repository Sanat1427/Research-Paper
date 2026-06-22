"""
FFT-based Power Spectral Density (PSD) — Paper Equation (2).

    P(f) = (1/M) * | Σ_{n=0}^{M-1} x[n] · e^{-j 2π f n / M} |²

IMPORTANT: Welch PSD is NOT used. Only direct FFT as specified.

Reference: Section 3.2, Sensors 25(12):3662.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from config import CE_THRESHOLD


def compute_psd(signal: np.ndarray) -> np.ndarray:
    """
    Compute one-sided PSD vector using NumPy FFT (Eq. 2).

    Parameters
    ----------
    signal : 1-D array of length M

    Returns
    -------
    psd : 1-D array, length M//2 + 1 (non-negative frequencies)
    """
    x = np.asarray(signal, dtype=np.float64).ravel()
    M = len(x)
    if M == 0:
        raise ValueError("Empty signal passed to compute_psd")

    # Direct DFT: X[k] = Σ x[n] exp(-j 2π k n / M)
    X = np.fft.fft(x)
    # Eq. (2): scale by 1/M, magnitude squared
    psd = (np.abs(X) ** 2) / M
    # Use one-sided spectrum for physical interpretability
    n_freq = M // 2 + 1
    psd_onesided = psd[:n_freq].copy()
    if M > 1:
        psd_onesided[1:-1] *= 2  # account for negative frequencies
    return psd_onesided


def compute_psd_batch(signals: List[np.ndarray]) -> List[np.ndarray]:
    """Compute PSD for each signal in a list."""
    return [compute_psd(s) for s in signals]


def _cross_entropy(prev: np.ndarray, curr: np.ndarray, eps: float = 1e-12) -> float:
    """
    Cross-entropy between consecutive average PSDs — Eq. (4):

        CE(N) = Σ_f  P̄_{N-1}(f) · log( P̄_N(f) )

    Both vectors are normalized to sum to 1 before computation.
    """
    p = np.clip(prev, eps, None)
    q = np.clip(curr, eps, None)
    p = p / p.sum()
    q = q / q.sum()
    # KL divergence: always >= 0, approaches 0 when distributions converge
    return float(np.sum(p * np.log(p / q)))


def construct_average_psd(
    signals: List[np.ndarray],
    ce_threshold: float = CE_THRESHOLD,
    max_samples: int | None = None,
) -> Tuple[np.ndarray, int, List[np.ndarray]]:
    """
    Algorithm 1 — Construct healthy-state average PSD P̄.

    Incrementally average PSDs from early healthy samples until
    cross-entropy between P̄_{N-1} and P̄_N falls below threshold.

    Parameters
    ----------
    signals : list of preprocessed vibration segments (chronological)
    ce_threshold : stop when CE < this value (default 1e-6)
    max_samples : optional cap on N

    Returns
    -------
    average_psd : P̄
    N : number of samples used
    psd_list : individual PSDs for first N samples
    """
    if not signals:
        raise ValueError("No signals provided for average PSD construction")

    psd_list: List[np.ndarray] = []
    prev_avg: np.ndarray | None = None
    N = 0

    limit = len(signals) if max_samples is None else min(len(signals), max_samples)

    for i in range(limit):
        psd_i = compute_psd(signals[i])
        psd_list.append(psd_i)
        N = i + 1
        avg = np.mean(psd_list, axis=0)

        if prev_avg is not None:
            ce = _cross_entropy(prev_avg, avg)
            if ce < ce_threshold:
                break
        prev_avg = avg

    average_psd = np.mean(psd_list[:N], axis=0)
    return average_psd, N, psd_list[:N]
