"""
Anti-Self-Healing Health Indicator (ASH-HI) — Section 3.3–3.4.

Algorithm 2: Skewness-based smoothing & segmentation parameter selection.
Algorithm 3: ASH-HI construction with reference PSD P* and correction PSD PCo.

Reference: Kim & Park (2025), Sensors 25(12):3662.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.stats import skew

from config import SKEWNESS_DELTA_THRESHOLD
from psd import compute_psd


@dataclass
class ASHHIParams:
    smoothing_window: int
    n_segments: int


def _moving_average_overlap1(x: np.ndarray, window: int) -> np.ndarray:
    """
    Moving average with overlap of 1 (paper Section 3.3).

    For window w, output[i] = mean(x[i:i+w]).
    """
    if window <= 1:
        return x.copy()
    w = int(window)
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n - w + 1):
        out[i] = np.mean(x[i : i + w])
    # Fill tail with last valid value
    if n >= w:
        out[n - w + 1 :] = out[n - w]
    return out


def _sample_skewness(x: np.ndarray) -> float:
    """
    Skewness — Eq. (5) with bias correction (scipy.stats.skew, Fisher=True).
    """
    if len(x) < 3:
        return 0.0
    return float(skew(x, bias=False))


def _normalize_sum_one(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize PSD so total sum equals 1 (Section 3.3)."""
    s = np.sum(x)
    if s < eps:
        return np.ones_like(x) / len(x)
    return x / s


def _minmax_normalize(x: np.ndarray) -> np.ndarray:
    """Min-max scale to [0, 1] before sum normalization if needed."""
    mn, mx = np.min(x), np.max(x)
    if mx - mn < 1e-12:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)


def select_smoothing_and_segmentation(
    average_psd: np.ndarray,
    delta_threshold: float = SKEWNESS_DELTA_THRESHOLD,
) -> ASHHIParams:
    """
    Algorithm 2 — Skewness-based parameter selection.

    Part A: increase smoothing window until |skew_new - skew_old| < threshold.
    Part B: choose segmentation count maximizing sum of segment skewness.
    """
    p = np.asarray(average_psd, dtype=np.float64)
    M = len(p)

    # Part A — smoothing selection
    old_skew = _sample_skewness(p)
    best_window = 1
    smoothed = p.copy()

    for w in range(2, M // 2 + 1):
        candidate = _moving_average_overlap1(p, w)
        new_skew = _sample_skewness(candidate)
        if abs(new_skew - old_skew) < delta_threshold:
            best_window = w - 1
            smoothed = _moving_average_overlap1(p, best_window)
            break
        old_skew = new_skew
        best_window = w
        smoothed = candidate

    smoothed = _minmax_normalize(smoothed)
    smoothed = _normalize_sum_one(smoothed)

    # Part B — segmentation selection
    best_m = 1
    best_score = -np.inf
    for m in range(1, M):
        seg_len = M // m
        if seg_len < 3:
            break
        total_skew = 0.0
        for s in range(m):
            start = s * seg_len
            end = start + seg_len if s < m - 1 else M
            total_skew += _sample_skewness(smoothed[start:end])
        if total_skew > best_score:
            best_score = total_skew
            best_m = m

    return ASHHIParams(smoothing_window=best_window, n_segments=best_m)


def process_psd(psd: np.ndarray, params: ASHHIParams) -> np.ndarray:
    """Smooth then sum-to-1 normalize (paper Section 3.3). Min-max is only
    used during parameter selection (Algorithm 2), not here."""
    x = _moving_average_overlap1(psd, params.smoothing_window)
    return _normalize_sum_one(x)


def _segment_mean_difference(ref: np.ndarray, cur: np.ndarray, n_seg: int) -> float:
    """
    Mean difference across identical segments (Algorithm 3).

    For each equal segment, compute mean(|ref_seg - cur_seg|), then average.
    """
    M = len(ref)
    seg_len = M // n_seg
    diffs = []
    for s in range(n_seg):
        start = s * seg_len
        end = start + seg_len if s < n_seg - 1 else M
        d = np.mean(np.abs(ref[start:end] - cur[start:end]))
        diffs.append(d)
    return float(np.mean(diffs))


def build_reference_psd(average_psd: np.ndarray, params: ASHHIParams) -> np.ndarray:
    """Create reference PSD P* from healthy average PSD."""
    return process_psd(average_psd, params)


def compute_ash_hi_series(
    signals: List[np.ndarray],
    average_psd: np.ndarray,
    params: ASHHIParams,
) -> np.ndarray:
    """
    Algorithm 3 — Compute ASH-HI time series for all samples.

    ASH-HI(t) = mean_segment_diff(P_Co, P_t) + mean_segment_diff(P*, P_t)

    P_Co is updated whenever degradation (P* vs current) exceeds prior maximum.
    """
    p_star = build_reference_psd(average_psd, params)
    p_co = p_star.copy()
    max_diff = 0.0
    ash_hi = np.zeros(len(signals), dtype=np.float64)

    for t, sig in enumerate(signals):
        psd_t = process_psd(compute_psd(sig), params)
        diff_star = _segment_mean_difference(p_star, psd_t, params.n_segments)

        if diff_star > max_diff:
            max_diff = diff_star
            p_co = psd_t.copy()

        diff_co = _segment_mean_difference(p_co, psd_t, params.n_segments)
        ash_hi[t] = diff_co + diff_star

    return ash_hi


def compute_baseline_features(ash_hi: np.ndarray) -> Tuple[float, float]:
    """Mean and std of first 200 ASH-HI values (Section 4.1)."""
    from config import FPT_BASELINE_POINTS

    n = min(FPT_BASELINE_POINTS, len(ash_hi))
    baseline = ash_hi[:n]
    return float(np.mean(baseline)), float(np.std(baseline))
