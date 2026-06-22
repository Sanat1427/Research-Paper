"""
Evaluation metrics — Section 5, Equations (6)–(8).

Trendability: Pearson correlation between time and HI (Eq. 6).
Robustness: volatility measure (Eq. 7).
RUL metrics: MSE, MAE, RMSE, R² (Eq. 8).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from config import PAPER_MSE


def trendability(hi: np.ndarray, time: Optional[np.ndarray] = None) -> float:
    """
    Trendability — Eq. (6): Pearson correlation between time and HI.

    Higher values indicate monotonic degradation tracking.
    """
    hi = np.asarray(hi, dtype=np.float64).ravel()
    t = time if time is not None else np.arange(len(hi), dtype=np.float64)
    if len(hi) < 3 or np.std(hi) < 1e-12:
        return 0.0
    r, _ = pearsonr(t, hi)
    return float(r)


def robustness(hi: np.ndarray) -> float:
    """
    Robustness — Eq. (7):

        R = (1/T) Σ exp( -|x_k - x̃_k| / x_k )

    where x̃ is the trend component (linear fit).
    """
    hi = np.asarray(hi, dtype=np.float64).ravel()
    T = len(hi)
    if T < 3:
        return 0.0
    t = np.arange(T, dtype=np.float64)
    coeffs = np.polyfit(t, hi, 1)
    trend = np.polyval(coeffs, t)
    denom = np.clip(np.abs(hi), 1e-8, None)
    score = np.mean(np.exp(-np.abs(hi - trend) / denom))
    return float(score)


def rul_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MSE — Eq. (8)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = min(len(y_true), len(y_pred))
    return float(np.mean((y_true[:n] - y_pred[:n]) ** 2))


def rul_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = min(len(y_true), len(y_pred))
    return float(np.mean(np.abs(y_true[:n] - y_pred[:n])))


def rul_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(rul_mse(y_true, y_pred)))


def rul_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = min(len(y_true), len(y_pred))
    yt, yp = y_true[:n], y_pred[:n]
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    if ss_tot < 1e-12:
        return 0.0
    return float(1 - ss_res / ss_tot)


def compute_all_rul_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "MSE": rul_mse(y_true, y_pred),
        "MAE": rul_mae(y_true, y_pred),
        "RMSE": rul_rmse(y_true, y_pred),
        "R2": rul_r2(y_true, y_pred),
    }


def compare_features(
    ash_hi: np.ndarray,
    signals: List[np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """
    Compare ASH-HI trendability/robustness vs classical time-domain features.

    Features: RMS, Variance, P2P, Skewness, Kurtosis (Table 3–4).
    """
    from scipy.stats import kurtosis, skew

    n = min(len(ash_hi), len(signals))
    ash_hi = ash_hi[:n]
    signals = signals[:n]

    features: Dict[str, np.ndarray] = {"ASH-HI": ash_hi}
    for name, fn in [
        ("RMS", lambda s: np.sqrt(np.mean(s ** 2))),
        ("Variance", lambda s: np.var(s)),
        ("P2P", lambda s: np.ptp(s)),
        ("Skewness", lambda s: skew(s)),
        ("Kurtosis", lambda s: kurtosis(s)),
    ]:
        features[name] = np.array([fn(s) for s in signals])

    results = {}
    for name, vals in features.items():
        results[name] = {
            "Trendability": trendability(vals),
            "Robustness": robustness(vals),
        }
    return results


def build_trendability_table(rows: List[Dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def build_robustness_table(rows: List[Dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def compare_with_paper_mse(bearing_id: str, mse: float) -> Dict[str, float]:
    """Compare reproduced MSE with paper Table 5."""
    paper = PAPER_MSE.get(bearing_id)
    return {
        "bearing_id": bearing_id,
        "reproduced_mse": mse,
        "paper_mse": paper,
        "abs_error": abs(mse - paper) if paper is not None else None,
    }
