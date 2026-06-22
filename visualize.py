"""
Publication-quality figures — Section 5, Figures 7–15.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURE_DIR
from fpt import fpt_threshold


def _setup_style():
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
        }
    )


def plot_ash_hi_vs_rms(
    ash_hi: np.ndarray,
    rms: np.ndarray,
    bearing_id: str,
    fpt_index: Optional[int] = None,
    save_dir: Optional[Path] = None,
) -> Path:
    """Figure 7 style: normalized ASH-HI vs RMS with FPT threshold."""
    _setup_style()
    save_dir = save_dir or FIGURE_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    t = np.arange(len(ash_hi))
    ash_n = ash_hi / (np.max(ash_hi) + 1e-8)
    rms_n = rms / (np.max(rms) + 1e-8)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, ash_n, label="ASH-HI (normalized)", color="#1f77b4", linewidth=1.5)
    ax.plot(t, rms_n, label="RMS (normalized)", color="#ff7f0e", linewidth=1.2, alpha=0.8)

    if fpt_index is not None:
        thr = fpt_threshold(ash_hi)
        ax.axhline(thr / (np.max(ash_hi) + 1e-8), color="red", linestyle="--", label="FPT threshold")
        ax.axvline(fpt_index, color="gray", linestyle=":", alpha=0.7)

    ax.set_xlabel("Time index")
    ax.set_ylabel("Normalized value")
    ax.set_title(f"ASH-HI vs RMS — {bearing_id}")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out = save_dir / f"ash_hi_vs_rms_{bearing_id.replace('/', '_')}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_rul_prediction(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bearing_id: str,
    save_dir: Optional[Path] = None,
) -> Path:
    """Figures 13–15 style: true vs predicted RUL."""
    _setup_style()
    save_dir = save_dir or FIGURE_DIR
    n = min(len(y_true), len(y_pred))
    t = np.arange(n)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, y_true[:n], color="red", label="True RUL", linewidth=1.5)
    ax.plot(t, y_pred[:n], color="#1f77b4", linestyle="--", label="Predicted RUL", linewidth=1.5)
    ax.set_xlim(0, n)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Time index")
    ax.set_ylabel("Normalized RUL")
    ax.set_title(f"RUL Prediction — {bearing_id}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out = save_dir / f"rul_prediction_{bearing_id.replace('/', '_')}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_hi_metrics_bars(
    metrics_df: pd.DataFrame,
    metric_col: str,
    title: str,
    save_name: str,
    save_dir: Optional[Path] = None,
) -> Path:
    """Bar chart for trendability or robustness tables."""
    _setup_style()
    save_dir = save_dir or FIGURE_DIR

    fig, ax = plt.subplots(figsize=(12, 5))
    feature_cols = [c for c in metrics_df.columns if c not in ("dataset", "bearing_id")]
    x = np.arange(len(metrics_df))
    width = 0.8 / max(len(feature_cols), 1)

    for i, col in enumerate(feature_cols):
        ax.bar(x + i * width, metrics_df[col], width, label=col)

    ax.set_xticks(x + width * (len(feature_cols) - 1) / 2)
    ax.set_xticklabels(metrics_df["bearing_id"], rotation=45, ha="right")
    ax.set_ylabel(metric_col)
    ax.set_title(title)
    ax.legend(ncol=3, fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    out = save_dir / save_name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_metrics_tables(
    trend_rows: List[Dict],
    robust_rows: List[Dict],
    mse_rows: List[Dict],
    save_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    save_dir = save_dir or FIGURE_DIR
    paths = {}
    for name, rows in [
        ("trendability", trend_rows),
        ("robustness", robust_rows),
        ("mse", mse_rows),
    ]:
        df = pd.DataFrame(rows)
        p = save_dir / f"{name}_table.csv"
        df.to_csv(p, index=False)
        paths[name] = p
    return paths
