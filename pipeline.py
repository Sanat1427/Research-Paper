"""
End-to-end reproduction pipeline with Leave-One-Bearing-Out cross-validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from config import DATA_ROOT, FIGURE_DIR, MODEL_DIR, OUTPUT_ROOT, PRETRAIN_EPOCHS, TRANSFER_EPOCHS
from data_loader import BearingDataLoader, generate_synthetic_bearing_data
from evaluate import (
    compare_features,
    compare_with_paper_mse,
    compute_all_rul_metrics,
    trendability,
    robustness,
)
from train import (
    BearingProcessed,
    build_dataset_from_bearings,
    pretrain_model,
    process_bearing_from_dataframe,
)
from transfer_learning import infer_rul, load_pretrained_model, transfer_learn
from utils import save_json, setup_logging, set_seed
from visualize import plot_ash_hi_vs_rms, plot_rul_prediction, save_metrics_tables


def load_or_synthesize_data(data_root: Path) -> Tuple[pd.DataFrame, bool]:
    """Load real data; fall back to synthetic if none found."""
    loader = BearingDataLoader(data_root)
    df, meta = loader.load_all()
    if len(df) > 0:
        return df, False

    logger = setup_logging("pipeline")
    logger.warning("No data in %s — generating synthetic bearings for demo.", data_root)
    frames = []
    for bid in ["PHM_1-1", "PHM_1-2", "IMS_1-1", "IMS_1-2"]:
        sdf, _ = generate_synthetic_bearing_data(
            bearing_id=bid,
            dataset="PHM2012" if bid.startswith("PHM") else "NASA_IMS",
            n_files=400,
            seed=hash(bid) % 10000,
        )
        frames.append(sdf)
    return pd.concat(frames, ignore_index=True), True


def process_all_bearings(df: pd.DataFrame) -> Dict[str, BearingProcessed]:
    bearing_ids = df["bearing_id"].unique()
    processed = {}
    logger = setup_logging("pipeline")
    for bid in bearing_ids:
        bp = process_bearing_from_dataframe(df, bid)
        if bp is not None:
            processed[bid] = bp
            logger.info(
                "Processed %s: T=%d FPT=%d trend=%.3f robust=%.3f",
                bid,
                len(bp.ash_hi),
                bp.fpt_index,
                trendability(bp.ash_hi),
                robustness(bp.ash_hi),
            )
    return processed


def leave_one_bearing_out_cv(
    processed: Dict[str, BearingProcessed],
    pretrain_epochs: int = PRETRAIN_EPOCHS,
    transfer_epochs: int = TRANSFER_EPOCHS,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    LOBO-CV: each bearing is target once; remaining bearings pre-train model.
    """
    logger = setup_logging("lobo_cv")
    set_seed()
    ids = list(processed.keys())
    trend_rows, robust_rows, mse_rows = [], [], []

    for target_id in ids:
        logger.info("=== LOBO target: %s ===", target_id)
        source = [processed[b] for b in ids if b != target_id]
        target = processed[target_id]

        train_ds = build_dataset_from_bearings(source)
        if len(train_ds) == 0:
            continue

        model = pretrain_model(
            train_ds,
            epochs=pretrain_epochs,
            save_path=MODEL_DIR / f"pretrain_exclude_{target_id}.pt",
        )
        model = transfer_learn(model, target, epochs=transfer_epochs)
        y_pred = infer_rul(model, target)
        metrics = compute_all_rul_metrics(target.rul, y_pred)

        mse_rows.append(
            {
                "bearing_id": target_id,
                "dataset": target.dataset,
                **metrics,
                **compare_with_paper_mse(target_id, metrics["MSE"]),
            }
        )

        feat_cmp = compare_features(target.ash_hi, _get_bearing_signals(df, target_id))
        row_t = {"dataset": target.dataset, "bearing_id": target_id}
        row_r = {"dataset": target.dataset, "bearing_id": target_id}
        for fname, vals in feat_cmp.items():
            row_t[fname] = vals["Trendability"]
            row_r[fname] = vals["Robustness"]
        trend_rows.append(row_t)
        robust_rows.append(row_r)

        plot_rul_prediction(target.rul, y_pred, target_id, FIGURE_DIR)

    return trend_rows, robust_rows, mse_rows


def _get_bearing_signals(df: pd.DataFrame, bearing_id: str) -> List[np.ndarray]:
    loader = BearingDataLoader(DATA_ROOT)
    return [sig for _, sig in loader.iter_bearing_signals(df, bearing_id)]


def run_full_pipeline(data_root: Optional[Path] = None) -> Dict:
    """Execute complete reproduction workflow."""
    data_root = data_root or DATA_ROOT
    logger = setup_logging("pipeline")
    set_seed()

    df, synthetic = load_or_synthesize_data(data_root)
    logger.info("Loaded %d records, synthetic=%s", len(df), synthetic)

    processed = process_all_bearings(df)
    if not processed:
        raise RuntimeError("No bearings could be processed.")

    # HI validation plots
    for bid, bp in processed.items():
        rms_vals = []
        for _, row in df[df["bearing_id"] == bid].sort_values("timestamp").iterrows():
            sig = np.asarray(row["signal"], dtype=np.float64)
            rms_vals.append(np.sqrt(np.mean(sig ** 2)))
        plot_ash_hi_vs_rms(bp.ash_hi, np.array(rms_vals), bid, bp.fpt_index, FIGURE_DIR)

    trend_rows, robust_rows, mse_rows = leave_one_bearing_out_cv(processed)
    table_paths = save_metrics_tables(trend_rows, robust_rows, mse_rows, FIGURE_DIR)

    summary = {
        "n_bearings": len(processed),
        "synthetic_data": synthetic,
        "mse_results": mse_rows,
        "table_paths": {k: str(v) for k, v in table_paths.items()},
    }
    save_json(summary, OUTPUT_ROOT / "reproduction_summary.json")
    logger.info("Pipeline complete. Summary saved to outputs/reproduction_summary.json")
    return summary


if __name__ == "__main__":
    run_full_pipeline()
