"""
Training dataset construction and pre-training loop — Section 4.2.

Pre-training: learn RUL + system HI on source domains with EOL labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ash_hi import compute_ash_hi_series, select_smoothing_and_segmentation
from config import (
    BATCH_SIZE,
    LEARNING_RATE,
    MODEL_DIR,
    PRETRAIN_EPOCHS,
    SEQUENCE_LENGTH,
    WEIGHT_DECAY,
)
from data_loader import BearingDataLoader, generate_synthetic_bearing_data
from fpt import detect_fpt
from model import ASHHITransformerRUL
from preprocessing import preprocess_batch
from psd import construct_average_psd as build_avg_psd
from rul_label import build_encoder_features, build_system_hi, generate_rul_labels
from utils import setup_logging, set_seed


@dataclass
class BearingProcessed:
    bearing_id: str
    dataset: str
    ash_hi: np.ndarray
    rul: np.ndarray
    features: np.ndarray
    system_hi: np.ndarray
    fpt_index: int


class RULWindowDataset(Dataset):
    """Sliding windows over encoder features with RUL target at window end."""

    def __init__(
        self,
        features: np.ndarray,
        rul: np.ndarray,
        system_hi: np.ndarray,
        seq_len: int = SEQUENCE_LENGTH,
    ):
        self.features = features.astype(np.float32)
        self.rul = rul.astype(np.float32)
        self.system_hi = system_hi.astype(np.float32)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.features) - self.seq_len)

    def __getitem__(self, idx: int):
        sl = slice(idx, idx + self.seq_len)
        x = self.features[sl]
        y = self.rul[idx + self.seq_len - 1]
        hi = self.system_hi
        return (
            torch.from_numpy(x),
            torch.tensor(y),
            torch.from_numpy(hi),
        )


class MultiBearingDataset(Dataset):
    """Concatenated bearings; each window carries its bearing-specific system HI."""

    def __init__(self, processed_list: List[BearingProcessed], seq_len: int = SEQUENCE_LENGTH):
        self.samples: List[Tuple[np.ndarray, float, np.ndarray]] = []
        self.seq_len = seq_len
        for bp in processed_list:
            n = max(0, len(bp.features) - seq_len)
            for idx in range(n):
                sl = slice(idx, idx + seq_len)
                self.samples.append(
                    (
                        bp.features[sl].astype(np.float32),
                        float(bp.rul[idx + seq_len - 1]),
                        bp.system_hi.astype(np.float32),
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y, hi = self.samples[idx]
        return torch.from_numpy(x), torch.tensor(y), torch.from_numpy(hi)


def process_bearing_from_dataframe(
    df: pd.DataFrame,
    bearing_id: str,
) -> Optional[BearingProcessed]:
    """Full signal → ASH-HI → FPT → RUL pipeline for one bearing."""
    loader = BearingDataLoader(Path("."))
    signals = [sig for _, sig in loader.iter_bearing_signals(df, bearing_id)]
    if len(signals) < 10:
        return None

    processed, kept = preprocess_batch(signals)
    if len(processed) < 10:
        return None

    avg_psd, _, _ = build_avg_psd(processed)
    params = select_smoothing_and_segmentation(avg_psd)
    ash_hi = compute_ash_hi_series(processed, avg_psd, params)
    fpt = detect_fpt(ash_hi)
    rul = generate_rul_labels(len(ash_hi), fpt)
    features = build_encoder_features(ash_hi)
    system_hi = build_system_hi(ash_hi, fpt)

    dataset_name = df[df["bearing_id"] == bearing_id]["dataset"].iloc[0]
    return BearingProcessed(
        bearing_id=bearing_id,
        dataset=str(dataset_name),
        ash_hi=ash_hi,
        rul=rul,
        features=features,
        system_hi=system_hi,
        fpt_index=fpt,
    )


def build_dataset_from_bearings(
    processed_list: List[BearingProcessed],
) -> MultiBearingDataset:
    """Concatenate multiple bearings; preserve per-bearing system HI."""
    return MultiBearingDataset(processed_list)


def pretrain_model(
    train_dataset: MultiBearingDataset,
    val_dataset: Optional[MultiBearingDataset] = None,
    epochs: int = PRETRAIN_EPOCHS,
    lr: float = LEARNING_RATE,
    device: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> ASHHITransformerRUL:
    """
    Pre-train on source domains with RUL + system HI (MSE losses).
    """
    logger = setup_logging("pretrain")
    set_seed()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    model = ASHHITransformerRUL(enable_hi_learner=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    mse = nn.MSELoss()

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = (
        DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        if val_dataset is not None
        else None
    )

    best_loss = float("inf")
    save_path = save_path or (MODEL_DIR / "best_pretrained_model.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0
        for x, y, sys_hi in train_loader:
            x, y, sys_hi = x.to(device), y.to(device), sys_hi.to(device)
            opt.zero_grad()
            rul_pred, hi_pred = model(x, true_system_hi=sys_hi)
            loss_rul = mse(rul_pred, y)
            loss_hi = mse(hi_pred, sys_hi) if hi_pred is not None else 0.0
            loss = loss_rul + 0.5 * loss_hi
            loss.backward()
            opt.step()
            train_loss += loss.item()
            n_batches += 1

        avg_train = train_loss / max(n_batches, 1)
        val_msg = ""
        if val_loader:
            model.eval()
            vloss = 0.0
            vb = 0
            with torch.no_grad():
                for x, y, sys_hi in val_loader:
                    x, y, sys_hi = x.to(device), y.to(device), sys_hi.to(device)
                    rp, hp = model(x, true_system_hi=sys_hi)
                    vloss += mse(rp, y).item()
                    vb += 1
            val_msg = f" | val_mse={vloss / max(vb, 1):.6f}"
            if vloss / max(vb, 1) < best_loss:
                best_loss = vloss / max(vb, 1)
                torch.save(model.state_dict(), save_path)

        if epoch % 10 == 0 or epoch == 1:
            logger.info("Epoch %d/%d train_mse=%.6f%s", epoch, epochs, avg_train, val_msg)

    if not val_loader:
        torch.save(model.state_dict(), save_path)
    logger.info("Saved pretrained model to %s", save_path)
    return model
