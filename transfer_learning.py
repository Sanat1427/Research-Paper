"""
Semi-supervised transfer learning — Section 4.2, Figure 6.

Target bearing has NO RUL/EOL labels. Encoder is adapted via system HI
prediction using initial + FPT ASH-HI curves computed without EOL knowledge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from config import BATCH_SIZE, LEARNING_RATE, MODEL_DIR, TRANSFER_EPOCHS, WEIGHT_DECAY
from model import ASHHITransformerRUL
from train import BearingProcessed, RULWindowDataset
from utils import setup_logging, set_seed


class TransferWindowDataset(Dataset):
    """
    Target-domain windows: only encoder features + system HI.
    RUL labels are NOT used during transfer (semi-supervised).
    """

    def __init__(self, processed: BearingProcessed, seq_len: int = 200):
        self.ds = RULWindowDataset(
            processed.features,
            processed.rul,  # stored but unused in loss
            processed.system_hi,
            seq_len=seq_len,
        )

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx):
        x, _, sys_hi = self.ds[idx]
        return x, sys_hi


def load_pretrained_model(
    path: Optional[Path] = None,
    device: Optional[str] = None,
) -> ASHHITransformerRUL:
    path = path or (MODEL_DIR / "best_pretrained_model.pt")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = ASHHITransformerRUL(enable_hi_learner=True).to(device)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def transfer_learn(
    model: ASHHITransformerRUL,
    target: BearingProcessed,
    epochs: int = TRANSFER_EPOCHS,
    lr: float = LEARNING_RATE,
    device: Optional[str] = None,
) -> ASHHITransformerRUL:
    """
    Adapt pretrained model to target bearing without RUL supervision.

    Loss: MSE between predicted and actual system HI only.
    """
    logger = setup_logging("transfer")
    set_seed()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.train()

    # Freeze decoder during encoder adaptation (semi-supervised HI learning)
    for name, param in model.named_parameters():
        if "transformer_decoder" in name or "rul_head" in name:
            param.requires_grad = False

    dataset = TransferWindowDataset(target)
    if len(dataset) == 0:
        logger.warning("Empty transfer dataset for %s", target.bearing_id)
        return model

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    opt = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=WEIGHT_DECAY,
    )
    mse = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        n = 0
        for x, sys_hi in loader:
            x, sys_hi = x.to(device), sys_hi.to(device)
            opt.zero_grad()
            enc_out = model.encode(x)
            pred_hi = model.predict_system_hi(enc_out)
            loss = mse(pred_hi, sys_hi)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n += 1
        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "Transfer %s epoch %d/%d hi_mse=%.6f",
                target.bearing_id,
                epoch,
                epochs,
                epoch_loss / max(n, 1),
            )

    # Unfreeze for inference
    for param in model.parameters():
        param.requires_grad = True

    return model


def infer_rul(
    model: ASHHITransformerRUL,
    processed: BearingProcessed,
    device: Optional[str] = None,
    seq_len: int = 200,
) -> np.ndarray:
    """
    Inference: HI learner disabled; predict RUL sequence (Section 4.2).
    """
    from config import SEQUENCE_LENGTH

    seq_len = SEQUENCE_LENGTH
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    features = processed.features.astype(np.float32)
    system_hi = torch.from_numpy(processed.system_hi.astype(np.float32)).unsqueeze(0)
    preds = np.ones(len(processed.rul), dtype=np.float64)

    with torch.no_grad():
        for idx in range(seq_len - 1, len(features)):
            window = features[idx - seq_len + 1 : idx + 1]
            x = torch.from_numpy(window).unsqueeze(0).to(device)
            sys = system_hi.to(device).expand(1, -1, -1)
            rul, _ = model(x, true_system_hi=sys, inference=True)
            preds[idx] = float(rul.item())

    return preds
