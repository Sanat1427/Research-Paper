"""
Transformer-based HI Learner + RUL predictor — Section 4.2.

Architecture:
  Input (seq_len, 3)  [current, z-score, min-max ASH-HI]
    → LSTM (replaces positional encoding)
    → Multi-Head Self-Attention
    → Transformer Encoder
    → HI Learner Head → predicted system HI (200, 2)
  Decoder input: concat(predicted HI, actual HI) → (200, 4)
    → Transformer Decoder
    → RUL regression head

Reference: Kim & Park (2025), Sensors 25(12):3662.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from config import (
    DROPOUT,
    INPUT_FEATURES,
    LSTM_HIDDEN,
    SEQUENCE_LENGTH,
    SYSTEM_HI_FEATURES,
    SYSTEM_HI_LENGTH,
    TRANSFORMER_DECODER_LAYERS,
    TRANSFORMER_D_MODEL,
    TRANSFORMER_DIM_FEEDFORWARD,
    TRANSFORMER_ENCODER_LAYERS,
    TRANSFORMER_NHEAD,
)


class PositionalEncodingReplacement(nn.Module):
    """LSTM encodes temporal order instead of sinusoidal positional encoding."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.proj = nn.Linear(hidden_dim, TRANSFORMER_D_MODEL)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.lstm(x)
        return self.dropout(self.proj(out))


class ASHHITransformerRUL(nn.Module):
    """
    Full model: encoder + HI learner + decoder for RUL prediction.
    """

    def __init__(
        self,
        seq_len: int = SEQUENCE_LENGTH,
        input_features: int = INPUT_FEATURES,
        system_hi_len: int = SYSTEM_HI_LENGTH,
        system_hi_features: int = SYSTEM_HI_FEATURES,
        enable_hi_learner: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.system_hi_len = system_hi_len
        self.system_hi_features = system_hi_features
        self.enable_hi_learner = enable_hi_learner

        self.temporal_encoder = PositionalEncodingReplacement(
            input_features, LSTM_HIDDEN, DROPOUT
        )

        self.self_attn = nn.MultiheadAttention(
            embed_dim=TRANSFORMER_D_MODEL,
            num_heads=TRANSFORMER_NHEAD,
            dropout=DROPOUT,
            batch_first=True,
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=TRANSFORMER_D_MODEL,
            nhead=TRANSFORMER_NHEAD,
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
            dropout=DROPOUT,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=TRANSFORMER_ENCODER_LAYERS
        )

        # HI learner: pool encoder output → system HI (200, 2)
        self.hi_learner = nn.Sequential(
            nn.Linear(TRANSFORMER_D_MODEL, TRANSFORMER_DIM_FEEDFORWARD),
            nn.ReLU(),
            nn.Linear(TRANSFORMER_DIM_FEEDFORWARD, system_hi_len * system_hi_features),
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=TRANSFORMER_D_MODEL,
            nhead=TRANSFORMER_NHEAD,
            dim_feedforward=TRANSFORMER_DIM_FEEDFORWARD,
            dropout=DROPOUT,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            dec_layer, num_layers=TRANSFORMER_DECODER_LAYERS
        )

        self.decoder_input_proj = nn.Linear(
            system_hi_features * 2, TRANSFORMER_D_MODEL
        )
        self.rul_head = nn.Sequential(
            nn.Linear(TRANSFORMER_D_MODEL, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Run LSTM + attention + transformer encoder."""
        h = self.temporal_encoder(x)
        attn_out, _ = self.self_attn(h, h, h)
        h = h + attn_out
        return self.transformer_encoder(h)

    def predict_system_hi(self, enc_out: torch.Tensor) -> torch.Tensor:
        """Predict system HI (B, system_hi_len, system_hi_features)."""
        pooled = enc_out.mean(dim=1)
        flat = self.hi_learner(pooled)
        return flat.view(-1, self.system_hi_len, self.system_hi_features)

    def decode_rul(
        self,
        enc_out: torch.Tensor,
        pred_hi: torch.Tensor,
        true_hi: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode RUL from concatenated system HI (predicted + actual).

        During inference, true_hi may be replaced by pred_hi.
        """
        if true_hi is None:
            true_hi = pred_hi.detach()
        dec_in = torch.cat([pred_hi, true_hi], dim=-1)  # (B, 200, 4)
        dec_emb = self.decoder_input_proj(dec_in)
        dec_out = self.transformer_decoder(dec_emb, enc_out)
        # Use last time step for scalar RUL
        return self.rul_head(dec_out[:, -1, :]).squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        true_system_hi: Optional[torch.Tensor] = None,
        inference: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Parameters
        ----------
        x : (B, seq_len, 3) encoder input windows
        true_system_hi : (B, 200, 2) ground-truth system HI (training)
        inference : if True, disable HI learner gradient path usage

        Returns
        -------
        rul_pred : (B,)
        pred_system_hi : (B, 200, 2) or None if HI learner disabled
        """
        enc_out = self.encode(x)
        pred_hi = None
        if self.enable_hi_learner and not inference:
            pred_hi = self.predict_system_hi(enc_out)
            hi_for_dec = true_system_hi if true_system_hi is not None else pred_hi
        elif self.enable_hi_learner and inference:
            pred_hi = self.predict_system_hi(enc_out)
            hi_for_dec = pred_hi
        else:
            hi_for_dec = true_system_hi if true_system_hi is not None else torch.zeros(
                x.size(0), self.system_hi_len, self.system_hi_features, device=x.device
            )

        hi_arg = pred_hi if pred_hi is not None else hi_for_dec[:, :, :2]
        rul = self.decode_rul(enc_out, hi_arg, hi_for_dec)
        return rul, pred_hi
