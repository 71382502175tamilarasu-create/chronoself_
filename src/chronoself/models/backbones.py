"""Temporal backbone encoders: LSTM, GRU, Causal TCN, and Causal Transformer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from chronoself.models.heads import MultiTaskHead, MultiTaskOutput


class SlotInputEncoder(nn.Module):
    """Projects discrete activity IDs and continuous slot features into hidden_dim."""

    def __init__(
        self,
        num_classes: int,
        cont_dim: int = 15,
        emb_dim: int = 24,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.act_embedding = nn.Embedding(num_classes, emb_dim)
        self.proj = nn.Sequential(
            nn.Linear(emb_dim + cont_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, act_ids: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        emb = self.act_embedding(act_ids)
        combined = torch.cat([emb, feats], dim=-1)
        return self.proj(combined)


class LSTMEncoder(nn.Module):
    """Multi-layer LSTM sequence encoder."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_out, _ = self.rnn(x)
        return seq_out[:, -1, :], seq_out


class GRUEncoder(nn.Module):
    """Multi-layer GRU sequence encoder."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.rnn = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_out, _ = self.rnn(x)
        return seq_out[:, -1, :], seq_out


class _CausalConvBlock(nn.Module):
    """Dilated 1D causal convolution with left-only padding, per-step norm, and residual."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def _step_norm(self, x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
        # Normalize strictly across channels per time step so future steps never affect past steps
        return norm(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        h = F.pad(x, (self.left_pad, 0))
        h = self.drop(F.gelu(self._step_norm(self.conv1(h), self.norm1)))
        h = F.pad(h, (self.left_pad, 0))
        h = self.drop(F.gelu(self._step_norm(self.conv2(h), self.norm2)))
        return x + h


class TCNEncoder(nn.Module):
    """Temporal Convolutional Network with exponentially dilated causal blocks."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _CausalConvBlock(hidden_dim, kernel_size, dilation=2**i, dropout=dropout)
                for i in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, C) -> (B, C, L)
        h = x.transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        seq_out = h.transpose(1, 2)
        return seq_out[:, -1, :], seq_out


class TransformerSequenceEncoder(nn.Module):
    """Causal Transformer encoder with learnable positional embeddings."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        max_len: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.size(1)
        if seq_len > self.pos_emb.size(1):
            raise ValueError(f"Sequence length {seq_len} exceeds max_len {self.pos_emb.size(1)}")
        h = x + self.pos_emb[:, :seq_len, :]
        # Causal mask blocks attending to future positions (upper triangle = -inf)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device),
            diagonal=1,
        )
        seq_out = self.encoder(h, mask=causal_mask)
        return seq_out[:, -1, :], seq_out


def build_sequence_encoder(
    arch_name: str,
    hidden_dim: int = 64,
    dropout: float = 0.15,
    max_len: int = 128,
) -> nn.Module:
    """Factory returning one of the 4 benchmark sequence encoders."""
    key = arch_name.lower().strip()
    if key == "lstm":
        return LSTMEncoder(hidden_dim=hidden_dim, dropout=dropout)
    if key == "gru":
        return GRUEncoder(hidden_dim=hidden_dim, dropout=dropout)
    if key == "tcn":
        return TCNEncoder(hidden_dim=hidden_dim, dropout=dropout)
    if key == "transformer":
        return TransformerSequenceEncoder(hidden_dim=hidden_dim, dropout=dropout, max_len=max_len)
    raise ValueError(f"Unsupported backbone '{arch_name}'. Expected lstm, gru, tcn, or transformer.")


class SingleClockPredictor(nn.Module):
    """Baseline single-branch neural model (LSTM / GRU / TCN / Transformer) for fair comparison."""

    def __init__(
        self,
        arch_name: str,
        num_classes: int,
        cont_dim: int = 15,
        hidden_dim: int = 64,
        dropout: float = 0.15,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.arch_name = arch_name.lower().strip()
        self.input_encoder = SlotInputEncoder(num_classes, cont_dim=cont_dim, hidden_dim=hidden_dim)
        self.backbone = build_sequence_encoder(
            self.arch_name,
            hidden_dim=hidden_dim,
            dropout=dropout,
            max_len=max_len,
        )
        self.head = MultiTaskHead(hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)

    def forward(
        self,
        hourly_act_ids: torch.Tensor,
        hourly_feats: torch.Tensor,
        daily_act_ids: torch.Tensor | None = None,
        daily_feats: torch.Tensor | None = None,
        weekly_act_ids: torch.Tensor | None = None,
        weekly_feats: torch.Tensor | None = None,
    ) -> MultiTaskOutput:
        # Single-branch models operate strictly on the primary recent sequence
        embedded = self.input_encoder(hourly_act_ids, hourly_feats)
        repr_vec, _ = self.backbone(embedded)
        return self.head(repr_vec)
