"""Proposed Three-Clock Temporal Attention Architecture.

Three independent temporal encoders (Hourly, Daily, Weekly) fused via
cross-scale attention, supporting configurable branch subsets for the
7-configuration ablation study.
"""

from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn

from chronoself.models.backbones import (
    GRUEncoder,
    SlotInputEncoder,
    TCNEncoder,
    TransformerSequenceEncoder,
)
from chronoself.models.heads import MultiTaskHead, MultiTaskOutput


class CrossScaleClockAttention(nn.Module):
    """Residual additive attention pooling over active temporal clock branches."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)
        self.fuse_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        branch_tensors: list[torch.Tensor],
        active_indices: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            branch_tensors: list of (B, hidden_dim) for [hourly, daily, weekly]
            active_indices: indices into [0, 1, 2] enabled in this run

        Returns:
            fused: (B, hidden_dim)
            full_weights: (B, 3) attention weights (0.0 for disabled branches)
        """
        device = branch_tensors[0].device
        batch_size = branch_tensors[0].size(0)
        stacked = torch.stack([branch_tensors[i] for i in active_indices], dim=1)  # (B, K, D)
        raw_scores = self.score(torch.tanh(self.proj(stacked))).squeeze(-1)         # (B, K)
        weights_active = torch.softmax(raw_scores, dim=-1)                          # (B, K)
        context = torch.sum(stacked * weights_active.unsqueeze(-1), dim=1)          # (B, D)

        # Residual anchor on highest-frequency active clock preserves fine-grained signals
        if len(active_indices) > 1:
            fused = self.fuse_norm(stacked[:, 0, :] + context)
        else:
            fused = context

        full_weights = torch.zeros((batch_size, 3), device=device, dtype=weights_active.dtype)
        for pos, orig_idx in enumerate(active_indices):
            full_weights[:, orig_idx] = weights_active[:, pos]
        return fused, full_weights


class ThreeClockModel(nn.Module):
    """
    Three-Clock Multi-Timescale Network:
      - Hourly Clock: Causal TCN/GRU over short-term 15m slots
      - Daily Clock: GRU over same time-of-day across past D days
      - Weekly Clock: Causal Transformer/attention over same weekday across past W weeks
    """

    def __init__(
        self,
        num_classes: int,
        cont_dim: int = 15,
        hidden_dim: int = 64,
        dropout: float = 0.15,
        active_clocks: tuple[str, ...] = ("hourly", "daily", "weekly"),
        max_hourly_len: int = 128,
        max_daily_len: int = 32,
        max_weekly_len: int = 32,
    ) -> None:
        super().__init__()
        valid = {"hourly", "daily", "weekly"}
        if not active_clocks or any(c not in valid for c in active_clocks):
            raise ValueError(f"active_clocks must be non-empty subset of {valid}, got {active_clocks}")

        self.active_clocks = tuple(active_clocks)
        self._active_indices = tuple(
            idx for idx, name in enumerate(("hourly", "daily", "weekly")) if name in self.active_clocks
        )
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        self.slot_encoder = SlotInputEncoder(
            num_classes=num_classes,
            cont_dim=cont_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        # Branch 1: Hourly micro-transitions (2-layer GRU over fine-grained recent slots)
        self.hourly_branch = GRUEncoder(hidden_dim=hidden_dim, num_layers=2, dropout=dropout)
        # Branch 2: Daily circadian pattern (GRU over prior days' matching slot)
        self.daily_branch = GRUEncoder(hidden_dim=hidden_dim, num_layers=1, dropout=0.0)
        # Branch 3: Weekly weekday/weekend recurrence (Causal Transformer over prior weeks)
        self.weekly_branch = TransformerSequenceEncoder(
            hidden_dim=hidden_dim,
            num_heads=4,
            num_layers=1,
            max_len=max(max_hourly_len, max_daily_len, max_weekly_len),
            dropout=dropout,
        )

        self.fusion = CrossScaleClockAttention(hidden_dim=hidden_dim)
        self.head = MultiTaskHead(hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)

    def forward(
        self,
        hourly_act_ids: torch.Tensor,
        hourly_feats: torch.Tensor,
        daily_act_ids: torch.Tensor,
        daily_feats: torch.Tensor,
        weekly_act_ids: torch.Tensor,
        weekly_feats: torch.Tensor,
    ) -> MultiTaskOutput:
        h_in = self.slot_encoder(hourly_act_ids, hourly_feats)
        d_in = self.slot_encoder(daily_act_ids, daily_feats)
        w_in = self.slot_encoder(weekly_act_ids, weekly_feats)

        h_repr, _ = self.hourly_branch(h_in)
        d_repr, _ = self.daily_branch(d_in)
        w_repr, _ = self.weekly_branch(w_in)

        fused, clock_weights = self.fusion([h_repr, d_repr, w_repr], self._active_indices)
        return self.head(fused, clock_weights=clock_weights)

    def expand_activity_vocabulary(self, new_num_classes: int) -> None:
        """
        Feature 12 helper: preserve learned weights while adding output/embedding
        slots for newly discovered user-confirmed activities.
        """
        if new_num_classes <= self.num_classes:
            return
        old_emb = self.slot_encoder.act_embedding
        new_emb = nn.Embedding(new_num_classes, old_emb.embedding_dim, device=old_emb.weight.device)
        with torch.no_grad():
            new_emb.weight[: self.num_classes].copy_(old_emb.weight)
        self.slot_encoder.act_embedding = new_emb

        old_cls = self.head.activity_head
        new_cls = nn.Linear(old_cls.in_features, new_num_classes, device=old_cls.weight.device)
        with torch.no_grad():
            new_cls.weight[: self.num_classes].copy_(old_cls.weight)
            new_cls.bias[: self.num_classes].copy_(old_cls.bias)
        self.head.activity_head = new_cls
        self.num_classes = new_num_classes
