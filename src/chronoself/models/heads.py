"""Shared multi-task prediction heads and joint loss for all ChronoSelf neural models."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class MultiTaskOutput:
    """Standardized forward pass output across backbones and Three-Clock models."""

    activity_logits: torch.Tensor       # (B, num_classes)
    start_offset_minutes: torch.Tensor  # (B,) >= 0
    duration_minutes: torch.Tensor      # (B,) >= 0
    representation: torch.Tensor        # (B, hidden_dim)
    clock_weights: torch.Tensor | None = None  # (B, 3) for Three-Clock interpretability


class MultiTaskHead(nn.Module):
    """Jointly predicts next activity logits, start offset, and activity duration."""

    def __init__(self, hidden_dim: int, num_classes: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.activity_head = nn.Linear(hidden_dim, num_classes)
        self.start_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )
        self.duration_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

    def forward(
        self,
        representation: torch.Tensor,
        clock_weights: torch.Tensor | None = None,
    ) -> MultiTaskOutput:
        h = self.drop(self.norm(representation))
        logits = self.activity_head(h)
        # Predict in hours internally so Softplus(0)~0.69 initializes near ~41 min
        start_offset = self.start_head(h).squeeze(-1) * 60.0
        duration = self.duration_head(h).squeeze(-1) * 60.0
        return MultiTaskOutput(
            activity_logits=logits,
            start_offset_minutes=start_offset,
            duration_minutes=duration,
            representation=representation,
            clock_weights=clock_weights,
        )


class MultiTaskLoss(nn.Module):
    """Balanced cross-entropy + hour-normalized Huber timing loss."""

    def __init__(
        self,
        start_weight: float = 0.5,
        duration_weight: float = 0.5,
        huber_delta_hours: float = 0.5,
    ) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.huber = nn.HuberLoss(delta=huber_delta_hours)
        self.start_weight = start_weight
        self.duration_weight = duration_weight

    def forward(
        self,
        output: MultiTaskOutput,
        target_activity: torch.Tensor,
        target_start_offset: torch.Tensor,
        target_duration: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ce_loss = self.ce(output.activity_logits, target_activity)
        start_loss = self.huber(output.start_offset_minutes / 60.0, target_start_offset / 60.0)
        dur_loss = self.huber(output.duration_minutes / 60.0, target_duration / 60.0)
        total = ce_loss + self.start_weight * start_loss + self.duration_weight * dur_loss
        parts = {
            "total": float(total.detach().item()),
            "ce": float(ce_loss.detach().item()),
            "start_huber": float(start_loss.detach().item()),
            "dur_huber": float(dur_loss.detach().item()),
        }
        return total, parts
