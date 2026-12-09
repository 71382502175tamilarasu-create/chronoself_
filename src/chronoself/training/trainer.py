"""PyTorch Dataset wrapper and reproducible training loop with early stopping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from chronoself.data.windowing import ThreeClockSampleSet
from chronoself.models.heads import MultiTaskLoss, MultiTaskOutput


class ThreeClockTorchDataset(Dataset):
    """Wraps ThreeClockSampleSet numpy arrays into PyTorch tensors."""

    def __init__(self, samples: ThreeClockSampleSet) -> None:
        self.h_ids = torch.tensor(samples.hourly_act_ids, dtype=torch.long)
        self.h_feats = torch.tensor(samples.hourly_feats, dtype=torch.float32)
        self.d_ids = torch.tensor(samples.daily_act_ids, dtype=torch.long)
        self.d_feats = torch.tensor(samples.daily_feats, dtype=torch.float32)
        self.w_ids = torch.tensor(samples.weekly_act_ids, dtype=torch.long)
        self.w_feats = torch.tensor(samples.weekly_feats, dtype=torch.float32)
        self.y_act = torch.tensor(samples.target_activity_id, dtype=torch.long)
        self.y_start = torch.tensor(samples.target_start_offset_min, dtype=torch.float32)
        self.y_dur = torch.tensor(samples.target_duration_min, dtype=torch.float32)
        self.trust = torch.tensor(samples.anchor_trust_scores, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.y_act.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "hourly_act_ids": self.h_ids[idx],
            "hourly_feats": self.h_feats[idx],
            "daily_act_ids": self.d_ids[idx],
            "daily_feats": self.d_feats[idx],
            "weekly_act_ids": self.w_ids[idx],
            "weekly_feats": self.w_feats[idx],
            "y_act": self.y_act[idx],
            "y_start": self.y_start[idx],
            "y_dur": self.y_dur[idx],
            "trust": self.trust[idx],
        }


@dataclass
class TrainHistory:
    """Recorded epoch losses and best validation checkpoint stats."""

    train_losses: list[float]
    val_losses: list[float]
    best_epoch: int
    best_val_loss: float


def _run_batch(model: nn.Module, batch: dict[str, torch.Tensor], device: torch.device) -> MultiTaskOutput:
    return model(
        batch["hourly_act_ids"].to(device),
        batch["hourly_feats"].to(device),
        batch["daily_act_ids"].to(device),
        batch["daily_feats"].to(device),
        batch["weekly_act_ids"].to(device),
        batch["weekly_feats"].to(device),
    )


def train_model(
    model: nn.Module,
    train_samples: ThreeClockSampleSet,
    val_samples: ThreeClockSampleSet | None = None,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    seed: int = 42,
    device: str = "cpu",
) -> TrainHistory:
    """Train any SingleClockPredictor or ThreeClockModel cleanly without future shuffling."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    model.to(dev)

    train_ds = ThreeClockTorchDataset(train_samples)
    if len(train_ds) == 0:
        raise ValueError("Cannot train model on empty training sample set")

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = (
        DataLoader(ThreeClockTorchDataset(val_samples), batch_size=min(batch_size, len(val_samples)), shuffle=False)
        if val_samples is not None and len(val_samples) > 0
        else None
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = MultiTaskLoss()

    best_state: dict[str, Any] | None = None
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad()
            out = _run_batch(model, batch, dev)
            loss, _ = criterion(
                out,
                batch["y_act"].to(dev),
                batch["y_start"].to(dev),
                batch["y_dur"].to(dev),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        avg_train = total_loss / max(1, n_batches)
        train_losses.append(avg_train)

        if val_loader is not None:
            model.eval()
            v_loss = 0.0
            v_batches = 0
            with torch.no_grad():
                for batch in val_loader:
                    out = _run_batch(model, batch, dev)
                    loss, _ = criterion(
                        out,
                        batch["y_act"].to(dev),
                        batch["y_start"].to(dev),
                        batch["y_dur"].to(dev),
                    )
                    v_loss += float(loss.item())
                    v_batches += 1
            avg_val = v_loss / max(1, v_batches)
        else:
            avg_val = avg_train

        val_losses.append(avg_val)
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return TrainHistory(
        train_losses=train_losses,
        val_losses=val_losses,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
    )


@torch.no_grad()
def predict_samples(
    model: nn.Module,
    samples: ThreeClockSampleSet,
    temperature: float = 1.0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run batched inference returning probabilities, timings, and clock weights."""
    dev = torch.device(device)
    model.to(dev)
    model.eval()

    ds = ThreeClockTorchDataset(samples)
    if len(ds) == 0:
        return {
            "probs": [],
            "logits": [],
            "pred_ids": [],
            "start_offset_min": [],
            "duration_min": [],
            "clock_weights": None,
        }

    loader = DataLoader(ds, batch_size=64, shuffle=False)
    all_logits, all_start, all_dur, all_cw = [], [], [], []
    for batch in loader:
        out = _run_batch(model, batch, dev)
        all_logits.append(out.activity_logits.cpu())
        all_start.append(out.start_offset_minutes.cpu())
        all_dur.append(out.duration_minutes.cpu())
        if out.clock_weights is not None:
            all_cw.append(out.clock_weights.cpu())

    logits = torch.cat(all_logits, dim=0)
    scaled_logits = logits / max(1e-3, float(temperature))
    probs = torch.softmax(scaled_logits, dim=-1)
    pred_ids = torch.argmax(probs, dim=-1)

    return {
        "logits": logits.numpy(),
        "probs": probs.numpy(),
        "pred_ids": pred_ids.numpy(),
        "start_offset_min": torch.cat(all_start, dim=0).numpy(),
        "duration_min": torch.cat(all_dur, dim=0).numpy(),
        "clock_weights": torch.cat(all_cw, dim=0).numpy() if all_cw else None,
    }


def save_checkpoint(model: nn.Module, path: Path, metadata: dict[str, Any] | None = None) -> Path:
    """Persist PyTorch model weights and metadata to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata or {}}, path)
    return path
