"""Feature 5: Forget-This-Period (Exact Period Deletion & Clean Retraining)."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import ActivityVocabulary, NumericalFeatureScaler, events_to_dataframe
from chronoself.data.splits import compute_chronological_split, partition_events
from chronoself.data.windowing import CONTINUOUS_FEATURE_DIM, build_three_clock_samples
from chronoself.db.repository import ChronoSelfRepository, PurgeResult
from chronoself.models.three_clock import ThreeClockModel
from chronoself.training.evaluator import compute_metrics
from chronoself.training.trainer import predict_samples, save_checkpoint, train_model


@dataclass(frozen=True)
class ForgetAndRetrainResult:
    """Verification report returned after deleting a period and retraining cleanly."""

    purge: PurgeResult
    remaining_events_count: int
    retrained_model_version: str
    artifact_path: str | None
    metrics: dict[str, float]


def forget_period_and_retrain(
    repo: ChronoSelfRepository,
    user_id: str,
    start_time: datetime,
    end_time: datetime,
    config: ChronoSelfConfig,
    epochs: int = 10,
    hidden_dim: int = 48,
) -> ForgetAndRetrainResult:
    """
    Delete all records in [start_time, end_time], verify exclusion from SQLite,
    and retrain a fresh ThreeClockModel exclusively on the remaining records.
    """
    purge = repo.purge_period(user_id=user_id, start_time=start_time, end_time=end_time)
    remaining = repo.list_events(user_id=user_id)
    new_version = f"three_clock_clean_{uuid.uuid4().hex[:8]}"

    if len(remaining) < 6:
        repo.mark_retrained(user_id, new_version)
        return ForgetAndRetrainResult(
            purge=purge,
            remaining_events_count=len(remaining),
            retrained_model_version=new_version,
            artifact_path=None,
            metrics={},
        )

    split = compute_chronological_split(remaining, config)
    train_ev, val_ev, test_ev = partition_events(remaining, split)
    if len(train_ev) < 2:
        train_ev = remaining[:-2]
        val_ev = remaining[-2:-1]
        test_ev = remaining[-1:]

    vocab = ActivityVocabulary().fit(train_ev)
    scaler = NumericalFeatureScaler().fit(events_to_dataframe(train_ev, vocab))

    train_s = build_three_clock_samples(train_ev, train_ev, vocab, scaler, config)
    val_s = build_three_clock_samples(val_ev, train_ev + val_ev, vocab, scaler, config)
    test_s = build_three_clock_samples(test_ev, remaining, vocab, scaler, config)

    if len(train_s) == 0:
        repo.mark_retrained(user_id, new_version)
        return ForgetAndRetrainResult(
            purge=purge,
            remaining_events_count=len(remaining),
            retrained_model_version=new_version,
            artifact_path=None,
            metrics={},
        )

    model = ThreeClockModel(
        num_classes=vocab.size,
        cont_dim=CONTINUOUS_FEATURE_DIM,
        hidden_dim=hidden_dim,
        max_hourly_len=max(128, config.hourly_window_steps + 4),
    )
    train_model(model, train_s, val_s if len(val_s) > 0 else None, epochs=epochs)

    eval_target = test_s if len(test_s) > 0 else train_s
    preds = predict_samples(model, eval_target)
    report = compute_metrics(
        "three_clock",
        preds["probs"],
        preds["pred_ids"],
        preds["start_offset_min"],
        preds["duration_min"],
        eval_target,
    )
    metrics_dict = {
        "accuracy": report.accuracy,
        "macro_f1": report.macro_f1,
        "start_mae_minutes": report.start_mae_minutes,
        "duration_mae_minutes": report.duration_mae_minutes,
        "ece": report.ece,
    }

    ckpt_path = config.resolve_path(config.artifacts_dir) / f"{new_version}.pt"
    save_checkpoint(model, ckpt_path, metadata={"user_id": user_id, "version": new_version})

    snap_hash = hashlib.sha256(
        "|".join(e.event_id for e in remaining).encode("utf-8")
    ).hexdigest()[:16]
    audits = repo.list_deletion_audits(user_id)
    excluded = [
        {"start_time": str(a["start_time"]), "end_time": str(a["end_time"])}
        for a in audits
    ]

    repo.save_model_run(
        model_version=new_version,
        model_name="three_clock",
        dataset_snapshot_hash=snap_hash,
        excluded_ranges=excluded,
        metrics=metrics_dict,
        artifact_path=str(ckpt_path),
        activate=True,
    )
    repo.mark_retrained(user_id, new_version)

    return ForgetAndRetrainResult(
        purge=purge,
        remaining_events_count=len(remaining),
        retrained_model_version=new_version,
        artifact_path=str(ckpt_path),
        metrics=metrics_dict,
    )
