"""Tests for Module 5: Three-Clock model, training loop, evaluation metrics, and 7-way ablation."""

from datetime import datetime, timedelta, timezone
import numpy as np
import pytest
import torch

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import ActivityVocabulary, NumericalFeatureScaler, events_to_dataframe
from chronoself.data.schema import CanonicalEvent, DatasetSource
from chronoself.data.splits import compute_chronological_split, partition_events
from chronoself.data.windowing import CONTINUOUS_FEATURE_DIM, build_three_clock_samples
from chronoself.models.three_clock import ThreeClockModel
from chronoself.training.evaluator import (
    ABLATION_CONFIGS,
    expected_calibration_error,
    run_model_comparison_suite,
    run_three_clock_ablation,
)
from chronoself.training.trainer import predict_samples, train_model


def _make_weekly_routine_dataset(days: int = 24):
    cfg = ChronoSelfConfig(
        slot_minutes=60,
        hourly_window_steps=6,
        daily_history_days=3,
        weekly_history_weeks=2,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
    )
    base = datetime(2025, 1, 6, 7, 0, tzinfo=timezone.utc)
    events: list[CanonicalEvent] = []
    idx = 0
    for d in range(days):
        d0 = base + timedelta(days=d)
        is_weekend = d0.weekday() >= 5
        morning_act = "Relax" if is_weekend else "Study"
        for off_h, dur, label in ((0, 60, "Exercise"), (2, 120, morning_act), (6, 45, "Lunch"), (11, 120, "Sleeping")):
            events.append(
                CanonicalEvent(
                    event_id=f"w_{idx:05d}",
                    user_id="u01",
                    dataset=DatasetSource.CASAS,
                    start_time=d0 + timedelta(hours=off_h),
                    end_time=d0 + timedelta(hours=off_h, minutes=dur),
                    activity_label=label,
                    coarse_location="Home",
                    movement_intensity=1.0,
                )
            )
            idx += 1

    split = compute_chronological_split(events, cfg)
    train_ev, val_ev, test_ev = partition_events(events, split)
    vocab = ActivityVocabulary().fit(train_ev)
    scaler = NumericalFeatureScaler().fit(events_to_dataframe(train_ev, vocab))

    train_s = build_three_clock_samples(train_ev, train_ev, vocab, scaler, cfg)
    val_s = build_three_clock_samples(val_ev, train_ev + val_ev, vocab, scaler, cfg)
    test_s = build_three_clock_samples(test_ev, events, vocab, scaler, cfg)
    return train_s, val_s, test_s, vocab


def test_three_clock_attention_weights_and_vocab_expansion():
    torch.manual_seed(0)
    model = ThreeClockModel(num_classes=5, cont_dim=CONTINUOUS_FEATURE_DIM, hidden_dim=32)
    h_id = torch.randint(0, 5, (4, 6))
    h_f = torch.randn(4, 6, CONTINUOUS_FEATURE_DIM)
    d_id = torch.randint(0, 5, (4, 3))
    d_f = torch.randn(4, 3, CONTINUOUS_FEATURE_DIM)
    w_id = torch.randint(0, 5, (4, 2))
    w_f = torch.randn(4, 2, CONTINUOUS_FEATURE_DIM)

    out = model(h_id, h_f, d_id, d_f, w_id, w_f)
    assert out.activity_logits.shape == (4, 5)
    assert out.clock_weights is not None
    assert out.clock_weights.shape == (4, 3)
    assert torch.allclose(out.clock_weights.sum(dim=-1), torch.ones(4), atol=1e-5)

    # Feature 12 incremental vocab expansion preserves logits shape and updates num_classes
    model.expand_activity_vocabulary(7)
    out_expanded = model(h_id, h_f, d_id, d_f, w_id, w_f)
    assert out_expanded.activity_logits.shape == (4, 7)


def test_ece_metric_bounds():
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]])
    y = np.array([0, 1, 0])
    ece = expected_calibration_error(probs, y, n_bins=5)
    assert 0.0 <= ece <= 1.0


def test_full_comparison_and_ablation_suite():
    train_s, val_s, test_s, vocab = _make_weekly_routine_dataset(days=20)
    reports = run_model_comparison_suite(
        train_s, val_s, test_s, num_classes=vocab.size, hidden_dim=24, epochs=3
    )
    names = [r.model_name for r in reports]
    assert names == [
        "baseline_same_time_yesterday",
        "baseline_time_slot_mode",
        "lstm",
        "gru",
        "tcn",
        "transformer",
        "three_clock",
    ]
    for r in reports:
        assert 0.0 <= r.accuracy <= 1.0
        assert 0.0 <= r.macro_f1 <= 1.0
        assert r.start_mae_minutes >= 0.0
        assert r.duration_mae_minutes >= 0.0
        assert 0.0 <= r.ece <= 1.0

    ablation_reports = run_three_clock_ablation(
        train_s, val_s, test_s, num_classes=vocab.size, hidden_dim=24, epochs=2
    )
    assert len(ablation_reports) == len(ABLATION_CONFIGS) == 7
