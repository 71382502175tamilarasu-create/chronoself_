"""Unit tests for Module 4: deterministic baselines and 4 PyTorch sequence backbones."""

from datetime import datetime, timedelta, timezone
import numpy as np
import pytest
import torch

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import ActivityVocabulary, NumericalFeatureScaler, events_to_dataframe
from chronoself.data.schema import CanonicalEvent, DatasetSource
from chronoself.data.windowing import CONTINUOUS_FEATURE_DIM, build_three_clock_samples
from chronoself.models.backbones import SingleClockPredictor, build_sequence_encoder
from chronoself.models.baselines import SameTimeYesterdayBaseline, TimeSlotFrequencyBaseline
from chronoself.models.heads import MultiTaskLoss


def _build_synthetic_samples():
    cfg = ChronoSelfConfig(
        slot_minutes=30,
        hourly_window_steps=8,
        daily_history_days=3,
        weekly_history_weeks=2,
    )
    base = datetime(2025, 2, 3, 7, 0, tzinfo=timezone.utc)
    events: list[CanonicalEvent] = []
    idx = 0
    for day in range(10):
        d0 = base + timedelta(days=day)
        for offset_h, dur, label in ((0, 60, "Exercise"), (2, 120, "Study"), (6, 45, "Lunch"), (10, 90, "Relax")):
            events.append(
                CanonicalEvent(
                    event_id=f"ev_{idx:04d}",
                    user_id="u01",
                    dataset=DatasetSource.CASAS,
                    start_time=d0 + timedelta(hours=offset_h),
                    end_time=d0 + timedelta(hours=offset_h, minutes=dur),
                    activity_label=label,
                    coarse_location="Home",
                    movement_intensity=1.0,
                )
            )
            idx += 1

    vocab = ActivityVocabulary().fit(events)
    df = events_to_dataframe(events, vocab)
    scaler = NumericalFeatureScaler().fit(df)
    samples = build_three_clock_samples(events, events, vocab, scaler, cfg)
    return samples, vocab


def test_deterministic_baselines_fit_and_predict():
    samples, vocab = _build_synthetic_samples()
    for cls in (SameTimeYesterdayBaseline, TimeSlotFrequencyBaseline):
        model = cls(num_classes=vocab.size).fit(samples)
        preds = model.predict(samples)
        assert preds.activity_probs.shape == (len(samples), vocab.size)
        assert np.allclose(preds.activity_probs.sum(axis=1), 1.0, atol=1e-4)
        assert np.all(preds.pred_start_offset_min >= 0.0)
        assert np.all(preds.pred_duration_min >= 0.0)


@pytest.mark.parametrize("arch", ["lstm", "gru", "tcn", "transformer"])
def test_backbone_forward_shapes_causality_and_overfit(arch: str):
    torch.manual_seed(42)
    samples, vocab = _build_synthetic_samples()

    x_ids = torch.tensor(samples.hourly_act_ids[:16], dtype=torch.long)
    x_feats = torch.tensor(samples.hourly_feats[:16], dtype=torch.float32)
    y_act = torch.tensor(samples.target_activity_id[:16], dtype=torch.long)
    y_start = torch.tensor(samples.target_start_offset_min[:16], dtype=torch.float32)
    y_dur = torch.tensor(samples.target_duration_min[:16], dtype=torch.float32)

    model = SingleClockPredictor(
        arch_name=arch,
        num_classes=vocab.size,
        cont_dim=CONTINUOUS_FEATURE_DIM,
        hidden_dim=32,
        dropout=0.0,
    )
    model.eval()

    out = model(x_ids, x_feats)
    assert out.activity_logits.shape == (16, vocab.size)
    assert out.start_offset_minutes.shape == (16,)
    assert out.duration_minutes.shape == (16,)
    assert torch.all(out.start_offset_minutes >= 0.0)
    assert torch.all(out.duration_minutes >= 0.0)

    # Causality check: perturbing the LAST step must not alter step 0 representation
    encoder = build_sequence_encoder(arch, hidden_dim=16, dropout=0.0)
    encoder.eval()
    seq = torch.randn(2, 6, 16)
    seq_perturbed = seq.clone()
    seq_perturbed[:, -1, :] += 50.0
    _, steps_orig = encoder(seq)
    _, steps_pert = encoder(seq_perturbed)
    assert torch.allclose(steps_orig[:, :-1, :], steps_pert[:, :-1, :], atol=1e-5)

    # Tiny-batch training sanity check: multi-task loss must decrease
    model.train()
    loss_fn = MultiTaskLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    initial_loss, _ = loss_fn(model(x_ids, x_feats), y_act, y_start, y_dur)
    for _ in range(15):
        opt.zero_grad()
        loss, _ = loss_fn(model(x_ids, x_feats), y_act, y_start, y_dur)
        loss.backward()
        opt.step()
    final_loss, _ = loss_fn(model(x_ids, x_feats), y_act, y_start, y_dur)
    assert float(final_loss.item()) < float(initial_loss.item())
