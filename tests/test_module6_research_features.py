"""Comprehensive unit tests for all 12 ChronoSelf research features."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pytest

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import ActivityVocabulary, NumericalFeatureScaler, events_to_dataframe
from chronoself.data.schema import (
    CanonicalEvent,
    DatasetSource,
    PredictabilityBand,
    PredictionRecord,
    SensorModalityQuality,
)
from chronoself.data.windowing import CONTINUOUS_FEATURE_DIM, build_three_clock_samples
from chronoself.db.repository import ChronoSelfRepository
from chronoself.features.drift_radar import analyze_routine_drift
from chronoself.features.expiry_reforecast import evaluate_and_reforecast
from chronoself.features.few_shot import evaluate_few_shot_personalization
from chronoself.features.forget_period import forget_period_and_retrain
from chronoself.features.habit_wheel import build_habit_fingerprint_wheel
from chronoself.features.influence_meter import run_simulated_influence_demonstration
from chronoself.features.predictability import (
    assess_predictability,
    compute_selective_risk_coverage,
    fit_temperature_scaler,
    summarize_hourly_predictability,
)
from chronoself.features.routine_recovery import estimate_routine_recovery
from chronoself.features.unknown_discovery import (
    cluster_unknown_patterns,
    confirm_discovered_activity,
    detect_unknown_events,
)
from chronoself.features.what_if import simulate_what_if
from chronoself.features.why_timeline import explain_prediction
from chronoself.models.three_clock import ThreeClockModel
from chronoself.training.trainer import train_model


def _build_routine_events(days: int = 16, user_id: str = "u01") -> list[CanonicalEvent]:
    base = datetime(2025, 3, 1, 6, 30, tzinfo=timezone.utc)
    events: list[CanonicalEvent] = []
    idx = 0
    for d in range(days):
        d0 = base + timedelta(days=d)
        schedule = (
            (0, 30, "Wake_Up"),
            (30, 60, "Exercise"),
            (150, 120, "Study"),
            (390, 45, "Lunch"),
            (960, 180, "Sleeping"),
        )
        for off_m, dur_m, lbl in schedule:
            events.append(
                CanonicalEvent(
                    event_id=f"{user_id}_ev_{idx:05d}",
                    user_id=user_id,
                    dataset=DatasetSource.CASAS,
                    start_time=d0 + timedelta(minutes=off_m),
                    end_time=d0 + timedelta(minutes=off_m + dur_m),
                    activity_label=lbl,
                    coarse_location="Home",
                    movement_intensity=1.0,
                )
            )
            idx += 1
    return events


def test_feature1_predictability_calibration_and_abstention():
    # Sharp logits should calibrate cleanly and abstain when uncertain or trust is low
    val_logits = np.array([[4.0, 0.2, 0.1], [0.1, 3.8, 0.2], [0.2, 0.1, 3.9]])
    val_targets = np.array([0, 1, 2])
    temp = fit_temperature_scaler(val_logits, val_targets)
    assert 0.1 <= temp <= 10.0

    confident = assess_predictability(np.array([0.88, 0.08, 0.04]), "Study", sensor_trust_score=1.0)
    assert confident.abstain is False
    assert confident.display_label == "Study"
    assert confident.band == PredictabilityBand.HIGH

    uncertain = assess_predictability(np.array([0.36, 0.34, 0.30]), "Study", sensor_trust_score=1.0)
    assert uncertain.abstain is True
    assert uncertain.display_label == "I am not sure"

    degraded = assess_predictability(np.array([0.85, 0.10, 0.05]), "Study", sensor_trust_score=0.15)
    assert degraded.abstain is True
    assert degraded.display_label == "I am not sure"

    curve = compute_selective_risk_coverage(np.array([[0.9, 0.1], [0.55, 0.45]]), np.array([0, 1]))
    assert len(curve) == 6

    hourly = summarize_hourly_predictability(
        np.array([[0.9, 0.1], [0.4, 0.6]]), [9, 14], np.array([1.0, 1.0])
    )
    assert len(hourly) == 24


def test_feature2_drift_radar_separates_exception_from_sustained_and_degraded():
    events = _build_routine_events(days=18)
    # Days 0..9 normal; Day 10 single-day exception; Days 11..12 normal; Days 13..16 sustained shift; Day 17 degraded sensor
    base = datetime(2025, 3, 1, 6, 30, tzinfo=timezone.utc)

    def _override_day(day_idx: int, label: str, trust: float = 1.0):
        target_date = (base + timedelta(days=day_idx)).date()
        for i, ev in enumerate(events):
            if ev.start_time.date() == target_date:
                events[i] = ev.model_copy(
                    update={
                        "activity_label": label,
                        "sensor_trust": SensorModalityQuality(overall_trust_score=trust),
                    }
                )

    _override_day(10, "Travel")
    for d in (13, 14, 15, 16):
        _override_day(d, "Travel")
    _override_day(17, "Travel", trust=0.20)

    report = analyze_routine_drift(
        events, baseline_days=7, jsd_threshold=0.15, persistence_days=3, min_trust_threshold=0.45
    )
    by_day = {pt.day: pt for pt in report.timeline}
    assert by_day[(base + timedelta(days=10)).date().isoformat()].status == "one_day_exception"
    assert by_day[(base + timedelta(days=14)).date().isoformat()].status == "sustained_drift"
    assert by_day[(base + timedelta(days=17)).date().isoformat()].status == "sensor_degraded"


def test_feature3_what_if_and_feature6_why_timeline_and_feature8_expiry(tmp_path: Path):
    cfg = ChronoSelfConfig(
        sqlite_path=tmp_path / "cs.db",
        artifacts_dir=tmp_path / "artifacts",
        slot_minutes=60,
        hourly_window_steps=6,
        daily_history_days=3,
        weekly_history_weeks=2,
    )
    events = _build_routine_events(days=14)
    vocab = ActivityVocabulary().fit(events)
    scaler = NumericalFeatureScaler().fit(events_to_dataframe(events, vocab))
    samples = build_three_clock_samples(events, events, vocab, scaler, cfg)

    model = ThreeClockModel(num_classes=vocab.size, cont_dim=CONTINUOUS_FEATURE_DIM, hidden_dim=24)
    train_model(model, samples, epochs=3)

    # Feature 3: What-If Time Machine
    sim = simulate_what_if(model, events, vocab, scaler, cfg, shift_minutes=120.0)
    assert sim.is_simulation is True
    assert "NOT a proven causal effect" in sim.disclaimer

    # Feature 6: Why Timeline
    why = explain_prediction(model, samples, len(samples) - 1, vocab, cfg, top_k=4)
    assert abs(sum(why.clock_importance.values()) - 1.0) < 1e-3
    assert len(why.top_contributors) > 0
    assert "not definitive causal" in why.explanation_note

    # Feature 8: Expiry & Reforecast
    repo = ChronoSelfRepository(cfg.sqlite_path)
    repo.upsert_events(events)
    now = events[-1].end_time
    active_pred = PredictionRecord(
        prediction_id="pred_active_1",
        issued_at=now,
        valid_until=now + timedelta(minutes=60),
        model_name="three_clock",
        model_version="v1",
        predicted_activity="Study",
        raw_confidence=0.80,
        trust_adjusted_confidence=0.80,
        predictability_score=80.0,
        predictability_band=PredictabilityBand.HIGH,
        predicted_start_offset_minutes=15.0,
        predicted_duration_minutes=60.0,
    )
    repo.save_prediction("u01", active_pred)
    observed = CanonicalEvent(
        event_id="obs_diverge",
        user_id="u01",
        dataset=DatasetSource.USER_LOG,
        start_time=now + timedelta(minutes=10),
        end_time=now + timedelta(minutes=40),
        activity_label="Exercise",  # Diverges from predicted "Study"
        coarse_location="Home",
        movement_intensity=2.0,
    )
    reforecast = evaluate_and_reforecast(
        repo, model, "u01", active_pred, observed, vocab, scaler, cfg, horizon_steps=2
    )
    assert reforecast.expired is True
    assert reforecast.revision_id is not None
    assert reforecast.update_latency_ms >= 0.0
    assert len(reforecast.updated_schedule) == 2


def test_feature5_forget_and_retrain(tmp_path: Path):
    cfg = ChronoSelfConfig(
        sqlite_path=tmp_path / "forget.db",
        artifacts_dir=tmp_path / "artifacts",
        slot_minutes=60,
        hourly_window_steps=6,
        daily_history_days=3,
        weekly_history_weeks=2,
    )
    repo = ChronoSelfRepository(cfg.sqlite_path)
    events = _build_routine_events(days=10)
    repo.upsert_events(events)

    purge_start = datetime(2025, 3, 5, 0, 0, tzinfo=timezone.utc)
    purge_end = datetime(2025, 3, 6, 23, 59, tzinfo=timezone.utc)
    res = forget_period_and_retrain(repo, "u01", purge_start, purge_end, cfg, epochs=2, hidden_dim=24)

    # 10 events on Mar 5-6 + 1 overnight Sleeping episode from Mar 4 (22:30->01:30) overlapping Mar 5
    assert res.purge.deleted_event_count == 11
    assert res.remaining_events_count == 39
    assert res.artifact_path is not None and Path(res.artifact_path).exists()


def test_feature7_wheel_feature9_recovery_feature11_fewshot_feature12_unknown_feature4_influence(tmp_path: Path):
    cfg = ChronoSelfConfig(
        sqlite_path=tmp_path / "adv.db",
        slot_minutes=60,
        hourly_window_steps=6,
        daily_history_days=3,
        weekly_history_weeks=2,
    )
    repo = ChronoSelfRepository(cfg.sqlite_path)
    src_events = _build_routine_events(days=12, user_id="src_u")
    tgt_events = _build_routine_events(days=18, user_id="tgt_u")

    # Feature 7: Habit Fingerprint Wheel
    wheel = build_habit_fingerprint_wheel(tgt_events)
    assert len(wheel) == 24
    assert any(w.dominant_activity == "Wake_Up" for w in wheel)

    # Feature 9: Routine Recovery Intelligence (woke up at 8:30 AM instead of 6:30 AM)
    rec = estimate_routine_recovery(tgt_events, disrupted_activity="Wake_Up", actual_start_hour=8.5)
    assert rec.disruption_delay_minutes == pytest.approx(120.0)
    assert 0.0 <= rec.routine_recovery_index <= 100.0
    assert len(rec.affected_activities) >= 1

    # Feature 11: Few-Shot Personalization (1, 3, 7, 14 days)
    curve = evaluate_few_shot_personalization(
        src_events, tgt_events, cfg, day_horizons=(1, 3, 7, 14), pretrain_epochs=2, adapt_epochs=2, hidden_dim=20
    )
    assert [pt.adaptation_days for pt in curve] == [1, 3, 7, 14]

    # Feature 12: Unknown Activity Discovery + incremental vocab/head expansion
    unk_events = [
        CanonicalEvent(
            event_id=f"unk_{i}",
            user_id="tgt_u",
            dataset=DatasetSource.USER_LOG,
            start_time=datetime(2025, 3, 20, 16, 0, tzinfo=timezone.utc) + timedelta(days=i),
            end_time=datetime(2025, 3, 20, 16, 45, tzinfo=timezone.utc) + timedelta(days=i),
            activity_label="UNKNOWN",
            is_unknown_activity=True,
        )
        for i in range(4)
    ]
    flagged, scores = detect_unknown_events(unk_events)
    assert len(flagged) == 4
    clusters = cluster_unknown_patterns(repo, "tgt_u", flagged, scores, max_clusters=2)
    assert len(clusters) >= 1

    vocab = ActivityVocabulary().fit(tgt_events)
    model = ThreeClockModel(num_classes=vocab.size, cont_dim=CONTINUOUS_FEATURE_DIM, hidden_dim=20)
    old_size = vocab.size
    new_id = confirm_discovered_activity(repo, clusters[0].cluster_id, "Gardening", vocab, model=model)
    assert new_id == old_size
    assert model.num_classes == old_size + 1

    # Feature 4: Prediction Influence Meter (simulated demo mode)
    inf_report = run_simulated_influence_demonstration(repo, "tgt_u", ["Study", "Exercise"], n_trials=12)
    assert inf_report.displayed_count == 6
    assert inf_report.undisplayed_count == 6
    assert inf_report.is_simulated_demo is True
