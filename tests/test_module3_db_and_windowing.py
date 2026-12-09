"""Unit tests for Module 3: SQLite persistence, Forget-This-Period guard, and Three-Clock windowing."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import (
    ActivityVocabulary,
    NumericalFeatureScaler,
    events_to_dataframe,
)
from chronoself.data.schema import (
    CanonicalEvent,
    DatasetSource,
    PredictabilityBand,
    PredictionRecord,
)
from chronoself.data.windowing import CONTINUOUS_FEATURE_DIM, build_three_clock_samples
from chronoself.db.repository import ChronoSelfRepository


def _make_event(
    idx: int,
    start: datetime,
    dur_min: int,
    label: str,
    user_id: str = "u01",
) -> CanonicalEvent:
    return CanonicalEvent(
        event_id=f"ev_{idx:05d}",
        user_id=user_id,
        dataset=DatasetSource.CASAS,
        start_time=start,
        end_time=start + timedelta(minutes=dur_min),
        activity_label=label,
        coarse_location="Home",
        movement_intensity=1.0,
    )


def test_sqlite_upsert_purge_blocks_reintroduction_and_tracks_retrain(tmp_path: Path):
    repo = ChronoSelfRepository(tmp_path / "chronoself_test.db")
    base = datetime(2025, 4, 1, 8, 0, tzinfo=timezone.utc)
    events = [
        _make_event(1, base, 60, "Study"),
        _make_event(2, base + timedelta(days=1), 60, "Work"),
        _make_event(3, base + timedelta(days=2), 60, "Exercise"),
        _make_event(4, base + timedelta(days=3), 60, "Relax"),
    ]
    saved, skipped = repo.upsert_events(events)
    assert saved == 4 and skipped == 0

    # Save a prediction inside the period to be purged
    pred_in_range = PredictionRecord(
        prediction_id="pred_day2",
        issued_at=base + timedelta(days=1, minutes=30),
        valid_until=base + timedelta(days=1, minutes=90),
        model_name="three_clock",
        model_version="v1",
        predicted_activity="Work",
        raw_confidence=0.82,
        trust_adjusted_confidence=0.82,
        predictability_score=82.0,
        predictability_band=PredictabilityBand.HIGH,
        predicted_start_offset_minutes=15.0,
        predicted_duration_minutes=60.0,
    )
    repo.save_prediction("u01", pred_in_range)

    # Purge days 1..2 (inclusive)
    purge = repo.purge_period(
        user_id="u01",
        start_time=base + timedelta(days=1),
        end_time=base + timedelta(days=2, hours=2),
    )
    assert purge.deleted_event_count == 2
    assert purge.deleted_prediction_count == 1
    assert purge.retrain_required is True

    remaining = repo.list_events(user_id="u01")
    assert [e.activity_label for e in remaining] == ["Study", "Relax"]

    # Attempting to re-import the full raw events must NOT silently reintroduce purged dates
    saved2, skipped2 = repo.upsert_events(events)
    assert skipped2 == 2
    assert len(repo.list_events(user_id="u01")) == 2

    audits = repo.list_deletion_audits("u01")
    assert len(audits) == 1
    assert audits[0]["retrain_required"] == 1

    repo.mark_retrained("u01", "v2_clean")
    audits_after = repo.list_deletion_audits("u01")
    assert audits_after[0]["retrain_required"] == 0
    assert audits_after[0]["retrained_model_version"] == "v2_clean"


def test_influence_logs_and_summary(tmp_path: Path):
    repo = ChronoSelfRepository(tmp_path / "chronoself_inf.db")
    repo.log_influence("p1", "u01", True, "Study", "Study", reaction_delay_minutes=2.0)
    repo.log_influence("p2", "u01", True, "Exercise", "Exercise", reaction_delay_minutes=4.0)
    repo.log_influence("p3", "u01", False, "Study", "Relax")
    repo.log_influence("p4", "u01", False, "Work", "Work")

    summary = repo.get_influence_summary("u01")
    assert summary["displayed_count"] == 2
    assert summary["undisplayed_count"] == 2
    assert summary["displayed_match_rate"] == pytest.approx(1.0)
    assert summary["undisplayed_match_rate"] == pytest.approx(0.5)
    assert summary["observed_match_rate_delta"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="consent"):
        repo.log_influence("p5", "u01", True, "Work", "Work", consented=False)


def test_three_clock_window_shapes_and_causal_lookups():
    cfg = ChronoSelfConfig(
        slot_minutes=30,
        hourly_window_steps=6,    # 3 hours lookback
        daily_history_days=3,     # 3 prior days
        weekly_history_weeks=2,   # 2 prior weeks
    )
    base = datetime(2025, 1, 6, 7, 0, tzinfo=timezone.utc)  # Monday
    events: list[CanonicalEvent] = []
    idx = 0
    for day in range(21):  # 3 full weeks
        d0 = base + timedelta(days=day)
        # 07:00-08:00 Exercise, 08:30-10:30 Study, 13:00-14:00 Lunch
        events.append(_make_event(idx, d0, 60, "Exercise"))
        idx += 1
        events.append(_make_event(idx, d0 + timedelta(hours=1, minutes=30), 120, "Study"))
        idx += 1
        events.append(_make_event(idx, d0 + timedelta(hours=6), 60, "Lunch"))
        idx += 1

    vocab = ActivityVocabulary().fit(events)
    df = events_to_dataframe(events, vocab)
    scaler = NumericalFeatureScaler().fit(df)

    # Build windows only for the final 2 days while providing all 21 days as causal history
    target_slice = events[-6:]
    samples = build_three_clock_samples(target_slice, events, vocab, scaler, cfg)

    assert len(samples) == 5
    assert samples.hourly_act_ids.shape == (5, 6)
    assert samples.hourly_feats.shape == (5, 6, CONTINUOUS_FEATURE_DIM)
    assert samples.daily_act_ids.shape == (5, 3)
    assert samples.daily_feats.shape == (5, 3, CONTINUOUS_FEATURE_DIM)
    assert samples.weekly_act_ids.shape == (5, 2)
    assert samples.weekly_feats.shape == (5, 2, CONTINUOUS_FEATURE_DIM)

    # First transition is Exercise (07:00-08:00) -> Study (08:30-10:30)
    # Anchor is 08:00, so target_start_offset_min = 30.0, target_duration_min = 120.0
    assert samples.target_activity_id[0] == vocab.encode("Study")
    assert samples.target_start_offset_min[0] == pytest.approx(30.0)
    assert samples.target_duration_min[0] == pytest.approx(120.0)

    # At anchor=08:00, the 3 prior days & 2 prior weeks at 08:00 all had Exercise ending at 08:00
    assert list(samples.daily_act_ids[0]) == [vocab.encode("Exercise")] * 3
    assert list(samples.weekly_act_ids[0]) == [vocab.encode("Exercise")] * 2
