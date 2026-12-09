"""Unit tests for Module 1: configuration and canonical schema contracts."""

from datetime import datetime, timedelta, timezone
import pytest
from pydantic import ValidationError

from chronoself.config import ChronoSelfConfig
from chronoself.data.schema import (
    CanonicalEvent,
    ChronologicalSplit,
    DatasetSource,
    PredictabilityBand,
    PredictionRecord,
    SensorModalityQuality,
)


def test_default_config_is_valid():
    cfg = ChronoSelfConfig()
    assert abs((cfg.train_ratio + cfg.val_ratio + cfg.test_ratio) - 1.0) < 1e-6
    assert cfg.forbid_sensitive_trait_inference is True
    assert cfg.require_simulation_disclaimer is True


def test_config_rejects_invalid_split_sum():
    with pytest.raises(ValidationError, match="Split ratios must sum to 1.0"):
        ChronoSelfConfig(train_ratio=0.8, val_ratio=0.1, test_ratio=0.2)


def test_canonical_event_normalizes_utc_and_duration():
    start = datetime(2025, 3, 1, 6, 30, 0)
    end = datetime(2025, 3, 1, 7, 15, 0)
    ev = CanonicalEvent(
        event_id="evt-001",
        user_id="aruba_r1",
        dataset=DatasetSource.CASAS,
        start_time=start,
        end_time=end,
        activity_label="  Sleeping ",
        coarse_location="Bedroom",
    )
    assert ev.start_time.tzinfo == timezone.utc
    assert ev.activity_label == "Sleeping"
    assert ev.duration_minutes == pytest.approx(45.0)
    assert ev.phone_usage_ratio is None


def test_canonical_event_rejects_inverted_timestamps():
    t0 = datetime(2025, 3, 1, 8, 0, tzinfo=timezone.utc)
    with pytest.raises(ValidationError, match="precedes start_time"):
        CanonicalEvent(
            event_id="evt-bad",
            user_id="u01",
            dataset=DatasetSource.CASAS,
            start_time=t0,
            end_time=t0 - timedelta(minutes=5),
            activity_label="Work",
        )


def test_canonical_event_rejects_non_consented_data():
    t0 = datetime(2025, 3, 1, 8, 0, tzinfo=timezone.utc)
    with pytest.raises(ValidationError, match="Non-consented"):
        CanonicalEvent(
            event_id="evt-noconsent",
            user_id="u01",
            dataset=DatasetSource.USER_LOG,
            start_time=t0,
            end_time=t0 + timedelta(minutes=10),
            activity_label="Walking",
            consented=False,
        )


def test_sensor_trust_invalid_timestamp_caps_score():
    with pytest.raises(ValidationError, match="overall_trust_score cannot exceed 0.5"):
        SensorModalityQuality(timestamp_valid=False, overall_trust_score=0.9)


def test_chronological_split_enforces_strict_order():
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    split = ChronologicalSplit(
        train_start=base,
        train_end=base + timedelta(days=30),
        val_end=base + timedelta(days=40),
        test_end=base + timedelta(days=50),
    )
    assert split.train_end < split.val_end < split.test_end

    with pytest.raises(ValidationError, match="train_start < train_end < val_end < test_end"):
        ChronologicalSplit(
            train_start=base,
            train_end=base + timedelta(days=30),
            val_end=base + timedelta(days=25),
            test_end=base + timedelta(days=50),
        )


def test_prediction_record_enforces_abstention_contract():
    now = datetime(2025, 3, 1, 9, 0, tzinfo=timezone.utc)
    rec = PredictionRecord(
        prediction_id="pred-1",
        issued_at=now,
        valid_until=now + timedelta(minutes=30),
        model_name="three_clock",
        model_version="v0.1",
        predicted_activity="I am not sure",
        abstain=True,
        raw_confidence=0.38,
        trust_adjusted_confidence=0.32,
        predictability_score=32.0,
        predictability_band=PredictabilityBand.LOW,
        predicted_start_offset_minutes=12.0,
        predicted_duration_minutes=40.0,
    )
    assert rec.abstain is True

    with pytest.raises(ValidationError, match="must be 'I am not sure'"):
        PredictionRecord(
            prediction_id="pred-bad",
            issued_at=now,
            valid_until=now + timedelta(minutes=30),
            model_name="three_clock",
            model_version="v0.1",
            predicted_activity="Study",
            abstain=True,
            raw_confidence=0.38,
            trust_adjusted_confidence=0.32,
            predictability_score=32.0,
            predictability_band=PredictabilityBand.LOW,
            predicted_start_offset_minutes=12.0,
            predicted_duration_minutes=40.0,
        )
