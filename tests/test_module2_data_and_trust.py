"""Unit tests for Module 2: loaders, Sensor Trust (F10), preprocessing, and zero-leakage splits."""

from datetime import datetime, timezone
from pathlib import Path
import pytest

from chronoself.config import ChronoSelfConfig
from chronoself.data.loaders import load_casas_file, load_extrasensory_csv, load_studentlife_dir
from chronoself.data.preprocessing import (
    ActivityVocabulary,
    NumericalFeatureScaler,
    clean_and_deduplicate,
    events_to_dataframe,
)
from chronoself.data.schema import DatasetSource
from chronoself.data.splits import compute_chronological_split, partition_events
from chronoself.features.sensor_trust import (
    ModalityObservation,
    SensorTrustEvaluator,
    adjust_confidence_with_trust,
)


def test_sensor_trust_handles_dataset_modalities_and_conflicts():
    evaluator = SensorTrustEvaluator(max_expected_gap_minutes=60.0)

    # CASAS lacks phone/sleep hardware; valid location + movement should score 1.0
    casas_ok = evaluator.score_observation(
        DatasetSource.CASAS,
        ModalityObservation(location_present=True, movement_value=1.2, gap_from_prev_minutes=10.0),
    )
    assert casas_ok.overall_trust_score == pytest.approx(1.0)
    assert casas_ok.missing_modality_count == 0

    # ExtraSensory missing phone and location should reduce trust
    es_degraded = evaluator.score_observation(
        DatasetSource.EXTRASENSORY,
        ModalityObservation(
            location_present=False,
            movement_value=0.5,
            phone_ratio=None,
            sleep_indicator=0.0,
        ),
    )
    assert es_degraded.missing_modality_count == 2
    assert es_degraded.overall_trust_score < 0.6

    # Sleep=1.0 combined with high movement intensity triggers conflict penalty
    conflict = evaluator.score_observation(
        DatasetSource.EXTRASENSORY,
        ModalityObservation(
            location_present=True,
            movement_value=12.0,
            phone_ratio=0.1,
            sleep_indicator=1.0,
        ),
    )
    assert conflict.overall_trust_score < 0.8

    # Low trust attenuates raw confidence sharply
    assert adjust_confidence_with_trust(0.90, 0.20) < adjust_confidence_with_trust(0.90, 0.95)


def test_casas_loader_parses_begin_end_and_unclosed_episodes(tmp_path: Path):
    casas_log = tmp_path / "aruba_sample.txt"
    casas_log.write_text(
        "\n".join(
            [
                "2010-11-04 06:30:00.000000 M003 ON Sleeping begin",
                "2010-11-04 06:35:00.000000 M003 OFF",
                "2010-11-04 07:00:00.000000 M003 ON Sleeping end",
                "2010-11-04 07:05:00.000000 M014 ON Meal_Preparation begin",
                "2010-11-04 07:10:00.000000 M014 OFF",
                "2010-11-04 07:25:00.000000 M014 ON Meal_Preparation end",
                "2010-11-04 08:00:00.000000 M009 ON Work begin",
                "2010-11-04 08:15:00.000000 M009 OFF",
            ]
        ),
        encoding="utf-8",
    )

    events = load_casas_file(
        casas_log,
        user_id="aruba_r1",
        sensor_room_map={"M003": "Bedroom", "M014": "Kitchen", "M009": "Office"},
    )
    assert len(events) == 3
    assert events[0].activity_label == "Sleeping"
    assert events[0].coarse_location == "Bedroom"
    assert events[0].duration_minutes == pytest.approx(30.0)
    assert events[0].phone_usage_ratio is None  # Never fabricated for CASAS
    assert events[1].activity_label == "Meal_Preparation"
    assert events[1].coarse_location == "Kitchen"
    assert events[2].activity_label == "Work"
    # Unclosed trailing episode receives continuity penalty
    assert events[2].sensor_trust.overall_trust_score < events[0].sensor_trust.overall_trust_score


def test_extrasensory_loader_preserves_nan_dropouts(tmp_path: Path):
    csv_file = tmp_path / "user_es.csv"
    t0 = int(datetime(2025, 1, 10, 8, 0, tzinfo=timezone.utc).timestamp())
    csv_file.write_text(
        "\n".join(
            [
                "timestamp,raw_acc:magnitude_stats:mean,phone_state:screen_on,label:SLEEPING,label:EATING,label:LOC_home",
                f"{t0},0.02,0.0,1,0,1",
                f"{t0 + 60},0.03,0.0,1,0,1",
                f"{t0 + 180},,,,0,1,",  # Missing sensor readings -> lower trust
                f"{t0 + 240},1.40,1.0,0,1,1",
            ]
        ),
        encoding="utf-8",
    )
    # Fix header/row alignment for row 3
    csv_file.write_text(
        "\n".join(
            [
                "timestamp,raw_acc:magnitude_stats:mean,phone_state:screen_on,label:SLEEPING,label:EATING,label:LOC_home",
                f"{t0},0.02,0.0,1,0,1",
                f"{t0 + 60},0.03,0.0,1,0,1",
                f"{t0 + 180},,,0,1,",  # Missing acc, phone, location
                f"{t0 + 240},1.40,1.0,0,1,1",
            ]
        ),
        encoding="utf-8",
    )

    events = load_extrasensory_csv(csv_file, user_id="es_u01")
    assert len(events) == 2
    assert events[0].activity_label == "Sleeping"
    assert events[0].duration_minutes == pytest.approx(2.0)
    assert events[0].sensor_trust.overall_trust_score == pytest.approx(1.0)
    assert events[1].activity_label == "Eating"
    assert events[1].sensor_trust.overall_trust_score == pytest.approx(1.0)

    # Now test single completely missing row
    csv_degraded = tmp_path / "user_es_deg.csv"
    csv_degraded.write_text(
        "\n".join(
            [
                "timestamp,raw_acc:magnitude_stats:mean,phone_state:screen_on,label:SLEEPING,label:EATING,label:LOC_home",
                f"{t0},,,0,1,",
            ]
        ),
        encoding="utf-8",
    )
    deg_events = load_extrasensory_csv(csv_degraded, user_id="es_u02")
    assert len(deg_events) == 1
    assert deg_events[0].sensor_trust.missing_modality_count == 3
    assert deg_events[0].sensor_trust.overall_trust_score < 0.5


def test_deduplication_zero_leakage_split_and_train_only_fit(tmp_path: Path):
    casas_log = tmp_path / "routine.txt"
    lines = [
        "2025-02-01 06:00:00 M001 ON Sleeping begin",
        "2025-02-01 07:00:00 M001 ON Sleeping end",
        "2025-02-01 06:00:00 M001 ON Sleeping begin",  # Duplicate episode
        "2025-02-01 07:00:00 M001 ON Sleeping end",
        "2025-02-01 08:00:00 M002 ON Breakfast begin",
        "2025-02-01 08:30:00 M002 ON Breakfast end",
        "2025-02-01 09:00:00 M003 ON Study begin",
        "2025-02-01 11:00:00 M003 ON Study end",
        "2025-02-01 13:00:00 M002 ON Lunch begin",
        "2025-02-01 13:45:00 M002 ON Lunch end",
        "2025-02-01 18:00:00 M004 ON Exercise begin",
        "2025-02-01 19:00:00 M004 ON Exercise end",
        "2025-02-01 22:00:00 M001 ON Novel_Test_Hobby begin",
        "2025-02-01 23:00:00 M001 ON Novel_Test_Hobby end",
    ]
    casas_log.write_text("\n".join(lines), encoding="utf-8")

    raw_events = load_casas_file(casas_log, user_id="u1")
    assert len(raw_events) == 7  # Includes duplicate
    cleaned = clean_and_deduplicate(raw_events)
    assert len(cleaned) == 6      # Exact duplicate removed

    cfg = ChronoSelfConfig(train_ratio=0.50, val_ratio=0.25, test_ratio=0.25)
    split = compute_chronological_split(cleaned, cfg)
    train, val, test = partition_events(cleaned, split)

    assert len(train) >= 1 and len(val) >= 1 and len(test) >= 1
    assert max(e.start_time for e in train) < min(e.start_time for e in val)
    assert max(e.start_time for e in val) < min(e.start_time for e in test)

    # Fit vocab ONLY on train: unseen test activity must map to UNKNOWN (id 0)
    vocab = ActivityVocabulary().fit(train)
    assert vocab.encode("Novel_Test_Hobby") == 0

    train_df = events_to_dataframe(train, vocab)
    test_df = events_to_dataframe(test, vocab)
    scaler = NumericalFeatureScaler().fit(train_df)
    scaled_test = scaler.transform(test_df)

    # Verify scaler stats match train mean, not test mean
    assert scaler.means["duration_minutes"] == pytest.approx(float(train_df["duration_minutes"].mean()))
    assert "duration_minutes_scaled" in scaled_test.columns
    assert "phone_usage_ratio_is_missing" in scaled_test.columns


def test_studentlife_loader_sensing_only_ignores_surveys(tmp_path: Path):
    sensing = tmp_path / "sensing"
    (sensing / "activity").mkdir(parents=True)
    (sensing / "phonelock").mkdir(parents=True)
    (sensing / "dark").mkdir(parents=True)
    (sensing / "wifi_location").mkdir(parents=True)
    # Create a survey folder to confirm it is never read or needed
    (tmp_path / "survey").mkdir(parents=True)
    (tmp_path / "survey" / "PHQ-9.csv").write_text("uid,score\nu00,99\n", encoding="utf-8")

    t0 = int(datetime(2025, 3, 10, 2, 0, tzinfo=timezone.utc).timestamp())
    (sensing / "activity" / "activity_u00.csv").write_text(
        "\n".join(
            [
                "timestamp, activity inference",
                f"{t0},0",
                f"{t0 + 60},0",
                f"{t0 + 180},1",
            ]
        ),
        encoding="utf-8",
    )
    (sensing / "phonelock" / "phonelock_u00.csv").write_text(
        f"start,end\n{t0 - 10},{t0 + 100}\n", encoding="utf-8"
    )
    (sensing / "dark" / "dark_u00.csv").write_text(
        f"start,end\n{t0 - 10},{t0 + 100}\n", encoding="utf-8"
    )
    (sensing / "wifi_location" / "wifi_location_u00.csv").write_text(
        f"time,location\n{t0},in[dorm_a]\n{t0 + 180},in[hall_b]\n", encoding="utf-8"
    )

    events = load_studentlife_dir(tmp_path, student_uid="u00")
    assert len(events) == 2
    assert events[0].activity_label == "Stationary"
    assert events[0].coarse_location == "in[dorm_a]"
    assert events[0].phone_usage_ratio == pytest.approx(0.0)
    assert events[0].sleep_indicator == pytest.approx(1.0)
    assert events[1].activity_label == "Walking"
    assert events[1].coarse_location == "in[hall_b]"
    assert events[1].phone_usage_ratio == pytest.approx(1.0)

