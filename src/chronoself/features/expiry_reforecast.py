"""Feature 8: Prediction Expiry & Reforecast Engine.

Monitors active predictions against actual observed events. When an activity
diverges from the forecast or its validity window lapses, marks the old
schedule expired, records a revision entry in SQLite, and recalculates
subsequent predictions with measured update latency.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import time
import uuid
from typing import Sequence

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import ActivityVocabulary, NumericalFeatureScaler
from chronoself.data.schema import CanonicalEvent, DatasetSource, PredictionRecord
from chronoself.data.windowing import build_three_clock_samples
from chronoself.db.database import get_connection
from chronoself.db.repository import ChronoSelfRepository
from chronoself.features.predictability import assess_predictability
from chronoself.models.three_clock import ThreeClockModel
from chronoself.training.trainer import predict_samples


@dataclass(frozen=True)
class ScheduleSlotForecast:
    """Single step in an original or revised daily schedule."""

    activity_label: str
    expected_start_time: str
    expected_duration_minutes: float
    predictability_score: float
    abstain: bool


@dataclass(frozen=True)
class ReforecastResult:
    """Comparison of original vs. event-triggered recalculated schedule."""

    expired: bool
    reason: str
    revision_id: str | None
    update_latency_ms: float
    original_schedule: list[ScheduleSlotForecast]
    updated_schedule: list[ScheduleSlotForecast]


def check_prediction_expiry(
    prediction: PredictionRecord,
    observed_activity: str,
    observed_time: datetime,
) -> tuple[bool, str]:
    """Return (is_expired, reason) for an active prediction against an actual observation."""
    if observed_time > prediction.valid_until:
        return True, f"Validity window expired at {prediction.valid_until.isoformat()}"
    if not prediction.abstain and observed_activity != prediction.predicted_activity:
        return (
            True,
            f"Observed '{observed_activity}' diverged from predicted '{prediction.predicted_activity}'",
        )
    return False, "Prediction remains valid"


def _rollout_schedule(
    model: ThreeClockModel,
    seed_history: list[CanonicalEvent],
    vocab: ActivityVocabulary,
    scaler: NumericalFeatureScaler,
    config: ChronoSelfConfig,
    model_version: str,
    steps: int = 3,
    temperature: float = 1.0,
) -> list[ScheduleSlotForecast]:
    """Autoregressively forecast the next `steps` activities from current history."""
    hist = list(seed_history)
    forecasts: list[ScheduleSlotForecast] = []

    for step in range(steps):
        if len(hist) < 2:
            break
        pair = hist[-2:]
        samples = build_three_clock_samples(pair, hist, vocab, scaler, config)
        if len(samples) == 0:
            break
        out = predict_samples(model, samples, temperature=temperature)
        pred_id = int(out["pred_ids"][0])
        pred_label = vocab.decode(pred_id)
        start_off = max(1.0, float(out["start_offset_min"][0]))
        dur = max(10.0, float(out["duration_min"][0]))
        trust = float(hist[-1].sensor_trust.overall_trust_score)
        assess = assess_predictability(
            out["probs"][0],
            predicted_label=pred_label,
            sensor_trust_score=trust,
            abstention_threshold=config.abstention_confidence_threshold,
        )

        next_start = hist[-1].end_time + timedelta(minutes=start_off)
        next_end = next_start + timedelta(minutes=dur)
        forecasts.append(
            ScheduleSlotForecast(
                activity_label=assess.display_label,
                expected_start_time=next_start.isoformat(),
                expected_duration_minutes=round(dur, 1),
                predictability_score=assess.predictability_score,
                abstain=assess.abstain,
            )
        )

        # Feed non-abstained label forward for rollout
        hist.append(
            CanonicalEvent(
                event_id=f"rollout_{step}_{uuid.uuid4().hex[:6]}",
                user_id=hist[-1].user_id,
                dataset=DatasetSource.USER_LOG,
                start_time=next_start,
                end_time=next_end,
                activity_label=pred_label,
                coarse_location=hist[-1].coarse_location,
                movement_intensity=hist[-1].movement_intensity,
                sensor_trust=hist[-1].sensor_trust,
            )
        )
    return forecasts


def evaluate_and_reforecast(
    repo: ChronoSelfRepository,
    model: ThreeClockModel,
    user_id: str,
    active_prediction: PredictionRecord,
    observed_event: CanonicalEvent,
    vocab: ActivityVocabulary,
    scaler: NumericalFeatureScaler,
    config: ChronoSelfConfig,
    horizon_steps: int = 3,
    temperature: float = 1.0,
) -> ReforecastResult:
    """
    Check if `active_prediction` expired given `observed_event`. If expired,
    record revision in SQLite and recalculate the remaining daily schedule.
    """
    t_start = time.perf_counter()
    # Keep a bounded recent history window (covers >= 4 weeks of events) for low-latency reforecast
    history = repo.list_events(user_id=user_id)[-500:]
    original_schedule = _rollout_schedule(
        model, history, vocab, scaler, config, active_prediction.model_version, steps=horizon_steps, temperature=temperature
    )

    expired, reason = check_prediction_expiry(
        active_prediction, observed_event.activity_label, observed_event.start_time
    )
    if not expired:
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return ReforecastResult(
            expired=False,
            reason=reason,
            revision_id=None,
            update_latency_ms=latency_ms,
            original_schedule=original_schedule,
            updated_schedule=original_schedule,
        )

    # Persist observed event (unless blocked by Forget-Period guard) and mark old prediction expired
    repo.upsert_events([observed_event])
    updated_history = repo.list_events(user_id=user_id)[-500:]
    updated_schedule = _rollout_schedule(
        model, updated_history, vocab, scaler, config, active_prediction.model_version, steps=horizon_steps, temperature=temperature
    )

    rev_id = f"rev_{uuid.uuid4().hex[:12]}"
    new_pred_id = f"pred_{uuid.uuid4().hex[:12]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(repo.db_path) as conn:
        conn.execute(
            "UPDATE predictions SET status = 'expired' WHERE prediction_id = ?",
            (active_prediction.prediction_id,),
        )
        conn.execute(
            """
            INSERT INTO prediction_revisions (
                revision_id, original_prediction_id, new_prediction_id,
                user_id, trigger_activity, triggered_at, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rev_id,
                active_prediction.prediction_id,
                new_pred_id,
                user_id,
                observed_event.activity_label,
                now_iso,
                reason,
            ),
        )
        conn.commit()

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return ReforecastResult(
        expired=True,
        reason=reason,
        revision_id=rev_id,
        update_latency_ms=latency_ms,
        original_schedule=original_schedule,
        updated_schedule=updated_schedule,
    )
