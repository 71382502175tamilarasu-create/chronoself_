"""Repository layer for events, Forget-This-Period purging, predictions, and influence logs."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from chronoself.data.schema import (
    CanonicalEvent,
    DatasetSource,
    PredictabilityBand,
    PredictionRecord,
    SensorModalityQuality,
)
from chronoself.db.database import get_connection, init_database


@dataclass(frozen=True)
class PurgeResult:
    """Confirmation summary returned by Forget-This-Period (Feature 5)."""

    purge_id: str
    user_id: str
    start_time: datetime
    end_time: datetime
    deleted_event_count: int
    deleted_prediction_count: int
    retrain_required: bool


def _to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _from_iso(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class ChronoSelfRepository:
    """Transactional SQLite data access with deletion-guard enforcement."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        init_database(self.db_path)

    def _get_blocked_ranges(self, conn, user_id: str) -> list[tuple[datetime, datetime]]:
        rows = conn.execute(
            "SELECT start_time, end_time FROM deletion_audit WHERE user_id = ?",
            (user_id,),
        ).fetchall()
        return [(_from_iso(r["start_time"]), _from_iso(r["end_time"])) for r in rows]

    @staticmethod
    def _overlaps_any(
        start: datetime,
        end: datetime,
        blocked: list[tuple[datetime, datetime]],
    ) -> bool:
        for b_start, b_end in blocked:
            if start <= b_end and end >= b_start:
                return True
        return False

    def upsert_events(self, events: Iterable[CanonicalEvent]) -> tuple[int, int]:
        """
        Insert or update consented events while blocking reintroduction of forgotten ranges.

        Returns (inserted_or_updated_count, skipped_due_to_purge_count).
        """
        saved = 0
        skipped_forgotten = 0
        blocked_cache: dict[str, list[tuple[datetime, datetime]]] = {}

        with get_connection(self.db_path) as conn:
            for ev in events:
                if ev.user_id not in blocked_cache:
                    blocked_cache[ev.user_id] = self._get_blocked_ranges(conn, ev.user_id)

                if self._overlaps_any(ev.start_time, ev.end_time, blocked_cache[ev.user_id]):
                    skipped_forgotten += 1
                    continue

                conn.execute(
                    """
                    INSERT INTO events (
                        event_id, user_id, dataset, start_time, end_time,
                        activity_label, is_unknown_activity, coarse_location,
                        phone_usage_ratio, sleep_indicator, movement_intensity,
                        overall_trust_score, sensor_trust_json, consented
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        user_id = excluded.user_id,
                        dataset = excluded.dataset,
                        start_time = excluded.start_time,
                        end_time = excluded.end_time,
                        activity_label = excluded.activity_label,
                        is_unknown_activity = excluded.is_unknown_activity,
                        coarse_location = excluded.coarse_location,
                        phone_usage_ratio = excluded.phone_usage_ratio,
                        sleep_indicator = excluded.sleep_indicator,
                        movement_intensity = excluded.movement_intensity,
                        overall_trust_score = excluded.overall_trust_score,
                        sensor_trust_json = excluded.sensor_trust_json,
                        consented = excluded.consented
                    """,
                    (
                        ev.event_id,
                        ev.user_id,
                        ev.dataset.value,
                        _to_iso(ev.start_time),
                        _to_iso(ev.end_time),
                        ev.activity_label,
                        int(ev.is_unknown_activity),
                        ev.coarse_location,
                        ev.phone_usage_ratio,
                        ev.sleep_indicator,
                        ev.movement_intensity,
                        ev.sensor_trust.overall_trust_score,
                        ev.sensor_trust.model_dump_json(),
                        int(ev.consented),
                    ),
                )
                saved += 1
            conn.commit()
        return saved, skipped_forgotten

    def list_events(
        self,
        user_id: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> list[CanonicalEvent]:
        """Return persisted events ordered chronologically."""
        clauses: list[str] = []
        params: list[object] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if start_time is not None:
            clauses.append("end_time >= ?")
            params.append(_to_iso(start_time))
        if end_time is not None:
            clauses.append("start_time <= ?")
            params.append(_to_iso(end_time))

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM events {where} ORDER BY user_id ASC, start_time ASC, end_time ASC"

        with get_connection(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[CanonicalEvent] = []
        for r in rows:
            trust = SensorModalityQuality.model_validate_json(r["sensor_trust_json"])
            results.append(
                CanonicalEvent(
                    event_id=r["event_id"],
                    user_id=r["user_id"],
                    dataset=DatasetSource(r["dataset"]),
                    start_time=_from_iso(r["start_time"]),
                    end_time=_from_iso(r["end_time"]),
                    activity_label=r["activity_label"],
                    is_unknown_activity=bool(r["is_unknown_activity"]),
                    coarse_location=r["coarse_location"],
                    phone_usage_ratio=r["phone_usage_ratio"],
                    sleep_indicator=r["sleep_indicator"],
                    movement_intensity=r["movement_intensity"],
                    sensor_trust=trust,
                    consented=bool(r["consented"]),
                )
            )
        return results

    def purge_period(
        self,
        user_id: str,
        start_time: datetime,
        end_time: datetime,
    ) -> PurgeResult:
        """
        Feature 5 (Forget-This-Period): atomically delete events and predictions
        overlapping [start_time, end_time] and record a permanent guard in deletion_audit.
        """
        start_iso = _to_iso(start_time)
        end_iso = _to_iso(end_time)
        if _from_iso(end_iso) < _from_iso(start_iso):
            raise ValueError("end_time must be >= start_time for purge_period")

        purge_id = f"purge_{uuid.uuid4().hex[:12]}"
        now_iso = _to_iso(datetime.now(timezone.utc))

        with get_connection(self.db_path) as conn:
            cur_ev = conn.execute(
                """
                DELETE FROM events
                WHERE user_id = ? AND start_time <= ? AND end_time >= ?
                """,
                (user_id, end_iso, start_iso),
            )
            deleted_events = cur_ev.rowcount

            cur_pred = conn.execute(
                """
                DELETE FROM predictions
                WHERE user_id = ? AND issued_at >= ? AND issued_at <= ?
                """,
                (user_id, start_iso, end_iso),
            )
            deleted_preds = cur_pred.rowcount

            conn.execute(
                """
                INSERT INTO deletion_audit (
                    purge_id, user_id, start_time, end_time,
                    deleted_event_count, deleted_prediction_count,
                    purged_at, retrain_required
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (purge_id, user_id, start_iso, end_iso, deleted_events, deleted_preds, now_iso),
            )
            conn.commit()

        return PurgeResult(
            purge_id=purge_id,
            user_id=user_id,
            start_time=_from_iso(start_iso),
            end_time=_from_iso(end_iso),
            deleted_event_count=deleted_events,
            deleted_prediction_count=deleted_preds,
            retrain_required=True,
        )

    def list_deletion_audits(self, user_id: str) -> list[dict[str, object]]:
        """List all Forget-This-Period audit records for a user."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM deletion_audit WHERE user_id = ? ORDER BY purged_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_retrained(self, user_id: str, model_version: str) -> None:
        """Mark pending deletion audits as retrained under the new clean model version."""
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE deletion_audit
                SET retrain_required = 0, retrained_model_version = ?
                WHERE user_id = ? AND retrain_required = 1
                """,
                (model_version, user_id),
            )
            conn.commit()

    def save_model_run(
        self,
        model_version: str,
        model_name: str,
        dataset_snapshot_hash: str,
        excluded_ranges: list[dict[str, str]],
        metrics: dict[str, float],
        artifact_path: str,
        activate: bool = True,
    ) -> None:
        """Register a trained model run and optionally set it as active."""
        now_iso = _to_iso(datetime.now(timezone.utc))
        with get_connection(self.db_path) as conn:
            if activate:
                conn.execute("UPDATE model_runs SET is_active = 0")
            conn.execute(
                """
                INSERT INTO model_runs (
                    model_version, model_name, dataset_snapshot_hash, trained_at,
                    excluded_ranges_json, metrics_json, artifact_path, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_version) DO UPDATE SET
                    metrics_json = excluded.metrics_json,
                    artifact_path = excluded.artifact_path,
                    is_active = excluded.is_active
                """,
                (
                    model_version,
                    model_name,
                    dataset_snapshot_hash,
                    now_iso,
                    json.dumps(excluded_ranges),
                    json.dumps(metrics),
                    artifact_path,
                    int(activate),
                ),
            )
            conn.commit()

    def get_active_model_run(self) -> Optional[dict[str, object]]:
        """Return the currently active model run metadata if one exists."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM model_runs WHERE is_active = 1 ORDER BY trained_at DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def save_prediction(self, user_id: str, pred: PredictionRecord, status: str = "active") -> None:
        """Persist a versioned prediction record."""
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    prediction_id, user_id, issued_at, valid_until, model_name,
                    model_version, predicted_activity, abstain, raw_confidence,
                    trust_adjusted_confidence, predictability_score, predictability_band,
                    predicted_start_offset_minutes, predicted_duration_minutes,
                    is_simulation, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pred.prediction_id,
                    user_id,
                    _to_iso(pred.issued_at),
                    _to_iso(pred.valid_until),
                    pred.model_name,
                    pred.model_version,
                    pred.predicted_activity,
                    int(pred.abstain),
                    pred.raw_confidence,
                    pred.trust_adjusted_confidence,
                    pred.predictability_score,
                    pred.predictability_band.value,
                    pred.predicted_start_offset_minutes,
                    pred.predicted_duration_minutes,
                    int(pred.is_simulation),
                    status,
                ),
            )
            conn.commit()

    def log_influence(
        self,
        prediction_id: str,
        user_id: str,
        was_displayed: bool,
        predicted_activity: str,
        observed_activity: str,
        reaction_delay_minutes: Optional[float] = None,
        consented: bool = True,
    ) -> str:
        """Record consented Prediction Influence Meter observation (Feature 4)."""
        if not consented:
            raise ValueError("Cannot store influence log without explicit user consent")
        log_id = f"inf_{uuid.uuid4().hex[:12]}"
        matched = int(predicted_activity == observed_activity)
        now_iso = _to_iso(datetime.now(timezone.utc))
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO influence_logs (
                    log_id, prediction_id, user_id, was_displayed,
                    predicted_activity, observed_activity, matched_prediction,
                    reaction_delay_minutes, consented, logged_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    log_id,
                    prediction_id,
                    user_id,
                    int(was_displayed),
                    predicted_activity,
                    observed_activity,
                    matched,
                    reaction_delay_minutes,
                    now_iso,
                ),
            )
            conn.commit()
        return log_id

    def get_influence_summary(self, user_id: str) -> dict[str, object]:
        """Compare match rates when predictions were displayed vs. withheld."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT was_displayed, matched_prediction FROM influence_logs WHERE user_id = ?",
                (user_id,),
            ).fetchall()

        disp = [r["matched_prediction"] for r in rows if r["was_displayed"] == 1]
        hidden = [r["matched_prediction"] for r in rows if r["was_displayed"] == 0]
        disp_rate = sum(disp) / len(disp) if disp else None
        hidden_rate = sum(hidden) / len(hidden) if hidden else None
        diff = (disp_rate - hidden_rate) if (disp_rate is not None and hidden_rate is not None) else None

        return {
            "displayed_count": len(disp),
            "undisplayed_count": len(hidden),
            "displayed_match_rate": round(disp_rate, 4) if disp_rate is not None else None,
            "undisplayed_match_rate": round(hidden_rate, 4) if hidden_rate is not None else None,
            "observed_match_rate_delta": round(diff, 4) if diff is not None else None,
        }
