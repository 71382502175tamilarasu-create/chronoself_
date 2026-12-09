"""SQLite connection manager and relational schema initialization."""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    dataset TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    activity_label TEXT NOT NULL,
    is_unknown_activity INTEGER NOT NULL DEFAULT 0,
    coarse_location TEXT,
    phone_usage_ratio REAL,
    sleep_indicator REAL,
    movement_intensity REAL,
    overall_trust_score REAL NOT NULL,
    sensor_trust_json TEXT NOT NULL,
    consented INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_events_user_time
    ON events (user_id, start_time, end_time);

CREATE TABLE IF NOT EXISTS deletion_audit (
    purge_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    deleted_event_count INTEGER NOT NULL,
    deleted_prediction_count INTEGER NOT NULL DEFAULT 0,
    purged_at TEXT NOT NULL,
    retrain_required INTEGER NOT NULL DEFAULT 1,
    retrained_model_version TEXT
);

CREATE INDEX IF NOT EXISTS idx_deletion_audit_user
    ON deletion_audit (user_id, start_time, end_time);

CREATE TABLE IF NOT EXISTS model_runs (
    model_version TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    dataset_snapshot_hash TEXT NOT NULL,
    trained_at TEXT NOT NULL,
    excluded_ranges_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    issued_at TEXT NOT NULL,
    valid_until TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_activity TEXT NOT NULL,
    abstain INTEGER NOT NULL DEFAULT 0,
    raw_confidence REAL NOT NULL,
    trust_adjusted_confidence REAL NOT NULL,
    predictability_score REAL NOT NULL,
    predictability_band TEXT NOT NULL,
    predicted_start_offset_minutes REAL NOT NULL,
    predicted_duration_minutes REAL NOT NULL,
    is_simulation INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active'
);

CREATE INDEX IF NOT EXISTS idx_predictions_user_time
    ON predictions (user_id, issued_at);

CREATE TABLE IF NOT EXISTS prediction_revisions (
    revision_id TEXT PRIMARY KEY,
    original_prediction_id TEXT NOT NULL,
    new_prediction_id TEXT,
    user_id TEXT NOT NULL,
    trigger_activity TEXT NOT NULL,
    triggered_at TEXT NOT NULL,
    reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS influence_logs (
    log_id TEXT PRIMARY KEY,
    prediction_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    was_displayed INTEGER NOT NULL,
    predicted_activity TEXT NOT NULL,
    observed_activity TEXT NOT NULL,
    matched_prediction INTEGER NOT NULL,
    reaction_delay_minutes REAL,
    consented INTEGER NOT NULL DEFAULT 1,
    logged_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS discovered_activities (
    cluster_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    representative_hour INTEGER NOT NULL,
    assigned_label TEXT,
    confirmed INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
"""


@contextmanager
def get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row dict access, foreign keys, and guaranteed close."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_database(db_path: Path) -> None:
    """Create all ChronoSelf tables and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
