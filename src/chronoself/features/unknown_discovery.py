"""Feature 12: Unknown Activity Discovery Engine.

Detects out-of-distribution / low-confidence activity episodes, groups similar
unknown patterns via clustering, persists candidate clusters for user labeling,
and incrementally expands ActivityVocabulary + ThreeClockModel output heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import uuid
from typing import Sequence
import numpy as np
from sklearn.cluster import KMeans

from chronoself.data.preprocessing import ActivityVocabulary
from chronoself.data.schema import CanonicalEvent
from chronoself.db.database import get_connection
from chronoself.db.repository import ChronoSelfRepository
from chronoself.models.three_clock import ThreeClockModel


@dataclass(frozen=True)
class UnknownClusterCandidate:
    """Recurring unlabelled behavioural pattern surfaced to the user."""

    cluster_id: str
    sample_count: int
    representative_hour: int
    mean_duration_minutes: float
    mean_unknown_score: float
    suggested_prompt: str


def compute_unknown_score(probs: np.ndarray) -> float:
    """Return open-set unknown score in [0, 1] (higher = less confident in known classes)."""
    p = np.asarray(probs, dtype=np.float64)
    return round(float(1.0 - np.max(p)), 4)


def detect_unknown_events(
    events: Sequence[CanonicalEvent],
    probs: np.ndarray | None = None,
    unknown_threshold: float = 0.50,
) -> tuple[list[CanonicalEvent], list[float]]:
    """
    Identify episodes labeled UNKNOWN or whose predictive max-probability
    falls below (1 - unknown_threshold).
    """
    flagged: list[CanonicalEvent] = []
    scores: list[float] = []
    for idx, ev in enumerate(events):
        score = 1.0 if ev.is_unknown_activity or ev.activity_label == "UNKNOWN" else 0.0
        if probs is not None and idx < len(probs):
            score = max(score, compute_unknown_score(probs[idx]))
        if score >= unknown_threshold or ev.activity_label == "UNKNOWN":
            flagged.append(ev)
            scores.append(round(score, 4))
    return flagged, scores


def cluster_unknown_patterns(
    repo: ChronoSelfRepository,
    user_id: str,
    unknown_events: Sequence[CanonicalEvent],
    unknown_scores: Sequence[float],
    max_clusters: int = 4,
) -> list[UnknownClusterCandidate]:
    """Group similar unknown episodes by time-of-day, duration, and movement."""
    if not unknown_events:
        return []

    feats = np.array(
        [
            [
                np.sin(2.0 * np.pi * ev.start_time.hour / 24.0),
                np.cos(2.0 * np.pi * ev.start_time.hour / 24.0),
                min(4.0, ev.duration_minutes / 60.0),
                ev.movement_intensity if ev.movement_intensity is not None else 0.5,
            ]
            for ev in unknown_events
        ],
        dtype=np.float64,
    )

    n_distinct = len(np.unique(feats, axis=0))
    k = min(max_clusters, max(1, n_distinct))
    if k == 1:
        labels = np.zeros(len(unknown_events), dtype=int)
    else:
        labels = KMeans(n_clusters=k, n_init=5, random_state=42).fit_predict(feats)

    candidates: list[UnknownClusterCandidate] = []
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(repo.db_path) as conn:
        for cid in range(k):
            idxs = [i for i, lbl in enumerate(labels) if lbl == cid]
            if not idxs:
                continue
            group = [unknown_events[i] for i in idxs]
            rep_hour = int(round(np.median([e.start_time.hour for e in group]))) % 24
            mean_dur = float(np.mean([e.duration_minutes for e in group]))
            mean_unk = float(np.mean([unknown_scores[i] for i in idxs])) if unknown_scores else 0.75
            cluster_id = f"unk_{user_id}_{cid}_{uuid.uuid4().hex[:6]}"

            conn.execute(
                """
                INSERT INTO discovered_activities (
                    cluster_id, user_id, sample_count, representative_hour,
                    assigned_label, confirmed, updated_at
                ) VALUES (?, ?, ?, ?, NULL, 0, ?)
                """,
                (cluster_id, user_id, len(group), rep_hour, now_iso),
            )
            candidates.append(
                UnknownClusterCandidate(
                    cluster_id=cluster_id,
                    sample_count=len(group),
                    representative_hour=rep_hour,
                    mean_duration_minutes=round(mean_dur, 1),
                    mean_unknown_score=round(mean_unk, 4),
                    suggested_prompt=(
                        f"Recurring pattern (~{rep_hour:02d}:00, ~{mean_dur:.0f} min, {len(group)} episodes). "
                        "Please provide a non-sensitive activity label."
                    ),
                )
            )
        conn.commit()
    return candidates


def confirm_discovered_activity(
    repo: ChronoSelfRepository,
    cluster_id: str,
    user_label: str,
    vocab: ActivityVocabulary,
    model: ThreeClockModel | None = None,
) -> int:
    """
    Confirm a user-supplied label for a discovered cluster, expand ActivityVocabulary,
    and optionally expand a live ThreeClockModel classification/embedding head.
    """
    cleaned = user_label.strip()
    if not cleaned:
        raise ValueError("Confirmed activity label cannot be empty")
    now_iso = datetime.now(timezone.utc).isoformat()

    with get_connection(repo.db_path) as conn:
        cur = conn.execute(
            """
            UPDATE discovered_activities
            SET assigned_label = ?, confirmed = 1, updated_at = ?
            WHERE cluster_id = ?
            """,
            (cleaned, now_iso, cluster_id),
        )
        if cur.rowcount == 0:
            raise ValueError(f"Unknown cluster_id '{cluster_id}'")
        conn.commit()

    new_id = vocab.add_discovered_activity(cleaned)
    if model is not None:
        model.expand_activity_vocabulary(vocab.size)
    return new_id
