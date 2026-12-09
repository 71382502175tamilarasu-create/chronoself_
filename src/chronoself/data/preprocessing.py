"""Leakage-free preprocessing: deduplication, encoding, cyclical time, and train-only scaling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional
import numpy as np
import pandas as pd

from chronoself.data.schema import CanonicalEvent

UNKNOWN_LABEL = "UNKNOWN"


def clean_and_deduplicate(events: Iterable[CanonicalEvent]) -> list[CanonicalEvent]:
    """
    Sort events chronologically per user and drop exact/near-duplicate episodes.

    Never drops differing activities even at identical start times unless
    (user_id, start_time, end_time, activity_label) matches identically.
    """
    ordered = sorted(events, key=lambda e: (e.user_id, e.start_time, e.end_time, e.activity_label))
    seen: set[tuple[str, object, object, str]] = set()
    cleaned: list[CanonicalEvent] = []
    for ev in ordered:
        key = (ev.user_id, ev.start_time, ev.end_time, ev.activity_label)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(ev)
    return cleaned


class ActivityVocabulary:
    """
    Maps activity strings to contiguous integer IDs, fitted ONLY on training data.

    Unseen labels encountered during validation/test map deterministically to UNKNOWN_LABEL
    so Feature 12 (Unknown Activity Discovery) can surface them without data leakage.
    """

    def __init__(self) -> None:
        self.label_to_id: dict[str, int] = {UNKNOWN_LABEL: 0}
        self.id_to_label: dict[int, str] = {0: UNKNOWN_LABEL}

    def fit(self, train_events: Iterable[CanonicalEvent]) -> "ActivityVocabulary":
        unique_labels = sorted(
            {ev.activity_label for ev in train_events if ev.activity_label != UNKNOWN_LABEL}
        )
        self.label_to_id = {UNKNOWN_LABEL: 0}
        self.id_to_label = {0: UNKNOWN_LABEL}
        for idx, label in enumerate(unique_labels, start=1):
            self.label_to_id[label] = idx
            self.id_to_label[idx] = label
        return self

    def encode(self, label: str) -> int:
        return self.label_to_id.get(label, 0)

    def decode(self, idx: int) -> str:
        return self.id_to_label.get(idx, UNKNOWN_LABEL)

    def add_discovered_activity(self, label: str) -> int:
        """Incrementally register a user-confirmed novel activity (Feature 12)."""
        cleaned = label.strip()
        if not cleaned:
            raise ValueError("Activity label cannot be empty")
        if cleaned not in self.label_to_id:
            new_id = len(self.label_to_id)
            self.label_to_id[cleaned] = new_id
            self.id_to_label[new_id] = cleaned
        return self.label_to_id[cleaned]

    @property
    def size(self) -> int:
        return len(self.label_to_id)


@dataclass
class NumericalFeatureScaler:
    """Z-score scaler fitted strictly on the training split with missing-value indicators."""

    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    columns: tuple[str, ...] = (
        "duration_minutes",
        "movement_intensity",
        "phone_usage_ratio",
        "sleep_indicator",
        "overall_trust_score",
    )

    def fit(self, train_df: pd.DataFrame) -> "NumericalFeatureScaler":
        self.means.clear()
        self.stds.clear()
        for col in self.columns:
            series = pd.to_numeric(train_df[col], errors="coerce").dropna()
            if series.empty:
                self.means[col] = 0.0
                self.stds[col] = 1.0
            else:
                mean = float(series.mean())
                std = float(series.std(ddof=0))
                self.means[col] = mean
                self.stds[col] = std if std > 1e-6 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.columns:
            missing_flag = out[col].isna().astype(np.float32)
            out[f"{col}_is_missing"] = missing_flag
            filled = pd.to_numeric(out[col], errors="coerce").fillna(self.means[col])
            out[f"{col}_scaled"] = ((filled - self.means[col]) / self.stds[col]).astype(np.float32)
        return out


def events_to_dataframe(
    events: Iterable[CanonicalEvent],
    vocab: Optional[ActivityVocabulary] = None,
) -> pd.DataFrame:
    """Convert cleaned CanonicalEvents into a tabular dataframe with cyclical time features."""
    rows = []
    prev_end_by_user: dict[str, object] = {}

    for ev in events:
        minute_of_day = ev.start_time.hour * 60 + ev.start_time.minute + ev.start_time.second / 60.0
        dow = ev.start_time.weekday()
        prev_end = prev_end_by_user.get(ev.user_id)
        hours_since_prev = (
            max(0.0, (ev.start_time - prev_end).total_seconds() / 3600.0)
            if prev_end is not None
            else 0.0
        )
        prev_end_by_user[ev.user_id] = ev.end_time

        rows.append(
            {
                "event_id": ev.event_id,
                "user_id": ev.user_id,
                "dataset": ev.dataset.value,
                "start_time": ev.start_time,
                "end_time": ev.end_time,
                "activity_label": ev.activity_label,
                "activity_id": vocab.encode(ev.activity_label) if vocab is not None else -1,
                "coarse_location": ev.coarse_location or "UNAVAILABLE",
                "duration_minutes": ev.duration_minutes,
                "movement_intensity": ev.movement_intensity,
                "phone_usage_ratio": ev.phone_usage_ratio,
                "sleep_indicator": ev.sleep_indicator,
                "overall_trust_score": ev.sensor_trust.overall_trust_score,
                "minute_sin": math.sin(2.0 * math.pi * minute_of_day / 1440.0),
                "minute_cos": math.cos(2.0 * math.pi * minute_of_day / 1440.0),
                "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
                "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
                "is_weekend": 1.0 if dow >= 5 else 0.0,
                "hours_since_prev": hours_since_prev,
            }
        )

    return pd.DataFrame(rows)
