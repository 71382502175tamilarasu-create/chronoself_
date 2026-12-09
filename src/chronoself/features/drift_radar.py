"""Feature 2: Routine Drift Radar.

Detects behavioural pattern shifts over time using Jensen-Shannon Divergence
and explicitly separates temporary 1-day exceptions from persistent routine drift,
while checking Sensor Trust so sensor outages are not mislabeled as habit drift.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence
import numpy as np

from chronoself.data.schema import CanonicalEvent


@dataclass(frozen=True)
class DailyDriftPoint:
    """Drift assessment for one calendar day."""

    day: str
    jsd_score: float
    drift_score_0_100: float
    mean_sensor_trust: float
    status: str  # "normal", "one_day_exception", "sustained_drift", "sensor_degraded"
    dominant_shift_note: str


@dataclass(frozen=True)
class DriftRadarReport:
    """Full longitudinal drift summary."""

    baseline_days_count: int
    overall_status: str
    latest_drift_score: float
    timeline: list[DailyDriftPoint]


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute bounded Jensen-Shannon Divergence in [0, 1] (base-2 log)."""
    p = np.asarray(p, dtype=np.float64) + 1e-8
    q = np.asarray(q, dtype=np.float64) + 1e-8
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm)))


def analyze_routine_drift(
    events: Sequence[CanonicalEvent],
    baseline_days: int = 14,
    jsd_threshold: float = 0.18,
    persistence_days: int = 3,
    min_trust_threshold: float = 0.45,
) -> DriftRadarReport:
    """
    Compare each day's time-of-day x activity distribution against a rolling
    historical baseline. Distinguishes 1-day exceptions from sustained drift.
    """
    if not events:
        return DriftRadarReport(0, "insufficient_data", 0.0, [])

    labels = sorted({ev.activity_label for ev in events})
    label_idx = {lbl: i for i, lbl in enumerate(labels)}
    n_classes = len(labels)

    # 4 coarse day-parts (Night 0-5, Morning 6-11, Afternoon 12-17, Evening 18-23) x n_classes
    by_day_events: dict[date, list[CanonicalEvent]] = defaultdict(list)
    for ev in sorted(events, key=lambda e: e.start_time):
        by_day_events[ev.start_time.date()].append(ev)

    sorted_days = sorted(by_day_events.keys())
    if len(sorted_days) <= 2:
        return DriftRadarReport(len(sorted_days), "insufficient_data", 0.0, [])

    effective_baseline = min(baseline_days, max(2, len(sorted_days) // 2))

    day_dists: dict[date, np.ndarray] = {}
    day_trusts: dict[date, float] = {}
    for d in sorted_days:
        mat = np.zeros((4, n_classes), dtype=np.float64)
        trusts = []
        for ev in by_day_events[d]:
            part = ev.start_time.hour // 6
            mat[part, label_idx[ev.activity_label]] += max(1.0, ev.duration_minutes)
            trusts.append(ev.sensor_trust.overall_trust_score)
        flat = mat.ravel()
        day_dists[d] = flat / flat.sum() if flat.sum() > 0 else np.full(4 * n_classes, 1.0 / (4 * n_classes))
        day_trusts[d] = float(sum(trusts) / len(trusts)) if trusts else 1.0

    # First compute raw daily JSDs vs. preceding baseline window
    raw_points: list[tuple[date, float, float, str]] = []
    for idx in range(effective_baseline, len(sorted_days)):
        d = sorted_days[idx]
        hist_days = sorted_days[max(0, idx - effective_baseline) : idx]
        base_dist = np.mean([day_dists[hd] for hd in hist_days], axis=0)
        cur_dist = day_dists[d]
        jsd = _js_divergence(base_dist, cur_dist)

        diff = cur_dist - base_dist
        top_slot = int(np.argmax(np.abs(diff)))
        part_name = ("Night", "Morning", "Afternoon", "Evening")[top_slot // n_classes]
        act_name = labels[top_slot % n_classes]
        direction = "increase" if diff[top_slot] > 0 else "decrease"
        note = f"{part_name} {act_name} ({direction})"
        raw_points.append((d, jsd, day_trusts[d], note))

    # Classify isolated 1-day exceptions vs. sustained multi-day drift
    timeline: list[DailyDriftPoint] = []
    consecutive_high = 0
    for i, (d, jsd, trust, note) in enumerate(raw_points):
        score_100 = round(min(100.0, (jsd / max(0.35, jsd_threshold * 2.0)) * 100.0), 2)
        if trust < min_trust_threshold:
            status = "sensor_degraded"
            consecutive_high = 0
        elif jsd >= jsd_threshold:
            consecutive_high += 1
            # Look ahead/behind streak for accurate exception vs. sustained labeling
            streak_ahead = 0
            for j in range(i + 1, min(len(raw_points), i + persistence_days)):
                if raw_points[j][1] >= jsd_threshold and raw_points[j][2] >= min_trust_threshold:
                    streak_ahead += 1
                else:
                    break
            if consecutive_high >= persistence_days or (consecutive_high + streak_ahead) >= persistence_days:
                status = "sustained_drift"
            else:
                status = "one_day_exception"
        else:
            consecutive_high = 0
            status = "normal"

        timeline.append(
            DailyDriftPoint(
                day=d.isoformat(),
                jsd_score=round(jsd, 4),
                drift_score_0_100=score_100,
                mean_sensor_trust=round(trust, 4),
                status=status,
                dominant_shift_note=note,
            )
        )

    latest = timeline[-1] if timeline else None
    overall = latest.status if latest else "normal"
    latest_score = latest.drift_score_0_100 if latest else 0.0
    return DriftRadarReport(
        baseline_days_count=effective_baseline,
        overall_status=overall,
        latest_drift_score=latest_score,
        timeline=timeline,
    )
