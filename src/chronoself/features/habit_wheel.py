"""Feature 7: Habit Fingerprint Wheel (24-Hour Polar Behaviour Profile)."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

from chronoself.data.schema import CanonicalEvent
from chronoself.features.drift_radar import analyze_routine_drift


@dataclass(frozen=True)
class HabitWheelSlice:
    """One hourly sector of the 24-hour Habit Fingerprint Wheel."""

    hour: int
    dominant_activity: str
    regularity_score: float       # 0..100 (dominant activity share)
    uncertainty_score: float      # 0..100 (100 - regularity, weighted by low sensor trust)
    drift_intensity: float        # 0..100
    repeated_activities: list[str]
    event_count: int


def build_habit_fingerprint_wheel(events: Sequence[CanonicalEvent]) -> list[HabitWheelSlice]:
    """Compute all 24 hourly polar wedges from historical events."""
    by_hour: dict[int, list[CanonicalEvent]] = defaultdict(list)
    for ev in events:
        by_hour[ev.start_time.hour].append(ev)

    drift_report = analyze_routine_drift(events)
    global_drift = drift_report.latest_drift_score

    slices: list[HabitWheelSlice] = []
    for hour in range(24):
        items = by_hour[hour]
        if not items:
            slices.append(
                HabitWheelSlice(
                    hour=hour,
                    dominant_activity="No Data",
                    regularity_score=0.0,
                    uncertainty_score=100.0,
                    drift_intensity=0.0,
                    repeated_activities=[],
                    event_count=0,
                )
            )
            continue

        counts = Counter(e.activity_label for e in items)
        dom_label, dom_count = counts.most_common(1)[0]
        regularity = (dom_count / len(items)) * 100.0
        mean_trust = sum(e.sensor_trust.overall_trust_score for e in items) / len(items)
        uncertainty = max(0.0, min(100.0, 100.0 - regularity * mean_trust))
        repeated = [lbl for lbl, cnt in counts.most_common(3) if cnt >= 2] or [dom_label]

        slices.append(
            HabitWheelSlice(
                hour=hour,
                dominant_activity=dom_label,
                regularity_score=round(regularity, 2),
                uncertainty_score=round(uncertainty, 2),
                drift_intensity=round(global_drift, 2),
                repeated_activities=repeated,
                event_count=len(items),
            )
        )
    return slices
