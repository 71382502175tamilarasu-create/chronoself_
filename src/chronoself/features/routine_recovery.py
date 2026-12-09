"""Feature 9: Routine Recovery Intelligence.

Learns normal anchor timings for daily activities, detects schedule disruptions
(e.g., waking up 2 hours late), and estimates downstream delayed/skipped/on-time
effects plus a Routine Recovery Index (0-100). Never used for medical assessment.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence
import numpy as np

from chronoself.data.schema import CanonicalEvent


@dataclass(frozen=True)
class ActivityRecoveryItem:
    """Estimated disruption effect on one upcoming normal activity."""

    activity_label: str
    usual_start_hour: float
    estimated_start_hour: float
    shift_minutes: float
    impact_status: str  # "delayed", "skipped", "on_time"


@dataclass(frozen=True)
class RoutineRecoveryReport:
    """Routine recovery forecast following an unexpected schedule disruption."""

    disrupted_activity: str
    disruption_delay_minutes: float
    estimated_recovery_hours: float
    routine_recovery_index: float  # 0 (major disruption) .. 100 (minimal/fast recovery)
    affected_activities: list[ActivityRecoveryItem]
    note: str = (
        "Statistical schedule-recovery estimate based on historical timing variance; "
        "not a medical or psychological assessment."
    )


def learn_normal_routine_anchors(
    events: Sequence[CanonicalEvent],
) -> list[dict[str, float | str]]:
    """Compute typical start hour, duration, and timing std per activity from history."""
    by_act_hour: dict[str, list[float]] = defaultdict(list)
    by_act_dur: dict[str, list[float]] = defaultdict(list)
    for ev in events:
        hr = ev.start_time.hour + ev.start_time.minute / 60.0
        by_act_hour[ev.activity_label].append(hr)
        by_act_dur[ev.activity_label].append(ev.duration_minutes)

    anchors = []
    for label, hrs in by_act_hour.items():
        if len(hrs) < 1:
            continue
        anchors.append(
            {
                "activity_label": label,
                "usual_start_hour": float(np.median(hrs)),
                "usual_duration_min": float(np.median(by_act_dur[label])),
                "flexibility_min": float(max(15.0, np.std(hrs) * 60.0)),
                "count": len(hrs),
            }
        )
    return sorted(anchors, key=lambda a: float(a["usual_start_hour"]))


def estimate_routine_recovery(
    historical_events: Sequence[CanonicalEvent],
    disrupted_activity: str,
    actual_start_hour: float,
    decay_rate_per_hour: float = 0.25,
) -> RoutineRecoveryReport:
    """
    Estimate downstream delays/skips and time to return to normal schedule
    after `disrupted_activity` starts at `actual_start_hour`.
    """
    anchors = learn_normal_routine_anchors(historical_events)
    if not anchors:
        return RoutineRecoveryReport(
            disrupted_activity=disrupted_activity,
            disruption_delay_minutes=0.0,
            estimated_recovery_hours=0.0,
            routine_recovery_index=100.0,
            affected_activities=[],
        )

    match = next((a for a in anchors if a["activity_label"] == disrupted_activity), anchors[0])
    delay_hours = max(0.0, actual_start_hour - float(match["usual_start_hour"]))
    delay_minutes = delay_hours * 60.0

    # Downstream activities occurring after usual_start_hour absorb exponentially decaying slack
    items: list[ActivityRecoveryItem] = []
    max_shift_seen = delay_minutes
    recovery_hours = 0.0

    for idx, anc in enumerate(anchors):
        u_hr = float(anc["usual_start_hour"])
        if u_hr < float(match["usual_start_hour"]):
            continue
        elapsed_since_disruption = max(0.0, u_hr - float(match["usual_start_hour"]))
        # Natural schedule slack absorbs ~decay_rate_per_hour of the delay each hour
        absorbed = elapsed_since_disruption * decay_rate_per_hour * 60.0
        remaining_shift = max(0.0, delay_minutes - absorbed)

        flex = float(anc["flexibility_min"])
        if remaining_shift <= 10.0:
            status = "on_time"
            est_hr = u_hr
        elif remaining_shift > max(90.0, 2.5 * flex) and idx < len(anchors) - 1:
            # Large collision with next anchor often compresses/skips discretionary middle block
            status = "skipped"
            est_hr = u_hr
        else:
            status = "delayed"
            est_hr = min(23.95, u_hr + remaining_shift / 60.0)
            recovery_hours = max(recovery_hours, elapsed_since_disruption + remaining_shift / 60.0)

        items.append(
            ActivityRecoveryItem(
                activity_label=str(anc["activity_label"]),
                usual_start_hour=round(u_hr, 2),
                estimated_start_hour=round(est_hr, 2),
                shift_minutes=round(remaining_shift, 1),
                impact_status=status,
            )
        )

    if delay_minutes > 10.0 and recovery_hours == 0.0:
        recovery_hours = delay_hours / max(0.1, decay_rate_per_hour)

    skipped_count = sum(1 for x in items if x.impact_status == "skipped")
    delayed_count = sum(1 for x in items if x.impact_status == "delayed")
    penalty = min(100.0, (max_shift_seen / 180.0) * 45.0 + skipped_count * 20.0 + delayed_count * 10.0)
    recovery_index = round(max(0.0, 100.0 - penalty), 2)

    return RoutineRecoveryReport(
        disrupted_activity=str(match["activity_label"]),
        disruption_delay_minutes=round(delay_minutes, 1),
        estimated_recovery_hours=round(recovery_hours, 2),
        routine_recovery_index=recovery_index,
        affected_activities=items,
    )
