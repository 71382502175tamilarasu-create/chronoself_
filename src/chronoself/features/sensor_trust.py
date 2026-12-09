"""Feature 10: Sensor Trust Intelligence.

Evaluates modality completeness, timestamp continuity, and cross-sensor
consistency so ChronoSelf can attenuate confidence on degraded inputs
instead of confusing missing sensors with behavioural drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from chronoself.data.schema import DatasetSource, SensorModalityQuality


# Modalities genuinely supported by each source. Unsupported modalities are
# treated as N/A rather than missing-sensor faults.
EXPECTED_MODALITIES: dict[DatasetSource, tuple[str, ...]] = {
    DatasetSource.CASAS: ("location", "movement"),
    DatasetSource.EXTRASENSORY: ("location", "movement", "phone", "sleep"),
    DatasetSource.STUDENTLIFE: ("location", "movement", "phone", "sleep"),
    DatasetSource.USER_LOG: ("location", "movement", "phone", "sleep"),
}


@dataclass(frozen=True)
class ModalityObservation:
    """Raw unvalidated sensor summary prior to trust scoring."""

    timestamp_valid: bool = True
    gap_from_prev_minutes: float = 0.0
    location_present: bool = False
    movement_value: Optional[float] = None
    phone_ratio: Optional[float] = None
    sleep_indicator: Optional[float] = None
    unclosed_episode: bool = False


class SensorTrustEvaluator:
    """Computes modality-level reliability and overall trust scores."""

    def __init__(
        self,
        max_expected_gap_minutes: float = 180.0,
        high_movement_conflict_threshold: float = 5.0,
    ) -> None:
        self.max_expected_gap_minutes = max_expected_gap_minutes
        self.high_movement_conflict_threshold = high_movement_conflict_threshold

    def score_observation(
        self,
        dataset: DatasetSource,
        obs: ModalityObservation,
    ) -> SensorModalityQuality:
        """Score a single observation based on expected modalities and consistency."""
        expected = set(EXPECTED_MODALITIES.get(dataset, ("location", "movement")))
        missing_count = 0

        # Location quality
        if "location" in expected:
            loc_q = 1.0 if obs.location_present else 0.0
            if not obs.location_present:
                missing_count += 1
        else:
            loc_q = 1.0

        # Movement quality (present and non-negative)
        if "movement" in expected:
            if obs.movement_value is None or obs.movement_value < 0.0:
                mov_q = 0.0
                missing_count += 1
            else:
                mov_q = 1.0
        else:
            mov_q = 1.0

        # Phone usage quality (present and in [0, 1])
        if "phone" in expected:
            if obs.phone_ratio is None or not (0.0 <= obs.phone_ratio <= 1.0):
                phone_q = 0.0
                missing_count += 1
            else:
                phone_q = 1.0
        else:
            phone_q = 1.0

        # Sleep quality (present and in [0, 1])
        if "sleep" in expected:
            if obs.sleep_indicator is None or not (0.0 <= obs.sleep_indicator <= 1.0):
                sleep_q = 0.0
                missing_count += 1
            else:
                sleep_q = 1.0
        else:
            sleep_q = 1.0

        # Cross-modality consistency check: sleeping=1.0 with intense movement
        consistency_penalty = 0.0
        if (
            obs.sleep_indicator is not None
            and obs.movement_value is not None
            and obs.sleep_indicator >= 0.8
            and obs.movement_value > self.high_movement_conflict_threshold
        ):
            consistency_penalty += 0.25
            mov_q = max(0.0, mov_q - 0.3)
            sleep_q = max(0.0, sleep_q - 0.3)

        # Temporal continuity penalty
        gap_penalty = 0.0
        if obs.gap_from_prev_minutes > self.max_expected_gap_minutes:
            excess = obs.gap_from_prev_minutes - self.max_expected_gap_minutes
            gap_penalty = min(0.35, 0.05 + (excess / (4.0 * self.max_expected_gap_minutes)) * 0.30)

        if obs.unclosed_episode:
            gap_penalty = max(gap_penalty, 0.20)

        expected_scores = []
        if "location" in expected:
            expected_scores.append(loc_q)
        if "movement" in expected:
            expected_scores.append(mov_q)
        if "phone" in expected:
            expected_scores.append(phone_q)
        if "sleep" in expected:
            expected_scores.append(sleep_q)

        base_completeness = sum(expected_scores) / max(1, len(expected_scores))
        overall = max(0.0, min(1.0, base_completeness - consistency_penalty - gap_penalty))

        if not obs.timestamp_valid:
            overall = min(overall, 0.40)

        return SensorModalityQuality(
            timestamp_valid=obs.timestamp_valid,
            location_quality=round(loc_q, 4),
            movement_quality=round(mov_q, 4),
            phone_quality=round(phone_q, 4),
            sleep_quality=round(sleep_q, 4),
            missing_modality_count=missing_count,
            overall_trust_score=round(overall, 4),
        )


def adjust_confidence_with_trust(
    raw_confidence: float,
    overall_trust_score: float,
    min_trust_floor: float = 0.40,
) -> float:
    """
    Attenuate model confidence when input sensor trust is degraded.

    If trust >= min_trust_floor, confidence scales smoothly from 0.7..1.0 of raw;
    below min_trust_floor, confidence drops sharply so abstention triggers cleanly.
    """
    raw = max(0.0, min(1.0, raw_confidence))
    trust = max(0.0, min(1.0, overall_trust_score))
    if trust >= min_trust_floor:
        factor = 0.70 + 0.30 * ((trust - min_trust_floor) / max(1e-6, 1.0 - min_trust_floor))
    else:
        factor = 0.70 * (trust / max(1e-6, min_trust_floor))
    return round(max(0.0, min(1.0, raw * factor)), 4)


def summarize_stream_trust(qualities: Iterable[SensorModalityQuality]) -> dict[str, float]:
    """Compute aggregate dataset/window trust diagnostics."""
    items = list(qualities)
    if not items:
        return {"mean_trust": 0.0, "low_trust_fraction": 1.0, "mean_missing_modalities": 0.0}
    n = len(items)
    mean_trust = sum(q.overall_trust_score for q in items) / n
    low_frac = sum(1 for q in items if q.overall_trust_score < 0.5) / n
    mean_missing = sum(q.missing_modality_count for q in items) / n
    return {
        "mean_trust": round(mean_trust, 4),
        "low_trust_fraction": round(low_frac, 4),
        "mean_missing_modalities": round(mean_missing, 4),
    }
