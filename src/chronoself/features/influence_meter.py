"""Feature 4: Prediction Influence Meter.

Tracks whether displaying a prediction to a user changes their subsequent
observed behaviour. Includes a clearly labeled simulated demonstration mode
and documents real multi-day human trials as future work.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Sequence

from chronoself.db.repository import ChronoSelfRepository


INFLUENCE_NOTE = (
    "Observation comparison only — does not establish causal effect without randomized "
    "multi-day real-user trials (documented as future work when using public passive datasets)."
)


@dataclass(frozen=True)
class InfluenceMeterReport:
    """Summary comparing displayed vs. undisplayed prediction follow-through."""

    displayed_count: int
    undisplayed_count: int
    displayed_match_rate: float | None
    undisplayed_match_rate: float | None
    observed_match_rate_delta: float | None
    is_simulated_demo: bool
    note: str = INFLUENCE_NOTE


def record_and_summarize_influence(
    repo: ChronoSelfRepository,
    user_id: str,
    prediction_id: str,
    was_displayed: bool,
    predicted_activity: str,
    observed_activity: str,
    reaction_delay_minutes: float | None = None,
    consented: bool = True,
    is_simulated_demo: bool = False,
) -> InfluenceMeterReport:
    """Persist one consented influence observation and return updated statistics."""
    repo.log_influence(
        prediction_id=prediction_id,
        user_id=user_id,
        was_displayed=was_displayed,
        predicted_activity=predicted_activity,
        observed_activity=observed_activity,
        reaction_delay_minutes=reaction_delay_minutes,
        consented=consented,
    )
    summary = repo.get_influence_summary(user_id)
    return InfluenceMeterReport(
        displayed_count=int(summary["displayed_count"]),
        undisplayed_count=int(summary["undisplayed_count"]),
        displayed_match_rate=summary["displayed_match_rate"],
        undisplayed_match_rate=summary["undisplayed_match_rate"],
        observed_match_rate_delta=summary["observed_match_rate_delta"],
        is_simulated_demo=is_simulated_demo,
    )


def run_simulated_influence_demonstration(
    repo: ChronoSelfRepository,
    user_id: str,
    activities: Sequence[str],
    n_trials: int = 20,
    seed: int = 42,
) -> InfluenceMeterReport:
    """
    Generate a clearly marked interactive demonstration when live multi-day
    user trial logs are unavailable.
    """
    rng = random.Random(seed)
    choices = list(activities) or ["Study", "Exercise", "Relax", "Lunch"]
    for i in range(n_trials):
        pred = rng.choice(choices)
        displayed = (i % 2 == 0)
        # In the demo harness, displayed predictions have a higher follow-through rate
        follow_prob = 0.78 if displayed else 0.55
        if rng.random() < follow_prob:
            obs = pred
        else:
            obs = rng.choice([c for c in choices if c != pred] or choices)
        repo.log_influence(
            prediction_id=f"sim_inf_{i:03d}",
            user_id=user_id,
            was_displayed=displayed,
            predicted_activity=pred,
            observed_activity=obs,
            reaction_delay_minutes=round(rng.uniform(1.0, 10.0), 1) if displayed else None,
            consented=True,
        )
    summary = repo.get_influence_summary(user_id)
    return InfluenceMeterReport(
        displayed_count=int(summary["displayed_count"]),
        undisplayed_count=int(summary["undisplayed_count"]),
        displayed_match_rate=summary["displayed_match_rate"],
        undisplayed_match_rate=summary["undisplayed_match_rate"],
        observed_match_rate_delta=summary["observed_match_rate_delta"],
        is_simulated_demo=True,
    )
