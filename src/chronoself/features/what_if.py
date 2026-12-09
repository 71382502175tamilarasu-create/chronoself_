"""Feature 3: What-If Time Machine (Counterfactual Sequence Simulator).

Simulates how downstream activity predictions may shift when an earlier event
is perturbed (e.g. sleeping 2 hours later). Explicitly marked as an associative
model simulation rather than proven causal effect.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Sequence
import torch

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import ActivityVocabulary, NumericalFeatureScaler
from chronoself.data.schema import CanonicalEvent
from chronoself.data.windowing import build_three_clock_samples
from chronoself.models.three_clock import ThreeClockModel
from chronoself.training.trainer import predict_samples


SIMULATION_DISCLAIMER = (
    "MODEL SIMULATION ONLY: Counterfactual rollout reflects learned temporal associations "
    "in historical sequences and is NOT a proven causal effect."
)


@dataclass(frozen=True)
class WhatIfComparison:
    """Side-by-side baseline vs. counterfactual model simulation."""

    perturbation_description: str
    baseline_activity: str
    baseline_start_offset_minutes: float
    baseline_duration_minutes: float
    baseline_confidence: float

    simulated_activity: str
    simulated_start_offset_minutes: float
    simulated_duration_minutes: float
    simulated_confidence: float

    start_shift_minutes: float
    duration_shift_minutes: float
    activity_changed: bool
    is_simulation: bool = True
    disclaimer: str = SIMULATION_DISCLAIMER


def simulate_what_if(
    model: ThreeClockModel,
    events: Sequence[CanonicalEvent],
    vocab: ActivityVocabulary,
    scaler: NumericalFeatureScaler,
    config: ChronoSelfConfig,
    target_event_id: str | None = None,
    shift_minutes: float = 120.0,
    replacement_activity: str | None = None,
    temperature: float = 1.0,
) -> WhatIfComparison:
    """
    Clone recent history, perturb the selected (or latest) event, and compare
    baseline vs. perturbed model predictions on the next transition.
    """
    ordered = sorted(events, key=lambda e: e.start_time)
    if len(ordered) < 2:
        raise ValueError("Need at least 2 events to run a What-If simulation")

    # Use last 2 events to form an evaluation anchor at ordered[-2].end_time -> ordered[-1]
    # or append a synthetic anchor window from ordered[-1]
    anchor_pair = ordered[-2:]
    base_samples = build_three_clock_samples(anchor_pair, ordered, vocab, scaler, config)
    if len(base_samples) == 0:
        raise ValueError("Unable to construct baseline window for What-If simulation")

    base_out = predict_samples(model, base_samples, temperature=temperature)
    base_id = int(base_out["pred_ids"][0])
    base_act = vocab.decode(base_id)
    base_conf = float(base_out["probs"][0, base_id])
    base_start = float(base_out["start_offset_min"][0])
    base_dur = float(base_out["duration_min"][0])

    # Apply counterfactual perturbation to target_event_id (default: ordered[-2])
    chosen_id = target_event_id or ordered[-2].event_id
    perturbed_events: list[CanonicalEvent] = []
    desc_parts = []
    for ev in ordered:
        if ev.event_id == chosen_id:
            delta = timedelta(minutes=shift_minutes)
            new_label = replacement_activity if replacement_activity else ev.activity_label
            perturbed_events.append(
                ev.model_copy(
                    update={
                        "start_time": ev.start_time + delta,
                        "end_time": ev.end_time + delta,
                        "activity_label": new_label,
                    }
                )
            )
            desc_parts.append(
                f"Perturbed '{ev.activity_label}' ({ev.event_id}) by {shift_minutes:+.0f} min"
                + (f" -> '{new_label}'" if replacement_activity else "")
            )
        else:
            perturbed_events.append(ev)

    if not desc_parts:
        raise ValueError(f"Event ID '{chosen_id}' not found in history")

    perturbed_sorted = sorted(perturbed_events, key=lambda e: e.start_time)
    sim_anchor_pair = [ev for ev in perturbed_sorted if ev.event_id == chosen_id]
    # Ensure a second event follows the perturbed event for build_three_clock_samples
    idx_chosen = perturbed_sorted.index(sim_anchor_pair[0])
    if idx_chosen + 1 < len(perturbed_sorted):
        pair_for_sim = perturbed_sorted[idx_chosen : idx_chosen + 2]
    else:
        pair_for_sim = perturbed_sorted[-2:]

    sim_samples = build_three_clock_samples(pair_for_sim, perturbed_sorted, vocab, scaler, config)
    sim_out = predict_samples(model, sim_samples, temperature=temperature)
    sim_id = int(sim_out["pred_ids"][0])
    sim_act = vocab.decode(sim_id)
    sim_conf = float(sim_out["probs"][0, sim_id])
    sim_start = float(sim_out["start_offset_min"][0])
    sim_dur = float(sim_out["duration_min"][0])

    return WhatIfComparison(
        perturbation_description="; ".join(desc_parts),
        baseline_activity=base_act,
        baseline_start_offset_minutes=round(base_start, 2),
        baseline_duration_minutes=round(base_dur, 2),
        baseline_confidence=round(base_conf, 4),
        simulated_activity=sim_act,
        simulated_start_offset_minutes=round(sim_start, 2),
        simulated_duration_minutes=round(sim_dur, 2),
        simulated_confidence=round(sim_conf, 4),
        start_shift_minutes=round(sim_start - base_start, 2),
        duration_shift_minutes=round(sim_dur - base_dur, 2),
        activity_changed=(sim_act != base_act),
        is_simulation=True,
        disclaimer=SIMULATION_DISCLAIMER,
    )
