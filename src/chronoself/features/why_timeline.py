"""Feature 6: Why Timeline (Clock Attention & Input Saliency Attribution).

Surfaces which past activities, time-of-day priors, and temporal clocks
contributed most to a prediction. Explicitly states that attention/saliency
scores are associative explanations, not definitive causal proof.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import numpy as np
import torch

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import ActivityVocabulary
from chronoself.data.windowing import ThreeClockSampleSet
from chronoself.models.three_clock import ThreeClockModel


EXPLANATION_NOTE = (
    "Attention weights and gradient attributions reflect associative model focus, "
    "not definitive causal explanations."
)


@dataclass(frozen=True)
class TimelineContributor:
    """Single historical slot/event ranked by attribution score."""

    clock_branch: str
    relative_time_label: str
    activity_label: str
    contribution_score: float


@dataclass(frozen=True)
class WhyTimelineExplanation:
    """Complete interpretability payload for one prediction."""

    predicted_activity: str
    clock_importance: dict[str, float]
    top_contributors: list[TimelineContributor]
    explanation_note: str = EXPLANATION_NOTE


def explain_prediction(
    model: ThreeClockModel,
    samples: ThreeClockSampleSet,
    sample_index: int,
    vocab: ActivityVocabulary,
    config: ChronoSelfConfig,
    top_k: int = 5,
) -> WhyTimelineExplanation:
    """
    Compute Three-Clock branch attention weights and gradient x input saliency
    over historical Hourly, Daily, and Weekly slots for a single sample.
    """
    model.eval()
    h_id = torch.tensor(samples.hourly_act_ids[sample_index : sample_index + 1], dtype=torch.long)
    h_f = torch.tensor(samples.hourly_feats[sample_index : sample_index + 1], dtype=torch.float32, requires_grad=True)
    d_id = torch.tensor(samples.daily_act_ids[sample_index : sample_index + 1], dtype=torch.long)
    d_f = torch.tensor(samples.daily_feats[sample_index : sample_index + 1], dtype=torch.float32, requires_grad=True)
    w_id = torch.tensor(samples.weekly_act_ids[sample_index : sample_index + 1], dtype=torch.long)
    w_f = torch.tensor(samples.weekly_feats[sample_index : sample_index + 1], dtype=torch.float32, requires_grad=True)

    out = model(h_id, h_f, d_id, d_f, w_id, w_f)
    pred_id = int(torch.argmax(out.activity_logits, dim=-1).item())
    target_logit = out.activity_logits[0, pred_id]
    model.zero_grad()
    target_logit.backward()

    cw = (
        out.clock_weights[0].detach().cpu().numpy()
        if out.clock_weights is not None
        else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    clock_importance = {
        "hourly_clock": round(float(cw[0]), 4),
        "daily_clock": round(float(cw[1]), 4),
        "weekly_clock": round(float(cw[2]), 4),
    }

    contributors: list[TimelineContributor] = []
    anchor = samples.anchor_timestamps[sample_index]

    # Hourly contributors
    h_sal = (h_f.grad[0] * h_f[0]).abs().sum(dim=-1).detach().cpu().numpy()
    L_H = h_id.size(1)
    for step in range(L_H):
        aid = int(h_id[0, step].item())
        if aid == 0 and float(samples.hourly_feats[sample_index, step, 14]) == 0.0:
            continue
        t_slot = anchor - timedelta(minutes=config.slot_minutes * (L_H - 1 - step))
        contributors.append(
            TimelineContributor(
                clock_branch="hourly",
                relative_time_label=t_slot.strftime("%Y-%m-%d %H:%M UTC"),
                activity_label=vocab.decode(aid),
                contribution_score=float(h_sal[step]) * max(0.05, float(cw[0])),
            )
        )

    # Daily contributors
    d_sal = (d_f.grad[0] * d_f[0]).abs().sum(dim=-1).detach().cpu().numpy()
    L_D = d_id.size(1)
    for d_idx in range(L_D):
        aid = int(d_id[0, d_idx].item())
        if aid == 0 and float(samples.daily_feats[sample_index, d_idx, 14]) == 0.0:
            continue
        days_back = L_D - d_idx
        contributors.append(
            TimelineContributor(
                clock_branch="daily",
                relative_time_label=f"{days_back}d ago (same time-of-day)",
                activity_label=vocab.decode(aid),
                contribution_score=float(d_sal[d_idx]) * max(0.05, float(cw[1])),
            )
        )

    # Weekly contributors
    w_sal = (w_f.grad[0] * w_f[0]).abs().sum(dim=-1).detach().cpu().numpy()
    L_W = w_id.size(1)
    for w_idx in range(L_W):
        aid = int(w_id[0, w_idx].item())
        if aid == 0 and float(samples.weekly_feats[sample_index, w_idx, 14]) == 0.0:
            continue
        weeks_back = L_W - w_idx
        contributors.append(
            TimelineContributor(
                clock_branch="weekly",
                relative_time_label=f"{weeks_back}w ago (same weekday)",
                activity_label=vocab.decode(aid),
                contribution_score=float(w_sal[w_idx]) * max(0.05, float(cw[2])),
            )
        )

    # Normalize contribution scores to sum to 1.0
    total_sal = sum(c.contribution_score for c in contributors)
    ranked = sorted(contributors, key=lambda c: c.contribution_score, reverse=True)[:top_k]
    if total_sal > 1e-8:
        ranked = [
            TimelineContributor(
                clock_branch=c.clock_branch,
                relative_time_label=c.relative_time_label,
                activity_label=c.activity_label,
                contribution_score=round(c.contribution_score / total_sal, 4),
            )
            for c in ranked
        ]

    return WhyTimelineExplanation(
        predicted_activity=vocab.decode(pred_id),
        clock_importance=clock_importance,
        top_contributors=ranked,
        explanation_note=EXPLANATION_NOTE,
    )
