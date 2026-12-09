"""Feature 1: Predictability Score, Temperature Scaling Calibration & Abstention."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn

from chronoself.data.schema import PredictabilityBand
from chronoself.features.sensor_trust import adjust_confidence_with_trust


@dataclass(frozen=True)
class PredictabilityAssessment:
    """Self-aware confidence & abstention result for one prediction."""

    raw_confidence: float
    trust_adjusted_confidence: float
    entropy_normalized: float
    predictability_score: float
    band: PredictabilityBand
    abstain: bool
    display_label: str


def fit_temperature_scaler(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    max_iter: int = 100,
) -> float:
    """Optimize scalar temperature T > 0 on validation logits to minimize NLL."""
    if len(val_targets) == 0:
        return 1.0
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    targets_t = torch.tensor(val_targets, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)
    ce = nn.CrossEntropyLoss()

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.5, 5.0)
        loss = ce(logits_t / temp, targets_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    temp_val = float(torch.exp(log_temp).clamp(0.5, 5.0).item())
    return round(temp_val, 4)


def assess_predictability(
    probs: np.ndarray,
    predicted_label: str,
    sensor_trust_score: float = 1.0,
    abstention_threshold: float = 0.55,
    min_trust_floor: float = 0.40,
) -> PredictabilityAssessment:
    """
    Combine calibrated max probability, normalized predictive entropy, and
    Sensor Trust Intelligence into a 0-100 Predictability Score and abstention flag.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0)
    p = p / p.sum()
    num_classes = len(p)

    raw_conf = float(np.max(p))
    entropy = float(-np.sum(p * np.log(p)))
    max_entropy = math.log(max(2, num_classes))
    norm_entropy = min(1.0, max(0.0, entropy / max_entropy))

    trust_adj = adjust_confidence_with_trust(
        raw_confidence=raw_conf,
        overall_trust_score=sensor_trust_score,
        min_trust_floor=min_trust_floor,
    )
    certainty_component = 0.65 * trust_adj + 0.35 * (1.0 - norm_entropy) * sensor_trust_score
    score = round(max(0.0, min(100.0, certainty_component * 100.0)), 2)

    if score >= 75.0:
        band = PredictabilityBand.HIGH
    elif score >= 50.0:
        band = PredictabilityBand.MEDIUM
    else:
        band = PredictabilityBand.LOW

    abstain = trust_adj < abstention_threshold
    display = "I am not sure" if abstain else predicted_label

    return PredictabilityAssessment(
        raw_confidence=round(raw_conf, 4),
        trust_adjusted_confidence=round(trust_adj, 4),
        entropy_normalized=round(norm_entropy, 4),
        predictability_score=score,
        band=band,
        abstain=abstain,
        display_label=display,
    )


def compute_selective_risk_coverage(
    probs: np.ndarray,
    y_true: np.ndarray,
    thresholds: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
) -> list[dict[str, float]]:
    """Measure coverage vs. accuracy on accepted predictions when abstaining below threshold."""
    if len(y_true) == 0:
        return []
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    results: list[dict[str, float]] = []
    for thr in thresholds:
        mask = confs >= thr
        cov = float(np.mean(mask))
        acc = float(np.mean(preds[mask] == y_true[mask])) if np.any(mask) else 1.0
        results.append(
            {
                "threshold": float(thr),
                "coverage": round(cov, 4),
                "selective_accuracy": round(acc, 4),
                "abstained_fraction": round(1.0 - cov, 4),
            }
        )
    return results


def summarize_hourly_predictability(
    probs: np.ndarray,
    hours: list[int],
    trust_scores: np.ndarray,
    abstention_threshold: float = 0.55,
) -> list[dict[str, object]]:
    """Aggregate average Predictability Score and uncertain periods across 24 hours."""
    by_hour: dict[int, list[PredictabilityAssessment]] = {h: [] for h in range(24)}
    for idx, hr in enumerate(hours):
        a = assess_predictability(
            probs[idx],
            predicted_label="activity",
            sensor_trust_score=float(trust_scores[idx]),
            abstention_threshold=abstention_threshold,
        )
        by_hour[hr % 24].append(a)

    summary = []
    for h in range(24):
        items = by_hour[h]
        if not items:
            summary.append(
                {
                    "hour": h,
                    "mean_predictability_score": 0.0,
                    "band": PredictabilityBand.LOW.value,
                    "abstention_rate": 1.0,
                    "sample_count": 0,
                }
            )
            continue
        mean_score = sum(x.predictability_score for x in items) / len(items)
        abst_rate = sum(1 for x in items if x.abstain) / len(items)
        band = (
            PredictabilityBand.HIGH.value
            if mean_score >= 75.0
            else PredictabilityBand.MEDIUM.value if mean_score >= 50.0 else PredictabilityBand.LOW.value
        )
        summary.append(
            {
                "hour": h,
                "mean_predictability_score": round(mean_score, 2),
                "band": band,
                "abstention_rate": round(abst_rate, 4),
                "sample_count": len(items),
            }
        )
    return summary
