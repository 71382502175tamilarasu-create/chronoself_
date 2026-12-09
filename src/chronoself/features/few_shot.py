"""Feature 11: Few-Shot Personalization Engine.

Pretrains a general ThreeClockModel on source users and evaluates strictly
causal target-user adaptation using 0 (general), 1, 3, 7, and 14 days of
target-user observations without leaking future test days.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import timedelta
from typing import Sequence

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import ActivityVocabulary, NumericalFeatureScaler, events_to_dataframe
from chronoself.data.schema import CanonicalEvent
from chronoself.data.windowing import CONTINUOUS_FEATURE_DIM, build_three_clock_samples
from chronoself.models.three_clock import ThreeClockModel
from chronoself.training.evaluator import EvaluationReport, compute_metrics
from chronoself.training.trainer import predict_samples, train_model


@dataclass(frozen=True)
class FewShotCurvePoint:
    """Performance comparison at a specific personal history horizon."""

    adaptation_days: int
    general_accuracy: float
    personalized_accuracy: float
    general_macro_f1: float
    personalized_macro_f1: float
    personalized_start_mae: float


def evaluate_few_shot_personalization(
    source_events: Sequence[CanonicalEvent],
    target_events: Sequence[CanonicalEvent],
    config: ChronoSelfConfig,
    day_horizons: tuple[int, ...] = (1, 3, 7, 14),
    pretrain_epochs: int = 8,
    adapt_epochs: int = 6,
    hidden_dim: int = 32,
) -> list[FewShotCurvePoint]:
    """
    Pretrain on `source_events`, hold out the tail of `target_events` as a
    strict future test set, and adapt on prefixes of 1, 3, 7, and 14 days.
    """
    ordered_source = sorted(source_events, key=lambda e: e.start_time)
    ordered_target = sorted(target_events, key=lambda e: e.start_time)
    if len(ordered_source) < 8 or len(ordered_target) < 8:
        raise ValueError("Need sufficient source and target events for few-shot evaluation")

    # Reserve the final 25% of target_events strictly for unseen future testing
    split_idx = max(4, int(len(ordered_target) * 0.75))
    adapt_pool = ordered_target[:split_idx]
    test_pool = ordered_target[split_idx:]
    if len(test_pool) < 2:
        raise ValueError("Insufficient target test tail events")

    vocab = ActivityVocabulary().fit(ordered_source)
    scaler = NumericalFeatureScaler().fit(events_to_dataframe(ordered_source, vocab))

    src_samples = build_three_clock_samples(ordered_source, ordered_source, vocab, scaler, config)
    test_samples = build_three_clock_samples(test_pool, ordered_target, vocab, scaler, config)
    if len(src_samples) == 0 or len(test_samples) == 0:
        raise ValueError("Unable to construct samples for few-shot experiment")

    max_len = max(128, config.hourly_window_steps + 4)
    base_model = ThreeClockModel(
        num_classes=vocab.size,
        cont_dim=CONTINUOUS_FEATURE_DIM,
        hidden_dim=hidden_dim,
        max_hourly_len=max_len,
    )
    train_model(base_model, src_samples, epochs=pretrain_epochs, lr=1e-3)

    gen_preds = predict_samples(base_model, test_samples)
    gen_report: EvaluationReport = compute_metrics(
        "general_zero_shot",
        gen_preds["probs"],
        gen_preds["pred_ids"],
        gen_preds["start_offset_min"],
        gen_preds["duration_min"],
        test_samples,
    )

    t0 = adapt_pool[0].start_time
    curve: list[FewShotCurvePoint] = []
    for days in day_horizons:
        cutoff = t0 + timedelta(days=days)
        prefix = [e for e in adapt_pool if e.start_time <= cutoff]
        if len(prefix) < 2:
            prefix = adapt_pool[:2]

        adapt_samples = build_three_clock_samples(prefix, prefix, vocab, scaler, config)
        if len(adapt_samples) == 0:
            curve.append(
                FewShotCurvePoint(
                    adaptation_days=days,
                    general_accuracy=gen_report.accuracy,
                    personalized_accuracy=gen_report.accuracy,
                    general_macro_f1=gen_report.macro_f1,
                    personalized_macro_f1=gen_report.macro_f1,
                    personalized_start_mae=gen_report.start_mae_minutes,
                )
            )
            continue

        adapted_model = copy.deepcopy(base_model)
        train_model(adapted_model, adapt_samples, epochs=adapt_epochs, lr=5e-4)
        p_preds = predict_samples(adapted_model, test_samples)
        p_report = compute_metrics(
            f"few_shot_{days}d",
            p_preds["probs"],
            p_preds["pred_ids"],
            p_preds["start_offset_min"],
            p_preds["duration_min"],
            test_samples,
        )
        curve.append(
            FewShotCurvePoint(
                adaptation_days=days,
                general_accuracy=gen_report.accuracy,
                personalized_accuracy=p_report.accuracy,
                general_macro_f1=gen_report.macro_f1,
                personalized_macro_f1=p_report.macro_f1,
                personalized_start_mae=p_report.start_mae_minutes,
            )
        )
    return curve
