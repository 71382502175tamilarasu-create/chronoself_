"""Evaluation metrics, 5-model benchmark runner, and 7-way Three-Clock ablation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from chronoself.data.windowing import CONTINUOUS_FEATURE_DIM, ThreeClockSampleSet
from chronoself.models.backbones import SingleClockPredictor
from chronoself.models.baselines import SameTimeYesterdayBaseline, TimeSlotFrequencyBaseline
from chronoself.models.three_clock import ThreeClockModel
from chronoself.training.trainer import predict_samples, train_model


@dataclass
class EvaluationReport:
    """Standardized metrics required across all models and ablations."""

    model_name: str
    accuracy: float
    macro_f1: float
    start_mae_minutes: float
    duration_mae_minutes: float
    ece: float
    brier_score: float
    sample_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over confidence bins."""
    if len(y_true) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def multiclass_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multi-class Brier score."""
    if len(y_true) == 0:
        return 0.0
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_metrics(
    model_name: str,
    probs: np.ndarray,
    pred_ids: np.ndarray,
    pred_start_min: np.ndarray,
    pred_dur_min: np.ndarray,
    samples: ThreeClockSampleSet,
) -> EvaluationReport:
    """Compute all required classification, timing, and calibration metrics."""
    y_true = samples.target_activity_id
    acc = float(accuracy_score(y_true, pred_ids))
    macro_f1 = float(f1_score(y_true, pred_ids, average="macro", zero_division=0))
    start_mae = float(np.mean(np.abs(pred_start_min - samples.target_start_offset_min)))
    dur_mae = float(np.mean(np.abs(pred_dur_min - samples.target_duration_min)))
    ece = expected_calibration_error(probs, y_true)
    brier = multiclass_brier_score(probs, y_true)

    return EvaluationReport(
        model_name=model_name,
        accuracy=round(acc, 4),
        macro_f1=round(macro_f1, 4),
        start_mae_minutes=round(start_mae, 4),
        duration_mae_minutes=round(dur_mae, 4),
        ece=round(ece, 4),
        brier_score=round(brier, 4),
        sample_count=len(samples),
    )


def run_model_comparison_suite(
    train_samples: ThreeClockSampleSet,
    val_samples: ThreeClockSampleSet,
    test_samples: ThreeClockSampleSet,
    num_classes: int,
    hidden_dim: int = 48,
    epochs: int = 15,
    batch_size: int = 64,
    seed: int = 42,
) -> list[EvaluationReport]:
    """
    Train and evaluate baselines, LSTM, GRU, TCN, Transformer, and Three-Clock
    on identical chronological splits.
    """
    reports: list[EvaluationReport] = []

    # 1. Deterministic baselines
    for name, baseline in (
        ("baseline_same_time_yesterday", SameTimeYesterdayBaseline(num_classes)),
        ("baseline_time_slot_mode", TimeSlotFrequencyBaseline(num_classes)),
    ):
        baseline.fit(train_samples)
        b_pred = baseline.predict(test_samples)
        reports.append(
            compute_metrics(
                name,
                b_pred.activity_probs,
                b_pred.pred_activity_ids,
                b_pred.pred_start_offset_min,
                b_pred.pred_duration_min,
                test_samples,
            )
        )

    # 2. Four sequence backbones
    max_len = max(128, int(train_samples.hourly_act_ids.shape[1]) + 4)
    for arch in ("lstm", "gru", "tcn", "transformer"):
        model = SingleClockPredictor(
            arch_name=arch,
            num_classes=num_classes,
            cont_dim=CONTINUOUS_FEATURE_DIM,
            hidden_dim=hidden_dim,
            max_len=max_len,
        )
        train_model(model, train_samples, val_samples, epochs=epochs, batch_size=batch_size, seed=seed)
        preds = predict_samples(model, test_samples)
        reports.append(
            compute_metrics(
                arch,
                preds["probs"],
                preds["pred_ids"],
                preds["start_offset_min"],
                preds["duration_min"],
                test_samples,
            )
        )

    # 3. Proposed Three-Clock Architecture
    tc_model = ThreeClockModel(
        num_classes=num_classes,
        cont_dim=CONTINUOUS_FEATURE_DIM,
        hidden_dim=hidden_dim,
        active_clocks=("hourly", "daily", "weekly"),
        max_hourly_len=max_len,
    )
    train_model(tc_model, train_samples, val_samples, epochs=epochs, seed=seed)
    tc_preds = predict_samples(tc_model, test_samples)
    reports.append(
        compute_metrics(
            "three_clock",
            tc_preds["probs"],
            tc_preds["pred_ids"],
            tc_preds["start_offset_min"],
            tc_preds["duration_min"],
            test_samples,
        )
    )
    return reports


ABLATION_CONFIGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ablation_hourly_only", ("hourly",)),
    ("ablation_daily_only", ("daily",)),
    ("ablation_weekly_only", ("weekly",)),
    ("ablation_hourly_daily", ("hourly", "daily")),
    ("ablation_hourly_weekly", ("hourly", "weekly")),
    ("ablation_daily_weekly", ("daily", "weekly")),
    ("ablation_full_three_clock", ("hourly", "daily", "weekly")),
)


def run_three_clock_ablation(
    train_samples: ThreeClockSampleSet,
    val_samples: ThreeClockSampleSet,
    test_samples: ThreeClockSampleSet,
    num_classes: int,
    hidden_dim: int = 48,
    epochs: int = 15,
    batch_size: int = 64,
    seed: int = 42,
) -> list[EvaluationReport]:
    """Run all 7 Three-Clock branch combinations on identical splits."""
    max_len = max(128, int(train_samples.hourly_act_ids.shape[1]) + 4)
    reports: list[EvaluationReport] = []
    for label, clocks in ABLATION_CONFIGS:
        model = ThreeClockModel(
            num_classes=num_classes,
            cont_dim=CONTINUOUS_FEATURE_DIM,
            hidden_dim=hidden_dim,
            active_clocks=clocks,
            max_hourly_len=max_len,
        )
        train_model(model, train_samples, val_samples, epochs=epochs, batch_size=batch_size, seed=seed)
        preds = predict_samples(model, test_samples)
        reports.append(
            compute_metrics(
                label,
                preds["probs"],
                preds["pred_ids"],
                preds["start_offset_min"],
                preds["duration_min"],
                test_samples,
            )
        )
    return reports
