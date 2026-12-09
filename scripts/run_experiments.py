"""Reproducible Experiment Runner for ChronoSelf.

Runs all core benchmarks, 7-way Three-Clock ablations, and Section 14
advanced research experiments on real public datasets (--casas / --extrasensory /
--studentlife) or an explicitly labeled synthetic verification sequence (--demo-data),
saving exact observed outputs to JSON without fabricating any numbers.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import tempfile
import numpy as np

from chronoself.config import ChronoSelfConfig
from chronoself.data.loaders import (
    CASAS_SHARED_ACTIVITY_MAP,
    load_casas_file,
    load_extrasensory_csv,
    load_studentlife_dir,
)
from chronoself.data.preprocessing import (
    ActivityVocabulary,
    NumericalFeatureScaler,
    clean_and_deduplicate,
    events_to_dataframe,
)
from chronoself.data.schema import (
    CanonicalEvent,
    DatasetSource,
    PredictabilityBand,
    PredictionRecord,
    SensorModalityQuality,
)
from chronoself.data.splits import compute_chronological_split, partition_events
from chronoself.data.windowing import CONTINUOUS_FEATURE_DIM, build_three_clock_samples
from chronoself.db.repository import ChronoSelfRepository
from chronoself.features.drift_radar import analyze_routine_drift
from chronoself.features.expiry_reforecast import evaluate_and_reforecast
from chronoself.features.few_shot import evaluate_few_shot_personalization
from chronoself.features.predictability import (
    assess_predictability,
    compute_selective_risk_coverage,
    fit_temperature_scaler,
)
from chronoself.features.routine_recovery import estimate_routine_recovery
from chronoself.features.unknown_discovery import detect_unknown_events
from chronoself.models.three_clock import ThreeClockModel
from chronoself.training.evaluator import (
    compute_metrics,
    run_model_comparison_suite,
    run_three_clock_ablation,
)
from chronoself.training.trainer import predict_samples, train_model


def _generate_synthetic_benchmark_events(
    user_id: str,
    days: int = 35,
    seed: int = 42,
    include_late_novel_activity: bool = True,
) -> list[CanonicalEvent]:
    """Generate a reproducible synthetic routine solely for pipeline verification when no raw file is supplied."""
    rng = random.Random(seed)
    base = datetime(2025, 1, 6, 6, 30, tzinfo=timezone.utc)
    events: list[CanonicalEvent] = []
    idx = 0
    for d in range(days):
        d0 = base + timedelta(days=d)
        is_wknd = d0.weekday() >= 5
        drift_offset = 90 if d >= days - 6 else 0
        blocks = [
            (0 + drift_offset, 30, "Wake_Up"),
            (45 + drift_offset, 50, "Relax" if is_wknd else "Exercise"),
            (150 + drift_offset, 120, "Hobbies" if is_wknd else "Study"),
            (390, 45, "Lunch"),
            (540, 90, "Work" if not is_wknd else "Shopping"),
            (960 + drift_offset, 420, "Sleeping"),
        ]
        if include_late_novel_activity and d >= days - 5:
            blocks.append((720, 45, "UNKNOWN"))

        for off_m, dur_m, lbl in blocks:
            jitter = rng.randint(-10, 10)
            s_dt = d0 + timedelta(minutes=max(0, off_m + jitter))
            e_dt = s_dt + timedelta(minutes=max(15, dur_m + rng.randint(-5, 5)))
            events.append(
                CanonicalEvent(
                    event_id=f"{user_id}_syn_{idx:05d}",
                    user_id=user_id,
                    dataset=DatasetSource.CASAS,
                    start_time=s_dt,
                    end_time=e_dt,
                    activity_label=lbl,
                    is_unknown_activity=(lbl == "UNKNOWN"),
                    coarse_location="Home",
                    movement_intensity=round(rng.uniform(0.2, 2.5), 2),
                    sensor_trust=SensorModalityQuality(overall_trust_score=1.0),
                )
            )
            idx += 1
    return events


def _measure_missing_data_experiment(
    model: ThreeClockModel,
    test_ev: list[CanonicalEvent],
    all_events: list[CanonicalEvent],
    vocab: ActivityVocabulary,
    scaler: NumericalFeatureScaler,
    cfg: ChronoSelfConfig,
    temp: float,
) -> list[dict[str, object]]:
    """Measure accuracy, ECE, and trust-adjusted confidence under 0%, 25%, and 50% sensor dropout."""
    results = []
    rng = np.random.default_rng(42)
    for drop_rate in (0.0, 0.25, 0.50):
        samples = build_three_clock_samples(test_ev, all_events, vocab, scaler, cfg)
        if drop_rate > 0.0 and len(samples) > 0:
            mask = rng.random(samples.hourly_feats[:, :, 7:13].shape) < drop_rate
            samples.hourly_feats[:, :, 7:13][mask] = 0.0
            trust_scores = np.clip(samples.anchor_trust_scores * (1.0 - drop_rate), 0.1, 1.0)
        else:
            trust_scores = samples.anchor_trust_scores

        preds = predict_samples(model, samples, temperature=temp)
        rep = compute_metrics(
            f"missing_{int(drop_rate * 100)}pct",
            preds["probs"],
            preds["pred_ids"],
            preds["start_offset_min"],
            preds["duration_min"],
            samples,
        )
        mean_adj_conf = (
            float(
                np.mean(
                    [
                        assess_predictability(
                            preds["probs"][i], "act", float(trust_scores[i]), cfg.abstention_confidence_threshold
                        ).trust_adjusted_confidence
                        for i in range(len(samples))
                    ]
                )
            )
            if len(samples) > 0
            else 0.0
        )
        row = rep.to_dict()
        row["dropout_rate"] = drop_rate
        row["mean_trust_adjusted_confidence"] = round(mean_adj_conf, 4)
        results.append(row)
    return results


def _measure_recovery_error_experiment(events: list[CanonicalEvent]) -> dict[str, float]:
    """Evaluate Routine Recovery timing MAE against actual observed post-disruption events."""
    by_day: dict[str, list[CanonicalEvent]] = {}
    for ev in events:
        by_day.setdefault(ev.start_time.date().isoformat(), []).append(ev)
    days_sorted = sorted(by_day.keys())
    if len(days_sorted) < 5:
        return {"mean_recovery_timing_mae_minutes": 0.0, "evaluated_events": 0}

    baseline_evs = [ev for d in days_sorted[:-4] for ev in by_day[d]]
    errors_min: list[float] = []
    for d in days_sorted[-4:]:
        # Filter to daytime anchor hours (05:00..21:00) to avoid midnight-wrapping sleep ambiguity
        day_evs = sorted(
            [e for e in by_day[d] if 5 <= e.start_time.hour <= 21],
            key=lambda e: e.start_time,
        )
        if len(day_evs) < 2:
            continue
        first = day_evs[0]
        actual_hr = first.start_time.hour + first.start_time.minute / 60.0
        rec = estimate_routine_recovery(baseline_evs, first.activity_label, actual_hr)
        est_map = {item.activity_label: item.estimated_start_hour for item in rec.affected_activities}
        for ev in day_evs[1:]:
            if ev.activity_label in est_map:
                obs_hr = ev.start_time.hour + ev.start_time.minute / 60.0
                errors_min.append(abs(est_map[ev.activity_label] - obs_hr) * 60.0)

    return {
        "mean_recovery_timing_mae_minutes": round(float(np.mean(errors_min)) if errors_min else 0.0, 2),
        "evaluated_events": len(errors_min),
    }


def _measure_reforecast_latency(
    model: ThreeClockModel,
    events: list[CanonicalEvent],
    vocab: ActivityVocabulary,
    scaler: NumericalFeatureScaler,
    cfg: ChronoSelfConfig,
    temp: float,
) -> dict[str, float]:
    """Measure event-triggered prediction expiry and schedule recalculation latency."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = ChronoSelfRepository(Path(tmpdir) / "lat.db")
        repo.upsert_events(events[:-3])
        latencies = []
        for idx, ev in enumerate(events[-3:]):
            active_pred = PredictionRecord(
                prediction_id=f"lat_p_{idx}",
                issued_at=ev.start_time - timedelta(minutes=15),
                valid_until=ev.start_time + timedelta(minutes=45),
                model_name="three_clock",
                model_version="v_lat",
                predicted_activity="Divergent_Expected_Activity",
                raw_confidence=0.80,
                trust_adjusted_confidence=0.80,
                predictability_score=80.0,
                predictability_band=PredictabilityBand.HIGH,
                predicted_start_offset_minutes=15.0,
                predicted_duration_minutes=45.0,
            )
            repo.save_prediction(ev.user_id, active_pred)
            res = evaluate_and_reforecast(
                repo, model, ev.user_id, active_pred, ev, vocab, scaler, cfg, horizon_steps=3, temperature=temp
            )
            latencies.append(res.update_latency_ms)
    return {
        "mean_update_latency_ms": round(float(np.mean(latencies)), 2),
        "max_update_latency_ms": round(float(np.max(latencies)), 2),
        "triggers_evaluated": len(latencies),
    }


def _measure_unknown_detection_metrics(
    test_ev: list[CanonicalEvent],
    probs: np.ndarray,
    vocab: ActivityVocabulary,
    unknown_threshold: float,
) -> dict[str, float]:
    """Compute true Precision, Recall, and F1 for unknown activity detection."""
    n = min(len(test_ev) - 1, len(probs))
    if n <= 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support_true_unknown": 0}
    target_ev = test_ev[1 : n + 1]
    flagged, _ = detect_unknown_events(target_ev, probs=probs[:n], unknown_threshold=unknown_threshold)
    flagged_ids = {e.event_id for e in flagged}

    tp = fp = fn = 0
    for ev in target_ev:
        is_true_unk = ev.is_unknown_activity or vocab.encode(ev.activity_label) == 0
        is_pred_unk = ev.event_id in flagged_ids
        if is_true_unk and is_pred_unk:
            tp += 1
        elif not is_true_unk and is_pred_unk:
            fp += 1
        elif is_true_unk and not is_pred_unk:
            fn += 1

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "support_true_unknown": tp + fn,
    }


def _measure_open_set_holdout_metrics(
    train_ev: list[CanonicalEvent],
    val_ev: list[CanonicalEvent],
    test_ev: list[CanonicalEvent],
    all_events: list[CanonicalEvent],
    scaler: NumericalFeatureScaler,
    cfg: ChronoSelfConfig,
    epochs: int,
) -> dict[str, object]:
    """Hold out one test-present activity from training to evaluate open-set unknown precision/recall."""
    from collections import Counter

    test_counts = Counter(e.activity_label for e in test_ev if e.activity_label != "UNKNOWN")
    if len(test_counts) < 3:
        return {"held_out_class": None, "precision": 0.0, "recall": 0.0, "f1": 0.0, "support_true_unknown": 0}
    # Choose a moderately rare activity present at least 5 times in test_ev
    candidates = [lbl for lbl, cnt in test_counts.most_common() if cnt >= 5]
    held_out = candidates[-1] if candidates else test_counts.most_common()[-1][0]

    filtered_train = [e for e in train_ev if e.activity_label != held_out]
    filtered_val = [e for e in val_ev if e.activity_label != held_out]
    holdout_vocab = ActivityVocabulary().fit(filtered_train)
    holdout_scaler = NumericalFeatureScaler().fit(events_to_dataframe(filtered_train, holdout_vocab))

    tr_s = build_three_clock_samples(filtered_train, filtered_train, holdout_vocab, holdout_scaler, cfg)
    va_s = build_three_clock_samples(filtered_val, filtered_train + filtered_val, holdout_vocab, holdout_scaler, cfg)
    te_s = build_three_clock_samples(test_ev, all_events, holdout_vocab, holdout_scaler, cfg)
    model = ThreeClockModel(num_classes=holdout_vocab.size, cont_dim=CONTINUOUS_FEATURE_DIM, hidden_dim=48)
    train_model(model, tr_s, va_s, epochs=max(4, epochs // 2))
    te_preds = predict_samples(model, te_s)
    metrics = _measure_unknown_detection_metrics(
        test_ev, te_preds["probs"], holdout_vocab, unknown_threshold=cfg.unknown_activity_threshold
    )
    metrics["held_out_class"] = held_out
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ChronoSelf reproducible benchmarks.")
    parser.add_argument("--casas", type=Path, default=None, help="Path to CASAS dataset text file")
    parser.add_argument("--few-shot-casas", type=Path, default=None, help="Optional second CASAS file for real source-user pretraining")
    parser.add_argument("--extrasensory", type=Path, default=None, help="Path to ExtraSensory user CSV")
    parser.add_argument("--studentlife", type=Path, default=None, help="Path to StudentLife sensing root")
    parser.add_argument("--student-uid", type=str, default="u00", help="StudentLife UID (default u00)")
    parser.add_argument("--demo-data", action="store_true", help="Use synthetic benchmark sequence (clearly labeled)")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs per model")
    parser.add_argument("--out", type=Path, default=Path("artifacts/experiments/results.json"))
    args = parser.parse_args()

    cfg = ChronoSelfConfig(slot_minutes=15, hourly_window_steps=32, daily_history_days=5, weekly_history_weeks=3)

    if args.casas is not None:
        events = clean_and_deduplicate(load_casas_file(args.casas, user_id="casas_u1"))
        source_mode = f"casas:{args.casas}"
    elif args.extrasensory is not None:
        events = clean_and_deduplicate(load_extrasensory_csv(args.extrasensory, user_id="es_u1"))
        source_mode = f"extrasensory:{args.extrasensory}"
    elif args.studentlife is not None:
        events = clean_and_deduplicate(load_studentlife_dir(args.studentlife, student_uid=args.student_uid))
        source_mode = f"studentlife:{args.studentlife}:{args.student_uid}"
    elif args.demo_data:
        events = clean_and_deduplicate(_generate_synthetic_benchmark_events("demo_u1", days=35))
        source_mode = "synthetic_demo_only"
    else:
        raise SystemExit("Specify --casas, --extrasensory, --studentlife, or --demo-data.")

    split = compute_chronological_split(events, cfg)
    train_ev, val_ev, test_ev = partition_events(events, split)
    vocab = ActivityVocabulary().fit(train_ev)
    scaler = NumericalFeatureScaler().fit(events_to_dataframe(train_ev, vocab))

    train_s = build_three_clock_samples(train_ev, train_ev, vocab, scaler, cfg)
    val_s = build_three_clock_samples(val_ev, train_ev + val_ev, vocab, scaler, cfg)
    test_s = build_three_clock_samples(test_ev, events, vocab, scaler, cfg)

    comparison = run_model_comparison_suite(
        train_s, val_s, test_s, num_classes=vocab.size, hidden_dim=48, epochs=args.epochs
    )
    ablation = run_three_clock_ablation(
        train_s, val_s, test_s, num_classes=vocab.size, hidden_dim=48, epochs=args.epochs
    )

    tc = ThreeClockModel(num_classes=vocab.size, cont_dim=CONTINUOUS_FEATURE_DIM, hidden_dim=48)
    train_model(tc, train_s, val_s, epochs=args.epochs)
    val_preds = predict_samples(tc, val_s)
    temp = fit_temperature_scaler(val_preds["logits"], val_s.target_activity_id)
    test_preds = predict_samples(tc, test_s, temperature=temp)
    risk_cov = compute_selective_risk_coverage(test_preds["probs"], test_s.target_activity_id)

    mid = max(1, len(test_ev) // 2)
    pre_s = build_three_clock_samples(test_ev[:mid], events, vocab, scaler, cfg)
    post_s = build_three_clock_samples(test_ev[mid:], events, vocab, scaler, cfg)
    pre_preds = predict_samples(tc, pre_s, temperature=temp)
    post_preds = predict_samples(tc, post_s, temperature=temp)
    before_rep = compute_metrics(
        "before_disruption_half",
        pre_preds["probs"], pre_preds["pred_ids"], pre_preds["start_offset_min"], pre_preds["duration_min"], pre_s,
    ) if len(pre_s) > 0 else None
    after_rep = compute_metrics(
        "after_disruption_half",
        post_preds["probs"], post_preds["pred_ids"], post_preds["start_offset_min"], post_preds["duration_min"], post_s,
    ) if len(post_s) > 0 else None

    missing_curve = _measure_missing_data_experiment(tc, test_ev, events, vocab, scaler, cfg, temp)
    drift = analyze_routine_drift(events, jsd_threshold=cfg.drift_jsd_threshold, persistence_days=cfg.drift_persistence_days)
    recovery_err = _measure_recovery_error_experiment(events)
    reforecast_lat = _measure_reforecast_latency(tc, events, vocab, scaler, cfg, temp)
    unknown_metrics = _measure_unknown_detection_metrics(
        test_ev, test_preds["probs"], vocab, cfg.unknown_activity_threshold
    )
    if unknown_metrics["support_true_unknown"] == 0:
        unknown_metrics = _measure_open_set_holdout_metrics(
            train_ev, val_ev, test_ev, events, scaler, cfg, args.epochs
        )

    if args.few_shot_casas is not None:
        src_u2 = clean_and_deduplicate(
            load_casas_file(args.few_shot_casas, user_id="casas_src", label_map=CASAS_SHARED_ACTIVITY_MAP)
        )
    else:
        src_u2 = _generate_synthetic_benchmark_events("src_u", days=20, seed=7, include_late_novel_activity=False)
    few_shot = evaluate_few_shot_personalization(src_u2, events, cfg, pretrain_epochs=4, adapt_epochs=4)

    payload = {
        "data_source": source_mode,
        "event_count": len(events),
        "vocab_size": vocab.size,
        "calibrated_temperature": temp,
        "model_comparison": [r.to_dict() for r in comparison],
        "three_clock_ablation": [r.to_dict() for r in ablation],
        "selective_risk_coverage": risk_cov,
        "missing_data_experiment": missing_curve,
        "drift_status": drift.overall_status,
        "drift_points_count": len(drift.timeline),
        "routine_recovery_error": recovery_err,
        "prediction_update_latency": reforecast_lat,
        "unknown_activity_detection": unknown_metrics,
        "disruption_split_comparison": {
            "before": before_rep.to_dict() if before_rep else None,
            "after": after_rep.to_dict() if after_rep else None,
        },
        "few_shot_curve": [asdict(pt) for pt in few_shot],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved ChronoSelf experiment results to {args.out}")


if __name__ == "__main__":
    main()
