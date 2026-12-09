"""Shared ChronoSelf orchestration service connecting SQLite, PyTorch models, and all 12 features."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from chronoself.config import ChronoSelfConfig
from chronoself.data.loaders import load_casas_file, load_extrasensory_csv, load_studentlife_dir
from chronoself.data.preprocessing import (
    ActivityVocabulary,
    NumericalFeatureScaler,
    clean_and_deduplicate,
    events_to_dataframe,
)
from chronoself.data.schema import CanonicalEvent, DatasetSource, PredictionRecord
from chronoself.data.splits import compute_chronological_split, partition_events
from chronoself.data.windowing import CONTINUOUS_FEATURE_DIM, build_three_clock_samples
from chronoself.db.repository import ChronoSelfRepository
from chronoself.features.ai_assistant import (
    ChronoSelfAssistantEngine,
    answer_user_doubt,
    detect_configured_providers,
)
from chronoself.features.drift_radar import analyze_routine_drift
from chronoself.features.expiry_reforecast import evaluate_and_reforecast
from chronoself.features.few_shot import evaluate_few_shot_personalization
from chronoself.features.forget_period import forget_period_and_retrain
from chronoself.features.habit_wheel import build_habit_fingerprint_wheel
from chronoself.features.influence_meter import (
    record_and_summarize_influence,
    run_simulated_influence_demonstration,
)
from chronoself.features.predictability import (
    assess_predictability,
    compute_selective_risk_coverage,
    fit_temperature_scaler,
    summarize_hourly_predictability,
)
from chronoself.features.routine_recovery import estimate_routine_recovery, learn_normal_routine_anchors
from chronoself.features.sensor_trust import summarize_stream_trust
from chronoself.features.unknown_discovery import (
    cluster_unknown_patterns,
    confirm_discovered_activity,
    detect_unknown_events,
)
from chronoself.features.what_if import simulate_what_if
from chronoself.features.why_timeline import explain_prediction
from chronoself.models.three_clock import ThreeClockModel
from chronoself.training.evaluator import (
    compute_metrics,
    run_model_comparison_suite,
    run_three_clock_ablation,
)
from chronoself.training.trainer import predict_samples, save_checkpoint, train_model


@dataclass
class UserModelBundle:
    """In-memory active trained model state for a user."""

    model: ThreeClockModel
    vocab: ActivityVocabulary
    scaler: NumericalFeatureScaler
    temperature: float
    model_version: str
    metrics: dict[str, float]


class ChronoSelfService:
    """Unified application service used by FastAPI routes."""

    def __init__(self, config: ChronoSelfConfig | None = None) -> None:
        self.config = config or ChronoSelfConfig()
        self.repo = ChronoSelfRepository(self.config.resolve_path(self.config.sqlite_path))
        self.bundles: dict[str, UserModelBundle] = {}
        self.last_predictions: dict[str, PredictionRecord] = {}
        self.assistant_engine = ChronoSelfAssistantEngine(self.config.project_root)

    def ingest_events(self, events: list[CanonicalEvent]) -> dict[str, Any]:
        cleaned = clean_and_deduplicate(events)
        saved, skipped = self.repo.upsert_events(cleaned)
        trust = summarize_stream_trust(e.sensor_trust for e in cleaned)
        return {"saved_count": saved, "skipped_forgotten_count": skipped, "trust_summary": trust}

    def ingest_file(self, source: DatasetSource, path: Path, user_id: str) -> dict[str, Any]:
        if source == DatasetSource.CASAS:
            events = load_casas_file(path, user_id=user_id)
        elif source == DatasetSource.EXTRASENSORY:
            events = load_extrasensory_csv(path, user_id=user_id)
        elif source == DatasetSource.STUDENTLIFE:
            events = load_studentlife_dir(path, student_uid=user_id)
        else:
            raise ValueError(f"File loader not configured for dataset source '{source.value}'")
        return self.ingest_events(events)

    def log_single_activity(
        self,
        user_id: str,
        activity_label: str,
        start_time: datetime,
        duration_minutes: float = 30.0,
        coarse_location: str | None = "Home",
        is_unknown_activity: bool = False,
    ) -> dict[str, Any]:
        ev = CanonicalEvent(
            event_id=f"log_{uuid.uuid4().hex[:10]}",
            user_id=user_id,
            dataset=DatasetSource.USER_LOG,
            start_time=start_time,
            end_time=start_time + timedelta(minutes=max(1.0, duration_minutes)),
            activity_label=activity_label,
            is_unknown_activity=is_unknown_activity or (activity_label.upper() == "UNKNOWN"),
            coarse_location=coarse_location,
            movement_intensity=1.0,
            consented=True,
        )
        return self.ingest_events([ev])

    def get_user_events_summary(self, user_id: str) -> dict[str, Any]:
        events = self.repo.list_events(user_id=user_id)
        trust = summarize_stream_trust(e.sensor_trust for e in events)
        return {
            "user_id": user_id,
            "event_count": len(events),
            "trust_summary": trust,
            "events": [
                {
                    "event_id": e.event_id,
                    "start_time": e.start_time.isoformat(),
                    "end_time": e.end_time.isoformat(),
                    "duration_minutes": round(e.duration_minutes, 1),
                    "activity_label": e.activity_label,
                    "coarse_location": e.coarse_location,
                    "overall_trust_score": e.sensor_trust.overall_trust_score,
                }
                for e in events[-100:]
            ],
        }

    def train_user_model(
        self,
        user_id: str,
        epochs: int = 12,
        hidden_dim: int = 48,
    ) -> dict[str, Any]:
        events = self.repo.list_events(user_id=user_id)
        if len(events) < 8:
            raise ValueError(f"Need at least 8 events for '{user_id}' to train, found {len(events)}")

        split = compute_chronological_split(events, self.config)
        train_ev, val_ev, test_ev = partition_events(events, split)
        if len(train_ev) < 3:
            train_ev = events[:-2]
            val_ev = events[-2:-1]
            test_ev = events[-1:]

        vocab = ActivityVocabulary().fit(train_ev)
        scaler = NumericalFeatureScaler().fit(events_to_dataframe(train_ev, vocab))
        train_s = build_three_clock_samples(train_ev, train_ev, vocab, scaler, self.config)
        val_s = build_three_clock_samples(val_ev, train_ev + val_ev, vocab, scaler, self.config)
        test_s = build_three_clock_samples(test_ev, events, vocab, scaler, self.config)

        if len(train_s) == 0:
            raise ValueError("Unable to form training sequence samples from available events")

        model = ThreeClockModel(
            num_classes=vocab.size,
            cont_dim=CONTINUOUS_FEATURE_DIM,
            hidden_dim=hidden_dim,
            max_hourly_len=max(128, self.config.hourly_window_steps + 4),
        )
        history = train_model(model, train_s, val_s if len(val_s) > 0 else None, epochs=epochs)

        temperature = 1.0
        if len(val_s) > 0:
            v_preds = predict_samples(model, val_s)
            temperature = fit_temperature_scaler(v_preds["logits"], val_s.target_activity_id)

        eval_s = test_s if len(test_s) > 0 else train_s
        t_preds = predict_samples(model, eval_s, temperature=temperature)
        report = compute_metrics(
            "three_clock",
            t_preds["probs"],
            t_preds["pred_ids"],
            t_preds["start_offset_min"],
            t_preds["duration_min"],
            eval_s,
        )
        metrics_dict = {
            "accuracy": report.accuracy,
            "macro_f1": report.macro_f1,
            "start_mae_minutes": report.start_mae_minutes,
            "duration_mae_minutes": report.duration_mae_minutes,
            "ece": report.ece,
            "brier_score": report.brier_score,
            "temperature": temperature,
        }

        version = f"three_clock_{uuid.uuid4().hex[:8]}"
        ckpt = save_checkpoint(
            model,
            self.config.resolve_path(self.config.artifacts_dir) / f"{version}.pt",
            metadata={"user_id": user_id, "version": version},
        )
        snap_hash = hashlib.sha256("|".join(e.event_id for e in events).encode()).hexdigest()[:16]
        audits = self.repo.list_deletion_audits(user_id)
        excluded = [{"start_time": str(a["start_time"]), "end_time": str(a["end_time"])} for a in audits]
        self.repo.save_model_run(
            model_version=version,
            model_name="three_clock",
            dataset_snapshot_hash=snap_hash,
            excluded_ranges=excluded,
            metrics=metrics_dict,
            artifact_path=str(ckpt),
            activate=True,
        )

        self.bundles[user_id] = UserModelBundle(
            model=model,
            vocab=vocab,
            scaler=scaler,
            temperature=temperature,
            model_version=version,
            metrics=metrics_dict,
        )
        return {
            "model_version": version,
            "best_epoch": history.best_epoch,
            "metrics": metrics_dict,
            "vocab_size": vocab.size,
        }

    def _require_bundle(self, user_id: str) -> UserModelBundle:
        if user_id not in self.bundles:
            self.train_user_model(user_id)
        return self.bundles[user_id]

    def predict_next(self, user_id: str) -> dict[str, Any]:
        bundle = self._require_bundle(user_id)
        events = self.repo.list_events(user_id=user_id)
        if len(events) < 2:
            raise ValueError("Need at least 2 events to generate a prediction")

        history_tail = events[-500:]
        samples = build_three_clock_samples(
            events[-2:], history_tail, bundle.vocab, bundle.scaler, self.config
        )
        out = predict_samples(bundle.model, samples, temperature=bundle.temperature)
        probs = out["probs"][0]
        pred_id = int(out["pred_ids"][0])
        pred_label = bundle.vocab.decode(pred_id)
        trust = float(events[-1].sensor_trust.overall_trust_score)
        assess = assess_predictability(
            probs,
            predicted_label=pred_label,
            sensor_trust_score=trust,
            abstention_threshold=self.config.abstention_confidence_threshold,
            min_trust_floor=self.config.sensor_trust_min_score,
        )
        start_off = max(0.0, float(out["start_offset_min"][0]))
        dur = max(1.0, float(out["duration_min"][0]))
        issued_at = events[-1].end_time
        valid_until = issued_at + timedelta(minutes=max(15.0, start_off + 15.0))

        rec = PredictionRecord(
            prediction_id=f"pred_{uuid.uuid4().hex[:12]}",
            issued_at=issued_at,
            valid_until=valid_until,
            model_name="three_clock",
            model_version=bundle.model_version,
            predicted_activity=assess.display_label,
            abstain=assess.abstain,
            raw_confidence=assess.raw_confidence,
            trust_adjusted_confidence=assess.trust_adjusted_confidence,
            predictability_score=assess.predictability_score,
            predictability_band=assess.band,
            predicted_start_offset_minutes=round(start_off, 2),
            predicted_duration_minutes=round(dur, 2),
        )
        self.repo.save_prediction(user_id, rec)
        self.last_predictions[user_id] = rec

        why = explain_prediction(bundle.model, samples, 0, bundle.vocab, self.config, top_k=5)
        return {
            "prediction": rec.model_dump(mode="json"),
            "sensor_trust_score": trust,
            "why_timeline": {
                "predicted_activity": why.predicted_activity,
                "clock_importance": why.clock_importance,
                "top_contributors": [asdict(c) for c in why.top_contributors],
                "explanation_note": why.explanation_note,
            },
        }

    def get_predictability_profile(self, user_id: str) -> dict[str, Any]:
        bundle = self._require_bundle(user_id)
        events = self.repo.list_events(user_id=user_id)[-1000:]
        samples = build_three_clock_samples(events, events, bundle.vocab, bundle.scaler, self.config)
        out = predict_samples(bundle.model, samples, temperature=bundle.temperature)
        hours = [ts.hour for ts in samples.anchor_timestamps]
        hourly = summarize_hourly_predictability(
            out["probs"],
            hours,
            samples.anchor_trust_scores,
            abstention_threshold=self.config.abstention_confidence_threshold,
        )
        curve = compute_selective_risk_coverage(out["probs"], samples.target_activity_id)
        return {"user_id": user_id, "hourly_profile": hourly, "risk_coverage": curve}

    def get_drift_report(self, user_id: str) -> dict[str, Any]:
        events = self.repo.list_events(user_id=user_id)
        report = analyze_routine_drift(
            events,
            jsd_threshold=self.config.drift_jsd_threshold,
            persistence_days=self.config.drift_persistence_days,
            min_trust_threshold=self.config.sensor_trust_min_score,
        )
        return {
            "user_id": user_id,
            "baseline_days_count": report.baseline_days_count,
            "overall_status": report.overall_status,
            "latest_drift_score": report.latest_drift_score,
            "timeline": [asdict(p) for p in report.timeline],
        }

    def run_what_if(
        self,
        user_id: str,
        shift_minutes: float,
        target_event_id: str | None = None,
        replacement_activity: str | None = None,
    ) -> dict[str, Any]:
        bundle = self._require_bundle(user_id)
        events = self.repo.list_events(user_id=user_id)[-500:]
        comp = simulate_what_if(
            bundle.model,
            events,
            bundle.vocab,
            bundle.scaler,
            self.config,
            target_event_id=target_event_id,
            shift_minutes=shift_minutes,
            replacement_activity=replacement_activity,
            temperature=bundle.temperature,
        )
        return asdict(comp)

    def get_habit_wheel(self, user_id: str) -> dict[str, Any]:
        events = self.repo.list_events(user_id=user_id)
        slices = build_habit_fingerprint_wheel(events)
        return {"user_id": user_id, "slices": [asdict(s) for s in slices]}

    def forget_period(self, user_id: str, start_time: datetime, end_time: datetime) -> dict[str, Any]:
        res = forget_period_and_retrain(
            self.repo, user_id, start_time, end_time, self.config, epochs=8, hidden_dim=48
        )
        # Clear stale cached bundle/prediction so subsequent predictions use clean model
        self.bundles.pop(user_id, None)
        self.last_predictions.pop(user_id, None)
        return {
            "purge_id": res.purge.purge_id,
            "deleted_event_count": res.purge.deleted_event_count,
            "deleted_prediction_count": res.purge.deleted_prediction_count,
            "remaining_events_count": res.remaining_events_count,
            "retrained_model_version": res.retrained_model_version,
            "metrics": res.metrics,
        }

    def trigger_expiry_reforecast(
        self,
        user_id: str,
        observed_activity: str,
        observed_time: datetime,
    ) -> dict[str, Any]:
        bundle = self._require_bundle(user_id)
        active_pred = self.last_predictions.get(user_id)
        if active_pred is None:
            self.predict_next(user_id)
            active_pred = self.last_predictions[user_id]

        obs_event = CanonicalEvent(
            event_id=f"obs_{uuid.uuid4().hex[:10]}",
            user_id=user_id,
            dataset=DatasetSource.USER_LOG,
            start_time=observed_time,
            end_time=observed_time + timedelta(minutes=30),
            activity_label=observed_activity,
            coarse_location="User_Report",
            movement_intensity=1.0,
        )
        res = evaluate_and_reforecast(
            self.repo,
            bundle.model,
            user_id,
            active_pred,
            obs_event,
            bundle.vocab,
            bundle.scaler,
            self.config,
            horizon_steps=3,
            temperature=bundle.temperature,
        )
        return {
            "expired": res.expired,
            "reason": res.reason,
            "revision_id": res.revision_id,
            "update_latency_ms": res.update_latency_ms,
            "original_schedule": [asdict(s) for s in res.original_schedule],
            "updated_schedule": [asdict(s) for s in res.updated_schedule],
        }

    def run_routine_recovery(
        self,
        user_id: str,
        disrupted_activity: str,
        actual_start_hour: float,
    ) -> dict[str, Any]:
        events = self.repo.list_events(user_id=user_id)
        report = estimate_routine_recovery(events, disrupted_activity, actual_start_hour)
        return {
            "disrupted_activity": report.disrupted_activity,
            "disruption_delay_minutes": report.disruption_delay_minutes,
            "estimated_recovery_hours": report.estimated_recovery_hours,
            "routine_recovery_index": report.routine_recovery_index,
            "affected_activities": [asdict(a) for a in report.affected_activities],
            "note": report.note,
        }

    def scan_unknown_activities(self, user_id: str) -> dict[str, Any]:
        events = self.repo.list_events(user_id=user_id)[-1000:]
        bundle = self._require_bundle(user_id)
        samples = build_three_clock_samples(events, events, bundle.vocab, bundle.scaler, self.config)
        probs = None
        if len(samples) > 0:
            probs = predict_samples(bundle.model, samples, temperature=bundle.temperature)["probs"]
        flagged, scores = detect_unknown_events(
            events, probs=probs, unknown_threshold=self.config.unknown_activity_threshold
        )
        candidates = cluster_unknown_patterns(self.repo, user_id, flagged, scores)
        return {
            "flagged_count": len(flagged),
            "clusters": [asdict(c) for c in candidates],
        }

    def confirm_unknown(self, user_id: str, cluster_id: str, label: str) -> dict[str, Any]:
        bundle = self._require_bundle(user_id)
        new_id = confirm_discovered_activity(
            self.repo, cluster_id, label, bundle.vocab, model=bundle.model
        )
        return {"cluster_id": cluster_id, "assigned_label": label, "new_vocab_id": new_id, "vocab_size": bundle.vocab.size}

    def run_benchmarks(self, user_id: str, epochs: int = 8) -> dict[str, Any]:
        events = self.repo.list_events(user_id=user_id)
        if len(events) < 12:
            raise ValueError("Need at least 12 events to run model comparison and ablations")
        split = compute_chronological_split(events, self.config)
        train_ev, val_ev, test_ev = partition_events(events, split)
        vocab = ActivityVocabulary().fit(train_ev)
        scaler = NumericalFeatureScaler().fit(events_to_dataframe(train_ev, vocab))
        train_s = build_three_clock_samples(train_ev, train_ev, vocab, scaler, self.config)
        val_s = build_three_clock_samples(val_ev, train_ev + val_ev, vocab, scaler, self.config)
        test_s = build_three_clock_samples(test_ev, events, vocab, scaler, self.config)

        comparison = run_model_comparison_suite(
            train_s, val_s, test_s, num_classes=vocab.size, hidden_dim=32, epochs=epochs
        )
        ablation = run_three_clock_ablation(
            train_s, val_s, test_s, num_classes=vocab.size, hidden_dim=32, epochs=epochs
        )
        return {
            "comparison": [r.to_dict() for r in comparison],
            "ablation": [r.to_dict() for r in ablation],
        }

    def run_few_shot(self, source_user_id: str, target_user_id: str) -> dict[str, Any]:
        src = self.repo.list_events(user_id=source_user_id)
        tgt = self.repo.list_events(user_id=target_user_id)
        curve = evaluate_few_shot_personalization(src, tgt, self.config, pretrain_epochs=4, adapt_epochs=4)
        return {"curve": [asdict(pt) for pt in curve]}

    def log_influence_observation(
        self,
        user_id: str,
        prediction_id: str,
        was_displayed: bool,
        predicted_activity: str,
        observed_activity: str,
        reaction_delay_minutes: float | None = None,
        consented: bool = True,
    ) -> dict[str, Any]:
        rep = record_and_summarize_influence(
            self.repo,
            user_id,
            prediction_id,
            was_displayed,
            predicted_activity,
            observed_activity,
            reaction_delay_minutes=reaction_delay_minutes,
            consented=consented,
        )
        return asdict(rep)

    def simulate_influence(self, user_id: str, n_trials: int = 20) -> dict[str, Any]:
        events = self.repo.list_events(user_id=user_id)
        acts = sorted({e.activity_label for e in events}) or ["Study", "Exercise", "Relax"]
        rep = run_simulated_influence_demonstration(self.repo, user_id, acts, n_trials=n_trials)
        return asdict(rep)

    def get_influence_report(self, user_id: str) -> dict[str, Any]:
        return self.repo.get_influence_summary(user_id)

    def get_dashboard_summary(self, user_id: str) -> dict[str, Any]:
        """Return learned routine anchors, latest-day timeline, and weekly behaviour breakdown."""
        events = self.repo.list_events(user_id=user_id)
        if not events:
            return {
                "user_id": user_id,
                "learned_routine": [],
                "daily_timeline": [],
                "weekly_summary": [],
            }
        anchors = learn_normal_routine_anchors(events)
        latest_date = events[-1].start_time.date()
        daily_timeline = [
            {
                "event_id": e.event_id,
                "activity_label": e.activity_label,
                "start_time": e.start_time.isoformat(),
                "end_time": e.end_time.isoformat(),
                "duration_minutes": round(e.duration_minutes, 1),
                "coarse_location": e.coarse_location,
            }
            for e in events
            if e.start_time.date() == latest_date
        ]

        day_names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
        hours_by_dow: dict[int, float] = defaultdict(float)
        counts_by_dow: dict[int, int] = defaultdict(int)
        for e in events:
            dow = e.start_time.weekday()
            hours_by_dow[dow] += e.duration_minutes / 60.0
            counts_by_dow[dow] += 1

        weekly_summary = [
            {
                "day": day_names[d],
                "is_weekend": d >= 5,
                "total_hours": round(hours_by_dow[d], 2),
                "event_count": counts_by_dow[d],
            }
            for d in range(7)
        ]
        return {
            "user_id": user_id,
            "latest_date": latest_date.isoformat(),
            "learned_routine": anchors[:12],
            "daily_timeline": daily_timeline,
            "weekly_summary": weekly_summary,
        }

    def get_latest_experiments(self) -> dict[str, Any]:
        """Load saved reproducible experiment JSON results if available."""
        exp_dir = self.config.resolve_path(self.config.artifacts_dir) / "experiments"
        for fname in ("casas_aruba_results.json", "results.json"):
            candidate = exp_dir / fname
            if candidate.exists():
                return json.loads(candidate.read_text(encoding="utf-8"))
        raise ValueError("No saved experiment results found in artifacts/experiments/")

    def get_assistant_status(self, user_id: str | None = None) -> dict[str, Any]:
        uid = (user_id or "aruba_r1").strip() or "aruba_r1"
        summary = self.get_user_events_summary(uid)
        return {
            "active": True,
            "knowledge_chunks": len(self.assistant_engine.entries),
            "providers": detect_configured_providers(),
            "user_id": uid,
            "event_count": summary.get("event_count", 0),
            "model_trained": uid in self.bundles,
        }

    async def ask_assistant(
        self,
        question: str,
        user_id: str | None = None,
        history: list[dict[str, str]] | None = None,
        provider: str = "auto",
        model_name: str | None = None,
        endpoint_url: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        return await answer_user_doubt(
            service=self,
            engine=self.assistant_engine,
            question=question,
            user_id=user_id,
            history=history,
            provider=provider,
            model_name=model_name,
            endpoint_url=endpoint_url,
            api_key=api_key,
        )
