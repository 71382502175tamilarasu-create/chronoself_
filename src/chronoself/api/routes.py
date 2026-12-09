"""FastAPI route definitions exposing all 12 ChronoSelf features and benchmarks."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from chronoself.data.schema import CanonicalEvent, DatasetSource


router = APIRouter(prefix="/api", tags=["chronoself"])


class SessionRequest(BaseModel):
    user_id: str = Field(min_length=1)
    consent_accepted: bool


class FileIngestRequest(BaseModel):
    user_id: str = Field(min_length=1)
    dataset: DatasetSource
    file_path: str = Field(min_length=1)


class EventsIngestRequest(BaseModel):
    events: list[CanonicalEvent]


class LogActivityRequest(BaseModel):
    activity_label: str = Field(min_length=1)
    start_time: datetime
    duration_minutes: float = Field(default=30.0, ge=1.0)
    coarse_location: Optional[str] = "Home"
    is_unknown_activity: bool = False


class WhatIfRequest(BaseModel):
    shift_minutes: float = 120.0
    target_event_id: Optional[str] = None
    replacement_activity: Optional[str] = None


class ForgetPeriodRequest(BaseModel):
    start_time: datetime
    end_time: datetime


class ExpiryCheckRequest(BaseModel):
    observed_activity: str = Field(min_length=1)
    observed_time: datetime


class RecoveryRequest(BaseModel):
    disrupted_activity: str = Field(min_length=1)
    actual_start_hour: float = Field(ge=0.0, le=23.99)


class UnknownConfirmRequest(BaseModel):
    cluster_id: str = Field(min_length=1)
    user_label: str = Field(min_length=1)


class InfluenceLogRequest(BaseModel):
    prediction_id: str = Field(min_length=1)
    was_displayed: bool
    predicted_activity: str = Field(min_length=1)
    observed_activity: str = Field(min_length=1)
    reaction_delay_minutes: Optional[float] = None
    consented: bool = True


class FewShotRequest(BaseModel):
    source_user_id: str
    target_user_id: str


class AssistantChatTurn(BaseModel):
    role: str = Field(min_length=1)
    content: str = Field(min_length=1)


class AssistantAskRequest(BaseModel):
    question: str = Field(min_length=1)
    user_id: Optional[str] = "aruba_r1"
    history: list[AssistantChatTurn] = Field(default_factory=list)
    provider: str = "auto"
    model_name: Optional[str] = None
    endpoint_url: Optional[str] = None
    api_key: Optional[str] = None


def _svc(request: Request):
    return request.app.state.service


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "system": "ChronoSelf"}


@router.post("/auth/session")
def create_session(payload: SessionRequest) -> dict[str, object]:
    if not payload.consent_accepted:
        raise HTTPException(status_code=403, detail="Explicit consent is required to use ChronoSelf")
    return {
        "user_id": payload.user_id,
        "consent_accepted": True,
        "ethics_notice": "No medical or sensitive trait inference is performed.",
    }


@router.post("/datasets/ingest-events")
def ingest_events(payload: EventsIngestRequest, request: Request) -> dict[str, object]:
    return _svc(request).ingest_events(payload.events)


@router.post("/datasets/log-activity/{user_id}")
def log_activity(user_id: str, payload: LogActivityRequest, request: Request) -> dict[str, object]:
    try:
        return _svc(request).log_single_activity(
            user_id=user_id,
            activity_label=payload.activity_label,
            start_time=payload.start_time,
            duration_minutes=payload.duration_minutes,
            coarse_location=payload.coarse_location,
            is_unknown_activity=payload.is_unknown_activity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/datasets/ingest-file")
def ingest_file(payload: FileIngestRequest, request: Request) -> dict[str, object]:
    p = Path(payload.file_path)
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Dataset file not found: {p}")
    try:
        return _svc(request).ingest_file(payload.dataset, p, payload.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/datasets/events/{user_id}")
def list_events(user_id: str, request: Request) -> dict[str, object]:
    return _svc(request).get_user_events_summary(user_id)


@router.post("/models/train/{user_id}")
def train_user(user_id: str, request: Request, epochs: int = 12) -> dict[str, object]:
    try:
        return _svc(request).train_user_model(user_id, epochs=epochs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/models/benchmark/{user_id}")
def benchmark_user(user_id: str, request: Request, epochs: int = 6) -> dict[str, object]:
    try:
        return _svc(request).run_benchmarks(user_id, epochs=epochs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/predict/{user_id}")
def predict_next(user_id: str, request: Request) -> dict[str, object]:
    try:
        return _svc(request).predict_next(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/predictability/{user_id}")
def predictability_profile(user_id: str, request: Request) -> dict[str, object]:
    try:
        return _svc(request).get_predictability_profile(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/drift/{user_id}")
def drift_radar(user_id: str, request: Request) -> dict[str, object]:
    return _svc(request).get_drift_report(user_id)


@router.post("/what-if/{user_id}")
def what_if(user_id: str, payload: WhatIfRequest, request: Request) -> dict[str, object]:
    try:
        return _svc(request).run_what_if(
            user_id,
            shift_minutes=payload.shift_minutes,
            target_event_id=payload.target_event_id,
            replacement_activity=payload.replacement_activity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/wheel/{user_id}")
def habit_wheel(user_id: str, request: Request) -> dict[str, object]:
    return _svc(request).get_habit_wheel(user_id)


@router.post("/forget/{user_id}")
def forget_period(user_id: str, payload: ForgetPeriodRequest, request: Request) -> dict[str, object]:
    try:
        return _svc(request).forget_period(user_id, payload.start_time, payload.end_time)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/expiry-reforecast/{user_id}")
def expiry_reforecast(
    user_id: str, payload: ExpiryCheckRequest, request: Request
) -> dict[str, object]:
    try:
        return _svc(request).trigger_expiry_reforecast(
            user_id, payload.observed_activity, payload.observed_time
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/recovery/{user_id}")
def routine_recovery(user_id: str, payload: RecoveryRequest, request: Request) -> dict[str, object]:
    return _svc(request).run_routine_recovery(
        user_id, payload.disrupted_activity, payload.actual_start_hour
    )


@router.post("/unknown-discovery/{user_id}/scan")
def scan_unknown(user_id: str, request: Request) -> dict[str, object]:
    try:
        return _svc(request).scan_unknown_activities(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/unknown-discovery/{user_id}/confirm")
def confirm_unknown(
    user_id: str, payload: UnknownConfirmRequest, request: Request
) -> dict[str, object]:
    try:
        return _svc(request).confirm_unknown(user_id, payload.cluster_id, payload.user_label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/few-shot/evaluate")
def evaluate_few_shot(payload: FewShotRequest, request: Request) -> dict[str, object]:
    try:
        return _svc(request).run_few_shot(payload.source_user_id, payload.target_user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/influence/{user_id}")
def log_influence(
    user_id: str, payload: InfluenceLogRequest, request: Request
) -> dict[str, object]:
    try:
        return _svc(request).log_influence_observation(
            user_id,
            payload.prediction_id,
            payload.was_displayed,
            payload.predicted_activity,
            payload.observed_activity,
            reaction_delay_minutes=payload.reaction_delay_minutes,
            consented=payload.consented,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/influence/{user_id}/simulate-demo")
def simulate_influence_demo(user_id: str, request: Request, n_trials: int = 20) -> dict[str, object]:
    return _svc(request).simulate_influence(user_id, n_trials=n_trials)


@router.get("/influence/{user_id}")
def get_influence(user_id: str, request: Request) -> dict[str, object]:
    return _svc(request).get_influence_report(user_id)


@router.get("/summary/{user_id}")
def dashboard_summary(user_id: str, request: Request) -> dict[str, object]:
    return _svc(request).get_dashboard_summary(user_id)


@router.get("/experiments/latest")
def latest_experiments(request: Request) -> dict[str, object]:
    try:
        return _svc(request).get_latest_experiments()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/assistant/status")
def assistant_status(request: Request, user_id: Optional[str] = "aruba_r1") -> dict[str, object]:
    return _svc(request).get_assistant_status(user_id=user_id)


@router.post("/assistant/ask")
async def assistant_ask(payload: AssistantAskRequest, request: Request) -> dict[str, object]:
    try:
        history = [{"role": t.role, "content": t.content} for t in payload.history]
        return await _svc(request).ask_assistant(
            question=payload.question,
            user_id=payload.user_id,
            history=history,
            provider=payload.provider,
            model_name=payload.model_name,
            endpoint_url=payload.endpoint_url,
            api_key=payload.api_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
