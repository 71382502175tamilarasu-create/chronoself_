"""Canonical data contracts shared across loaders, models, drift, and API layers."""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class DatasetSource(str, Enum):
    """Supported public datasets and consented live user logs."""

    CASAS = "casas"
    EXTRASENSORY = "extrasensory"
    STUDENTLIFE = "studentlife"
    USER_LOG = "user_log"


class PredictabilityBand(str, Enum):
    """Human-readable predictability buckets."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SensorModalityQuality(BaseModel):
    """Per-record modality reliability signals for Sensor Trust Intelligence (Feature 10)."""

    timestamp_valid: bool = True
    location_quality: float = Field(default=1.0, ge=0.0, le=1.0)
    movement_quality: float = Field(default=1.0, ge=0.0, le=1.0)
    phone_quality: float = Field(default=1.0, ge=0.0, le=1.0)
    sleep_quality: float = Field(default=1.0, ge=0.0, le=1.0)
    missing_modality_count: int = Field(default=0, ge=0)
    overall_trust_score: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def verify_trust_consistency(self) -> "SensorModalityQuality":
        if not self.timestamp_valid and self.overall_trust_score > 0.5:
            raise ValueError("overall_trust_score cannot exceed 0.5 when timestamp_valid is False")
        return self


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize naive datetimes to UTC and convert aware datetimes to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class CanonicalEvent(BaseModel):
    """
    Dataset-agnostic behavioural event record.

    Optional sensor fields remain None when a dataset does not provide that modality
    (never fabricated or assumed).
    """

    event_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    dataset: DatasetSource
    start_time: datetime
    end_time: datetime
    activity_label: str = Field(min_length=1)
    is_unknown_activity: bool = False

    # Optional modalities (populated only when actually present in source data)
    coarse_location: Optional[str] = None
    phone_usage_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    sleep_indicator: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    movement_intensity: Optional[float] = Field(default=None, ge=0.0)

    sensor_trust: SensorModalityQuality = Field(default_factory=SensorModalityQuality)
    consented: bool = True

    @field_validator("start_time", "end_time", mode="before")
    @classmethod
    def normalize_timestamps(cls, value: datetime) -> datetime:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        return _ensure_utc(value)

    @field_validator("activity_label")
    @classmethod
    def normalize_label(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("activity_label cannot be empty or whitespace")
        return cleaned

    @model_validator(mode="after")
    def validate_chronology_and_consent(self) -> "CanonicalEvent":
        if self.end_time < self.start_time:
            raise ValueError(
                f"end_time ({self.end_time.isoformat()}) precedes start_time ({self.start_time.isoformat()})"
            )
        if not self.consented:
            raise ValueError("Non-consented records are not permitted in ChronoSelf")
        return self

    @property
    def duration_minutes(self) -> float:
        """Duration of the event in minutes."""
        return (self.end_time - self.start_time).total_seconds() / 60.0


class ChronologicalSplit(BaseModel):
    """Strict non-overlapping chronological split boundaries preventing temporal leakage."""

    train_start: datetime
    train_end: datetime
    val_end: datetime
    test_end: datetime

    @field_validator("train_start", "train_end", "val_end", "test_end", mode="before")
    @classmethod
    def normalize_bounds(cls, value: datetime) -> datetime:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        return _ensure_utc(value)

    @model_validator(mode="after")
    def check_strict_ordering(self) -> "ChronologicalSplit":
        if not (self.train_start < self.train_end < self.val_end < self.test_end):
            raise ValueError(
                "ChronologicalSplit requires train_start < train_end < val_end < test_end"
            )
        return self


class PredictionRecord(BaseModel):
    """Standard prediction output contract including uncertainty, version, and simulation flags."""

    prediction_id: str
    issued_at: datetime
    valid_until: datetime
    model_name: str
    model_version: str

    predicted_activity: str
    abstain: bool = False
    raw_confidence: float = Field(ge=0.0, le=1.0)
    trust_adjusted_confidence: float = Field(ge=0.0, le=1.0)
    predictability_score: float = Field(ge=0.0, le=100.0)
    predictability_band: PredictabilityBand

    predicted_start_offset_minutes: float = Field(ge=0.0)
    predicted_duration_minutes: float = Field(ge=0.0)

    is_simulation: bool = False
    disclaimer: str = (
        "Probabilistic model estimate based on historical patterns; not a guaranteed future event."
    )

    @field_validator("issued_at", "valid_until", mode="before")
    @classmethod
    def normalize_prediction_times(cls, value: datetime) -> datetime:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        return _ensure_utc(value)

    @model_validator(mode="after")
    def enforce_abstention_text(self) -> "PredictionRecord":
        if self.abstain and self.predicted_activity != "I am not sure":
            raise ValueError("When abstain=True, predicted_activity must be 'I am not sure'")
        if self.valid_until < self.issued_at:
            raise ValueError("valid_until must be >= issued_at")
        return self
