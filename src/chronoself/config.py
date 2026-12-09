"""Central configuration for ChronoSelf training, inference, drift, and safety thresholds."""

from pathlib import Path
from pydantic import BaseModel, Field, model_validator


class ChronoSelfConfig(BaseModel):
    """Validated project-wide configuration."""

    # Workspace & storage paths
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    data_raw_dir: Path = Path("data/raw")
    data_processed_dir: Path = Path("data/processed")
    sqlite_path: Path = Path("data/chronoself.db")
    artifacts_dir: Path = Path("artifacts")

    # Chronological split ratios (strictly time-ordered, never randomly shuffled)
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)

    # Three-Clock architecture parameters
    slot_minutes: int = Field(default=15, ge=5, le=60)
    hourly_window_steps: int = Field(default=48, ge=4)   # 48 * 15m = 12 hours
    daily_history_days: int = Field(default=7, ge=1)     # 7 prior days at matching time slot
    weekly_history_weeks: int = Field(default=4, ge=1)   # 4 prior weeks on matching weekday

    # Feature thresholds
    abstention_confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    drift_jsd_threshold: float = Field(default=0.18, ge=0.0, le=1.0)
    drift_persistence_days: int = Field(default=3, ge=2)
    sensor_trust_min_score: float = Field(default=0.40, ge=0.0, le=1.0)
    unknown_activity_threshold: float = Field(default=0.50, ge=0.0, le=1.0)

    # Ethical guardrails
    forbid_sensitive_trait_inference: bool = True
    require_simulation_disclaimer: bool = True

    @model_validator(mode="after")
    def validate_split_sum(self) -> "ChronoSelfConfig":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self

    def resolve_path(self, relative_or_abs: Path) -> Path:
        """Resolve a path relative to project_root if it is not already absolute."""
        if relative_or_abs.is_absolute():
            return relative_or_abs
        return self.project_root / relative_or_abs
