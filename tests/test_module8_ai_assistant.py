"""Tests for the collaborative ChronoSelf AI Assistant (RAG + Live Telemetry + Provider Fallback)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from fastapi.testclient import TestClient

from chronoself.api.main import create_app
from chronoself.config import ChronoSelfConfig
from chronoself.data.schema import CanonicalEvent, DatasetSource


def _seed_events(n: int = 12) -> list[CanonicalEvent]:
    base = datetime(2025, 6, 1, 7, 0, tzinfo=timezone.utc)
    acts = ["Wake_Up", "Study", "Lunch", "Relax"]
    out: list[CanonicalEvent] = []
    for i in range(n):
        st = base + timedelta(hours=4 * i)
        out.append(
            CanonicalEvent(
                event_id=f"ai_ev_{i}",
                user_id="ai_user",
                dataset=DatasetSource.USER_LOG,
                start_time=st,
                end_time=st + timedelta(minutes=45),
                activity_label=acts[i % len(acts)],
                coarse_location="Home",
                movement_intensity=1.0,
                consented=True,
            )
        )
    return out


def test_ai_assistant_status_and_live_doubt_clearing(tmp_path: Path):
    cfg = ChronoSelfConfig(
        sqlite_path=tmp_path / "ai_test.db",
        artifacts_dir=tmp_path / "artifacts",
        slot_minutes=60,
        hourly_window_steps=6,
        daily_history_days=3,
        weekly_history_weeks=2,
    )
    app = create_app(cfg)
    client = TestClient(app)

    status_before = client.get("/api/assistant/status?user_id=ai_user")
    assert status_before.status_code == 200
    s_json = status_before.json()
    assert s_json["active"] is True
    assert s_json["knowledge_chunks"] >= 10
    assert s_json["event_count"] == 0

    # Login/consent doubt before ingest
    r1 = client.post(
        "/api/assistant/ask",
        json={"question": "Why is informed consent required at sign in?", "user_id": "ai_user"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert "consent" in d1["answer"].lower()
    assert d1["provider_mode"] == "chronoself_rag"
    assert len(d1["suggested_questions"]) >= 2

    # Ingest + train live model, then verify live prediction is grounded into AI answer
    ing = client.post(
        "/api/datasets/ingest-events",
        json={"events": [e.model_dump(mode="json") for e in _seed_events(12)]},
    )
    assert ing.status_code == 200
    tr = client.post("/api/models/train/ai_user?epochs=2")
    assert tr.status_code == 200

    r2 = client.post(
        "/api/assistant/ask",
        json={
            "question": "What is my current live next activity prediction and predictability score?",
            "user_id": "ai_user",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["context_snapshot"]["event_count"] == 12
    assert d2["context_snapshot"]["trained"] is True
    assert "Live Workspace Summary" in d2["answer"]

    # Request unreachable external provider -> graceful fallback with transparent diagnostic
    r3 = client.post(
        "/api/assistant/ask",
        json={
            "question": "Explain the Three-Clock architecture.",
            "user_id": "ai_user",
            "provider": "ollama",
            "endpoint_url": "http://127.0.0.1:59999",
        },
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["fallback_used"] is True
    assert d3["external_error"] is not None
    assert "Three-Clock" in d3["answer"] or "three" in d3["answer"].lower()
