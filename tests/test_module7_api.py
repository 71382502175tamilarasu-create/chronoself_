"""End-to-end integration tests for the FastAPI backend across all 12 ChronoSelf features."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from fastapi.testclient import TestClient

from chronoself.api.main import create_app
from chronoself.config import ChronoSelfConfig


def _write_casas_fixture(path: Path, days: int = 12) -> None:
    base = datetime(2025, 5, 1, 6, 30, tzinfo=timezone.utc)
    lines: list[str] = []
    for d in range(days):
        d0 = base + timedelta(days=d)
        for off_m, dur_m, sensor, act in (
            (0, 30, "M001", "Wake_Up"),
            (40, 50, "M004", "Exercise"),
            (150, 120, "M009", "Study"),
            (390, 45, "M014", "Lunch"),
            (600, 60, "M002", "UNKNOWN"),
            (960, 180, "M001", "Sleeping"),
        ):
            s_dt = d0 + timedelta(minutes=off_m)
            e_dt = s_dt + timedelta(minutes=dur_m)
            lines.append(f"{s_dt.strftime('%Y-%m-%d %H:%M:%S')} {sensor} ON {act} begin")
            lines.append(f"{e_dt.strftime('%Y-%m-%d %H:%M:%S')} {sensor} OFF {act} end")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_end_to_end_fastapi_all_features(tmp_path: Path):
    cfg = ChronoSelfConfig(
        sqlite_path=tmp_path / "api_test.db",
        artifacts_dir=tmp_path / "artifacts",
        slot_minutes=60,
        hourly_window_steps=6,
        daily_history_days=3,
        weekly_history_weeks=2,
    )
    app = create_app(cfg)
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.post("/api/auth/session", json={"user_id": "u01", "consent_accepted": False}).status_code == 403
    assert client.post("/api/auth/session", json={"user_id": "u01", "consent_accepted": True}).status_code == 200

    casas_file = tmp_path / "aruba_fixture.txt"
    _write_casas_fixture(casas_file, days=12)

    ing = client.post(
        "/api/datasets/ingest-file",
        json={"user_id": "u01", "dataset": "casas", "file_path": str(casas_file)},
    )
    assert ing.status_code == 200
    assert ing.json()["saved_count"] == 72

    ev_res = client.get("/api/datasets/events/u01")
    assert ev_res.status_code == 200
    assert ev_res.json()["event_count"] == 72

    sum_res = client.get("/api/summary/u01")
    assert sum_res.status_code == 200
    assert len(sum_res.json()["weekly_summary"]) == 7

    log_res = client.post(
        "/api/datasets/log-activity/u01",
        json={
            "activity_label": "Study",
            "start_time": "2025-05-14T10:00:00Z",
            "duration_minutes": 45.0,
            "coarse_location": "Desk",
        },
    )
    assert log_res.status_code == 200
    assert log_res.json()["saved_count"] == 1

    tr = client.post("/api/models/train/u01?epochs=3")
    assert tr.status_code == 200
    assert "model_version" in tr.json()

    pred = client.get("/api/predict/u01")
    assert pred.status_code == 200
    p_body = pred.json()
    assert "prediction" in p_body
    assert "why_timeline" in p_body

    assert client.get("/api/predictability/u01").status_code == 200
    assert client.get("/api/drift/u01").status_code == 200

    wi = client.post("/api/what-if/u01", json={"shift_minutes": 120.0})
    assert wi.status_code == 200
    assert wi.json()["is_simulation"] is True

    wheel = client.get("/api/wheel/u01")
    assert wheel.status_code == 200
    assert len(wheel.json()["slices"]) == 24

    exp = client.post(
        "/api/expiry-reforecast/u01",
        json={
            "observed_activity": "Travel",
            "observed_time": "2025-05-15T09:00:00Z",
        },
    )
    assert exp.status_code == 200
    assert exp.json()["expired"] is True

    rec = client.post(
        "/api/recovery/u01",
        json={"disrupted_activity": "Wake_Up", "actual_start_hour": 8.5},
    )
    assert rec.status_code == 200
    assert "routine_recovery_index" in rec.json()

    scan = client.post("/api/unknown-discovery/u01/scan")
    assert scan.status_code == 200
    clusters = scan.json()["clusters"]
    assert len(clusters) >= 1
    conf = client.post(
        "/api/unknown-discovery/u01/confirm",
        json={"cluster_id": clusters[0]["cluster_id"], "user_label": "Reading"},
    )
    assert conf.status_code == 200
    assert conf.json()["assigned_label"] == "Reading"

    inf_sim = client.post("/api/influence/u01/simulate-demo?n_trials=10")
    assert inf_sim.status_code == 200
    assert inf_sim.json()["is_simulated_demo"] is True

    forget = client.post(
        "/api/forget/u01",
        json={"start_time": "2025-05-05T00:00:00Z", "end_time": "2025-05-06T23:59:59Z"},
    )
    assert forget.status_code == 200
    assert forget.json()["deleted_event_count"] > 0

    bench = client.post("/api/models/benchmark/u01?epochs=2")
    assert bench.status_code == 200
    assert len(bench.json()["comparison"]) == 7
    assert len(bench.json()["ablation"]) == 7

    # Ingest second user and test Few-Shot endpoint
    casas_src = tmp_path / "src_fixture.txt"
    _write_casas_fixture(casas_src, days=10)
    assert client.post(
        "/api/datasets/ingest-file",
        json={"user_id": "src_u", "dataset": "casas", "file_path": str(casas_src)},
    ).status_code == 200
    fs_res = client.post("/api/few-shot/evaluate", json={"source_user_id": "src_u", "target_user_id": "u01"})
    assert fs_res.status_code == 200
    assert len(fs_res.json()["curve"]) == 4

    # Saved experiment lookup returns 404 when no file exists in isolated tmp_path artifacts_dir
    assert client.get("/api/experiments/latest").status_code == 404
