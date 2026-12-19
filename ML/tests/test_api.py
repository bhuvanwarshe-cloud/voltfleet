"""Phase 6 tests: FastAPI AI & simulation endpoints."""

from fastapi.testclient import TestClient

from voltfleet.api.main import app


def test_api_endpoints() -> None:
    with TestClient(app) as client:
        # Health
        r = client.get("/health")
        assert r.status_code == 200
        h = r.json()
        assert h["status"] == "ok"
        assert h["simulated_data"] is True

        # Places
        r = client.get("/places")
        assert r.status_code == 200
        assert len(r.json()["hubs"]) == 3

        # Scenario
        r = client.post("/scenario", json={"seed": 42, "num_vans": 4, "num_jobs": 12})
        assert r.status_code == 200
        scen_id = r.json()["scenario_id"]

        # Production endpoint rejects non-PPO unless allow_fallback=True
        r_forbid = client.post("/runs", json={"scenario_id": scen_id, "policy": "heuristic"})
        assert r_forbid.status_code == 403

        # Explicit fallback allowed when owner opts in
        r = client.post("/runs", json={"scenario_id": scen_id, "policy": "heuristic", "allow_fallback": True})
        assert r.status_code == 200
        run_data = r.json()
        assert run_data["fallback_mode"] is True
        run_id = run_data["run_id"]
        assert run_data["kpis"]["strandings"] == 0.0
        assert run_data["inference_ms_mean"] < 10.0

        # Events & Timeseries & Driver state
        assert client.get(f"/runs/{run_id}").status_code == 200
        assert client.get(f"/runs/{run_id}/events?from_t=0&to_t=200").status_code == 200
        assert client.get(f"/runs/{run_id}/timeseries").status_code == 200
        assert client.get(f"/driver/{run_id}/V01/state?t=60").status_code == 200

        # Route
        r = client.get("/route?from=0&to=3")
        assert r.status_code == 200
        assert len(r.json()["polyline"]) >= 2

        # Compare
        r = client.post("/compare", json={"seed": 42, "num_vans": 4, "num_jobs": 12})
        assert r.status_code == 200
        assert "nearest" in r.json()["results"]

        # Live session + advance + disrupt
        r = client.post("/sessions", json={"seed": 42, "num_vans": 4, "num_jobs": 12, "policy": "nearest", "allow_fallback": True})
        assert r.status_code == 200
        sid = r.json()["session_id"]

        r = client.post(f"/sessions/{sid}/advance?steps=3")
        assert r.status_code == 200
        assert len(r.json()["new_events"]) > 0

        # Smooth minute-by-minute game tick + live state + dynamic job injection
        r_tick = client.post(f"/sessions/{sid}/tick?dt_min=5.0")
        assert r_tick.status_code == 200
        assert "clock_str" in r_tick.json()

        r_add = client.post(f"/sessions/{sid}/add_job", json={"weight_kg": 45.0, "deadline_in_min": 60.0, "priority": "urgent"})
        assert r_add.status_code == 200

        r_state = client.get(f"/sessions/{sid}/state")
        assert r_state.status_code == 200
        assert "clock_str" in r_state.json()
        assert len(r_state.json()["vehicles"]) == 4

        r = client.post(f"/sessions/{sid}/disrupt", json={"type": "traffic", "zone": 0, "duration_min": 30})
        assert r.status_code == 200

        # Human-in-the-loop feedback endpoint
        r_fb = client.get("/ai/feedback")
        assert r_fb.status_code == 200
