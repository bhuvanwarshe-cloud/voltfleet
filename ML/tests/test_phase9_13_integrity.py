"""Phase 9-13 tests: canonical state, event replay, data quality, RBAC, idempotency, persistence, and property invariants."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voltfleet.api.main import app
from voltfleet.planners.rolling_horizon import RollingHorizonPlanner
from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.planner_engine import PlanStore, reconcile_plan_against_state
from voltfleet.sim.scenario import ScenarioGenerator
from voltfleet.sim.state_engine import (
    CanonicalChargerState,
    CanonicalJobState,
    CanonicalVehicleState,
    EventStore,
    ReplanController,
    TypedEvent,
    build_canonical_fleet_state,
    build_provenance,
    compute_prediction_uncertainty,
    replay_events,
    validate_fleet_data_quality,
)


def test_canonical_state_data_quality_replay_and_provenance() -> None:
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)
    scen = gen.generate(seed=901, num_vans=4, num_jobs=10)
    sim = FleetSimulator(geo, cfg, scen)

    cstate = build_canonical_fleet_state(
        sim, operation_mode="simulation", telemetry_age_sec_map={"V01": 250.0}, stale_threshold_sec=120.0
    )
    assert cstate.vehicles[0].stale_telemetry is True
    assert cstate.vehicles[0].available_for_dispatch is False
    assert cstate.data_quality["issue_count"] >= 1
    assert any(i["code"] == "STALE_TELEMETRY" for i in cstate.data_quality["issues"])

    # Invalid coordinates / SoC / duplicate job detection
    bad_v = CanonicalVehicleState(
        "V99", "e-van", "IDLE", 200.0, 79.0, 0.0, 0.0, "2026-01-01", 0.0, False, "OK",
        None, None, 0.0, 0.0, 1000.0, 1.5, 1.0, 1.0, 30.0, 0.0, 0.0, 0.0, "D1", "ACTIVE", True
    )
    bad_j1 = CanonicalJobState("J1", "J1", [21.1, 79.0], [21.2, 79.1], 50.0, False, 10.0, 5.0, "normal", 5.0, None, "PENDING", "AT_HUB", None, None)
    bad_j2 = CanonicalJobState("J1", "J1", [21.1, 79.0], [21.2, 79.1], -5.0, False, 0.0, 50.0, "normal", 5.0, None, "PENDING", "AT_HUB", None, None)
    bad_c = CanonicalChargerState("C1", "Test", 21.1, 79.0, True, [], [], 0.0, 50.0, 80.0, 10.0)
    dq = validate_fleet_data_quality([bad_v], [bad_j1, bad_j2], [bad_c])
    codes = {i["code"] for i in dq["issues"]}
    assert dq["valid"] is False
    assert {"IMPOSSIBLE_SOC", "INVALID_COORDS", "DUPLICATE_JOB", "IMPOSSIBLE_PAYLOAD", "INVALID_TIMESTAMPS", "CHARGER_POWER_EXCEEDED"} <= codes

    # EventStore deduplication + deterministic replay
    store = EventStore()
    e1 = TypedEvent("ev1", "JobCreated", 0.0, "t0", "J1", {})
    e2 = TypedEvent("ev2", "DeliveryCompleted", 25.0, "t1", "J1", {"status": "DONE"})
    assert store.append(e1) is True
    assert store.append(e1) is False  # deduplicated
    assert store.append(e2) is True
    rep = replay_events(store.list_events())
    assert rep["jobs_status"]["J1"] == "DONE"

    # ReplanController debouncing + uncertainty + provenance
    rc = ReplanController(min_debounce_min=3.0)
    assert rc.should_replan(10.0, "new_job") is True
    assert rc.should_replan(11.0, "traffic_incident") is False  # debounced
    assert rc.should_replan(14.0, "breakdown") is True

    unc = compute_prediction_uncertainty([10.0, 20.0], [10.5, 19.0], provenance="synthetic")
    assert unc["mae"] > 0.0 and unc["provenance"] == "synthetic"

    prov = build_provenance(cfg, geo.geo_mode, "uncalibrated_assumption", "ppo", 901)
    assert prov["operation_mode"] == "simulation"
    assert prov["seed"] == 901


def test_api_rbac_idempotent_dispatch_csv_stale_approval_and_restart(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VOLTFLEET_FEEDBACK_PATH", str(tmp_path / "fb.jsonl"))
    db_file = tmp_path / "test_voltfleet.db"
    monkeypatch.setenv("VOLTFLEET_DB_PATH", str(db_file))
    monkeypatch.setenv("VOLTFLEET_REQUIRE_AUTH", "true")
    monkeypatch.setenv("VOLTFLEET_API_KEY", "secret-key-123")

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert "X-Request-ID" in h.headers
        if not h.json()["model_loaded"]:
            pytest.skip("No PPO model loaded in test environment")

        # Missing API key -> 401
        r_no_key = client.post("/plans/propose", json={"seed": 42, "num_vans": 4, "num_jobs": 8})
        assert r_no_key.status_code == 401

        mgr_headers = {"X-API-Key": "secret-key-123", "X-Role": "manager"}
        drv_headers = {"X-API-Key": "secret-key-123", "X-Role": "driver"}

        # Import CSV orders
        csv_text = "job_id,pickup_hub_idx,drop_node,weight_kg,release_time,deadline,priority,divisible\nCSV1,0,15,60,0,240,urgent,false\nCSV2,1,20,80,0,300,normal,false"
        r_csv = client.post("/orders/import-csv", json={"csv_text": csv_text, "seed": 99, "num_vans": 4}, headers=mgr_headers)
        assert r_csv.status_code == 200
        scen_id = r_csv.json()["scenario_id"]

        # Propose plan from imported scenario
        r_prop = client.post("/plans/propose", json={"scenario_id": scen_id}, headers=mgr_headers)
        assert r_prop.status_code == 200
        plan = r_prop.json()
        pid = plan["plan_id"]
        fp = plan["state_fingerprint"]
        assert plan["provenance"]["operation_mode"] == "simulation"

        # Driver cannot approve -> 403
        r_drv = client.post(f"/plans/{pid}/approve", headers=drv_headers)
        assert r_drv.status_code == 403

        # Stale approval rejected -> 409
        r_stale = client.post(f"/plans/{pid}/approve?expected_fingerprint=badfp", headers=mgr_headers)
        assert r_stale.status_code == 409

        # Manager approves with matching fingerprint
        r_app = client.post(f"/plans/{pid}/approve?expected_fingerprint={fp}", headers=mgr_headers)
        assert r_app.status_code == 200

        # Idempotent dispatch (duplicate request with same Idempotency-Key)
        disp_headers = {**mgr_headers, "Idempotency-Key": "disp-key-001"}
        r_d1 = client.post(f"/plans/{pid}/dispatch", headers=disp_headers)
        r_d2 = client.post(f"/plans/{pid}/dispatch", headers=disp_headers)
        assert r_d1.status_code == 200 and r_d2.status_code == 200
        assert r_d1.json() == r_d2.json()

        # Reconcile & canonical state & audit events
        assert client.post(f"/plans/{pid}/reconcile").status_code == 200
        r_ev = client.get("/events")
        assert r_ev.status_code == 200
        assert r_ev.json()["replay"]["plan_statuses"][pid] == "PlanDispatched"

        # Live canonical state & driver view endpoints
        r_sess = client.post("/sessions", json={"seed": 42, "num_vans": 4, "num_jobs": 8, "policy": "rolling_horizon", "allow_fallback": True})
        sid = r_sess.json()["session_id"]
        r_can = client.get(f"/sessions/{sid}/canonical")
        assert r_can.status_code == 200
        assert len(r_can.json()["vehicles"]) == 4
        r_drv_view = client.get(f"/sessions/{sid}/driver/V01")
        assert r_drv_view.status_code == 200
        assert r_drv_view.json()["van_id"] == "V01"
        assert "route_polyline" in r_drv_view.json()

    # Simulate server restart: new PlanStore reading same SQLite file recovers dispatched plan & idempotency key
    restarted_store = PlanStore(base_dir=tmp_path / "plans_dir", db_path=db_file)
    recovered = restarted_store.load(pid)
    assert recovered is not None
    assert recovered["status"] == "DISPATCHED"
    assert restarted_store.get_idempotent_dispatch("disp-key-001") is not None


def test_property_safety_invariants_across_30_randomized_episodes() -> None:
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)
    planner = RollingHorizonPlanner(oracle=False)

    for seed in range(21000, 21030):
        scen = gen.generate(seed=seed, disruption_prob=0.50, hard_case_prob=0.40)
        sim = FleetSimulator(geo, cfg, scen)
        completed_ids: set[str] = set()

        while not sim.done:
            vid = sim.run_until_decision()
            if vid is None:
                break
            van = sim.vans[vid]
            dtype, target_id, reason = planner.decide_sim(sim, van)
            sim.apply_decision(vid, dtype, target_id, reason)

            # Invariant 1: payload capacity never exceeded
            for v in sim.vans.values():
                assert v.current_payload_kg <= v.payload_kg + 1e-6

            # Invariant 2: no job assigned to multiple vehicles simultaneously
            assigned_map = {}
            for v in sim.vans.values():
                if v.current_job_id is not None:
                    assert v.current_job_id not in assigned_map
                    assigned_map[v.current_job_id] = v.id

            # Invariant 3: station site power limit never exceeded
            for ch in sim.chargers.values():
                active_kw = sum(p.active_power_kw for p in ch.plugs if p.occupied_by is not None)
                assert active_kw <= ch.site_max_kw + 1e-6

            # Invariant 4: completed jobs never revert to PENDING
            for j in sim.jobs.values():
                if j.id in completed_ids:
                    assert j.status in ("DONE", "LATE_DONE")
                if j.status in ("DONE", "LATE_DONE"):
                    completed_ids.add(j.id)

        kpis = sim.get_kpis()
        assert kpis["strandings"] == 0.0


def test_api_degraded_mode_and_disruption_validation(tmp_path: Path, monkeypatch) -> None:
    import voltfleet.api.main as api_main

    monkeypatch.setenv("VOLTFLEET_FEEDBACK_PATH", str(tmp_path / "fb2.jsonl"))
    monkeypatch.setenv("VOLTFLEET_DB_PATH", str(tmp_path / "db2.db"))
    monkeypatch.setenv("VOLTFLEET_REQUIRE_AUTH", "false")

    with TestClient(app) as client:
        orig = api_main.state.ppo_planner
        try:
            api_main.state.ppo_planner = None
            r_503 = client.post("/plans/propose", json={"seed": 42, "num_vans": 4, "num_jobs": 8})
            assert r_503.status_code == 503
            r_fb = client.post("/plans/propose?allow_fallback=true", json={"seed": 42, "num_vans": 4, "num_jobs": 8})
            assert r_fb.status_code == 200
            assert r_fb.json()["dispatch_mode"] == "degraded_fallback"
        finally:
            api_main.state.ppo_planner = orig

        r_sess = client.post("/sessions", json={"seed": 42, "num_vans": 4, "num_jobs": 8, "policy": "rolling_horizon", "allow_fallback": True})
        sid = r_sess.json()["session_id"]
        r_bad_van = client.post(f"/sessions/{sid}/disrupt", json={"type": "breakdown", "van_id": "V999"})
        assert r_bad_van.status_code == 404
        r_bad_type = client.post(f"/sessions/{sid}/disrupt", json={"type": "meteor_strike"})
        assert r_bad_type.status_code == 422

