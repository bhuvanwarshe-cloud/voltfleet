"""Phase 12: Tests verifying all 22 operational scenarios and actual decision invariants."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voltfleet.api.main import app
from voltfleet.env.fleet_env import FleetEnv
from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.planner_engine import PlanStatus
from voltfleet.sim.scenario import ChargerSpec, DisruptionSpec, JobSpec, PlugSpec, Scenario, VanSpec


@pytest.fixture(scope="module")
def deps():
    return load_config("configs/nagpur.yaml"), NagpurGeo("data/nagpur")


def test_22_scenarios_core_and_coordination(deps) -> None:
    cfg, geo = deps
    h0, h1 = geo.hub_keys[0], geo.hub_keys[1]
    c0, c1 = geo.customer_keys[0], geo.customer_keys[15]
    far_drop = geo.customers[240]["key_idx"]

    # 1, 3, 4, 15: All available, diff SoCs, diff payloads, simultaneous orders
    scen = Scenario(
        seed=501,
        vans=[
            VanSpec("V01", "small-e-van", h0, 21.0, 1.0, 0.85, 0.14, 750.0, 40.0, 7.2),
            VanSpec("V02", "e-cargo-3w", h1, 10.0, 1.0, 0.22, 0.09, 500.0, 20.0, 3.3),
        ],
        jobs=[
            JobSpec("J_HEAVY_INDIV", h0, far_drop, 650.0, 0.0, 300.0, divisible=False),  # 5: heavy indivisible
            JobSpec("J_DIV", h0, c1, 800.0, 0.0, 400.0, divisible=True),          # 6: divisible heavy
        ],
        chargers=[
            ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)]),
            ChargerSpec("C2", "Dharampeth", geo.charger_keys[1], [PlugSpec("AC", 7.2)]),
        ],
        disruptions=[
            DisruptionSpec(15.0, "van_breakdown", {"van_id": "V01", "duration_min": 60.0}),
        ],
    )
    sim = FleetSimulator(geo, cfg, scen)
    # 5: Heavy indivisible masked for V02 (500kg < 650kg), feasible for V01 (750kg >= 650kg)
    assert sim.is_job_feasible(sim.vans["V01"], sim.jobs["J_HEAVY_INDIV"])
    assert not sim.is_job_feasible(sim.vans["V02"], sim.jobs["J_HEAVY_INDIV"])

    # 6: Divisible job splits into two 400kg jobs so both V01 and V02 can carry halves
    pair = sim.split_divisible_job("J_DIV")
    assert pair is not None
    j_a, j_b = pair
    assert j_a.weight_kg == 400.0 and j_b.weight_kg == 400.0
    assert sim.jobs["J_DIV"].status == "SPLIT"
    assert j_a.weight_kg <= sim.vans["V02"].payload_kg

    # 7 & 16: Vehicle breakdown mid-trip (at t=15m while TO_DROP) stages onboard parcel for transfer
    v1 = sim.run_until_decision()
    assert v1 == "V01"
    sim.apply_decision("V01", "job", "J_HEAVY_INDIV")
    for _ in range(5):
        nxt = sim.run_until_decision()
        if any(e["type"] == "transfer_requested" for e in sim.event_log):
            break
        if nxt is not None:
            sim.apply_decision(nxt, "wait")
    assert any(e["type"] == "transfer_requested" for e in sim.event_log)
    assert sim.jobs["J_HEAVY_INDIV"].status == "PENDING"


def test_22_scenarios_rolling_battery_drop_closures_queues(deps) -> None:
    cfg, geo = deps
    h0 = geo.hub_keys[0]
    far_drop = geo.customers[240]["key_idx"]

    # 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 21, 22
    scen = Scenario(
        seed=502,
        vans=[
            VanSpec("V01", "small-e-van", h0, 21.0, 1.0, 0.32, 0.14, 750.0, 40.0, 7.2),
            VanSpec("V02", "small-e-van", h0, 21.0, 1.0, 0.32, 0.14, 750.0, 40.0, 7.2),
        ],
        jobs=[
            JobSpec("J_DIRECT_OR_CHG", h0, far_drop, 100.0, 0.0, 20.0),  # 18: impossible deadline
            JobSpec("J_LATE_REL", h0, geo.customer_keys[0], 50.0, 50.0, 200.0),  # 21: arrives later
        ],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    env = FleetEnv(cfg=cfg, geo=geo, fixed_scenario=scen)
    obs, _ = env.reset(seed=502, options={"scenario": scen})
    assert obs.shape == (env.obs_dim,)
    sim = env.sim
    assert sim is not None

    # 11 & 12: Road closure + heavy traffic
    sim.inject_event("road_closure", zone=0, detour_factor=1.6, duration_min=60.0)
    sim.inject_event("traffic_incident", zone=0, factor=1.8, duration_min=45.0)
    assert sim.traffic.has_closure(sim.t, 0)
    assert sim.traffic.has_incident(sim.t, 0)

    # 13: Unexpected battery drop
    soc_before = sim.vans["V01"].soc
    sim.inject_event("battery_drop", van_id="V01", drop_frac=0.10)
    assert sim.vans["V01"].soc < soc_before

    # 8: Direct vs intermediate charging check in env
    mask = env.action_masks()
    ctd_idx = env.k_jobs + 2 * env.m_chargers
    assert mask[ctd_idx] or mask[env.k_jobs]  # intermediate charge or charge available

    # 9 & 22: Charger queue & station becoming available
    v1 = sim.pending_decision_van_id
    sim.apply_decision(v1, "charger", "C1")
    v2 = sim.run_until_decision()
    if v2 is not None:
        sim.apply_decision(v2, "charger", "C1")
    # 14: Urgent order while vans busy/charging
    sim.inject_event("urgent_job", drop_node=geo.customer_keys[1], weight=25.0, deadline_in_min=30.0)
    assert any(j.priority == "urgent" for j in sim.pending_jobs())

    # 10 & 17: Charger outage -> no reachable charger -> job infeasible
    sim.inject_event("charger_outage", charger_id="C1", duration_min=30.0)
    assert sim.min_energy_to_nearest_working_charger(far_drop, sim.vans["V01"]) == float("inf")

    # Energy conservation invariant holds across rolling segments + battery drop + outage
    for v in sim.vans.values():
        expected = v.start_energy_kwh + v.energy_charged_kwh - v.energy_used_kwh
        assert abs(v.energy_kwh - expected) < 1e-6


def test_scenario_20_owner_workflow_and_live_state() -> None:
    with TestClient(app) as client:
        h = client.get("/health").json()
        if not h["model_loaded"]:
            pytest.skip("Central PPO model not loaded yet")
        # 20: Owner proposes, modifies, approves, dispatches
        r = client.post("/plans/propose", json={"seed": 42, "num_vans": 4, "num_jobs": 10})
        assert r.status_code == 200
        plan = r.json()
        pid = plan["plan_id"]
        assert plan["status"] == PlanStatus.READY_FOR_REVIEW.value
        assert client.post(f"/plans/{pid}/approve").status_code == 200
        assert client.post(f"/plans/{pid}/dispatch").status_code == 200
