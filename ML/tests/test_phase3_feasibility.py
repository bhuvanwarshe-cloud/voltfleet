"""Phase 3 tests: deterministic feasibility & decomposition engine, unified safety margins, split KPIs, and rescue."""

import pytest

from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.feasibility import (
    compute_emergency_margin_kwh,
    compute_planning_reserve_kwh,
    evaluate_job_feasibility,
)
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import ChargerSpec, DisruptionSpec, JobSpec, PlugSpec, Scenario, VanSpec


@pytest.fixture(scope="module")
def deps():
    return load_config("configs/nagpur.yaml"), NagpurGeo("data/nagpur")


def test_unified_margin_policy(deps) -> None:
    cfg, geo = deps
    h0 = geo.hub_keys[0]
    c0 = geo.customer_keys[0]
    scen = Scenario(
        seed=801,
        vans=[VanSpec("V01", "e-cargo-3w", h0, 10.0, 1.0, 0.25, 0.09, 500.0, 20.0, 3.3)],
        jobs=[JobSpec("J1", h0, c0, 50.0, 0.0, 300.0)],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    sim = FleetSimulator(geo, cfg, scen)
    van = sim.vans["V01"]
    ch = sim.chargers["C1"]
    r_zero = compute_planning_reserve_kwh(van.usable_capacity_kwh, 0.0, cfg.fleet)
    r_big = compute_planning_reserve_kwh(van.usable_capacity_kwh, 8.0, cfg.fleet)
    assert r_zero >= 0.10 * van.usable_capacity_kwh
    assert r_big >= r_zero
    assert compute_emergency_margin_kwh(van.usable_capacity_kwh, cfg.fleet) < r_zero
    assert sim.is_charger_feasible(van, ch, emergency=False) is True


def test_feasibility_cascade_branches(deps) -> None:
    cfg, geo = deps
    h0, h1 = geo.hub_keys[0], geo.hub_keys[1]
    c0 = geo.customer_keys[0]
    far_drop = max(geo.customer_keys, key=lambda c: geo.dist(h0, c))

    # 1. Heavy indivisible -> UNSERVICEABLE_WEIGHT (excluded from denominator)
    # 2. Heavy divisible -> SPLIT_PARALLEL across two vans
    # 3. Low-SoC van -> FEASIBLE_CHARGE_THEN_DELIVER
    # 4. Impossible deadline -> LATE_RISK
    scen = Scenario(
        seed=802,
        vans=[
            VanSpec("V01", "small-e-van", h0, 21.0, 1.0, 0.27, 0.14, 750.0, 40.0, 7.2),
            VanSpec("V02", "e-cargo-3w", h1, 10.0, 1.0, 0.90, 0.09, 500.0, 20.0, 3.3),
        ],
        jobs=[
            JobSpec("J_INDIV_OVER", h0, c0, 900.0, 0.0, 300.0, divisible=False),
            JobSpec("J_DIV_PARALLEL", h0, c0, 900.0, 0.0, 300.0, divisible=True),
            JobSpec("J_LATE", h0, far_drop, 100.0, 0.0, 10.0, divisible=False),
        ],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    sim = FleetSimulator(geo, cfg, scen)
    assert sim.jobs["J_INDIV_OVER"].status == "UNSERVICEABLE_WEIGHT"
    kpis_init = sim.get_kpis()
    assert kpis_init["unserviceable_weight_jobs"] == 1.0
    assert kpis_init["total_jobs"] == 2.0  # excluded from serviceable denominator

    dec_over = evaluate_job_feasibility(sim, sim.jobs["J_INDIV_OVER"])
    assert dec_over.overall_status == "UNSERVICEABLE_WEIGHT"
    assert "UNSERVICEABLE_WEIGHT" in dec_over.reason_codes

    dec_div = evaluate_job_feasibility(sim, sim.jobs["J_DIV_PARALLEL"])
    assert dec_div.overall_status == "SPLIT_PARALLEL"
    assert dec_div.decomposition == "parallel_split"
    assert len(dec_div.parts) == 2

    dec_late = evaluate_job_feasibility(sim, sim.jobs["J_LATE"])
    assert dec_late.late_risk is True
    assert "LATE_RISK" in dec_late.reason_codes

    # 5. Low-SoC single van with far job -> charge_then_deliver
    scen_ctd = Scenario(
        seed=803,
        vans=[VanSpec("V01", "e-cargo-3w", h0, 10.0, 1.0, 0.27, 0.09, 500.0, 20.0, 3.3)],
        jobs=[JobSpec("J_FAR", h0, far_drop, 300.0, 0.0, 400.0)],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    sim_ctd = FleetSimulator(geo, cfg, scen_ctd)
    dec_ctd = evaluate_job_feasibility(sim_ctd, sim_ctd.jobs["J_FAR"])
    assert dec_ctd.van_assessments["V01"].mode == "charge_then_deliver"
    assert "FEASIBLE_CHARGE_THEN_DELIVER" in dec_ctd.reason_codes

    # 6. No charger operational -> NO_REACHABLE_CHARGER / UNSERVICEABLE_DEADLINE
    sim_ctd.chargers["C1"].operational = False
    dec_nochg = evaluate_job_feasibility(sim_ctd, sim_ctd.jobs["J_FAR"])
    assert dec_nochg.overall_status == "UNSERVICEABLE_DEADLINE"
    assert "NO_REACHABLE_CHARGER" in dec_nochg.reason_codes


def test_split_parent_completion_and_breakdown_rescue_timing(deps) -> None:
    cfg, geo = deps
    h0 = geo.hub_keys[0]
    far_drop = max(geo.customer_keys, key=lambda c: geo.dist(h0, c))
    scen = Scenario(
        seed=804,
        vans=[
            VanSpec("V01", "small-e-van", h0, 21.0, 1.0, 0.90, 0.14, 750.0, 40.0, 7.2),
            VanSpec("V02", "small-e-van", h0, 21.0, 1.0, 0.90, 0.14, 750.0, 40.0, 7.2),
        ],
        jobs=[
            JobSpec("J_DIV", h0, far_drop, 800.0, 0.0, 300.0, divisible=True),
        ],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[DisruptionSpec(15.0, "van_breakdown", {"van_id": "V01", "duration_min": 30.0})],
    )
    sim = FleetSimulator(geo, cfg, scen)
    pair = sim.split_divisible_job("J_DIV")
    assert pair is not None
    ja, jb = pair

    v1 = sim.run_until_decision()
    assert v1 == "V01"
    sim.apply_decision("V01", "job", ja.id)
    v2 = sim.run_until_decision()
    assert v2 == "V02"
    sim.apply_decision("V02", "job", jb.id)

    # Run remaining decisions with greedy assignment so rescue completes
    while not sim.done:
        vid = sim.run_until_decision()
        if vid is None:
            break
        van = sim.vans[vid]
        feas = [j for j in sim.pending_jobs() if sim.is_job_feasible(van, j)]
        if feas:
            sim.apply_decision(vid, "job", feas[0].id)
        else:
            sim.apply_decision(vid, "wait")

    kpis = sim.get_kpis()
    # 1 top-level split order -> total_jobs == 1.0, done_jobs == 1.0 (NOT double-counted as 2!)
    assert kpis["total_jobs"] == 1.0
    assert kpis["done_jobs"] + kpis["late_done_jobs"] == 1.0
    assert any(e["type"] == "transfer_requested" for e in sim.event_log)
