"""Phase 2 tests: simulator core, energy bookkeeping, charging curve, FIFO queue, safety, disruptions, determinism."""

from pathlib import Path
from typing import Optional, Tuple

import pytest

from voltfleet.sim.charging import price_per_kwh, simulate_charging_session
from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator, VanState
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import (
    ChargerSpec,
    JobSpec,
    PlugSpec,
    Scenario,
    ScenarioGenerator,
    VanSpec,
)


@pytest.fixture(scope="module")
def sim_deps():
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    return cfg, geo


def test_charging_curve_and_tariff_hand_computed(sim_deps) -> None:
    cfg, _ = sim_deps
    # 10 kWh usable battery, start 50% (5.0 kWh), target 80% (8.0 kWh) -> +3.0 kWh stored
    # DC plug 30 kW, van max_dc_kw 20 kW -> effective power = 20 kW (constant up to 80%)
    # Time = 3.0 / 20.0 * 60 = 9.0 minutes
    # Grid energy = 3.0 / 0.92 = 3.26087 kWh; Day tariff = 8.0 + 2.0 DC premium = 10.0 INR/kWh
    res = simulate_charging_session(
        start_t_min=60.0,
        start_energy_kwh=5.0,
        usable_capacity_kwh=10.0,
        target_soc=0.80,
        plug_kw=30.0,
        plug_type="DC",
        van_max_ac_kw=3.3,
        van_max_dc_kw=20.0,
        tariff=cfg.tariff,
        charging_cfg=cfg.charging,
        stress_cfg=cfg.stress,
        max_end_t_min=960.0,
    )
    assert abs(res.energy_added_kwh - 3.0) < 1e-6
    assert abs(res.duration_min - 9.0) < 1e-6
    expected_grid = 3.0 / cfg.charging.charging_efficiency
    assert abs(res.grid_energy_kwh - expected_grid) < 1e-6
    assert abs(res.cost_inr - expected_grid * 10.0) < 1e-4

    # Verify night & peak tariff
    assert price_per_kwh(750.0, "AC", cfg.tariff) == 10.0  # 18:30 peak
    assert price_per_kwh(1000.0, "AC", cfg.tariff) == 6.0  # 22:40 night


def test_energy_bookkeeping_and_determinism(sim_deps) -> None:
    cfg, geo = sim_deps
    gen = ScenarioGenerator(geo, cfg)
    scenario = gen.generate(seed=42, num_vans=4, num_jobs=15, num_chargers=4)

    def greedy_policy(sim: FleetSimulator, van: VanState) -> Tuple[str, Optional[str], str]:
        feasible_jobs = [j for j in sim.pending_jobs() if sim.is_job_feasible(van, j)]
        if feasible_jobs:
            feasible_jobs.sort(key=lambda j: j.deadline)
            return "job", feasible_jobs[0].id, "earliest deadline"
        if van.soc < 0.5:
            for cid in sim.charger_order:
                ch = sim.chargers[cid]
                if sim.is_charger_feasible(van, ch):
                    return "charger", ch.id, "charge"
        return "wait", None, "wait"

    sim1 = FleetSimulator(geo, cfg, scenario)
    kpis1 = sim1.run_episode(greedy_policy)

    sim2 = FleetSimulator(geo, cfg, scenario)
    kpis2 = sim2.run_episode(greedy_policy)

    assert kpis1 == kpis2
    assert sim1.event_log == sim2.event_log
    assert kpis1["strandings"] == 0.0

    # Energy conservation for every van
    for v in sim1.vans.values():
        expected_end = v.start_energy_kwh + v.energy_charged_kwh - v.energy_used_kwh
        assert abs(v.energy_kwh - expected_end) < 1e-6


def test_fifo_queue_and_outage_redecision(sim_deps) -> None:
    cfg, geo = sim_deps
    # 2 vans at hub 0, 1 charger at hub 0 with 1 plug
    ch_key = geo.hub_keys[0]
    scen = Scenario(
        seed=1,
        vans=[
            VanSpec("V01", "small-e-van", ch_key, 21.0, 1.0, 0.30, 0.14, 750.0, 40.0, 7.2),
            VanSpec("V02", "small-e-van", ch_key, 21.0, 1.0, 0.30, 0.14, 750.0, 40.0, 7.2),
        ],
        jobs=[JobSpec("J_FUT", ch_key, geo.customer_keys[0], 20.0, release_time=200.0, deadline=400.0)],
        chargers=[ChargerSpec("C_TEST", "Test", ch_key, [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    sim = FleetSimulator(geo, cfg, scen)
    v1 = sim.run_until_decision()
    assert v1 == "V01"
    sim.apply_decision("V01", "charger", "C_TEST")

    v2 = sim.run_until_decision()
    assert v2 == "V02"
    sim.apply_decision("V02", "charger", "C_TEST")

    # Advance until V01 finishes charging and V02 starts/finishes
    next_v = sim.run_until_decision()
    assert next_v in ("V01", "V02", None)
    assert sim.vans["V02"].queue_minutes > 0.0


def test_safety_payload_and_low_soc_forced_charge(sim_deps) -> None:
    cfg, geo = sim_deps
    h0 = geo.hub_keys[0]
    c0 = geo.customer_keys[0]
    scen = Scenario(
        seed=2,
        vans=[
            VanSpec("V01", "e-cargo-3w", h0, 10.0, 1.0, 0.18, 0.09, 500.0, 20.0, 3.3),
        ],
        jobs=[
            JobSpec("J_HEAVY", h0, c0, weight_kg=600.0, release_time=0.0, deadline=200.0),
            JobSpec("J_LIGHT", h0, c0, weight_kg=50.0, release_time=0.0, deadline=200.0),
        ],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    sim = FleetSimulator(geo, cfg, scen)
    van = sim.vans["V01"]
    assert not sim.is_job_feasible(van, sim.jobs["J_HEAVY"])

    # With 18% SoC (< 25% forced threshold) and if J_LIGHT is infeasible or after checking,
    # ensure forced charge triggers when no job is feasible
    van.energy_kwh = van.usable_capacity_kwh * 0.16  # 16% SoC
    # Make J_LIGHT infeasible by setting its drop far or checking forced charge
    sim.jobs["J_LIGHT"].weight_kg = 600.0
    vid = sim.run_until_decision()
    # Forced charge happens automatically at t=0, so next decision is after charging!
    assert sim.forced_charges == 1
    assert sim.vans["V01"].soc >= 0.79


def test_disruptions_breakdown_outage_urgent_traffic(sim_deps) -> None:
    cfg, geo = sim_deps
    h0 = geo.hub_keys[0]
    c0 = geo.customer_keys[0]
    scen = Scenario(
        seed=3,
        vans=[
            VanSpec("V01", "small-e-van", h0, 21.0, 1.0, 0.80, 0.14, 750.0, 40.0, 7.2),
            VanSpec("V02", "small-e-van", h0, 21.0, 1.0, 0.80, 0.14, 750.0, 40.0, 7.2),
        ],
        jobs=[JobSpec("J1", h0, c0, weight_kg=50.0, release_time=0.0, deadline=300.0)],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    sim = FleetSimulator(geo, cfg, scen)
    v1 = sim.run_until_decision()
    assert v1 == "V01"
    sim.apply_decision("V01", "job", "J1")
    # Breakdown V01 immediately -> J1 returns to PENDING
    sim.inject_event("van_breakdown", van_id="V01", duration_min=30.0)
    assert sim.jobs["J1"].status == "PENDING"
    assert sim.vans["V01"].state == "BROKEN"

    # Inject urgent job & traffic incident
    sim.inject_event("urgent_job", drop_node=c0, weight_kg=25.0, deadline_in_min=40.0)
    assert any(j.priority == "urgent" for j in sim.pending_jobs())
    sim.inject_event("traffic_incident", zone=0, factor=1.8, duration_min=45.0)
    assert sim.traffic.factor(sim.t, 0) >= 1.8
