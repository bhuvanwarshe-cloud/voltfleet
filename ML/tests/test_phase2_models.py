"""Phase 2 tests: longitudinal physics energy model v2, calibration, traffic v2, charging v2, and fade proxy."""

from pathlib import Path

import numpy as np
import pytest

from scripts.calibrate_energy import calibrate_vehicle_c_rr
from voltfleet.sim.charging import compute_site_demand_charge_inr, simulate_charging_session
from voltfleet.sim.config import load_config
from voltfleet.sim.energy import (
    EnergyModel,
    ResidualCorrection,
    compute_physics_leg_energy_kwh,
    estimate_capacity_fade_frac,
)
from voltfleet.sim.engine import ChargerState, PlugState, VanState
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.traffic import TrafficModel


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/nagpur.yaml")


def test_calibrated_physics_hits_rated_range_within_5pct(cfg) -> None:
    for vname in cfg.fleet.vehicle_types:
        res = calibrate_vehicle_c_rr(cfg, vname)
        assert res["error_pct"] < 5.0
        # Also verify the values stored in configs/nagpur.yaml directly hit rated range within 5%
        vt = cfg.fleet.vehicle_types[vname]
        model = EnergyModel(cfg.energy)
        pred_kwh_km = model.predict(1.0, vt, load_kg=100.0, speed_kmh=25.0, temp_c=28.0)
        pred_range = vt.battery_kwh / pred_kwh_km
        cfg_err_pct = abs(pred_range - vt.rated_range_km) / vt.rated_range_km * 100.0
        assert cfg_err_pct < 5.0, f"{vname}: pred_range={pred_range:.1f}, rated={vt.rated_range_km}"


def test_physics_energy_monotonicity_and_round_trip_sanity(cfg) -> None:
    vt = cfg.fleet.vehicle_types["small-e-van"]
    e_cfg = cfg.energy

    e_empty = compute_physics_leg_energy_kwh(10.0, 0.0, 28.0, vt, e_cfg, ambient_temp_c=28.0)
    e_heavy = compute_physics_leg_energy_kwh(10.0, 600.0, 28.0, vt, e_cfg, ambient_temp_c=28.0)
    assert 0.0 < e_empty < e_heavy

    # Speed above optimum increases energy via aerodynamic drag; severe crawl raises aux + stop-start
    e_opt = compute_physics_leg_energy_kwh(10.0, 200.0, 32.0, vt, e_cfg, ambient_temp_c=28.0)
    e_fast = compute_physics_leg_energy_kwh(10.0, 200.0, 65.0, vt, e_cfg, ambient_temp_c=28.0)
    e_crawl = compute_physics_leg_energy_kwh(10.0, 200.0, 8.0, vt, e_cfg, ambient_temp_c=28.0)
    assert e_fast > e_opt
    assert e_crawl > e_opt

    # Hot summer temperature extreme increases energy
    e_mild = compute_physics_leg_energy_kwh(10.0, 200.0, 28.0, vt, e_cfg, ambient_temp_c=28.0)
    e_hot = compute_physics_leg_energy_kwh(10.0, 200.0, 28.0, vt, e_cfg, ambient_temp_c=43.0)
    assert e_hot > e_mild

    # Round-trip grade sanity: uphill + downhill energy must stay positive (regen < energy spent)
    e_up = compute_physics_leg_energy_kwh(5.0, 200.0, 30.0, vt, e_cfg, grade_rad=0.05)
    e_down = compute_physics_leg_energy_kwh(5.0, 200.0, 30.0, vt, e_cfg, grade_rad=-0.05)
    assert e_up > 0.0
    assert e_down >= 0.0
    assert (e_up + e_down) > 2.0 * compute_physics_leg_energy_kwh(5.0, 200.0, 30.0, vt, e_cfg, grade_rad=0.0) - 0.5
    assert (e_up + e_down) > 0.0

    # 3-wheeler has zero regen
    vt_3w = cfg.fleet.vehicle_types["e-cargo-3w"]
    assert vt_3w.eta_regen == 0.0


def test_residual_correction_on_synthetic_telematics(cfg) -> None:
    csv_path = Path("data/nagpur/sample_telematics_synthetic.csv")
    assert csv_path.exists()
    vt = cfg.fleet.vehicle_types["small-e-van"]
    em = EnergyModel(cfg.energy)
    rc = ResidualCorrection()
    stats = rc.fit_from_csv(csv_path, em, vt, provenance="synthetic_example")
    assert stats["n_trips"] == 8.0
    assert rc.fitted is True
    assert rc.data_provenance == "synthetic_example"
    em_corr = EnergyModel(cfg.energy, residual=rc)
    pred = em_corr.predict(10.0, vt, load_kg=200.0, speed_kmh=25.0, temp_c=32.0)
    assert pred > 0.0


def test_traffic_v2_profiles_variants_and_noise(cfg) -> None:
    tm_wd = TrafficModel(cfg.traffic)
    assert tm_wd.profile_data is not None
    assert tm_wd.source_tag == "uncalibrated_assumption"

    # Morning peak (09:00 => t=180m) slower than early morning (06:30 => t=30m)
    v_early = tm_wd.speed_kmh(30.0, zone=0)
    v_peak = tm_wd.speed_kmh(180.0, zone=0)
    assert v_early > v_peak

    # Weekend vs weekday & monsoon slowdown
    tm_we = TrafficModel(cfg.traffic.model_copy(update={"day_type": "weekend"}))
    assert tm_we.speed_kmh(180.0, zone=0) > v_peak

    tm_mon = TrafficModel(cfg.traffic.model_copy(update={"weather_variant": "monsoon"}))
    t_norm = tm_wd.travel_time_min(10.0, start_t_min=150.0, zone=0)
    t_mon = tm_mon.travel_time_min(10.0, start_t_min=150.0, zone=0)
    assert t_mon > t_norm

    # Execution noise variability
    tm_noisy = TrafficModel(cfg.traffic.model_copy(update={"execution_noise_sigma": 0.15}))
    rng = np.random.default_rng(123)
    samples = [tm_noisy.travel_time_min(10.0, 150.0, 0, rng=rng, apply_noise=True) for _ in range(20)]
    assert np.std(samples) > 0.1


def test_charging_v2_site_cap_maintenance_connectors_and_fade(cfg) -> None:
    # Site cap limits effective power
    res_uncapped = simulate_charging_session(
        60.0, 5.0, 21.0, 0.80, 40.0, "DC", 7.2, 40.0, cfg.tariff, cfg.charging, cfg.stress
    )
    res_capped = simulate_charging_session(
        60.0, 5.0, 21.0, 0.80, 40.0, "DC", 7.2, 40.0, cfg.tariff, cfg.charging, cfg.stress, site_available_kw=10.0
    )
    assert res_capped.duration_min > res_uncapped.duration_min

    # Connector compatibility & reservation & maintenance window
    van = VanState("V01", "e-cargo-3w", 0, 0, 10.0, 5.0, 1.0, 0.09, 500.0, 20.0, 3.3, 1.0, accepted_plugs=("AC",))
    ch = ChargerState(
        "C1",
        "Test",
        1,
        [PlugState(0, "DC", 30.0), PlugState(1, "AC", 7.2, reserved_for="V02")],
        maintenance_windows=[(100.0, 160.0)],
    )
    assert ch.accepts_van(van) is True
    assert ch.free_plugs_for(van) == []  # AC plug reserved for V02, DC plug not accepted by V01
    ch.plugs[1].reserved_for = "V01"
    assert len(ch.free_plugs_for(van)) == 1
    assert ch.is_operational_at(90.0) is True
    assert ch.is_operational_at(120.0) is False

    # Demand charge off by default, enabled computes positive charge
    assert compute_site_demand_charge_inr(60.0, cfg.tariff) == 0.0
    t_on = cfg.tariff.model_copy(update={"demand_charge_enabled": True, "demand_charge_inr_per_kw": 150.0})
    assert compute_site_demand_charge_inr(60.0, t_on) == 9000.0

    # Capacity fade proxy off by default, positive when enabled
    assert estimate_capacity_fade_frac(10.0, 0.6, 1.0, 35.0, cfg.stress) == 0.0
    s_on = cfg.stress.model_copy(update={"enable_capacity_fade_proxy": True})
    assert 0.0 < estimate_capacity_fade_frac(10.0, 0.6, 1.0, 35.0, s_on) < 0.05

    geo = NagpurGeo("data/nagpur")
    assert geo.approximate_geography == (geo.geo_mode != "osm")
