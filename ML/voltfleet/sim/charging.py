"""Charging curve, time-of-use electricity tariff, and charger plug/queue logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from voltfleet.sim.config import ChargingConfig, StressConfig, TariffConfig
from voltfleet.sim.energy import dc_fast_stress, high_soc_stress


def price_per_kwh(t_min: float, plug_type: str, tariff: TariffConfig) -> float:
    """Time-of-use electricity price in INR/kWh at minute t_min (from 06:00)."""
    # t_min in [0, 720): 06:00 - 18:00 (day)
    # t_min in [720, 960): 18:00 - 22:00 (evening peak)
    # outside [0, 960): 22:00 - 06:00 (night)
    t_mod = t_min % 1440.0
    if 0.0 <= t_mod < 720.0:
        base = tariff.day_inr_per_kwh
    elif 720.0 <= t_mod < 960.0:
        base = tariff.peak_inr_per_kwh
    else:
        base = tariff.night_inr_per_kwh

    if plug_type.upper() == "DC":
        base += tariff.dc_premium_inr_per_kwh
    return float(base)


def effective_charge_power_kw(
    soc: float,
    max_power_kw: float,
    charging_cfg: ChargingConfig,
) -> float:
    """Constant power up to taper_start_soc (80%), then linear taper to 25% at 100% SoC."""
    if soc <= charging_cfg.taper_start_soc:
        return float(max_power_kw)
    if soc >= 1.0:
        return float(max_power_kw * charging_cfg.taper_end_power_frac)
    frac = (soc - charging_cfg.taper_start_soc) / max(1e-6, 1.0 - charging_cfg.taper_start_soc)
    mult = 1.0 - frac * (1.0 - charging_cfg.taper_end_power_frac)
    return float(max_power_kw * mult)


@dataclass
class ChargeSessionResult:
    duration_min: float
    energy_added_kwh: float
    grid_energy_kwh: float
    cost_inr: float
    end_energy_kwh: float
    stress_added: float
    minutes_above_90: float
    kwh_dc_above_1c: float


def simulate_charging_session(
    start_t_min: float,
    start_energy_kwh: float,
    usable_capacity_kwh: float,
    target_soc: float,
    plug_kw: float,
    plug_type: str,
    van_max_ac_kw: float,
    van_max_dc_kw: float,
    tariff: TariffConfig,
    charging_cfg: ChargingConfig,
    stress_cfg: StressConfig,
    max_end_t_min: float = 960.0,
) -> ChargeSessionResult:
    """Integrate a charging session in 1-minute steps up to target_soc or max_end_t_min."""
    van_limit = van_max_dc_kw if plug_type.upper() == "DC" else van_max_ac_kw
    max_power_kw = min(plug_kw, van_limit)
    target_energy = min(usable_capacity_kwh, usable_capacity_kwh * target_soc)

    if max_power_kw <= 0.0 or start_energy_kwh >= target_energy - 1e-9 or start_t_min >= max_end_t_min:
        return ChargeSessionResult(
            duration_min=0.0,
            energy_added_kwh=0.0,
            grid_energy_kwh=0.0,
            cost_inr=0.0,
            end_energy_kwh=start_energy_kwh,
            stress_added=0.0,
            minutes_above_90=0.0,
            kwh_dc_above_1c=0.0,
        )

    eff = max(0.5, min(1.0, getattr(charging_cfg, "charging_efficiency", 0.92)))
    energy = start_energy_kwh
    t = start_t_min
    total_cost = 0.0
    total_grid_kwh = 0.0
    total_min = 0.0
    minutes_above_90 = 0.0
    kwh_dc_above_1c = 0.0

    # Integrate in 1-minute steps (or fractional last step if capped by max_end_t_min)
    while energy < target_energy - 1e-9 and t < max_end_t_min - 1e-9:
        dt = min(1.0, max_end_t_min - t)
        soc = energy / usable_capacity_kwh
        p_kw = effective_charge_power_kw(soc, max_power_kw, charging_cfg)
        max_kwh_step = p_kw * (dt / 60.0)
        needed_kwh = target_energy - energy
        if needed_kwh < max_kwh_step:
            actual_dt = dt * (needed_kwh / max(max_kwh_step, 1e-12))
            added_kwh = needed_kwh
        else:
            actual_dt = dt
            added_kwh = max_kwh_step

        grid_kwh = added_kwh / eff
        step_price = price_per_kwh(t, plug_type, tariff)
        total_cost += grid_kwh * step_price
        total_grid_kwh += grid_kwh
        energy += added_kwh
        t += actual_dt
        total_min += actual_dt

        mid_soc = (energy - 0.5 * added_kwh) / usable_capacity_kwh
        if mid_soc > stress_cfg.high_soc_threshold:
            minutes_above_90 += actual_dt
        if plug_type.upper() == "DC" and p_kw > usable_capacity_kwh:
            kwh_dc_above_1c += added_kwh

    stress = high_soc_stress(minutes_above_90, stress_cfg) + dc_fast_stress(
        kwh_dc_above_1c, stress_cfg
    )
    return ChargeSessionResult(
        duration_min=float(total_min),
        energy_added_kwh=float(energy - start_energy_kwh),
        grid_energy_kwh=float(total_grid_kwh),
        cost_inr=float(total_cost),
        end_energy_kwh=float(energy),
        stress_added=float(stress),
        minutes_above_90=float(minutes_above_90),
        kwh_dc_above_1c=float(kwh_dc_above_1c),
    )


def estimate_charge_minutes_and_cost(
    start_t_min: float,
    start_energy_kwh: float,
    usable_capacity_kwh: float,
    target_soc: float,
    plug_kw: float,
    plug_type: str,
    van_max_ac_kw: float,
    van_max_dc_kw: float,
    tariff: TariffConfig,
    charging_cfg: ChargingConfig,
    stress_cfg: StressConfig,
) -> Tuple[float, float]:
    """Quick helper returning (duration_min, cost_inr) without end-of-day cutoff."""
    res = simulate_charging_session(
        start_t_min=start_t_min,
        start_energy_kwh=start_energy_kwh,
        usable_capacity_kwh=usable_capacity_kwh,
        target_soc=target_soc,
        plug_kw=plug_kw,
        plug_type=plug_type,
        van_max_ac_kw=van_max_ac_kw,
        van_max_dc_kw=van_max_dc_kw,
        tariff=tariff,
        charging_cfg=charging_cfg,
        stress_cfg=stress_cfg,
        max_end_t_min=start_t_min + 1440.0,
    )
    return res.duration_min, res.cost_inr
