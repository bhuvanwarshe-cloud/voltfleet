"""Energy consumption and battery stress proxy calculations."""

from __future__ import annotations

from voltfleet.sim.config import EnergyConfig, StressConfig


def leg_energy_kwh(
    dist_km: float,
    base_kwh_per_km: float,
    payload_kg: float,
    traffic_factor: float,
    energy_cfg: EnergyConfig,
    consumption_scale: float = 1.0,
) -> float:
    """Compute energy consumed (kWh) for a road leg.

    Formula (simulated assumption):
        E = dist_km * (base_kwh_per_km + payload_factor * payload_kg) * traffic_factor * temp_factor * scale
    """
    if dist_km <= 0.0:
        return 0.0
    rate = base_kwh_per_km + energy_cfg.payload_factor_kwh_per_km_kg * max(0.0, payload_kg)
    return float(dist_km * rate * traffic_factor * energy_cfg.temp_factor * consumption_scale)


def leg_time_min(base_time_min: float, traffic_factor: float) -> float:
    """Scale precomputed base travel time by the current traffic factor."""
    return float(max(0.0, base_time_min) * traffic_factor)


def deep_discharge_stress(soc_min_of_leg: float, stress_cfg: StressConfig) -> float:
    """Stress increment for deep discharge below threshold (default 20% SoC)."""
    if soc_min_of_leg >= stress_cfg.deep_discharge_threshold:
        return 0.0
    return float(stress_cfg.deep_discharge_weight * (stress_cfg.deep_discharge_threshold - soc_min_of_leg))


def high_soc_stress(minutes_above_thresh: float, stress_cfg: StressConfig) -> float:
    """Stress increment for dwelling above high-SoC threshold (default 90% SoC)."""
    if minutes_above_thresh <= 0.0:
        return 0.0
    return float(stress_cfg.high_soc_weight * (minutes_above_thresh / 60.0))


def dc_fast_stress(kwh_above_1c: float, stress_cfg: StressConfig) -> float:
    """Stress increment proxy for DC fast charging above 1C equivalent power."""
    if kwh_above_1c <= 0.0:
        return 0.0
    return float(stress_cfg.dc_fast_weight * kwh_above_1c)
