"""Pydantic configuration models for VoltFleet loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import yaml
from pydantic import BaseModel, Field


class CityConfig(BaseModel):
    name: str = "Nagpur"
    center_lat: float = 21.1458
    center_lon: float = 79.0882
    radius_km: float = 12.0
    fallback_circuity_factor: float = 1.35
    fallback_speed_kmh: float = 22.0
    customer_points_per_area: int = 40
    customer_area_radius_km: float = 1.2


class OperatingDayConfig(BaseModel):
    start_hour: int = 6
    end_hour: int = 22
    total_minutes: int = 960
    pickup_load_min: float = 5.0
    drop_service_min: float = 5.0


class VehicleTypeConfig(BaseModel):
    count: int
    battery_kwh: float
    base_kwh_per_km: float
    payload_kg: float
    max_dc_kw: float
    max_ac_kw: float


class FleetConfig(BaseModel):
    min_vans: int = 3
    max_vans: int = 15
    default_vans: int = 12
    safe_reserve_frac: float = 0.15
    charge_target_frac: float = 0.80
    charger_margin_frac: float = 0.03
    forced_charge_buffer_frac: float = 0.10
    vehicle_types: Dict[str, VehicleTypeConfig]


class EnergyConfig(BaseModel):
    payload_factor_kwh_per_km_kg: float = 0.00006
    temp_factor: float = 1.0


class TrafficConfig(BaseModel):
    schedule: List[Tuple[float, float, float]] = Field(
        default_factory=lambda: [
            (0.0, 120.0, 1.0),
            (120.0, 300.0, 1.4),
            (300.0, 660.0, 1.2),
            (660.0, 840.0, 1.5),
            (840.0, 900.0, 1.2),
            (900.0, 960.0, 1.0),
        ]
    )
    incident_multiplier: float = 1.8


class TariffConfig(BaseModel):
    night_inr_per_kwh: float = 6.0
    day_inr_per_kwh: float = 8.0
    peak_inr_per_kwh: float = 10.0
    dc_premium_inr_per_kwh: float = 2.0


class ChargingConfig(BaseModel):
    taper_start_soc: float = 0.80
    taper_end_power_frac: float = 0.25
    useful_soc_limit: float = 0.95
    charging_efficiency: float = 0.92  # grid-to-battery efficiency (assumption)


class StressConfig(BaseModel):
    deep_discharge_weight: float = 2.0
    deep_discharge_threshold: float = 0.20
    high_soc_weight: float = 1.0
    high_soc_threshold: float = 0.90
    dc_fast_weight: float = 0.5


class EnvConfig(BaseModel):
    k_jobs: int = 8
    m_chargers: int = 4
    hard_deadline: bool = False
    max_consecutive_waits: int = 6
    wait_step_minutes: float = 10.0


class RewardConfig(BaseModel):
    on_time_delivery: float = 10.0
    late_delivery_base: float = 4.0
    late_per_minute: float = 0.05
    late_floor: float = -4.0
    urgent_on_time_bonus: float = 5.0
    failed_job_penalty: float = -15.0
    energy_cost_per_inr: float = -0.5
    energy_used_per_kwh: float = -0.1
    queue_per_minute: float = -0.05
    idle_wait_per_minute: float = -0.02
    stress_per_unit: float = -1.0
    peak_unneeded_charge_penalty: float = -1.0
    forced_charge_penalty: float = -2.0
    stranding_penalty: float = -1000.0
    terminal_soc_bonus_per_pct: float = 0.5
    terminal_soc_bonus_max: float = 10.0


class VoltFleetConfig(BaseModel):
    city: CityConfig
    operating_day: OperatingDayConfig
    fleet: FleetConfig
    energy: EnergyConfig
    traffic: TrafficConfig
    tariff: TariffConfig
    charging: ChargingConfig
    stress: StressConfig
    env: EnvConfig
    reward: RewardConfig


def load_config(path: str | Path = "configs/nagpur.yaml") -> VoltFleetConfig:
    """Load and validate a VoltFleet YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return VoltFleetConfig.model_validate(raw)
