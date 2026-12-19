"""Pydantic configuration models for VoltFleet loaded from YAML, with explicit provenance tags."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, Field

SourceTag = Literal["datasheet", "calibrated", "assumed", "placeholder", "uncalibrated_assumption"]


class CityConfig(BaseModel):
    name: str = "Nagpur"
    center_lat: float = 21.1458
    center_lon: float = 79.0882
    radius_km: float = 12.0
    fallback_circuity_factor: float = 1.35
    fallback_speed_kmh: float = 22.0
    customer_points_per_area: int = 40
    customer_area_radius_km: float = 1.2
    source: SourceTag = "assumed"


class OperatingDayConfig(BaseModel):
    start_hour: int = 6
    end_hour: int = 22
    total_minutes: int = 960
    pickup_load_min: float = 5.0
    drop_service_min: float = 5.0
    rescue_transfer_min: float = 10.0
    source: SourceTag = "assumed"


class VehicleTypeConfig(BaseModel):
    count: int
    battery_kwh: float
    base_kwh_per_km: float
    payload_kg: float
    max_dc_kw: float
    max_ac_kw: float
    # Physics v2 longitudinal parameters (with safe defaults for backward compatibility)
    curb_mass_kg: float = 1200.0
    c_rr: float = 0.013
    c_d: float = 0.45
    frontal_area_m2: float = 2.6
    eta_drive: float = 0.87
    eta_regen: float = 0.50
    regen_max_kw: float = 15.0
    aux_power_kw: float = 0.35
    rated_range_km: float = 140.0
    max_speed_kmh: float = 60.0
    taper_start_soc: float = 0.80
    taper_end_power_frac: float = 0.25
    accepted_plugs: List[str] = Field(default_factory=lambda: ["AC", "DC"])
    source: SourceTag = "assumed"


class FleetConfig(BaseModel):
    min_vans: int = 3
    max_vans: int = 15
    default_vans: int = 12
    # Unified safety margin policy (Section 4)
    planning_reserve_frac: float = 0.15
    uncertainty_k: float = 0.10
    uncertainty_fixed_soc: float = 0.02
    emergency_margin_frac: float = 0.03
    # Legacy aliases kept synced for compatibility
    safe_reserve_frac: float = 0.15
    charge_target_frac: float = 0.80
    charger_margin_frac: float = 0.03
    forced_charge_buffer_frac: float = 0.10
    vehicle_types: Dict[str, VehicleTypeConfig]
    source: SourceTag = "assumed"


class TemperatureMultiplierSegment(BaseModel):
    max_temp_c: float
    aux_multiplier: float
    efficiency_multiplier: float


class EnergyConfig(BaseModel):
    mode: Literal["physics_v2", "linear"] = "physics_v2"
    payload_factor_kwh_per_km_kg: float = 0.00006
    temp_factor: float = 1.0
    ambient_temp_c: float = 30.0
    air_density_kg_m3: float = 1.225
    gravity_mps2: float = 9.81
    stop_start_congested_speed_kmh: float = 28.0
    stop_start_max_stops_per_km: float = 2.2
    temp_segments: List[TemperatureMultiplierSegment] = Field(
        default_factory=lambda: [
            TemperatureMultiplierSegment(max_temp_c=18.0, aux_multiplier=1.10, efficiency_multiplier=1.06),
            TemperatureMultiplierSegment(max_temp_c=32.0, aux_multiplier=1.00, efficiency_multiplier=1.00),
            TemperatureMultiplierSegment(max_temp_c=40.0, aux_multiplier=1.35, efficiency_multiplier=1.05),
            TemperatureMultiplierSegment(max_temp_c=60.0, aux_multiplier=1.70, efficiency_multiplier=1.12),
        ]
    )
    source: SourceTag = "calibrated"


class TrafficConfig(BaseModel):
    profile_path: str = "data/nagpur/traffic_profile.json"
    day_type: Literal["weekday", "weekend"] = "weekday"
    weather_variant: Literal["normal", "monsoon", "festival"] = "normal"
    execution_noise_sigma: float = 0.0  # 0.0 keeps deterministic tests; >0 for execution perturbation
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
    source: SourceTag = "uncalibrated_assumption"


class TariffConfig(BaseModel):
    night_inr_per_kwh: float = 6.0
    day_inr_per_kwh: float = 8.0
    peak_inr_per_kwh: float = 10.0
    dc_premium_inr_per_kwh: float = 2.0
    demand_charge_enabled: bool = False
    demand_charge_inr_per_kw: float = 150.0
    source: SourceTag = "assumed"


class ChargingConfig(BaseModel):
    taper_start_soc: float = 0.80
    taper_end_power_frac: float = 0.25
    useful_soc_limit: float = 0.95
    charging_efficiency: float = 0.92
    default_site_max_kw: float = 120.0
    allow_plug_reservation: bool = False
    source: SourceTag = "assumed"


class StressConfig(BaseModel):
    deep_discharge_weight: float = 2.0
    deep_discharge_threshold: float = 0.20
    high_soc_weight: float = 1.0
    high_soc_threshold: float = 0.90
    dc_fast_weight: float = 0.5
    enable_capacity_fade_proxy: bool = False
    fade_ambient_temp_c: float = 32.0
    source: SourceTag = "assumed"


class EnvConfig(BaseModel):
    k_jobs: int = 8
    m_chargers: int = 4
    hard_deadline: bool = False
    max_consecutive_waits: int = 6
    wait_step_minutes: float = 10.0
    decision_tick_minutes: Optional[float] = None
    time_scale_gamma_per_min: Optional[float] = None
    allow_split_actions: bool = True
    allow_ctd_actions: bool = True
    allow_dual_charge_levels: bool = True
    obs_mode: Literal["v1_409", "v2_extended"] = "v1_409"
    source: SourceTag = "assumed"


class RewardConfig(BaseModel):
    # Reward v2: INR-equivalent operating cost (Section 6.1)
    mode: Literal["v2_inr", "v1_legacy"] = "v2_inr"
    delivery_value_inr: float = 120.0
    urgent_on_time_bonus_inr: float = 40.0
    late_fraction: float = 0.20
    late_base_inr: float = 24.0
    late_per_min_inr: float = 1.2
    late_cap_inr: float = 134.0
    failed_job_penalty_inr: float = -180.0
    energy_cost_per_inr: float = -1.0
    sustainability_kwh_weight: float = 0.0
    queue_per_min_inr: float = -1.5
    idle_wait_per_min_inr: float = -0.5
    stress_per_unit_inr: float = -4.0
    forced_charge_penalty_inr: float = -15.0
    stranding_penalty_inr: float = -5000.0
    terminal_soc_bonus_per_pct_inr: float = 0.5
    terminal_soc_bonus_max_inr: float = 15.0
    # Legacy v1 fields retained only if mode == "v1_legacy"
    on_time_delivery: float = 25.0
    late_delivery_base: float = 8.0
    late_per_minute: float = 0.05
    late_floor: float = -4.0
    urgent_on_time_bonus: float = 10.0
    failed_job_penalty: float = -35.0
    energy_used_per_kwh: float = 0.0
    queue_per_minute: float = -0.25
    idle_wait_per_minute: float = -0.10
    stress_per_unit: float = -1.0
    peak_unneeded_charge_penalty: float = 0.0
    forced_charge_penalty: float = -4.0
    stranding_penalty: float = -1000.0
    terminal_soc_bonus_per_pct: float = 0.2
    terminal_soc_bonus_max: float = 5.0
    source: SourceTag = "assumed"


class DifficultyPresetConfig(BaseModel):
    num_vans: int
    num_jobs: int
    num_chargers: int
    disruption_prob: float
    hard_case_prob: float = 0.20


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
    presets: Dict[str, DifficultyPresetConfig] = Field(
        default_factory=lambda: {
            "easy": DifficultyPresetConfig(num_vans=8, num_jobs=18, num_chargers=8, disruption_prob=0.05, hard_case_prob=0.05),
            "balanced": DifficultyPresetConfig(num_vans=8, num_jobs=40, num_chargers=7, disruption_prob=0.20, hard_case_prob=0.20),
            "scarce_vans": DifficultyPresetConfig(num_vans=4, num_jobs=36, num_chargers=6, disruption_prob=0.15, hard_case_prob=0.25),
            "scarce_chargers": DifficultyPresetConfig(num_vans=8, num_jobs=40, num_chargers=2, disruption_prob=0.20, hard_case_prob=0.60),
            "disrupted": DifficultyPresetConfig(num_vans=8, num_jobs=40, num_chargers=6, disruption_prob=0.75, hard_case_prob=0.25),
            "stress": DifficultyPresetConfig(num_vans=5, num_jobs=50, num_chargers=3, disruption_prob=0.75, hard_case_prob=0.60),
        }
    )


def load_config(path: str | Path = "configs/nagpur.yaml") -> VoltFleetConfig:
    """Load and validate a VoltFleet YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return VoltFleetConfig.model_validate(raw)
