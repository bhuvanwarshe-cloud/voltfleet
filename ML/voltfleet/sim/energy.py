"""Physics-based longitudinal EV energy model v2, telematics residual hook, and battery stress/fade proxies."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from voltfleet.sim.config import EnergyConfig, StressConfig, VehicleTypeConfig


def temperature_multipliers(ambient_temp_c: float, energy_cfg: EnergyConfig) -> Tuple[float, float]:
    """Return (aux_multiplier, efficiency_multiplier) from piecewise ambient temperature segments (assumed)."""
    for seg in energy_cfg.temp_segments:
        if ambient_temp_c <= seg.max_temp_c:
            return float(seg.aux_multiplier), float(seg.efficiency_multiplier)
    if energy_cfg.temp_segments:
        last = energy_cfg.temp_segments[-1]
        return float(last.aux_multiplier), float(last.efficiency_multiplier)
    return 1.0, 1.0


def compute_physics_leg_energy_kwh(
    dist_km: float,
    payload_kg: float,
    speed_kmh: float,
    vehicle: VehicleTypeConfig,
    energy_cfg: EnergyConfig,
    ambient_temp_c: Optional[float] = None,
    grade_rad: float = 0.0,
    accel_mps2: float = 0.0,
    consumption_scale: float = 1.0,
    include_stop_start: bool = True,
) -> float:
    """Longitudinal vehicle dynamics energy model integrated over a road segment.

    Equations:
      P_wheel = (m*g*C_rr*cos(theta) + 0.5*rho*C_d*A*v^2 + m*g*sin(theta) + m*a) * v
      P_bat   = P_wheel / eta_drive   if P_wheel >= 0
              = max(-regen_max_w, P_wheel * eta_regen)   if P_wheel < 0
      E_seg   = (P_bat + P_aux * aux_mult) * dt_h * eff_mult + E_stop_start
    """
    if dist_km <= 0.0:
        return 0.0

    temp_c = energy_cfg.ambient_temp_c if ambient_temp_c is None else float(ambient_temp_c)
    aux_mult, eff_mult = temperature_multipliers(temp_c, energy_cfg)

    v_kmh = max(3.0, min(float(speed_kmh), float(vehicle.max_speed_kmh)))
    v_ms = v_kmh / 3.6
    dt_sec = (dist_km * 1000.0) / v_ms
    dt_h = dt_sec / 3600.0

    mass_kg = float(vehicle.curb_mass_kg) + max(0.0, float(payload_kg))
    g = float(energy_cfg.gravity_mps2)
    rho = float(energy_cfg.air_density_kg_m3)

    if grade_rad == 0.0:
        f_roll = mass_kg * g * float(vehicle.c_rr)
        f_grade = 0.0
    else:
        f_roll = mass_kg * g * float(vehicle.c_rr) * math.cos(grade_rad)
        f_grade = mass_kg * g * math.sin(grade_rad)
    f_aero = 0.5 * rho * float(vehicle.c_d) * float(vehicle.frontal_area_m2) * (v_ms * v_ms)
    f_accel = mass_kg * float(accel_mps2)

    p_wheel_w = (f_roll + f_aero + f_grade + f_accel) * v_ms
    if p_wheel_w >= 0.0:
        p_bat_w = p_wheel_w / max(0.1, float(vehicle.eta_drive))
    else:
        regen_cap_w = float(vehicle.regen_max_kw) * 1000.0
        p_bat_w = max(-regen_cap_w, p_wheel_w * max(0.0, float(vehicle.eta_regen)))

    p_aux_w = float(vehicle.aux_power_kw) * 1000.0 * aux_mult
    drive_and_aux_kwh = ((p_bat_w + p_aux_w) * dt_h / 1000.0) * eff_mult

    # Urban stop-and-go congestion kinetic loss assumption
    stop_start_kwh = 0.0
    if include_stop_start and v_kmh < energy_cfg.stop_start_congested_speed_kmh:
        congestion_frac = 1.0 - (v_kmh / max(1.0, energy_cfg.stop_start_congested_speed_kmh))
        stops_per_km = energy_cfg.stop_start_max_stops_per_km * congestion_frac
        ke_j = 0.5 * mass_kg * (v_ms ** 2)
        net_loss_frac = max(0.2, (1.0 / max(0.1, vehicle.eta_drive)) - float(vehicle.eta_regen))
        stop_start_kwh = dist_km * stops_per_km * (ke_j * net_loss_frac / 3_600_000.0) * eff_mult

    total_kwh = max(0.0, (drive_and_aux_kwh + stop_start_kwh) * float(energy_cfg.temp_factor) * float(consumption_scale))
    return float(total_kwh)


@dataclass
class ResidualCorrection:
    """Linear ridge residual correction fitted ONLY from real (or labeled synthetic) telematics CSV trips."""

    weights: Optional[np.ndarray] = None
    bias: float = 0.0
    fitted: bool = False
    data_provenance: str = "unfitted"

    @staticmethod
    def _featurize(dist_km: float, speed_kmh: float, payload_kg: float, temp_c: float) -> np.ndarray:
        return np.array([dist_km, dist_km * (speed_kmh / 30.0), dist_km * (payload_kg / 500.0), dist_km * ((temp_c - 25.0) / 15.0)], dtype=np.float64)

    def fit(self, rows: Sequence[Dict[str, float]], base_predictions_kwh: Sequence[float], ridge_alpha: float = 1e-2, provenance: str = "synthetic_example") -> Dict[str, float]:
        if len(rows) == 0:
            raise ValueError("Cannot fit ResidualCorrection on empty telematics dataset.")
        x_list = [
            self._featurize(float(r["distance_km"]), float(r["speed_kmh"]), float(r["payload_kg"]), float(r["ambient_temp_c"]))
            for r in rows
        ]
        x_mat = np.vstack(x_list)
        y_res = np.array([float(r["measured_kwh"]) - float(b) for r, b in zip(rows, base_predictions_kwh)], dtype=np.float64)

        x_aug = np.hstack([x_mat, np.ones((len(rows), 1), dtype=np.float64)])
        reg = ridge_alpha * np.eye(x_aug.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.0
        theta = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_res)
        self.weights = theta[:-1]
        self.bias = float(theta[-1])
        self.fitted = True
        self.data_provenance = provenance

        preds = x_mat @ self.weights + self.bias
        rmse = float(np.sqrt(np.mean((y_res - preds) ** 2)))
        mae = float(np.mean(np.abs(y_res - preds)))
        return {"rmse_kwh": round(rmse, 5), "mae_kwh": round(mae, 5), "n_trips": float(len(rows))}

    def fit_from_csv(self, csv_path: str | Path, energy_model: "EnergyModel", vehicle: VehicleTypeConfig, provenance: str = "synthetic_example") -> Dict[str, float]:
        rows: List[Dict[str, float]] = []
        with Path(csv_path).open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(
                    {
                        "distance_km": float(row["distance_km"]),
                        "speed_kmh": float(row["speed_kmh"]),
                        "payload_kg": float(row["payload_kg"]),
                        "ambient_temp_c": float(row["ambient_temp_c"]),
                        "measured_kwh": float(row["measured_kwh"]),
                    }
                )
        base_preds = [
            energy_model.predict(
                segment_km=r["distance_km"],
                vehicle=vehicle,
                load_kg=r["payload_kg"],
                speed_kmh=r["speed_kmh"],
                temp_c=r["ambient_temp_c"],
                apply_residual=False,
            )
            for r in rows
        ]
        return self.fit(rows, base_preds, provenance=provenance)

    def predict_delta(self, dist_km: float, speed_kmh: float, payload_kg: float, temp_c: float) -> float:
        if not self.fitted or self.weights is None:
            return 0.0
        feat = self._featurize(dist_km, speed_kmh, payload_kg, temp_c)
        return float(np.dot(feat, self.weights) + self.bias)


class EnergyModel:
    """Unified physics-based energy predictor with optional telematics residual correction hook."""

    def __init__(self, energy_cfg: EnergyConfig, residual: Optional[ResidualCorrection] = None) -> None:
        self.cfg = energy_cfg
        self.residual = residual

    def predict(
        self,
        segment_km: float,
        vehicle: VehicleTypeConfig,
        load_kg: float,
        speed_kmh: float,
        temp_c: Optional[float] = None,
        grade_rad: float = 0.0,
        accel_mps2: float = 0.0,
        consumption_scale: float = 1.0,
        apply_residual: bool = True,
    ) -> float:
        if segment_km <= 0.0:
            return 0.0
        temp_val = self.cfg.ambient_temp_c if temp_c is None else float(temp_c)
        if self.cfg.mode == "linear":
            tf_speed = max(0.5, 22.0 / max(4.0, float(speed_kmh)))
            rate = vehicle.base_kwh_per_km + self.cfg.payload_factor_kwh_per_km_kg * max(0.0, load_kg)
            base_kwh = float(segment_km * rate * tf_speed * self.cfg.temp_factor * consumption_scale)
        else:
            base_kwh = compute_physics_leg_energy_kwh(
                dist_km=segment_km,
                payload_kg=load_kg,
                speed_kmh=speed_kmh,
                vehicle=vehicle,
                energy_cfg=self.cfg,
                ambient_temp_c=temp_val,
                grade_rad=grade_rad,
                accel_mps2=accel_mps2,
                consumption_scale=consumption_scale,
            )
        if apply_residual and self.residual is not None and self.residual.fitted:
            base_kwh = max(0.0, base_kwh + self.residual.predict_delta(segment_km, speed_kmh, load_kg, temp_val))
        return float(base_kwh)


def leg_energy_kwh(
    dist_km: float,
    base_kwh_per_km: float,
    payload_kg: float,
    traffic_factor: float,
    energy_cfg: EnergyConfig,
    consumption_scale: float = 1.0,
    vehicle_physics: Optional[VehicleTypeConfig] = None,
    speed_kmh: Optional[float] = None,
    ambient_temp_c: Optional[float] = None,
    grade_rad: float = 0.0,
) -> float:
    """Compute leg energy (kWh), dispatching to physics_v2 when vehicle_physics is provided."""
    if dist_km <= 0.0:
        return 0.0
    if vehicle_physics is not None and energy_cfg.mode == "physics_v2":
        eff_speed = speed_kmh if speed_kmh is not None else (22.0 / max(0.25, float(traffic_factor)))
        return compute_physics_leg_energy_kwh(
            dist_km=dist_km,
            payload_kg=payload_kg,
            speed_kmh=eff_speed,
            vehicle=vehicle_physics,
            energy_cfg=energy_cfg,
            ambient_temp_c=ambient_temp_c,
            grade_rad=grade_rad,
            consumption_scale=consumption_scale,
        )
    rate = base_kwh_per_km + energy_cfg.payload_factor_kwh_per_km_kg * max(0.0, payload_kg)
    return float(dist_km * rate * traffic_factor * energy_cfg.temp_factor * consumption_scale)


def leg_time_min(base_time_min: float, traffic_factor: float) -> float:
    """Scale precomputed base travel time by the current traffic factor."""
    return float(max(0.0, base_time_min) * traffic_factor)


def deep_discharge_stress(soc_min_of_leg: float, stress_cfg: StressConfig) -> float:
    """Battery stress proxy increment for deep discharge below threshold (default 20% SoC)."""
    if soc_min_of_leg >= stress_cfg.deep_discharge_threshold:
        return 0.0
    return float(stress_cfg.deep_discharge_weight * (stress_cfg.deep_discharge_threshold - soc_min_of_leg))


def high_soc_stress(minutes_above_thresh: float, stress_cfg: StressConfig) -> float:
    """Battery stress proxy increment for dwelling above high-SoC threshold (default 90% SoC)."""
    if minutes_above_thresh <= 0.0:
        return 0.0
    return float(stress_cfg.high_soc_weight * (minutes_above_thresh / 60.0))


def dc_fast_stress(kwh_above_1c: float, stress_cfg: StressConfig) -> float:
    """Battery stress proxy increment for DC fast charging above 1C equivalent power."""
    if kwh_above_1c <= 0.0:
        return 0.0
    return float(stress_cfg.dc_fast_weight * kwh_above_1c)


def estimate_capacity_fade_frac(
    ah_throughput_equiv_cycles: float,
    mean_soc: float,
    c_rate: float,
    temp_c: float,
    stress_cfg: StressConfig,
) -> float:
    """Optional semi-empirical capacity-fade proxy (NOT a validated electrochemical model).

    Inspired by Arrhenius + cycle-depth / C-rate empirical degradation forms (Wang et al. 2011;
    Schmalstieg et al. 2014). Enabled only when stress_cfg.enable_capacity_fade_proxy is True.
    """
    if not stress_cfg.enable_capacity_fade_proxy or ah_throughput_equiv_cycles <= 0.0:
        return 0.0
    temp_k = max(250.0, float(temp_c) + 273.15)
    # Activation energy / gas constant proxy scaled relative to 25C (298.15 K)
    arrhenius = math.exp(-3800.0 * ((1.0 / temp_k) - (1.0 / 298.15)))
    soc_factor = 1.0 + 0.4 * max(0.0, mean_soc - 0.50)
    c_factor = 1.0 + 0.25 * max(0.0, c_rate - 0.5)
    # Typical LFP/NMC order-of-magnitude ~2e-4 fractional capacity loss per equivalent full cycle
    fade = 2.0e-4 * float(ah_throughput_equiv_cycles) * arrhenius * soc_factor * c_factor
    return float(min(0.50, max(0.0, fade)))
