"""Canonical Fleet State Engine, typed append-only event log + replay, data quality, and provenance."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from voltfleet.sim.charging import price_per_kwh
from voltfleet.sim.config import VoltFleetConfig

EventType = Literal[
    "JobCreated",
    "JobReleased",
    "JobCancelled",
    "VehicleLocationUpdated",
    "VehicleSOCUpdated",
    "VehicleUnavailable",
    "PickupCompleted",
    "DeliveryCompleted",
    "ChargerOccupied",
    "ChargingStarted",
    "ChargingCompleted",
    "TrafficIncidentStarted",
    "RoadClosureStarted",
    "RoadClosureEnded",
    "VehicleBreakdown",
    "RescueStarted",
    "RescueCompleted",
    "PlanProposed",
    "PlanModified",
    "PlanApproved",
    "PlanRejected",
    "PlanDispatched",
]

TrustLabel = Literal["measured", "calibrated", "assumed", "synthetic", "predicted"]


@dataclass
class TypedEvent:
    event_id: str
    event_type: str
    sim_t_min: float
    wall_timestamp: str
    entity_id: str
    payload: Dict[str, Any] = field(default_factory=dict)
    source: TrustLabel = "synthetic"


class EventStore:
    """Append-only deduplicated typed event store with JSONL persistence."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self._events: List[TypedEvent] = []
        self._seen_ids: set[str] = set()
        if self.path is not None and self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        d = json.loads(line)
                        ev = TypedEvent(**d)
                        if ev.event_id not in self._seen_ids:
                            self._seen_ids.add(ev.event_id)
                            self._events.append(ev)

    def append(self, event: TypedEvent) -> bool:
        if event.event_id in self._seen_ids:
            return False
        self._seen_ids.add(event.event_id)
        self._events.append(event)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(event)) + "\n")
        return True

    def list_events(self) -> List[Dict[str, Any]]:
        return [asdict(e) for e in self._events]

    def __len__(self) -> int:
        return len(self._events)


@dataclass
class CanonicalVehicleState:
    id: str
    van_type: str
    state: str
    lat: float
    lon: float
    heading_deg: float
    speed_kmh: float
    telemetry_timestamp: str
    telemetry_age_sec: float
    stale_telemetry: bool
    data_quality_status: str
    assigned_job_id: Optional[str]
    current_stop: Optional[str]
    remaining_route_km: float
    current_payload_kg: float
    remaining_capacity_kg: float
    soc: float
    predicted_soc: float
    soh: float
    battery_temp_c: Optional[float]
    trip_distance_km: float
    eta_min: float
    predicted_free_t: float
    driver_id: Optional[str]
    shift_status: str
    available_for_dispatch: bool


@dataclass
class CanonicalJobState:
    job_id: str
    order_id: str
    pickup: List[float]
    drop: List[float]
    weight_kg: float
    divisible: bool
    release_time: float
    deadline: float
    priority: str
    service_duration_min: float
    assigned_vehicle_id: Optional[str]
    status: str
    parcel_custody: str
    predicted_delivery_min: Optional[float]
    actual_delivery_min: Optional[float]


@dataclass
class CanonicalChargerState:
    station_id: str
    name: str
    lat: float
    lon: float
    operational: bool
    plugs: List[Dict[str, Any]]
    queue: List[str]
    est_wait_min: float
    site_max_kw: float
    current_power_kw: float
    current_tariff_inr_per_kwh: float


@dataclass
class CanonicalFleetState:
    sim_t_min: float
    operation_mode: Literal["simulation", "shadow", "live"]
    geo_mode: str
    vehicles: List[CanonicalVehicleState]
    jobs: List[CanonicalJobState]
    chargers: List[CanonicalChargerState]
    state_fingerprint: str
    data_quality: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_canonical_fleet_state(
    sim: Any,
    operation_mode: Literal["simulation", "shadow", "live"] = "simulation",
    telemetry_age_sec_map: Optional[Dict[str, float]] = None,
    stale_threshold_sec: float = 120.0,
) -> CanonicalFleetState:
    """Project simulator state into the single canonical fleet state used across API, UI, and driver view."""
    now_iso = datetime.now().isoformat()
    age_map = telemetry_age_sec_map or {}

    c_vehicles: List[CanonicalVehicleState] = []
    for vid in sim.van_order:
        v = sim.vans[vid]
        free_t, _, end_soc = sim.predict_van_availability(v)
        age_sec = float(age_map.get(vid, 0.0))
        stale = age_sec > stale_threshold_sec

        # Estimate heading and instantaneous speed
        heading = 0.0
        speed_kmh = 0.0
        if v.state in ("TO_PICKUP", "TO_DROP", "TO_CHARGER"):
            lat0, lon0 = sim.geo.coords(v.leg_from_key)
            lat1, lon1 = sim.geo.coords(v.leg_to_key)
            heading = round(math.degrees(math.atan2(lon1 - lon0, lat1 - lat0)) % 360.0, 1)
            dur_h = max(1e-4, (v.leg_end_t - v.leg_start_t) / 60.0)
            speed_kmh = round(v.leg_total_km / dur_h, 1)

        dq_status = "STALE_TELEMETRY" if stale else "OK"
        avail = (v.state in ("IDLE", "WAITING")) and not stale

        c_vehicles.append(
            CanonicalVehicleState(
                id=v.id,
                van_type=v.van_type,
                state=v.state,
                lat=round(v.current_lat, 6),
                lon=round(v.current_lon, 6),
                heading_deg=heading,
                speed_kmh=speed_kmh,
                telemetry_timestamp=now_iso,
                telemetry_age_sec=age_sec,
                stale_telemetry=stale,
                data_quality_status=dq_status,
                assigned_job_id=v.current_job_id,
                current_stop=v.target_charger_id or v.current_job_id,
                remaining_route_km=round(v.leg_remaining_km, 2),
                current_payload_kg=round(v.current_payload_kg, 2),
                remaining_capacity_kg=round(max(0.0, v.payload_kg - v.current_payload_kg), 2),
                soc=round(v.soc, 4),
                predicted_soc=round(end_soc, 4),
                soh=round(v.health, 4),
                battery_temp_c=float(sim.cfg.energy.ambient_temp_c),
                trip_distance_km=round(v.distance_km, 2),
                eta_min=round(free_t, 2),
                predicted_free_t=round(free_t, 2),
                driver_id=f"DRV-{v.id}",
                shift_status="OFF_DUTY" if v.state == "BROKEN" else "ACTIVE",
                available_for_dispatch=avail,
            )
        )

    c_jobs: List[CanonicalJobState] = []
    for jid in sim.job_order:
        j = sim.jobs[jid]
        custody = "ON_VEHICLE" if j.picked_up and j.status == "ASSIGNED" else ("DELIVERED" if j.status in ("DONE", "LATE_DONE") else "AT_HUB")
        c_jobs.append(
            CanonicalJobState(
                job_id=j.id,
                order_id=j.parent_job_id or j.id,
                pickup=list(sim.geo.coords(j.pickup_key)),
                drop=list(sim.geo.coords(j.drop_key)),
                weight_kg=j.weight_kg,
                divisible=j.divisible,
                release_time=j.release_time,
                deadline=j.deadline,
                priority=j.priority,
                service_duration_min=j.service_time,
                assigned_vehicle_id=j.assigned_van_id,
                status=j.status,
                parcel_custody=custody,
                predicted_delivery_min=j.completed_time,
                actual_delivery_min=j.completed_time,
            )
        )

    c_chargers: List[CanonicalChargerState] = []
    for cid in sim.charger_order:
        ch = sim.chargers[cid]
        lat, lon = sim.geo.coords(ch.node_key)
        cur_kw = sum(p.active_power_kw for p in ch.plugs if p.occupied_by is not None)
        has_dc = any(p.plug_type == "DC" for p in ch.plugs)
        c_chargers.append(
            CanonicalChargerState(
                station_id=ch.id,
                name=ch.name,
                lat=lat,
                lon=lon,
                operational=ch.is_operational_at(sim.t),
                plugs=[asdict(p) for p in ch.plugs],
                queue=list(ch.queue),
                est_wait_min=round((len(ch.queue) + 1) * 15.0 / max(1, len(ch.plugs)), 1) if all(p.occupied_by is not None for p in ch.plugs) else 0.0,
                site_max_kw=ch.site_max_kw,
                current_power_kw=round(cur_kw, 2),
                current_tariff_inr_per_kwh=price_per_kwh(sim.t, "DC" if has_dc else "AC", sim.cfg.tariff),
            )
        )

    dq_report = validate_fleet_data_quality(c_vehicles, c_jobs, c_chargers)
    fp_payload = json.dumps(
        {
            "t": round(sim.t, 1),
            "vans": [(v.id, v.state, round(v.soc, 2), v.stale_telemetry) for v in c_vehicles],
            "jobs": [(j.job_id, j.status, j.assigned_vehicle_id) for j in c_jobs],
            "chargers": [(c.station_id, c.operational) for c in c_chargers],
        },
        sort_keys=True,
    )
    fingerprint = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()[:16]

    return CanonicalFleetState(
        sim_t_min=round(sim.t, 2),
        operation_mode=operation_mode,
        geo_mode=sim.geo.geo_mode,
        vehicles=c_vehicles,
        jobs=c_jobs,
        chargers=c_chargers,
        state_fingerprint=fingerprint,
        data_quality=dq_report,
    )


def validate_fleet_data_quality(
    vehicles: Sequence[CanonicalVehicleState],
    jobs: Sequence[CanonicalJobState],
    chargers: Sequence[CanonicalChargerState],
) -> Dict[str, Any]:
    """Validate coordinates, SoC, payloads, stale telemetry, duplicate IDs, and equipment limits."""
    issues: List[Dict[str, Any]] = []

    seen_jobs: set[str] = set()
    for j in jobs:
        if j.job_id in seen_jobs:
            issues.append({"severity": "error", "code": "DUPLICATE_JOB", "entity": j.job_id})
        seen_jobs.add(j.job_id)
        if j.weight_kg <= 0.0 or j.weight_kg > 5000.0:
            issues.append({"severity": "error", "code": "IMPOSSIBLE_PAYLOAD", "entity": j.job_id})
        if j.deadline < j.release_time:
            issues.append({"severity": "error", "code": "INVALID_TIMESTAMPS", "entity": j.job_id})
        for pt in (j.pickup, j.drop):
            if len(pt) != 2 or not (-90.0 <= pt[0] <= 90.0 and -180.0 <= pt[1] <= 180.0):
                issues.append({"severity": "error", "code": "INVALID_COORDS", "entity": j.job_id})

    for v in vehicles:
        if not (0.0 <= v.soc <= 1.0):
            issues.append({"severity": "error", "code": "IMPOSSIBLE_SOC", "entity": v.id})
        if not (-90.0 <= v.lat <= 90.0 and -180.0 <= v.lon <= 180.0):
            issues.append({"severity": "error", "code": "INVALID_COORDS", "entity": v.id})
        if v.stale_telemetry:
            issues.append({"severity": "warning", "code": "STALE_TELEMETRY", "entity": v.id})

    for ch in chargers:
        if ch.current_power_kw > ch.site_max_kw + 1e-6:
            issues.append({"severity": "error", "code": "CHARGER_POWER_EXCEEDED", "entity": ch.station_id})

    has_error = any(i["severity"] == "error" for i in issues)
    return {
        "valid": not has_error,
        "issue_count": len(issues),
        "issues": issues,
    }


def replay_events(events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Deterministically reconstruct entity timeline & final status from an append-only typed event log."""
    ordered = sorted(events, key=lambda e: (float(e["sim_t_min"]), str(e.get("wall_timestamp", ""))))
    jobs_status: Dict[str, str] = {}
    van_states: Dict[str, Dict[str, Any]] = {}
    plan_statuses: Dict[str, str] = {}

    for ev in ordered:
        et = ev["event_type"]
        eid = ev["entity_id"]
        p = ev.get("payload", {})
        if et == "JobCreated":
            jobs_status[eid] = "PENDING"
        elif et == "JobCancelled":
            jobs_status[eid] = "CANCELLED"
        elif et == "PickupCompleted":
            jobs_status[eid] = "ASSIGNED"
        elif et == "DeliveryCompleted":
            jobs_status[eid] = p.get("status", "DONE")
        elif et == "VehicleLocationUpdated":
            st = van_states.setdefault(eid, {})
            st.update({"lat": p.get("lat"), "lon": p.get("lon"), "t": ev["sim_t_min"]})
        elif et == "VehicleSOCUpdated":
            st = van_states.setdefault(eid, {})
            st["soc"] = p.get("soc")
        elif et == "VehicleBreakdown":
            st = van_states.setdefault(eid, {})
            st["state"] = "BROKEN"
        elif et.startswith("Plan"):
            plan_statuses[eid] = et

    return {
        "event_count": len(ordered),
        "jobs_status": jobs_status,
        "van_states": van_states,
        "plan_statuses": plan_statuses,
    }


class ReplanController:
    """Debounced replanning trigger controller (avoids thrashing on simultaneous events)."""

    def __init__(self, min_debounce_min: float = 2.0) -> None:
        self.min_debounce_min = min_debounce_min
        self.last_replan_t: float = -1e9
        self.trigger_log: List[Dict[str, Any]] = []

    def should_replan(self, sim_t_min: float, trigger: str, force: bool = False) -> bool:
        elapsed = sim_t_min - self.last_replan_t
        triggered = force or (elapsed >= self.min_debounce_min)
        self.trigger_log.append(
            {
                "sim_t_min": round(sim_t_min, 2),
                "trigger": trigger,
                "executed": triggered,
                "debounced": not triggered,
            }
        )
        if triggered:
            self.last_replan_t = sim_t_min
        return triggered


def compute_prediction_uncertainty(
    planned_vals: Sequence[float],
    actual_vals: Sequence[float],
    provenance: TrustLabel = "synthetic",
) -> Dict[str, Any]:
    """Compute MAE, RMSE, MAPE, and 90% interval coverage between planned and actual execution."""
    if not planned_vals or len(planned_vals) != len(actual_vals):
        return {"n": 0, "mae": 0.0, "rmse": 0.0, "mape_pct": 0.0, "coverage_90": 1.0, "provenance": provenance}
    p = np.asarray(planned_vals, dtype=np.float64)
    a = np.asarray(actual_vals, dtype=np.float64)
    err = a - p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(a), 1e-6)) * 100.0)
    band = np.maximum(0.10 * np.abs(p), 1e-6)
    cov = float(np.mean(np.abs(err) <= band * 1.645))
    return {
        "n": len(planned_vals),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 2),
        "coverage_90": round(cov, 4),
        "provenance": provenance,
    }


def build_provenance(
    cfg: VoltFleetConfig,
    geo_mode: str,
    traffic_source: str,
    policy_version: str,
    seed: Optional[int],
    operation_mode: Literal["simulation", "shadow", "live"] = "simulation",
) -> Dict[str, Any]:
    """Return full provenance metadata so every run/plan is reproducible and trust-labeled."""
    try:
        commit_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit_hash = "unknown"
    cfg_hash = hashlib.sha256(cfg.model_dump_json().encode("utf-8")).hexdigest()[:12]
    return {
        "operation_mode": operation_mode,
        "dataset_version": "nagpur_v2",
        "config_hash": cfg_hash,
        "road_graph_version": geo_mode,
        "traffic_profile_version": f"traffic_v2 ({traffic_source})",
        "energy_model_version": f"{cfg.energy.mode} ({cfg.energy.source})",
        "charger_model_version": f"charging_v2 ({cfg.charging.source})",
        "policy_version": policy_version,
        "code_commit_hash": commit_hash,
        "seed": seed,
        "trust_labels": {
            "geography": "calibrated" if geo_mode == "osm" else "assumed",
            "energy": cfg.energy.source,
            "traffic": traffic_source,
            "telemetry": "synthetic",
            "kpi_predictions": "predicted",
        },
    }
