"""Pure Python + NumPy discrete-event EV fleet simulator core."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from voltfleet.sim.charging import (
    ChargeSessionResult,
    price_per_kwh,
    simulate_charging_session,
)
from voltfleet.sim.config import VehicleTypeConfig, VoltFleetConfig
from voltfleet.sim.energy import deep_discharge_stress, leg_energy_kwh, leg_time_min
from voltfleet.sim.feasibility import compute_emergency_margin_kwh, compute_planning_reserve_kwh
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.metrics import compute_kpis
from voltfleet.sim.scenario import ChargerSpec, JobSpec, Scenario, VanSpec
from voltfleet.sim.traffic import TrafficModel


@dataclass
class VanState:
    id: str
    van_type: str
    home_hub_key: int
    node_key: int
    usable_capacity_kwh: float
    energy_kwh: float
    health: float
    base_kwh_per_km: float
    payload_kg: float
    max_dc_kw: float
    max_ac_kw: float
    consumption_scale: float
    vehicle_type_cfg: Optional[VehicleTypeConfig] = None
    accepted_plugs: Tuple[str, ...] = ("AC", "DC")

    state: str = "IDLE"  # IDLE, TO_PICKUP, TO_DROP, TO_CHARGER, QUEUED, CHARGING, WAITING, BROKEN
    current_job_id: Optional[str] = None
    current_payload_kg: float = 0.0
    target_charger_id: Optional[str] = None
    queued_job_id: Optional[str] = None
    requested_charge_target_soc: Optional[float] = None
    broken_until: float = 0.0
    time_free: float = 0.0
    consecutive_waits: int = 0

    # Active leg / charge tracking for disruptions & interpolation
    leg_from_key: int = 0
    leg_to_key: int = 0
    leg_start_t: float = 0.0
    leg_end_t: float = 0.0
    leg_id: int = 0
    leg_total_km: float = 0.0
    leg_travelled_km: float = 0.0
    leg_remaining_km: float = 0.0
    leg_payload_kg: float = 0.0
    leg_progress: float = 0.0
    current_lat: float = 0.0
    current_lon: float = 0.0
    charge_plug_idx: Optional[int] = None
    charge_start_t: float = 0.0
    charge_start_energy: float = 0.0
    charge_target_soc: float = 0.80
    charge_expected_result: Optional[ChargeSessionResult] = None
    queue_enter_t: float = 0.0

    # Cumulative stats
    start_energy_kwh: float = 0.0
    distance_km: float = 0.0
    energy_used_kwh: float = 0.0
    energy_charged_kwh: float = 0.0
    grid_energy_kwh: float = 0.0
    cost_inr: float = 0.0
    drive_minutes: float = 0.0
    charge_minutes: float = 0.0
    queue_minutes: float = 0.0
    idle_wait_minutes: float = 0.0
    min_soc_reached: float = 1.0
    stress_score: float = 0.0

    @property
    def soc(self) -> float:
        return float(self.energy_kwh / max(self.usable_capacity_kwh, 1e-9))


@dataclass
class JobState:
    id: str
    pickup_key: int
    drop_key: int
    weight_kg: float
    release_time: float
    deadline: float
    service_time: float
    priority: str
    divisible: bool = False
    parent_job_id: Optional[str] = None
    status: str = "PENDING"  # PENDING, ASSIGNED, RESERVED, DONE, LATE_DONE, FAILED, SPLIT
    assigned_van_id: Optional[str] = None
    picked_up: bool = False
    completed_time: Optional[float] = None


@dataclass
class PlugState:
    index: int
    plug_type: str
    power_kw: float
    occupied_by: Optional[str] = None
    active_power_kw: float = 0.0
    reserved_for: Optional[str] = None


@dataclass
class ChargerState:
    id: str
    name: str
    node_key: int
    plugs: List[PlugState]
    queue: Deque[str] = field(default_factory=deque)
    operational: bool = True
    site_max_kw: float = 120.0
    maintenance_windows: List[Tuple[float, float]] = field(default_factory=list)

    def is_operational_at(self, t_min: float) -> bool:
        if not self.operational:
            return False
        for m_start, m_end in self.maintenance_windows:
            if m_start <= t_min < m_end:
                return False
        return True

    def available_site_kw(self) -> float:
        used_kw = sum(p.active_power_kw for p in self.plugs if p.occupied_by is not None)
        return float(max(0.0, self.site_max_kw - used_kw))

    def accepts_van(self, van: VanState) -> bool:
        for p in self.plugs:
            if p.plug_type not in van.accepted_plugs:
                continue
            if p.plug_type == "DC" and van.max_dc_kw > 0:
                return True
            if p.plug_type == "AC" and van.max_ac_kw > 0:
                return True
        return False

    def free_plugs_for(self, van: VanState) -> List[PlugState]:
        res: List[PlugState] = []
        for p in self.plugs:
            if p.occupied_by is None and p.plug_type in van.accepted_plugs and p.reserved_for in (None, van.id):
                if (p.plug_type == "DC" and van.max_dc_kw > 0) or (
                    p.plug_type == "AC" and van.max_ac_kw > 0
                ):
                    res.append(p)
        return res


class FleetSimulator:
    """Discrete-event simulator for Nagpur EV delivery fleet."""

    def __init__(
        self,
        geo: NagpurGeo,
        cfg: VoltFleetConfig,
        scenario: Scenario,
        exec_energy_scale: float = 1.0,
        exec_traffic_noise: bool = False,
        allow_empirical_stranding: bool = False,
    ) -> None:
        self.geo = geo
        self.cfg = cfg
        self.scenario = scenario
        self.exec_energy_scale: float = float(exec_energy_scale)
        self.exec_traffic_noise: bool = bool(exec_traffic_noise)
        self.allow_empirical_stranding: bool = bool(allow_empirical_stranding)
        self._exec_rng = np.random.default_rng(int(scenario.seed) + 7919)

        self.t: float = 0.0
        self.day_end: float = float(cfg.operating_day.total_minutes)
        self.done: bool = False
        self._seq: int = 0
        self._heap: List[Tuple[float, int, str, Dict[str, Any]]] = []

        self.traffic = TrafficModel(
            cfg.traffic,
            episode_scale=scenario.traffic_episode_scale,
            start_hour=cfg.operating_day.start_hour,
        )

        # Initialize vans
        self.vans: Dict[str, VanState] = {}
        self.van_order: List[str] = []
        for vs in scenario.vans:
            usable = vs.battery_kwh * vs.health
            start_e = usable * vs.start_soc
            lat0, lon0 = geo.coords(vs.home_hub_key)
            vt_cfg = cfg.fleet.vehicle_types.get(vs.van_type)
            acc_plugs = tuple(vt_cfg.accepted_plugs) if vt_cfg is not None else ("AC", "DC")
            v = VanState(
                id=vs.id,
                van_type=vs.van_type,
                home_hub_key=vs.home_hub_key,
                node_key=vs.home_hub_key,
                usable_capacity_kwh=usable,
                energy_kwh=start_e,
                health=vs.health,
                base_kwh_per_km=vs.base_kwh_per_km,
                payload_kg=vs.payload_kg,
                max_dc_kw=vs.max_dc_kw,
                max_ac_kw=vs.max_ac_kw,
                consumption_scale=vs.consumption_scale,
                vehicle_type_cfg=vt_cfg,
                accepted_plugs=acc_plugs,
                leg_from_key=vs.home_hub_key,
                leg_to_key=vs.home_hub_key,
                current_lat=lat0,
                current_lon=lon0,
                start_energy_kwh=start_e,
                min_soc_reached=vs.start_soc,
            )
            self.vans[v.id] = v
            self.van_order.append(v.id)

        # Initialize chargers
        self.chargers: Dict[str, ChargerState] = {}
        self.charger_order: List[str] = []
        for cs in scenario.chargers:
            plugs = [
                PlugState(index=idx, plug_type=p.type, power_kw=p.power_kw)
                for idx, p in enumerate(cs.plugs)
            ]
            c = ChargerState(
                id=cs.id,
                name=cs.name,
                node_key=cs.node_key,
                plugs=plugs,
                site_max_kw=cfg.charging.default_site_max_kw,
            )
            self.chargers[c.id] = c
            self.charger_order.append(c.id)

        # Initialize jobs
        self.jobs: Dict[str, JobState] = {}
        self.job_order: List[str] = []
        for js in scenario.jobs:
            j = JobState(
                id=js.id,
                pickup_key=js.pickup_key,
                drop_key=js.drop_key,
                weight_kg=js.weight_kg,
                release_time=js.release_time,
                deadline=js.deadline,
                service_time=js.service_time,
                priority=js.priority,
                divisible=getattr(js, "divisible", False),
                parent_job_id=getattr(js, "parent_job_id", None),
            )
            self.jobs[j.id] = j
            self.job_order.append(j.id)
            if j.release_time <= 0.0:
                j.status = "PENDING"
            else:
                j.status = "FUTURE"
                self._push_event(j.release_time, "JOB_RELEASE", {"job_id": j.id})

        # Schedule disruptions
        for d in scenario.disruptions:
            self._push_event(d.time, "DISRUPTION_START", {"kind": d.kind, "params": d.params})

        # Schedule initial VAN_FREE at t=0 in fixed van_id order
        for vid in self.van_order:
            self._push_event(0.0, "VAN_FREE", {"van_id": vid})

        # Bookkeeping & logs
        self.forced_charges: int = 0
        self.strandings: int = 0
        self.peak_concurrent_charging_kw: float = 0.0
        self.total_plug_busy_minutes: float = 0.0
        self.event_log: List[Dict[str, Any]] = []
        self.pending_decision_van_id: Optional[str] = None
        self.defer_finalize: bool = False
        self._extra_job_counter: int = 0

        # Per-step delta tracking for RL reward attribution
        self._step_deltas: Dict[str, Any] = self._fresh_step_deltas()

        # Flag overweight indivisible jobs at intake so RL excludes them
        max_fleet_payload = max((v.payload_kg for v in self.vans.values()), default=0.0)
        for j in self.jobs.values():
            if not j.divisible and j.weight_kg > max_fleet_payload:
                j.status = "UNSERVICEABLE_WEIGHT"
                self._log(
                    "unserviceable_weight",
                    job_id=j.id,
                    from_key=j.pickup_key,
                    to_key=j.drop_key,
                    reason=f"Order {j.id} ({j.weight_kg:.1f}kg) indivisible and exceeds max fleet capacity ({max_fleet_payload:.1f}kg)",
                )

    def _fresh_step_deltas(self) -> Dict[str, Any]:
        return {
            "on_time_deliveries": 0,
            "urgent_on_time": 0,
            "late_lateness_list": [],
            "failed_jobs": 0,
            "energy_cost_inr": 0.0,
            "energy_used_kwh": 0.0,
            "queue_minutes": 0.0,
            "idle_wait_minutes": 0.0,
            "stress_added": 0.0,
            "peak_unneeded_charges": 0,
            "forced_charges": 0,
            "strandings": 0,
        }

    def pop_step_deltas(self) -> Dict[str, Any]:
        d = self._step_deltas
        self._step_deltas = self._fresh_step_deltas()
        return d

    def _push_event(self, time: float, etype: str, payload: Dict[str, Any]) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (float(time), self._seq, etype, payload))

    def _log(
        self,
        etype: str,
        van_id: Optional[str] = None,
        job_id: Optional[str] = None,
        charger_id: Optional[str] = None,
        from_key: Optional[int] = None,
        to_key: Optional[int] = None,
        soc_pct: Optional[float] = None,
        kwh: float = 0.0,
        cost_inr: float = 0.0,
        reason: str = "",
    ) -> None:
        from_coords = list(self.geo.coords(from_key)) if from_key is not None else None
        to_coords = list(self.geo.coords(to_key)) if to_key is not None else None
        self.event_log.append(
            {
                "t": round(float(self.t), 2),
                "type": etype,
                "van": van_id,
                "job": job_id,
                "charger": charger_id,
                "from": from_coords,
                "to": to_coords,
                "soc": round(float(soc_pct), 2) if soc_pct is not None else None,
                "kwh": round(float(kwh), 4),
                "cost_inr": round(float(cost_inr), 2),
                "reason": reason,
            }
        )

    def _effective_speed_and_time(
        self, from_key: int, to_key: int, van: VanState, at_t: Optional[float] = None
    ) -> Tuple[float, float, float]:
        dist = self.geo.dist(from_key, to_key)
        base_t = self.geo.time(from_key, to_key)
        t_eval = self.t if at_t is None else float(at_t)
        zone = self.geo.zone(from_key)
        v_max = van.vehicle_type_cfg.max_speed_kmh if van.vehicle_type_cfg is not None else 65.0
        if self.traffic.profile_data is not None:
            speed = self.traffic.speed_kmh(t_eval, zone, vehicle_max_kmh=v_max)
            t_min = self.traffic.travel_time_min(dist, t_eval, zone, vehicle_max_kmh=v_max)
        else:
            tf = self.traffic.factor(t_eval, zone)
            speed = min(v_max, 22.0 / max(0.25, tf))
            t_min = leg_time_min(base_t, tf)
        return dist, speed, t_min

    def _leg_energy_only(
        self, from_key: int, to_key: int, van: VanState, payload_kg: float, at_t: Optional[float] = None
    ) -> float:
        dist = self.geo.dist(from_key, to_key)
        if dist <= 0.0:
            return 0.0
        t_eval = self.t if at_t is None else float(at_t)
        zone = self.geo.zone(from_key)
        tf = self.traffic.factor(t_eval, zone)
        if self.traffic.profile_data is not None:
            v_max = van.vehicle_type_cfg.max_speed_kmh if van.vehicle_type_cfg is not None else 65.0
            speed = self.traffic.speed_kmh(t_eval, zone, vehicle_max_kmh=v_max)
        else:
            v_max = van.vehicle_type_cfg.max_speed_kmh if van.vehicle_type_cfg is not None else 65.0
            speed = min(v_max, 22.0 / max(0.25, tf))
        return leg_energy_kwh(
            dist,
            van.base_kwh_per_km,
            payload_kg,
            tf,
            self.cfg.energy,
            van.consumption_scale,
            vehicle_physics=van.vehicle_type_cfg,
            speed_kmh=speed,
        )

    def _leg_energy_and_time(
        self, from_key: int, to_key: int, van: VanState, payload_kg: float
    ) -> Tuple[float, float, float]:
        dist, speed, t_min = self._effective_speed_and_time(from_key, to_key, van)
        tf = self.traffic.factor(self.t, self.geo.zone(from_key))
        e = leg_energy_kwh(
            dist,
            van.base_kwh_per_km,
            payload_kg,
            tf,
            self.cfg.energy,
            van.consumption_scale,
            vehicle_physics=van.vehicle_type_cfg,
            speed_kmh=speed,
        )
        return e, t_min, dist

    def min_energy_to_nearest_working_charger(self, from_key: int, van: VanState) -> float:
        best_dist = float("inf")
        t_now = self.t
        dist_fn = self.geo.dist
        chargers = self.chargers
        for cid in self.charger_order:
            ch = chargers[cid]
            if not ch.is_operational_at(t_now) or not ch.accepts_van(van):
                continue
            d = dist_fn(from_key, ch.node_key)
            if d < best_dist:
                best_dist = d
        if best_dist == float("inf"):
            return float("inf")
        zone = self.geo.zone(from_key)
        tf = self.traffic.factor(t_now, zone)
        v_max = van.vehicle_type_cfg.max_speed_kmh if van.vehicle_type_cfg is not None else 65.0
        speed = self.traffic.speed_kmh(t_now, zone, vehicle_max_kmh=v_max) if self.traffic.profile_data is not None else None
        return leg_energy_kwh(
            best_dist,
            van.base_kwh_per_km,
            0.0,
            tf,
            self.cfg.energy,
            van.consumption_scale,
            vehicle_physics=van.vehicle_type_cfg,
            speed_kmh=speed,
        )

    def is_job_feasible(self, van: VanState, job: JobState, check_deadline: bool = False) -> bool:
        if job.status != "PENDING" or job.weight_kg > van.payload_kg:
            return False
        e1, t1, _ = self._leg_energy_and_time(van.node_key, job.pickup_key, van, 0.0)
        t_drop_start = self.t + t1 + self.cfg.operating_day.pickup_load_min
        if check_deadline:
            dist2, speed2, t2 = self._effective_speed_and_time(job.pickup_key, job.drop_key, van, at_t=t_drop_start)
            tf_drop = self.traffic.factor(t_drop_start, self.geo.zone(job.pickup_key))
            e2 = leg_energy_kwh(
                dist2,
                van.base_kwh_per_km,
                job.weight_kg,
                tf_drop,
                self.cfg.energy,
                van.consumption_scale,
                vehicle_physics=van.vehicle_type_cfg,
                speed_kmh=speed2,
            )
        else:
            t2 = 0.0
            e2 = self._leg_energy_only(job.pickup_key, job.drop_key, van, job.weight_kg, at_t=t_drop_start)
        e_chg = self.min_energy_to_nearest_working_charger(job.drop_key, van)
        reserve_kwh = compute_planning_reserve_kwh(van.usable_capacity_kwh, e1 + e2, self.cfg.fleet)
        if (van.energy_kwh - (e1 + e2 + e_chg)) < reserve_kwh - 1e-9:
            return False
        if check_deadline:
            finish_t = t_drop_start + t2 + job.service_time
            if finish_t > job.deadline:
                return False
        return True

    def is_charger_feasible(self, van: VanState, charger: ChargerState, emergency: bool = False) -> bool:
        if not charger.is_operational_at(self.t) or not charger.accepts_van(van):
            return False
        if van.soc >= self.cfg.charging.useful_soc_limit - 1e-9:
            return False
        e = self._leg_energy_only(van.node_key, charger.node_key, van, 0.0)
        margin_kwh = (
            compute_emergency_margin_kwh(van.usable_capacity_kwh, self.cfg.fleet)
            if emergency
            else compute_planning_reserve_kwh(van.usable_capacity_kwh, e, self.cfg.fleet)
        )
        return (van.energy_kwh - e) >= margin_kwh - 1e-9

    def pending_jobs(self) -> List[JobState]:
        return [self.jobs[jid] for jid in self.job_order if self.jobs[jid].status == "PENDING"]

    def operational_chargers(self) -> List[ChargerState]:
        return [self.chargers[cid] for cid in self.charger_order if self.chargers[cid].is_operational_at(self.t)]

    def _consume_leg_energy(self, van: VanState, e: float, dist_km: float, drive_min: float) -> None:
        actual_e = float(e) * self.exec_energy_scale
        if van.energy_kwh - actual_e < -1e-6:
            self.strandings += 1
            self._step_deltas["strandings"] += 1
            if not self.allow_empirical_stranding:
                raise RuntimeError(
                    f"Stranding bug: van {van.id} at t={self.t:.2f} needed {actual_e:.4f} kWh, has {van.energy_kwh:.4f} kWh"
                )
            van.energy_used_kwh += van.energy_kwh
            self._step_deltas["energy_used_kwh"] += van.energy_kwh
            van.energy_kwh = 0.0
            van.distance_km += dist_km
            van.drive_minutes += drive_min
            van.min_soc_reached = 0.0
            if van.current_job_id is not None and van.current_job_id in self.jobs:
                j = self.jobs[van.current_job_id]
                if j.status == "ASSIGNED":
                    j.status = "FAILED"
                    self._step_deltas["failed_jobs"] += 1
                van.current_job_id = None
                van.current_payload_kg = 0.0
            if van.queued_job_id is not None and van.queued_job_id in self.jobs:
                qj = self.jobs[van.queued_job_id]
                if qj.status == "RESERVED":
                    qj.status = "PENDING"
                    qj.assigned_van_id = None
                van.queued_job_id = None
            van.state = "BROKEN"
            van.broken_until = self.day_end + 1.0
            self._log(
                "stranding",
                van_id=van.id,
                from_key=van.node_key,
                to_key=van.leg_to_key,
                soc_pct=0.0,
                kwh=actual_e,
                reason=f"Empirical stranding under model mismatch (needed {actual_e:.2f} kWh)",
            )
            return
        van.energy_kwh = max(0.0, van.energy_kwh - actual_e)
        van.energy_used_kwh += actual_e
        van.distance_km += dist_km
        van.drive_minutes += drive_min
        van.min_soc_reached = min(van.min_soc_reached, van.soc)
        stress = deep_discharge_stress(van.soc, self.cfg.stress)
        van.stress_score += stress
        self._step_deltas["energy_used_kwh"] += actual_e
        self._step_deltas["stress_added"] += stress

    def _update_peak_charging_kw(self) -> None:
        total_kw = sum(
            p.active_power_kw
            for c in self.chargers.values()
            for p in c.plugs
            if p.occupied_by is not None
        )
        if total_kw > self.peak_concurrent_charging_kw:
            self.peak_concurrent_charging_kw = total_kw

    def _start_charging_on_plug(self, van: VanState, charger: ChargerState, plug: PlugState) -> None:
        base_target = (
            van.requested_charge_target_soc
            if van.requested_charge_target_soc is not None
            else self.cfg.fleet.charge_target_frac
        )
        target_soc = max(base_target, van.soc + 0.05)
        target_soc = min(target_soc, 1.0)
        van.requested_charge_target_soc = None
        if van.soc > 0.50 and price_per_kwh(self.t, plug.plug_type, self.cfg.tariff) >= self.cfg.tariff.peak_inr_per_kwh:
            self._step_deltas["peak_unneeded_charges"] += 1

        taper_start = van.vehicle_type_cfg.taper_start_soc if van.vehicle_type_cfg is not None else None
        taper_end = van.vehicle_type_cfg.taper_end_power_frac if van.vehicle_type_cfg is not None else None
        site_avail = charger.available_site_kw()

        res = simulate_charging_session(
            start_t_min=self.t,
            start_energy_kwh=van.energy_kwh,
            usable_capacity_kwh=van.usable_capacity_kwh,
            target_soc=target_soc,
            plug_kw=plug.power_kw,
            plug_type=plug.plug_type,
            van_max_ac_kw=van.max_ac_kw,
            van_max_dc_kw=van.max_dc_kw,
            tariff=self.cfg.tariff,
            charging_cfg=self.cfg.charging,
            stress_cfg=self.cfg.stress,
            max_end_t_min=self.day_end,
            site_available_kw=site_avail,
            taper_start_soc=taper_start,
            taper_end_power_frac=taper_end,
        )

        van.state = "CHARGING"
        van.target_charger_id = charger.id
        van.charge_plug_idx = plug.index
        van.charge_start_t = self.t
        van.charge_start_energy = van.energy_kwh
        van.charge_target_soc = target_soc
        van.charge_expected_result = res

        van_limit = van.max_dc_kw if plug.plug_type == "DC" else van.max_ac_kw
        plug.occupied_by = van.id
        plug.reserved_for = None
        plug.active_power_kw = min(plug.power_kw, van_limit, site_avail)
        self._update_peak_charging_kw()

        self._log(
            "charge_start",
            van_id=van.id,
            charger_id=charger.id,
            from_key=charger.node_key,
            to_key=charger.node_key,
            soc_pct=van.soc * 100.0,
            kwh=res.energy_added_kwh,
            cost_inr=res.cost_inr,
            reason=f"Plug {plug.index} ({plug.plug_type} {plug.power_kw}kW), est {res.duration_min:.1f}m",
        )
        self._push_event(
            self.t + res.duration_min,
            "CHARGE_END",
            {
                "van_id": van.id,
                "charger_id": charger.id,
                "plug_idx": plug.index,
                "start_t": self.t,
                "result": res,
            },
        )

    def _interrupt_charging(self, van: VanState, charger: ChargerState) -> None:
        """Credit partial charging from charge_start_t to self.t when interrupted by outage."""
        if van.charge_plug_idx is None:
            return
        plug = charger.plugs[van.charge_plug_idx]
        elapsed = max(0.0, self.t - van.charge_start_t)
        taper_start = van.vehicle_type_cfg.taper_start_soc if van.vehicle_type_cfg is not None else None
        taper_end = van.vehicle_type_cfg.taper_end_power_frac if van.vehicle_type_cfg is not None else None
        res = simulate_charging_session(
            start_t_min=van.charge_start_t,
            start_energy_kwh=van.charge_start_energy,
            usable_capacity_kwh=van.usable_capacity_kwh,
            target_soc=van.charge_target_soc,
            plug_kw=plug.power_kw,
            plug_type=plug.plug_type,
            van_max_ac_kw=van.max_ac_kw,
            van_max_dc_kw=van.max_dc_kw,
            tariff=self.cfg.tariff,
            charging_cfg=self.cfg.charging,
            stress_cfg=self.cfg.stress,
            max_end_t_min=self.t,
            site_available_kw=max(plug.active_power_kw, charger.available_site_kw()),
            taper_start_soc=taper_start,
            taper_end_power_frac=taper_end,
        )
        van.energy_kwh = res.end_energy_kwh
        van.energy_charged_kwh += res.energy_added_kwh
        van.grid_energy_kwh += res.grid_energy_kwh
        van.cost_inr += res.cost_inr
        van.charge_minutes += elapsed
        van.stress_score += res.stress_added
        self.total_plug_busy_minutes += elapsed

        self._step_deltas["energy_cost_inr"] += res.cost_inr
        self._step_deltas["stress_added"] += res.stress_added

        plug.occupied_by = None
        plug.active_power_kw = 0.0
        van.charge_plug_idx = None
        van.charge_expected_result = None
        van.target_charger_id = None
        van.state = "IDLE"
        van.time_free = self.t
        self._push_event(self.t, "VAN_FREE", {"van_id": van.id})

    def _best_reachable_charger(self, van: VanState, emergency: bool = True) -> Optional[ChargerState]:
        best_ch: Optional[ChargerState] = None
        best_score = float("inf")
        for cid in self.charger_order:
            ch = self.chargers[cid]
            if not self.is_charger_feasible(van, ch, emergency=emergency):
                continue
            _, t_min, _ = self._leg_energy_and_time(van.node_key, ch.node_key, van, 0.0)
            q_pen = len(ch.queue) * 15.0
            if t_min + q_pen < best_score:
                best_score = t_min + q_pen
                best_ch = ch
        return best_ch

    def _all_jobs_finished(self) -> bool:
        for j in self.jobs.values():
            if j.status in ("PENDING", "ASSIGNED", "RESERVED", "FUTURE"):
                return False
        return True

    def _has_future_events(self) -> bool:
        return any(
            ev[2] in ("JOB_RELEASE", "DISRUPTION_START", "ROUTE_SEGMENT", "ARRIVE_PICKUP", "ARRIVE_DROP", "ARRIVE_CHARGER", "CHARGE_END", "DISRUPTION_END")
            for ev in self._heap
        )

    def _finalize_day(self) -> None:
        if self.done:
            return
        self.done = True
        for j in self.jobs.values():
            if j.status in ("PENDING", "ASSIGNED", "RESERVED", "FUTURE"):
                j.status = "FAILED"
                self._step_deltas["failed_jobs"] += 1
                self._log(
                    "job_failed",
                    job_id=j.id,
                    from_key=j.pickup_key,
                    to_key=j.drop_key,
                    reason="Unfinished at end of operating day (22:00)",
                )

    def inject_event(self, kind: str, **kwargs: Any) -> None:
        """Public API to inject live disruptions: van_breakdown, charger_outage, traffic_incident, urgent_job."""
        self._handle_disruption_start(kind, kwargs)

    def _handle_disruption_start(self, kind: str, params: Dict[str, Any]) -> None:
        if kind == "traffic_incident":
            zone = int(params["zone"])
            factor = float(params.get("factor", self.cfg.traffic.incident_multiplier))
            dur = float(params.get("duration_min", 45.0))
            self.traffic.add_incident(zone=zone, factor=factor, end_time=self.t + dur)
            self._log("incident", reason=f"Traffic incident in zone {zone} ({factor:.1f}x for {dur:.0f}m)")
        elif kind == "road_closure":
            zone = int(params["zone"])
            detour = float(params.get("detour_factor", 1.6))
            dur = float(params.get("duration_min", 60.0))
            self.traffic.add_closure(zone=zone, detour_factor=detour, end_time=self.t + dur)
            self._log("road_closure", reason=f"Road closure in zone {zone} ({detour:.1f}x detour for {dur:.0f}m)")
        elif kind == "charger_outage":
            cid = str(params["charger_id"])
            dur = float(params.get("duration_min", 60.0))
            ch = self.chargers.get(cid)
            if ch is not None and ch.operational:
                ch.operational = False
                self._log("outage", charger_id=cid, from_key=ch.node_key, to_key=ch.node_key, reason=f"Charger {cid} outage for {dur:.0f}m")
                # Re-offer decisions to queued vans
                while ch.queue:
                    vid = ch.queue.popleft()
                    v = self.vans[vid]
                    q_wait = max(0.0, self.t - v.queue_enter_t)
                    v.queue_minutes += q_wait
                    self._step_deltas["queue_minutes"] += q_wait
                    v.state = "IDLE"
                    v.target_charger_id = None
                    v.time_free = self.t
                    self._push_event(self.t, "VAN_FREE", {"van_id": vid})
                # Interrupt actively charging vans at this station
                for p in ch.plugs:
                    if p.occupied_by is not None:
                        v = self.vans[p.occupied_by]
                        self._interrupt_charging(v, ch)
                self._push_event(self.t + dur, "DISRUPTION_END", {"kind": "charger_outage", "charger_id": cid})
        elif kind == "van_breakdown":
            vid = str(params["van_id"])
            dur = float(params.get("duration_min", 40.0))
            v = self.vans.get(vid)
            if v is not None and v.state != "BROKEN":
                prev_state = v.state
                # Snap node_key to nearest endpoint if broken down mid-leg
                if prev_state in ("TO_PICKUP", "TO_DROP", "TO_CHARGER"):
                    v.node_key = v.leg_from_key if v.leg_progress < 0.5 else v.leg_to_key
                if v.current_job_id is not None:
                    job = self.jobs[v.current_job_id]
                    if not job.picked_up:
                        job.status = "PENDING"
                        job.assigned_van_id = None
                    else:
                        # Parcel on board: stage explicit rescue job at broken van's node with configured transfer time
                        transfer_min = float(self.cfg.operating_day.rescue_transfer_min)
                        job.status = "PENDING"
                        job.pickup_key = v.node_key
                        job.picked_up = False
                        job.assigned_van_id = None
                        job.service_time += transfer_min
                        self._log(
                            "transfer_requested",
                            van_id=vid,
                            job_id=job.id,
                            from_key=v.node_key,
                            to_key=job.drop_key,
                            soc_pct=v.soc * 100.0,
                            reason=f"Van {vid} breakdown with {job.id} onboard: rescue staged at node {v.node_key} (+{transfer_min:.0f}m transfer)",
                        )
                    v.current_job_id = None
                    v.current_payload_kg = 0.0
                if v.queued_job_id is not None and v.queued_job_id in self.jobs:
                    qj = self.jobs[v.queued_job_id]
                    if qj.status == "RESERVED":
                        qj.status = "PENDING"
                        qj.assigned_van_id = None
                    v.queued_job_id = None
                if prev_state == "CHARGING" and v.target_charger_id is not None:
                    self._interrupt_charging(v, self.chargers[v.target_charger_id])
                elif prev_state == "QUEUED" and v.target_charger_id is not None:
                    ch = self.chargers[v.target_charger_id]
                    if vid in ch.queue:
                        ch.queue.remove(vid)
                    v.target_charger_id = None
                v.state = "BROKEN"
                v.broken_until = self.t + dur
                self._log("breakdown", van_id=vid, from_key=v.node_key, to_key=v.node_key, soc_pct=v.soc * 100.0, reason=f"Van {vid} breakdown for {dur:.0f}m (was {prev_state})")
                self._push_event(self.t + dur, "DISRUPTION_END", {"kind": "van_breakdown", "van_id": vid})
        elif kind == "urgent_job":
            self._extra_job_counter += 1
            jid = f"JU{self._extra_job_counter:02d}"
            pickup_key = int(params.get("pickup_key", self.geo.hub_keys[0]))
            drop_key = int(params.get("drop_key", params.get("drop_node", self.geo.customer_keys[0])))
            weight_kg = float(params.get("weight_kg", params.get("weight", 50.0)))
            deadline_in = float(params.get("deadline_in_min", 45.0))
            j = JobState(
                id=jid,
                pickup_key=pickup_key,
                drop_key=drop_key,
                weight_kg=weight_kg,
                release_time=self.t,
                deadline=min(self.day_end, self.t + deadline_in),
                service_time=self.cfg.operating_day.drop_service_min,
                priority="urgent",
                status="PENDING",
            )
            self.jobs[jid] = j
            self.job_order.append(jid)
            self._log("urgent_job", job_id=jid, from_key=pickup_key, to_key=drop_key, reason=f"Urgent order {jid} ({weight_kg}kg, due in {deadline_in:.0f}m)")
        elif kind == "battery_drop":
            vid = str(params["van_id"])
            v = self.vans.get(vid)
            if v is not None:
                drop_frac = float(params.get("drop_frac", 0.15))
                drop_kwh = float(params.get("drop_kwh", drop_frac * v.usable_capacity_kwh))
                actual_drop = min(max(0.0, drop_kwh), max(0.0, v.energy_kwh - 0.02 * v.usable_capacity_kwh))
                v.energy_kwh -= actual_drop
                v.energy_used_kwh += actual_drop
                v.min_soc_reached = min(v.min_soc_reached, v.soc)
                self._step_deltas["energy_used_kwh"] += actual_drop
                self._log(
                    "battery_drop",
                    van_id=vid,
                    from_key=v.node_key,
                    to_key=v.node_key,
                    soc_pct=v.soc * 100.0,
                    kwh=actual_drop,
                    reason=f"Unexpected battery drop -{actual_drop:.2f} kWh (SoC now {v.soc*100:.1f}%)",
                )
                if v.state == "IDLE":
                    self._push_event(self.t, "VAN_FREE", {"van_id": vid})

    def split_divisible_job(self, job_id: str) -> Optional[Tuple[JobState, JobState]]:
        """Split a divisible pending package into two coordinated half-weight deliveries."""
        job = self.jobs.get(job_id)
        if job is None or not job.divisible or job.status != "PENDING":
            return None
        w1 = round(job.weight_kg * 0.5, 1)
        w2 = round(job.weight_kg - w1, 1)
        job.status = "SPLIT"
        j1 = JobState(
            id=f"{job.id}_A",
            pickup_key=job.pickup_key,
            drop_key=job.drop_key,
            weight_kg=w1,
            release_time=job.release_time,
            deadline=job.deadline,
            service_time=job.service_time,
            priority=job.priority,
            divisible=False,
            parent_job_id=job.id,
            status="PENDING",
        )
        j2 = JobState(
            id=f"{job.id}_B",
            pickup_key=job.pickup_key,
            drop_key=job.drop_key,
            weight_kg=w2,
            release_time=job.release_time,
            deadline=job.deadline,
            service_time=job.service_time,
            priority=job.priority,
            divisible=False,
            parent_job_id=job.id,
            status="PENDING",
        )
        self.jobs[j1.id] = j1
        self.jobs[j2.id] = j2
        self.job_order.extend([j1.id, j2.id])
        self._log(
            "split_job",
            job_id=job.id,
            from_key=job.pickup_key,
            to_key=job.drop_key,
            reason=f"Split divisible package {job.id} ({job.weight_kg}kg) into {j1.id} ({w1}kg) + {j2.id} ({w2}kg)",
        )
        return j1, j2

    def _interpolate_moving_vans(self, at_t: float) -> None:
        """Update visual lat/lon of vans currently moving between segments at continuous time at_t."""
        for v in self.vans.values():
            if v.state in ("TO_PICKUP", "TO_DROP", "TO_CHARGER") and v.leg_end_t > v.leg_start_t + 1e-9:
                p = max(0.0, min(1.0, (at_t - v.leg_start_t) / (v.leg_end_t - v.leg_start_t)))
                lat0, lon0 = self.geo.coords(v.leg_from_key)
                lat1, lon1 = self.geo.coords(v.leg_to_key)
                v.current_lat = lat0 + p * (lat1 - lat0)
                v.current_lon = lon0 + p * (lon1 - lon0)

    def run_until_decision(self, max_t: Optional[float] = None) -> Optional[str]:
        """Advance event heap until a van needs a decision, max_t is reached, or day ends."""
        if self.done:
            return None
        if self.pending_decision_van_id is not None:
            return self.pending_decision_van_id

        while self._heap:
            if max_t is not None and self._heap[0][0] > min(self.day_end, max_t) + 1e-9:
                self.t = min(self.day_end, max_t)
                self.traffic.prune_expired(self.t)
                self._interpolate_moving_vans(self.t)
                if self.t >= self.day_end - 1e-9 and not self._has_future_events():
                    self._finalize_day()
                return None

            t_ev, _, etype, payload = heapq.heappop(self._heap)
            if t_ev > self.day_end + 1e-9:
                self.t = self.day_end
                self._finalize_day()
                return None

            self.t = t_ev
            self.traffic.prune_expired(self.t)

            if etype == "JOB_RELEASE":
                job = self.jobs[payload["job_id"]]
                if job.status == "FUTURE":
                    job.status = "PENDING"
                    self._log(
                        "job_release",
                        job_id=job.id,
                        from_key=job.pickup_key,
                        to_key=job.drop_key,
                        reason=f"New order {job.id} arrived ({job.weight_kg:.0f}kg, due {job.deadline:.0f}m)",
                    )
            elif etype == "DISRUPTION_START":
                self._handle_disruption_start(payload["kind"], payload["params"])
            elif etype == "DISRUPTION_END":
                kind = payload["kind"]
                if kind == "charger_outage":
                    ch = self.chargers[payload["charger_id"]]
                    ch.operational = True
                elif kind == "van_breakdown":
                    v = self.vans[payload["van_id"]]
                    v.state = "IDLE"
                    v.time_free = self.t
                    self._push_event(self.t, "VAN_FREE", {"van_id": v.id})
            elif etype == "ARRIVE_PICKUP":
                v = self.vans[payload["van_id"]]
                job = self.jobs[payload["job_id"]]
                if v.state != "TO_PICKUP" or v.current_job_id != job.id:
                    continue
                v.node_key = job.pickup_key
                # Check if a mid-leg traffic incident made pickup->drop unsafe before loading parcel
                load_t = self.cfg.operating_day.pickup_load_min
                dist2, speed2, _ = self._effective_speed_and_time(job.pickup_key, job.drop_key, v, at_t=self.t + load_t)
                tf2 = self.traffic.factor(self.t + load_t, self.geo.zone(job.pickup_key))
                e2 = leg_energy_kwh(
                    dist2,
                    v.base_kwh_per_km,
                    job.weight_kg,
                    tf2,
                    self.cfg.energy,
                    v.consumption_scale,
                    vehicle_physics=v.vehicle_type_cfg,
                    speed_kmh=speed2,
                )
                e_chg = self.min_energy_to_nearest_working_charger(job.drop_key, v)
                reserve_kwh = self.cfg.fleet.safe_reserve_frac * v.usable_capacity_kwh
                if (v.energy_kwh - (e2 + e_chg)) < reserve_kwh - 1e-9 or (v.energy_kwh - e2) < 0.0:
                    job.status = "PENDING"
                    job.picked_up = False
                    job.assigned_van_id = None
                    v.current_job_id = None
                    v.state = "IDLE"
                    v.time_free = self.t
                    self._log(
                        "wait",
                        van_id=v.id,
                        job_id=job.id,
                        from_key=v.leg_from_key,
                        to_key=job.pickup_key,
                        soc_pct=v.soc * 100.0,
                        reason=f"Traffic spike at pickup: released {job.id} to preserve reserve",
                    )
                    self._push_event(self.t, "VAN_FREE", {"van_id": v.id})
                    continue

                job.picked_up = True
                v.current_payload_kg = job.weight_kg
                self._log(
                    "arrive_pickup",
                    van_id=v.id,
                    job_id=job.id,
                    from_key=v.leg_from_key,
                    to_key=job.pickup_key,
                    soc_pct=v.soc * 100.0,
                    reason=f"Picked up {job.id} ({job.weight_kg}kg)",
                )
                # Drive pickup -> drop after pickup_load_min using segmented rolling updates
                self._start_leg(
                    v,
                    new_state="TO_DROP",
                    from_key=job.pickup_key,
                    to_key=job.drop_key,
                    payload_kg=job.weight_kg,
                    start_t=self.t + load_t,
                    finish_etype="ARRIVE_DROP",
                    finish_payload={"van_id": v.id, "job_id": job.id},
                )
            elif etype == "ROUTE_SEGMENT":
                v = self.vans[payload["van_id"]]
                if v.leg_id != payload["leg_id"] or v.state not in ("TO_PICKUP", "TO_DROP", "TO_CHARGER"):
                    continue
                seg_idx = int(payload["seg_idx"])
                n_segs = int(payload["n_segs"])
                base_t = float(payload["base_t"])
                seg_t = float(payload["seg_t"])
                frac = 1.0 / n_segs
                seg_dist = v.leg_total_km * frac
                zone = self.geo.zone(v.leg_from_key)
                tf = self.traffic.factor(self.t, zone)
                v_max = v.vehicle_type_cfg.max_speed_kmh if v.vehicle_type_cfg is not None else 65.0
                seg_speed = self.traffic.speed_kmh(self.t, zone, vehicle_max_kmh=v_max) if self.traffic.profile_data is not None else None
                seg_e = leg_energy_kwh(
                    seg_dist,
                    v.base_kwh_per_km,
                    v.leg_payload_kg,
                    tf,
                    self.cfg.energy,
                    v.consumption_scale,
                    vehicle_physics=v.vehicle_type_cfg,
                    speed_kmh=seg_speed,
                )
                # Guard against mid-segment stranding only when empirical stranding is disabled
                if not self.allow_empirical_stranding and v.energy_kwh - seg_e < 0.0:
                    seg_e = max(0.0, v.energy_kwh - 0.01 * v.usable_capacity_kwh)
                self._consume_leg_energy(v, seg_e, seg_dist, seg_t)
                if v.state == "BROKEN":
                    continue
                v.leg_travelled_km += seg_dist
                v.leg_remaining_km = max(0.0, v.leg_total_km - v.leg_travelled_km)
                v.leg_progress = (seg_idx + 1) / n_segs
                lat0, lon0 = self.geo.coords(v.leg_from_key)
                lat1, lon1 = self.geo.coords(v.leg_to_key)
                v.current_lat = lat0 + v.leg_progress * (lat1 - lat0)
                v.current_lon = lon0 + v.leg_progress * (lon1 - lon0)

                if seg_idx + 1 >= n_segs:
                    self._push_event(self.t, payload["finish_etype"], payload["finish_payload"])
                else:
                    rem_frac = 1.0 - v.leg_progress
                    if self.traffic.profile_data is not None:
                        rem_t_total = self.traffic.travel_time_min(
                            v.leg_remaining_km,
                            self.t,
                            zone,
                            vehicle_max_kmh=v_max,
                            rng=self._exec_rng if self.exec_traffic_noise else None,
                            apply_noise=self.exec_traffic_noise,
                        )
                        rem_t_next = rem_t_total / max(1, (n_segs - seg_idx - 1))
                        v.leg_end_t = self.t + rem_t_total
                    else:
                        rem_t_next = leg_time_min(base_t * frac, tf)
                        v.leg_end_t = self.t + leg_time_min(base_t * rem_frac, tf)
                    rem_e = leg_energy_kwh(
                        v.leg_remaining_km,
                        v.base_kwh_per_km,
                        v.leg_payload_kg,
                        tf,
                        self.cfg.energy,
                        v.consumption_scale,
                        vehicle_physics=v.vehicle_type_cfg,
                        speed_kmh=seg_speed,
                    )
                    reserve_kwh = self.cfg.fleet.safe_reserve_frac * v.usable_capacity_kwh
                    # Rolling safety check mid-journey
                    if v.state == "TO_PICKUP" and v.current_job_id in self.jobs:
                        e_chg_dest = self.min_energy_to_nearest_working_charger(v.leg_to_key, v)
                        if (v.energy_kwh - rem_e - e_chg_dest) < reserve_kwh - 1e-9:
                            job = self.jobs[v.current_job_id]
                            job.status = "PENDING"
                            job.assigned_van_id = None
                            v.current_job_id = None
                            v.node_key = v.leg_from_key if v.leg_progress < 0.5 else v.leg_to_key
                            v.state = "IDLE"
                            v.time_free = self.t
                            self._log(
                                "wait",
                                van_id=v.id,
                                job_id=job.id,
                                from_key=v.leg_from_key,
                                to_key=v.node_key,
                                soc_pct=v.soc * 100.0,
                                reason=f"Rolling replan mid-route: released {job.id} due to low reserve ({v.soc*100:.0f}%)",
                            )
                            self._push_event(self.t, "VAN_FREE", {"van_id": v.id})
                            continue
                    elif v.state == "TO_DROP" and v.current_job_id in self.jobs:
                        if (v.energy_kwh - rem_e) < 0.03 * v.usable_capacity_kwh:
                            v.node_key = v.leg_from_key if v.leg_progress < 0.5 else v.leg_to_key
                            best_ch = self._best_reachable_charger(v)
                            if best_ch is not None:
                                job = self.jobs[v.current_job_id]
                                job.status = "RESERVED"
                                job.pickup_key = v.node_key
                                job.picked_up = False
                                v.queued_job_id = job.id
                                v.current_job_id = None
                                v.current_payload_kg = 0.0
                                self._dispatch_to_charger(
                                    v,
                                    best_ch,
                                    reason=f"Emergency mid-trip charge detour at {best_ch.id} before completing {job.id}",
                                    event_name="forced_charge",
                                )
                                continue

                    self._push_event(
                        self.t + rem_t_next,
                        "ROUTE_SEGMENT",
                        {
                            "van_id": v.id,
                            "leg_id": v.leg_id,
                            "seg_idx": seg_idx + 1,
                            "n_segs": n_segs,
                            "base_t": base_t,
                            "seg_t": rem_t_next,
                            "finish_etype": payload["finish_etype"],
                            "finish_payload": payload["finish_payload"],
                        },
                    )
            elif etype == "ARRIVE_DROP":
                v = self.vans[payload["van_id"]]
                job = self.jobs[payload["job_id"]]
                if v.state != "TO_DROP" or v.current_job_id != job.id:
                    continue
                v.node_key = job.drop_key
                finish_t = self.t + job.service_time
                job.completed_time = finish_t
                if finish_t <= job.deadline + 1e-9:
                    job.status = "DONE"
                    self._step_deltas["on_time_deliveries"] += 1
                    if job.priority == "urgent":
                        self._step_deltas["urgent_on_time"] += 1
                else:
                    job.status = "LATE_DONE"
                    self._step_deltas["late_lateness_list"].append(finish_t - job.deadline)

                self._log(
                    "arrive_drop",
                    van_id=v.id,
                    job_id=job.id,
                    from_key=v.leg_from_key,
                    to_key=job.drop_key,
                    soc_pct=v.soc * 100.0,
                    reason=f"Delivered {job.id} ({job.status})",
                )
                v.current_job_id = None
                v.current_payload_kg = 0.0
                v.state = "IDLE"
                v.time_free = finish_t
                self._push_event(finish_t, "VAN_FREE", {"van_id": v.id})
            elif etype == "ARRIVE_CHARGER":
                v = self.vans[payload["van_id"]]
                ch = self.chargers[payload["charger_id"]]
                if v.state != "TO_CHARGER" or v.target_charger_id != ch.id:
                    continue
                v.node_key = ch.node_key
                if not ch.operational:
                    v.state = "IDLE"
                    v.target_charger_id = None
                    v.time_free = self.t
                    self._push_event(self.t, "VAN_FREE", {"van_id": v.id})
                    continue
                free = ch.free_plugs_for(v)
                if free:
                    # Pick highest effective power plug
                    best_plug = max(
                        free,
                        key=lambda p: min(p.power_kw, v.max_dc_kw if p.plug_type == "DC" else v.max_ac_kw),
                    )
                    self._start_charging_on_plug(v, ch, best_plug)
                else:
                    v.state = "QUEUED"
                    v.queue_enter_t = self.t
                    ch.queue.append(v.id)
                    self._log(
                        "queue",
                        van_id=v.id,
                        charger_id=ch.id,
                        from_key=ch.node_key,
                        to_key=ch.node_key,
                        soc_pct=v.soc * 100.0,
                        reason=f"Queued at {ch.id} (pos {len(ch.queue)})",
                    )
            elif etype == "CHARGE_END":
                v = self.vans[payload["van_id"]]
                ch = self.chargers[payload["charger_id"]]
                plug_idx = int(payload["plug_idx"])
                res: ChargeSessionResult = payload["result"]
                if (
                    v.state != "CHARGING"
                    or v.target_charger_id != ch.id
                    or v.charge_plug_idx != plug_idx
                    or abs(v.charge_start_t - float(payload.get("start_t", -1.0))) > 1e-9
                ):
                    continue
                plug = ch.plugs[plug_idx]
                v.energy_kwh = res.end_energy_kwh
                v.energy_charged_kwh += res.energy_added_kwh
                v.grid_energy_kwh += res.grid_energy_kwh
                v.cost_inr += res.cost_inr
                v.charge_minutes += res.duration_min
                v.stress_score += res.stress_added
                self.total_plug_busy_minutes += res.duration_min
                self._step_deltas["energy_cost_inr"] += res.cost_inr
                self._step_deltas["stress_added"] += res.stress_added

                plug.occupied_by = None
                plug.active_power_kw = 0.0
                v.charge_plug_idx = None
                v.charge_expected_result = None
                v.target_charger_id = None
                v.state = "IDLE"
                v.time_free = self.t

                self._log(
                    "charge_end",
                    van_id=v.id,
                    charger_id=ch.id,
                    from_key=ch.node_key,
                    to_key=ch.node_key,
                    soc_pct=v.soc * 100.0,
                    kwh=res.energy_added_kwh,
                    cost_inr=res.cost_inr,
                    reason=f"Charged +{res.energy_added_kwh:.2f} kWh to {v.soc * 100:.0f}%",
                )
                if v.queued_job_id is not None and v.queued_job_id in self.jobs:
                    qj = self.jobs[v.queued_job_id]
                    v.queued_job_id = None
                    if qj.status in ("PENDING", "RESERVED"):
                        qj.status = "PENDING"
                        if self.is_job_feasible(v, qj):
                            self._dispatch_to_job(v, qj, reason=f"Continuing chained plan to {qj.id} after charge")
                        else:
                            qj.assigned_van_id = None
                            self._push_event(self.t, "VAN_FREE", {"van_id": v.id})
                    else:
                        self._push_event(self.t, "VAN_FREE", {"van_id": v.id})
                else:
                    self._push_event(self.t, "VAN_FREE", {"van_id": v.id})

                # Serve next compatible van in FIFO queue
                if ch.operational and ch.queue:
                    for q_vid in list(ch.queue):
                        qv = self.vans[q_vid]
                        free_plugs = ch.free_plugs_for(qv)
                        if free_plugs:
                            ch.queue.remove(q_vid)
                            q_wait = max(0.0, self.t - qv.queue_enter_t)
                            qv.queue_minutes += q_wait
                            self._step_deltas["queue_minutes"] += q_wait
                            best_p = max(
                                free_plugs,
                                key=lambda p: min(p.power_kw, qv.max_dc_kw if p.plug_type == "DC" else qv.max_ac_kw),
                            )
                            self._start_charging_on_plug(qv, ch, best_p)
                            break
            elif etype == "WAIT_END":
                v = self.vans[payload["van_id"]]
                if v.state == "WAITING":
                    v.state = "IDLE"
                    v.time_free = self.t
                    self._push_event(self.t, "VAN_FREE", {"van_id": v.id})
            elif etype == "VAN_FREE":
                v = self.vans[payload["van_id"]]
                if v.state != "IDLE":
                    continue
                if self.t >= self.day_end - 1e-9:
                    continue
                if not self.defer_finalize and self._all_jobs_finished() and not self._has_future_events():
                    self._finalize_day()
                    return None

                # Safety Rule 4: unified planning-reserve forced charge fallback if no feasible job
                if not any(self.is_job_feasible(v, j) for j in self.pending_jobs()):
                    e_near_chg = self.min_energy_to_nearest_working_charger(v.node_key, v)
                    req_reserve = compute_planning_reserve_kwh(v.usable_capacity_kwh, e_near_chg if not math.isinf(e_near_chg) else 0.0, self.cfg.fleet)
                    if (v.energy_kwh - e_near_chg) < req_reserve - 1e-9:
                        best_ch = self._best_reachable_charger(v, emergency=True)
                        if best_ch is not None:
                            self.forced_charges += 1
                            self._step_deltas["forced_charges"] += 1
                            self._dispatch_to_charger(
                                v,
                                best_ch,
                                reason=f"Safety layer forced charge (SoC {v.soc * 100:.0f}% below planning reserve)",
                                event_name="forced_charge",
                            )
                            continue

                tick = self.cfg.env.decision_tick_minutes
                if tick is not None and tick > 0.0 and self.t > 1e-6:
                    rem = self.t % tick
                    if rem > 1e-6 and (tick - rem) > 1e-6:
                        next_tick = self.t + (tick - rem)
                        if next_tick < self.day_end - 1e-9:
                            self._push_event(next_tick, "VAN_FREE", {"van_id": v.id})
                            continue

                self.pending_decision_van_id = v.id
                return v.id

        self._finalize_day()
        return None

    def _start_leg(
        self,
        van: VanState,
        new_state: str,
        from_key: int,
        to_key: int,
        payload_kg: float,
        start_t: float,
        finish_etype: str,
        finish_payload: Dict[str, Any],
    ) -> Tuple[float, float]:
        dist_km, speed, est_t = self._effective_speed_and_time(from_key, to_key, van, at_t=start_t)
        if self.exec_traffic_noise and self.traffic.config.execution_noise_sigma > 0.0 and dist_km > 0.0:
            est_t *= float(self._exec_rng.lognormal(mean=0.0, sigma=self.traffic.config.execution_noise_sigma))
        base_t = self.geo.time(from_key, to_key)
        tf = self.traffic.factor(start_t, self.geo.zone(from_key))
        est_e = leg_energy_kwh(
            dist_km,
            van.base_kwh_per_km,
            payload_kg,
            tf,
            self.cfg.energy,
            van.consumption_scale,
            vehicle_physics=van.vehicle_type_cfg,
            speed_kmh=speed,
        )
        n_segs = max(1, min(4, int(math.ceil(base_t / 12.0)))) if dist_km > 1e-6 else 1

        van.leg_id += 1
        van.state = new_state
        van.leg_from_key = from_key
        van.leg_to_key = to_key
        van.leg_start_t = start_t
        van.leg_end_t = start_t + est_t
        van.leg_total_km = dist_km
        van.leg_travelled_km = 0.0
        van.leg_remaining_km = dist_km
        van.leg_payload_kg = payload_kg
        van.leg_progress = 0.0
        lat0, lon0 = self.geo.coords(from_key)
        van.current_lat, van.current_lon = lat0, lon0

        seg_t = est_t / n_segs
        self._push_event(
            start_t + seg_t,
            "ROUTE_SEGMENT",
            {
                "van_id": van.id,
                "leg_id": van.leg_id,
                "seg_idx": 0,
                "n_segs": n_segs,
                "base_t": base_t,
                "seg_t": seg_t,
                "finish_etype": finish_etype,
                "finish_payload": finish_payload,
            },
        )
        return est_e, est_t

    def _dispatch_to_charger(
        self,
        van: VanState,
        charger: ChargerState,
        reason: str = "",
        event_name: str = "depart",
    ) -> None:
        van.target_charger_id = charger.id
        van.consecutive_waits = 0
        est_e, _ = self._start_leg(
            van,
            new_state="TO_CHARGER",
            from_key=van.node_key,
            to_key=charger.node_key,
            payload_kg=0.0,
            start_t=self.t,
            finish_etype="ARRIVE_CHARGER",
            finish_payload={"van_id": van.id, "charger_id": charger.id},
        )
        self._log(
            event_name,
            van_id=van.id,
            charger_id=charger.id,
            from_key=van.node_key,
            to_key=charger.node_key,
            soc_pct=van.soc * 100.0,
            kwh=est_e,
            reason=reason,
        )

    def predict_van_availability(self, van: VanState) -> Tuple[float, int, float]:
        """Predict (free_time, end_node_key, end_soc) for any van in the fleet."""
        if van.state in ("IDLE", "WAITING"):
            return self.t, van.node_key, van.soc
        if van.state == "BROKEN":
            return max(self.t, van.broken_until), van.node_key, van.soc
        if van.state == "TO_PICKUP" and van.current_job_id in self.jobs:
            job = self.jobs[van.current_job_id]
            tf1 = self.traffic.factor(self.t, self.geo.zone(van.leg_from_key))
            e1_rem = leg_energy_kwh(van.leg_remaining_km, van.base_kwh_per_km, 0.0, tf1, self.cfg.energy, van.consumption_scale)
            tf2 = self.traffic.factor(van.leg_end_t + self.cfg.operating_day.pickup_load_min, self.geo.zone(job.pickup_key))
            d2 = self.geo.dist(job.pickup_key, job.drop_key)
            e2 = leg_energy_kwh(d2, van.base_kwh_per_km, job.weight_kg, tf2, self.cfg.energy, van.consumption_scale)
            t2 = leg_time_min(self.geo.time(job.pickup_key, job.drop_key), tf2)
            free_t = van.leg_end_t + self.cfg.operating_day.pickup_load_min + t2 + job.service_time
            end_soc = max(0.0, (van.energy_kwh - e1_rem - e2) / max(van.usable_capacity_kwh, 1e-9))
            return free_t, job.drop_key, end_soc
        if van.state == "TO_DROP" and van.current_job_id in self.jobs:
            job = self.jobs[van.current_job_id]
            tf2 = self.traffic.factor(self.t, self.geo.zone(van.leg_from_key))
            e2_rem = leg_energy_kwh(van.leg_remaining_km, van.base_kwh_per_km, job.weight_kg, tf2, self.cfg.energy, van.consumption_scale)
            end_soc = max(0.0, (van.energy_kwh - e2_rem) / max(van.usable_capacity_kwh, 1e-9))
            return van.leg_end_t + job.service_time, job.drop_key, end_soc
        if van.state == "TO_CHARGER":
            return van.leg_end_t + 30.0, van.leg_to_key, self.cfg.fleet.charge_target_frac
        if van.state == "CHARGING" and van.charge_expected_result is not None:
            return van.charge_start_t + van.charge_expected_result.duration_min, van.node_key, van.charge_target_soc
        if van.state == "QUEUED":
            return self.t + 30.0, van.node_key, self.cfg.fleet.charge_target_frac
        return self.t, van.node_key, van.soc

    def _dispatch_to_job(self, van: VanState, job: JobState, reason: str = "") -> None:
        job.status = "ASSIGNED"
        job.assigned_van_id = van.id
        van.current_job_id = job.id
        van.consecutive_waits = 0

        est_e1, _ = self._start_leg(
            van,
            new_state="TO_PICKUP",
            from_key=van.node_key,
            to_key=job.pickup_key,
            payload_kg=0.0,
            start_t=self.t,
            finish_etype="ARRIVE_PICKUP",
            finish_payload={"van_id": van.id, "job_id": job.id},
        )
        self._log(
            "depart",
            van_id=van.id,
            job_id=job.id,
            from_key=van.node_key,
            to_key=job.pickup_key,
            soc_pct=van.soc * 100.0,
            kwh=est_e1,
            reason=reason or f"Assigned {job.id} (due {job.deadline:.0f}m)",
        )

    def apply_decision(
        self,
        van_id: str,
        decision_type: str,
        target_id: Optional[str] = None,
        reason: str = "",
        target_soc: Optional[float] = None,
        queued_job_id: Optional[str] = None,
    ) -> None:
        """Apply a policy decision ('job', 'charger', 'charge_then_job', 'wait') for the pending van."""
        if self.pending_decision_van_id != van_id:
            raise ValueError(f"Expected decision for {self.pending_decision_van_id}, got {van_id}")
        self.pending_decision_van_id = None
        van = self.vans[van_id]

        if decision_type == "job":
            if target_id is None or target_id not in self.jobs:
                raise ValueError(f"Invalid job id: {target_id}")
            job = self.jobs[target_id]
            if not self.is_job_feasible(van, job):
                raise ValueError(f"Infeasible job {target_id} for van {van_id}")
            self._dispatch_to_job(van, job, reason=reason)

        elif decision_type in ("charger", "charge_then_job"):
            if target_id is None or target_id not in self.chargers:
                raise ValueError(f"Invalid charger id: {target_id}")
            ch = self.chargers[target_id]
            if not self.is_charger_feasible(van, ch):
                raise ValueError(f"Infeasible charger {target_id} for van {van_id}")
            van.requested_charge_target_soc = target_soc
            if decision_type == "charge_then_job" and queued_job_id is not None and queued_job_id in self.jobs:
                qj = self.jobs[queued_job_id]
                if qj.status == "PENDING":
                    qj.status = "RESERVED"
                    qj.assigned_van_id = van.id
                    van.queued_job_id = qj.id
            self._dispatch_to_charger(
                van, ch, reason=reason or f"Going to charge at {ch.id}"
            )

        elif decision_type == "wait":
            van.state = "WAITING"
            van.consecutive_waits += 1
            step = self.cfg.env.wait_step_minutes
            # Wake up at next job release if sooner, or wait_step_minutes
            next_release = min(
                (j.release_time for j in self.jobs.values() if j.status == "FUTURE"),
                default=self.day_end,
            )
            wait_until = min(self.day_end, max(self.t + 1.0, min(self.t + step, next_release)))
            actual_wait = max(0.0, wait_until - self.t)
            van.idle_wait_minutes += actual_wait

            # Penalize idle waiting only when jobs are pending & feasible
            if any(self.is_job_feasible(van, j) for j in self.pending_jobs()):
                self._step_deltas["idle_wait_minutes"] += actual_wait

            self._log(
                "wait",
                van_id=van.id,
                from_key=van.node_key,
                to_key=van.node_key,
                soc_pct=van.soc * 100.0,
                reason=reason or f"Wait {actual_wait:.0f}m",
            )
            if wait_until < self.day_end - 1e-9:
                self._push_event(wait_until, "WAIT_END", {"van_id": van.id})
        else:
            raise ValueError(f"Unknown decision_type: {decision_type}")

    def run_episode(
        self,
        decide_fn: Callable[["FleetSimulator", VanState], Tuple[str, Optional[str], str]],
    ) -> Dict[str, float]:
        """Run a full simulated day using a planner callback."""
        while not self.done:
            vid = self.run_until_decision()
            if vid is None:
                break
            van = self.vans[vid]
            dtype, target_id, reason = decide_fn(self, van)
            self.apply_decision(vid, dtype, target_id, reason)
        return self.get_kpis()

    def get_kpis(self) -> Dict[str, float]:
        return compute_kpis(
            vans=list(self.vans.values()),
            jobs=list(self.jobs.values()),
            chargers=list(self.chargers.values()),
            total_day_minutes=self.day_end,
            peak_concurrent_charging_kw=self.peak_concurrent_charging_kw,
            total_plug_busy_minutes=self.total_plug_busy_minutes,
            forced_charges=self.forced_charges,
            strandings=self.strandings,
        )
