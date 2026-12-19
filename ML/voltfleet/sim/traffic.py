"""Data-driven time-of-day traffic model v2, weather/day variants, incidents, and road closures."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from voltfleet.sim.config import TrafficConfig


@lru_cache(maxsize=8)
def _load_profile_json(path_str: str) -> Dict[str, Any]:
    with Path(path_str).open("r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class ActiveIncident:
    zone: int
    factor: float
    end_time: float


@dataclass
class RoadClosure:
    zone: int
    detour_factor: float
    end_time: float
    closed_edges: Optional[List[Tuple[int, int]]] = None


class TrafficModel:
    """Computes speed profiles, time-dependent travel times, incidents, and closures."""

    def __init__(
        self,
        config: TrafficConfig,
        episode_scale: float = 1.0,
        start_hour: int = 6,
    ) -> None:
        self.config = config
        self.schedule: List[Tuple[float, float, float]] = list(config.schedule)
        self.incident_multiplier: float = config.incident_multiplier
        self.episode_scale: float = episode_scale
        self.start_hour: int = start_hour
        self.active_incidents: List[ActiveIncident] = []
        self.active_closures: List[RoadClosure] = []

        self.profile_data: Optional[Dict[str, Any]] = None
        self.source_tag: str = config.source
        self._weather_mult: float = 1.0
        self._inv_ep_scale: float = 1.0 / max(0.25, self.episode_scale)
        self._start_min_offset: float = start_hour * 60.0
        self._ff_by_rc: Dict[str, float] = {"arterial": 42.0, "collector": 30.0, "local": 22.0}
        self._hourly_by_rc: Dict[str, Dict[int, Tuple[float, ...]]] = {}
        p = Path(config.profile_path)
        if p.exists():
            self.profile_data = _load_profile_json(str(p.resolve()))
            self.source_tag = str(self.profile_data.get("source", config.source))
            self._rebuild_fast_tables()

    def _rebuild_fast_tables(self) -> None:
        if self.profile_data is None:
            self._hourly_by_rc = {}
            return
        self._weather_mult = float(
            self.profile_data.get("weather_multipliers", {}).get(self.config.weather_variant, 1.0)
        )
        for rc, info in self.profile_data.get("road_classes", {}).items():
            self._ff_by_rc[str(rc)] = float(info.get("free_flow_kmh", 22.0))
        day_prof = self.profile_data.get("profiles", {}).get(self.config.day_type, {})
        tables: Dict[str, Dict[int, Tuple[float, ...]]] = {}
        for rc, zmap in day_prof.items():
            zt: Dict[int, Tuple[float, ...]] = {}
            for zk, arr in zmap.items():
                try:
                    zt[int(zk)] = tuple(float(x) for x in arr)
                except (TypeError, ValueError):
                    continue
            tables[str(rc)] = zt
        self._hourly_by_rc = tables

    def _hour_of_day(self, t_min: float) -> int:
        return (int(self._start_min_offset + t_min) // 60) % 24

    def free_flow_speed_kmh(self, road_class: str = "collector") -> float:
        return self._ff_by_rc.get(road_class, 22.0)

    def speed_factor(self, t_min: float, zone: int, road_class: str = "collector") -> float:
        """Speed multiplier in (0, 1] relative to free-flow from profile_data (or schedule fallback)."""
        if self._hourly_by_rc:
            rc_prof = self._hourly_by_rc.get(road_class) or self._hourly_by_rc.get("collector")
            if rc_prof:
                hourly = rc_prof.get(zone) or rc_prof.get(0)
                if hourly:
                    hr = (int(self._start_min_offset + t_min) // 60) % 24
                    val = hourly[hr] * self._weather_mult * self._inv_ep_scale
                    if val < 0.15:
                        return 0.15
                    if val > 1.0:
                        return 1.0
                    return val

        # Fallback to piecewise TOD schedule
        tod = 1.0
        for start, end, mult in self.schedule:
            if start <= t_min < end:
                tod = mult
                break
        return max(0.15, min(1.0, 1.0 / max(0.25, tod * self.episode_scale)))

    def _incident_and_closure_mult(self, t_min: float, zone: int) -> float:
        if not self.active_incidents and not self.active_closures:
            return 1.0
        inc_mult = 1.0
        for inc in self.active_incidents:
            if inc.zone == zone and inc.end_time > t_min:
                inc_mult = max(inc_mult, inc.factor)
        closure_mult = 1.0
        for cl in self.active_closures:
            if cl.zone == zone and cl.end_time > t_min:
                closure_mult = max(closure_mult, cl.detour_factor)
        return inc_mult * closure_mult

    def speed_kmh(
        self,
        t_min: float,
        zone: int,
        road_class: str = "collector",
        vehicle_max_kmh: float = 65.0,
    ) -> float:
        """Effective travel speed (km/h) accounting for road class, zone, TOD, weather, incidents, and vehicle cap."""
        ff = self._ff_by_rc.get(road_class, 22.0)
        sf = self.speed_factor(t_min, zone, road_class)
        disruption = self._incident_and_closure_mult(t_min, zone) if (self.active_incidents or self.active_closures) else 1.0
        raw_speed = (ff * sf) / (disruption if disruption > 1.0 else 1.0)
        if raw_speed < 4.0:
            return 4.0
        return vehicle_max_kmh if raw_speed > vehicle_max_kmh else raw_speed

    def travel_time_min(
        self,
        dist_km: float,
        start_t_min: float,
        zone: int,
        road_class: str = "collector",
        vehicle_max_kmh: float = 65.0,
        rng: Optional[np.random.Generator] = None,
        apply_noise: bool = False,
        step_min: float = 5.0,
    ) -> float:
        """Integrate time(leg, t) = integral of 1 / speed(road_class, zone, hour(t)) along dist_km."""
        if dist_km <= 0.0:
            return 0.0
        rem_km = float(dist_km)
        t_cur = float(start_t_min)
        elapsed = 0.0
        fast_hr = bool(self._hourly_by_rc and not self.active_incidents and not self.active_closures)
        for _ in range(500):
            v_kmh = self.speed_kmh(t_cur, zone, road_class=road_class, vehicle_max_kmh=vehicle_max_kmh)
            if fast_hr:
                rem_hr_min = 60.0 - ((self._start_min_offset + t_cur) % 60.0)
                dt_chunk = rem_hr_min if rem_hr_min > 1e-6 else 60.0
            else:
                dt_chunk = step_min
            max_step_km = v_kmh * (dt_chunk / 60.0)
            if rem_km <= max_step_km + 1e-9:
                elapsed += (rem_km / v_kmh) * 60.0
                break
            rem_km -= max_step_km
            t_cur += dt_chunk
            elapsed += dt_chunk

        if apply_noise and self.config.execution_noise_sigma > 0.0 and rng is not None:
            noise = float(rng.lognormal(mean=0.0, sigma=self.config.execution_noise_sigma))
            elapsed *= noise
        return float(elapsed)

    def tod_factor(self, t_min: float, zone: int = 0, road_class: str = "collector") -> float:
        """Time-of-day travel-time slowdown factor (>= 1.0 when congested)."""
        if self.profile_data is None:
            for start, end, mult in self.schedule:
                if start <= t_min < end:
                    return mult * self.episode_scale
            return 1.0 * self.episode_scale
        return float(1.0 / max(0.15, self.speed_factor(t_min, zone, road_class)))

    def add_incident(self, zone: int, factor: float, end_time: float) -> None:
        self.active_incidents.append(ActiveIncident(zone=zone, factor=factor, end_time=end_time))

    def add_closure(
        self,
        zone: int,
        detour_factor: float,
        end_time: float,
        closed_edges: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        self.active_closures.append(
            RoadClosure(zone=zone, detour_factor=detour_factor, end_time=end_time, closed_edges=closed_edges)
        )

    def prune_expired(self, t_min: float) -> None:
        if self.active_incidents:
            self.active_incidents = [inc for inc in self.active_incidents if inc.end_time > t_min]
        if self.active_closures:
            self.active_closures = [cl for cl in self.active_closures if cl.end_time > t_min]

    def has_incident(self, t_min: float, zone: int) -> bool:
        return any(inc.zone == zone and inc.end_time > t_min for inc in self.active_incidents)

    def has_closure(self, t_min: float, zone: int) -> bool:
        return any(cl.zone == zone and cl.end_time > t_min for cl in self.active_closures)

    def factor(self, t_min: float, zone: int, road_class: str = "collector") -> float:
        """Combined time-of-day, active incident, and road-closure travel-time multiplier for a zone."""
        base = self.tod_factor(t_min, zone=zone, road_class=road_class)
        return float(base * self._incident_and_closure_mult(t_min, zone))
