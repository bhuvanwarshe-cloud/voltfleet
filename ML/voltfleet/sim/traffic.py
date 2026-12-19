"""Time-of-day traffic model, zone-level incidents, and road closures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from voltfleet.sim.config import TrafficConfig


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


class TrafficModel:
    """Computes traffic & road-closure multipliers as a function of time and zone."""

    def __init__(self, config: TrafficConfig, episode_scale: float = 1.0) -> None:
        self.schedule: List[Tuple[float, float, float]] = list(config.schedule)
        self.incident_multiplier: float = config.incident_multiplier
        self.episode_scale: float = episode_scale
        self.active_incidents: List[ActiveIncident] = []
        self.active_closures: List[RoadClosure] = []

    def tod_factor(self, t_min: float) -> float:
        """Time-of-day multiplier for minute t_min in [0, 960]."""
        for start, end, mult in self.schedule:
            if start <= t_min < end:
                return mult * self.episode_scale
        return 1.0 * self.episode_scale

    def add_incident(self, zone: int, factor: float, end_time: float) -> None:
        self.active_incidents.append(ActiveIncident(zone=zone, factor=factor, end_time=end_time))

    def add_closure(self, zone: int, detour_factor: float, end_time: float) -> None:
        self.active_closures.append(RoadClosure(zone=zone, detour_factor=detour_factor, end_time=end_time))

    def prune_expired(self, t_min: float) -> None:
        if self.active_incidents:
            self.active_incidents = [inc for inc in self.active_incidents if inc.end_time > t_min]
        if self.active_closures:
            self.active_closures = [cl for cl in self.active_closures if cl.end_time > t_min]

    def has_incident(self, t_min: float, zone: int) -> bool:
        return any(inc.zone == zone and inc.end_time > t_min for inc in self.active_incidents)

    def has_closure(self, t_min: float, zone: int) -> bool:
        return any(cl.zone == zone and cl.end_time > t_min for cl in self.active_closures)

    def factor(self, t_min: float, zone: int) -> float:
        """Combined time-of-day, active incident, and road-closure detour factor for a zone."""
        base = self.tod_factor(t_min)
        inc_mult = 1.0
        for inc in self.active_incidents:
            if inc.zone == zone and inc.end_time > t_min:
                inc_mult = max(inc_mult, inc.factor)
        closure_mult = 1.0
        for cl in self.active_closures:
            if cl.zone == zone and cl.end_time > t_min:
                closure_mult = max(closure_mult, cl.detour_factor)
        return base * inc_mult * closure_mult
