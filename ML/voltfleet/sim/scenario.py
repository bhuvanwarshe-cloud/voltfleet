"""Scenario data structures and domain-randomized scenario generator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from voltfleet.sim.config import VoltFleetConfig
from voltfleet.sim.geo import NagpurGeo


@dataclass
class VanSpec:
    id: str
    van_type: str
    home_hub_key: int
    battery_kwh: float
    health: float
    start_soc: float
    base_kwh_per_km: float
    payload_kg: float
    max_dc_kw: float
    max_ac_kw: float
    consumption_scale: float = 1.0


@dataclass
class JobSpec:
    id: str
    pickup_key: int
    drop_key: int
    weight_kg: float
    release_time: float
    deadline: float
    service_time: float = 5.0
    priority: str = "normal"  # "normal" or "urgent"
    divisible: bool = False
    parent_job_id: Optional[str] = None


@dataclass
class PlugSpec:
    type: str  # "AC" or "DC"
    power_kw: float


@dataclass
class ChargerSpec:
    id: str
    name: str
    node_key: int
    plugs: List[PlugSpec]


@dataclass
class DisruptionSpec:
    time: float
    kind: str  # "van_breakdown" | "charger_outage" | "traffic_incident" | "urgent_job"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Scenario:
    seed: int
    vans: List[VanSpec]
    jobs: List[JobSpec]
    chargers: List[ChargerSpec]
    disruptions: List[DisruptionSpec]
    traffic_episode_scale: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Scenario":
        return cls(
            seed=int(data["seed"]),
            vans=[VanSpec(**v) for v in data["vans"]],
            jobs=[JobSpec(**j) for j in data["jobs"]],
            chargers=[
                ChargerSpec(
                    id=c["id"],
                    name=c["name"],
                    node_key=int(c["node_key"]),
                    plugs=[PlugSpec(**p) for p in c["plugs"]],
                )
                for c in data["chargers"]
            ],
            disruptions=[DisruptionSpec(**d) for d in data.get("disruptions", [])],
            traffic_episode_scale=float(data.get("traffic_episode_scale", 1.0)),
            metadata=dict(data.get("metadata", {})),
        )

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "Scenario":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


class ScenarioGenerator:
    """Deterministic domain-randomized scenario generator for Nagpur EV fleet."""

    HUB_WEIGHTS = np.array([0.5, 0.3, 0.2], dtype=np.float64)

    def __init__(self, geo: NagpurGeo, cfg: VoltFleetConfig) -> None:
        self.geo = geo
        self.cfg = cfg

    def generate(
        self,
        seed: int,
        num_vans: Optional[int] = None,
        num_jobs: Optional[int] = None,
        num_chargers: Optional[int] = None,
        traffic_variation: bool = True,
        disruption_prob: float = 0.25,
        hard_case_prob: float = 0.20,
    ) -> Scenario:
        """Generate a reproducible Scenario from a seed and difficulty parameters."""
        rng = np.random.default_rng(seed)

        # 1. Fleet count & composition
        if num_vans is None:
            num_vans = int(rng.integers(self.cfg.fleet.min_vans, self.cfg.fleet.max_vans + 1))
        num_vans = max(self.cfg.fleet.min_vans, min(self.cfg.fleet.max_vans, num_vans))

        if num_jobs is None:
            num_jobs = int(rng.integers(max(10, num_vans * 3), min(101, num_vans * 9 + 1)))

        if num_chargers is None:
            num_chargers = len(self.geo.chargers)
        num_chargers = max(1, min(len(self.geo.chargers), num_chargers))

        # Build type pool proportional to nagpur.yaml counts
        type_items = list(self.cfg.fleet.vehicle_types.items())
        type_names = [t[0] for t in type_items]
        type_weights = np.array([t[1].count for t in type_items], dtype=np.float64)
        type_weights /= np.sum(type_weights)

        is_hard_low_soc = bool(rng.random() < hard_case_prob)
        is_overload = bool(rng.random() < hard_case_prob)
        if is_overload and num_jobs < 80:
            num_jobs = int(min(100, round(num_jobs * 1.25)))

        vans: List[VanSpec] = []
        for i in range(num_vans):
            vtype_name = str(rng.choice(type_names, p=type_weights))
            vtype = self.cfg.fleet.vehicle_types[vtype_name]
            hub_idx = int(rng.choice(len(self.geo.hub_keys), p=self.HUB_WEIGHTS))
            home_hub_key = self.geo.hub_keys[hub_idx]

            health = float(rng.uniform(0.90, 1.00))
            if is_hard_low_soc and i < max(1, num_vans // 4):
                start_soc = float(rng.uniform(0.25, 0.45))
            else:
                start_soc = float(rng.uniform(0.60, 1.00))
            consumption_scale = float(rng.uniform(0.90, 1.10))

            vans.append(
                VanSpec(
                    id=f"V{i + 1:02d}",
                    van_type=vtype_name,
                    home_hub_key=home_hub_key,
                    battery_kwh=vtype.battery_kwh,
                    health=round(health, 4),
                    start_soc=round(start_soc, 4),
                    base_kwh_per_km=vtype.base_kwh_per_km,
                    payload_kg=vtype.payload_kg,
                    max_dc_kw=vtype.max_dc_kw,
                    max_ac_kw=vtype.max_ac_kw,
                    consumption_scale=round(consumption_scale, 4),
                )
            )

        # 2. Chargers
        chosen_chargers = self.geo.chargers[:num_chargers]
        chargers: List[ChargerSpec] = [
            ChargerSpec(
                id=c["id"],
                name=c["name"],
                node_key=int(c["key_idx"]),
                plugs=[PlugSpec(type=p["type"], power_kw=float(p["power_kw"])) for p in c["plugs"]],
            )
            for c in chosen_chargers
        ]

        # 3. Jobs
        morning_frac = float(rng.uniform(0.50, 0.60))
        num_morning = int(round(num_jobs * morning_frac))
        max_payload = max(v.payload_kg for v in vans)
        min_payload = min(v.payload_kg for v in vans)

        jobs: List[JobSpec] = []
        for j in range(num_jobs):
            hub_idx = int(rng.choice(len(self.geo.hub_keys), p=self.HUB_WEIGHTS))
            pickup_key = self.geo.hub_keys[hub_idx]
            drop_key = int(rng.choice(self.geo.customer_keys))

            # Weight 2 to 300 kg (log-normal), clipped to max_payload; ~10% heavy divisible shipments
            divisible = bool(rng.random() < 0.10)
            if divisible and j > 0:
                lo_w = min(min_payload + 50.0, max_payload * 0.8)
                hi_w = max(lo_w + 10.0, min(950.0, max_payload * 1.4))
                weight_kg = round(float(rng.uniform(lo_w, hi_w)), 1)
            else:
                raw_w = float(np.exp(rng.normal(mean := 3.4, 0.9)))
                weight_kg = round(float(np.clip(raw_w, 2.0, min(300.0, max_payload))), 1)
                # Hard case: ensure at least one job heavier than smallest van if fleet has mixed payloads
                if j == 0 and max_payload > min_payload and rng.random() < 0.5:
                    weight_kg = round(float(rng.uniform(min_payload + 20.0, max_payload)), 1)

            if j < num_morning:
                release_time = 0.0
            else:
                release_time = round(float(rng.uniform(1.0, 720.0)), 1)  # up to 18:00

            is_urgent = bool(rng.random() < 0.10)
            base_travel = self.geo.time(pickup_key, drop_key) * 1.3 + self.cfg.operating_day.pickup_load_min + self.cfg.operating_day.drop_service_min
            if is_urgent:
                slack = float(rng.uniform(30.0, 60.0))
                priority = "urgent"
            else:
                slack = float(rng.uniform(45.0, 180.0))
                priority = "normal"

            deadline = round(min(float(self.cfg.operating_day.total_minutes), release_time + base_travel + slack), 1)
            jobs.append(
                JobSpec(
                    id=f"J{j + 1:03d}",
                    pickup_key=pickup_key,
                    drop_key=drop_key,
                    weight_kg=weight_kg,
                    release_time=release_time,
                    deadline=deadline,
                    service_time=self.cfg.operating_day.drop_service_min,
                    priority=priority,
                    divisible=divisible,
                )
            )

        # Sort jobs by release_time for cleanliness
        jobs.sort(key=lambda x: (x.release_time, x.deadline))

        # 4. Disruptions
        disruptions: List[DisruptionSpec] = []
        if disruption_prob > 0.0:
            if rng.random() < disruption_prob:
                zone = int(rng.integers(0, len(self.geo.hub_keys)))
                t_inc = round(float(rng.uniform(60.0, 660.0)), 1)
                dur = round(float(rng.uniform(30.0, 60.0)), 1)
                disruptions.append(
                    DisruptionSpec(
                        time=t_inc,
                        kind="traffic_incident",
                        params={"zone": zone, "factor": self.cfg.traffic.incident_multiplier, "duration_min": dur},
                    )
                )
            if rng.random() < disruption_prob and len(chargers) > 1:
                ch = chargers[int(rng.integers(0, len(chargers)))]
                t_out = round(float(rng.uniform(90.0, 600.0)), 1)
                dur = round(float(rng.uniform(30.0, 90.0)), 1)
                disruptions.append(
                    DisruptionSpec(
                        time=t_out,
                        kind="charger_outage",
                        params={"charger_id": ch.id, "duration_min": dur},
                    )
                )
            if rng.random() < disruption_prob * 0.6 and len(vans) > 2:
                v = vans[int(rng.integers(0, len(vans)))]
                t_brk = round(float(rng.uniform(120.0, 600.0)), 1)
                dur = round(float(rng.uniform(20.0, 60.0)), 1)
                disruptions.append(
                    DisruptionSpec(
                        time=t_brk,
                        kind="van_breakdown",
                        params={"van_id": v.id, "duration_min": dur},
                    )
                )

        traffic_scale = float(rng.uniform(0.90, 1.15)) if traffic_variation else 1.0

        return Scenario(
            seed=seed,
            vans=vans,
            jobs=jobs,
            chargers=chargers,
            disruptions=sorted(disruptions, key=lambda d: d.time),
            traffic_episode_scale=round(traffic_scale, 4),
            metadata={
                "num_vans": len(vans),
                "num_jobs": len(jobs),
                "num_chargers": len(chargers),
                "traffic_variation": traffic_variation,
                "disruption_prob": disruption_prob,
                "is_hard_low_soc": is_hard_low_soc,
                "is_overload": is_overload,
            },
        )
