"""KPI computation from completed or in-progress simulation state."""

from __future__ import annotations

from typing import Any, Dict, List


def compute_kpis(
    vans: List[Any],
    jobs: List[Any],
    chargers: List[Any],
    total_day_minutes: float,
    peak_concurrent_charging_kw: float,
    total_plug_busy_minutes: float,
    forced_charges: int,
    strandings: int,
) -> Dict[str, float]:
    """Compute all VoltFleet evaluation KPIs from simulation entities.

    Rules:
      - UNSERVICEABLE_WEIGHT jobs (indivisible and heavier than max fleet van) are excluded from the
        serviceable denominator and reported separately in `unserviceable_weight_jobs`.
      - SPLIT parent jobs are evaluated as a single order whose completion time is max(parts) and is
        on-time ONLY if every part succeeded on time (never double-counted as multiple orders).
    """
    total_energy_used = sum(v.energy_used_kwh for v in vans)
    total_energy_charged = sum(v.energy_charged_kwh for v in vans)
    total_grid_energy = sum(getattr(v, "grid_energy_kwh", v.energy_charged_kwh) for v in vans)
    total_cost_inr = sum(v.cost_inr for v in vans)
    total_drive_min = sum(v.drive_minutes for v in vans)
    total_queue_min = sum(v.queue_minutes for v in vans)
    total_stress = sum(v.stress_score for v in vans)

    unserviceable_weight_jobs = [j for j in jobs if j.status == "UNSERVICEABLE_WEIGHT"]
    children_by_parent: Dict[str, List[Any]] = {}
    for j in jobs:
        pid = getattr(j, "parent_job_id", None)
        if pid is not None:
            children_by_parent.setdefault(pid, []).append(j)

    # Top-level serviceable orders only (exclude split child parts from denominator)
    top_orders = [
        j
        for j in jobs
        if getattr(j, "parent_job_id", None) is None and j.status != "UNSERVICEABLE_WEIGHT"
    ]

    done_count = 0
    late_count = 0
    failed_count = 0
    lateness_values: List[float] = []

    for j in top_orders:
        if j.status == "SPLIT":
            parts = children_by_parent.get(j.id, [])
            if parts and all(p.status in ("DONE", "LATE_DONE") and p.completed_time is not None for p in parts):
                max_done_t = max(float(p.completed_time) for p in parts)
                if max_done_t <= j.deadline + 1e-9:
                    done_count += 1
                else:
                    late_count += 1
                    lateness_values.append(max(0.0, max_done_t - j.deadline))
            else:
                failed_count += 1
        elif j.status == "DONE":
            done_count += 1
        elif j.status == "LATE_DONE":
            late_count += 1
            if j.completed_time is not None:
                lateness_values.append(max(0.0, float(j.completed_time) - j.deadline))
        elif j.status == "FAILED":
            failed_count += 1

    delivered_count = done_count + late_count
    total_jobs = len(top_orders)

    mean_lateness = float(sum(lateness_values) / len(lateness_values)) if lateness_values else 0.0
    on_time_rate = float(done_count / total_jobs) if total_jobs > 0 else 1.0
    kwh_per_delivery = float(total_energy_used / delivered_count) if delivered_count > 0 else 0.0
    cost_per_delivery_inr = float(total_cost_inr / delivered_count) if delivered_count > 0 else 0.0

    total_plugs = sum(len(c.plugs) for c in chargers)
    plug_util = (
        float(total_plug_busy_minutes / (total_plugs * total_day_minutes))
        if total_plugs > 0 and total_day_minutes > 0
        else 0.0
    )

    min_soc_reached = min((v.min_soc_reached for v in vans), default=1.0)
    mean_dod = float(sum(1.0 - v.min_soc_reached for v in vans) / len(vans)) if vans else 0.0
    fleet_driving_util = (
        float(total_drive_min / (len(vans) * total_day_minutes))
        if vans and total_day_minutes > 0
        else 0.0
    )
    mean_end_soc = float(sum(v.soc for v in vans) / len(vans)) if vans else 0.0

    return {
        "total_energy_kwh": round(float(total_energy_used), 4),
        "total_energy_charged_kwh": round(float(total_energy_charged), 4),
        "total_grid_energy_kwh": round(float(total_grid_energy), 4),
        "kwh_per_delivery": round(kwh_per_delivery, 4),
        "energy_cost_inr": round(float(total_cost_inr), 2),
        "cost_per_delivery_inr": round(cost_per_delivery_inr, 2),
        "on_time_rate": round(on_time_rate, 4),
        "mean_lateness_min": round(mean_lateness, 2),
        "total_jobs": float(total_jobs),
        "done_jobs": float(done_count),
        "late_done_jobs": float(late_count),
        "unserved_jobs": float(failed_count),
        "unserviceable_weight_jobs": float(len(unserviceable_weight_jobs)),
        "charger_queue_minutes": round(float(total_queue_min), 2),
        "plug_utilization": round(plug_util, 4),
        "peak_concurrent_charging_kw": round(float(peak_concurrent_charging_kw), 2),
        "min_soc_reached": round(float(min_soc_reached), 4),
        "mean_depth_of_discharge": round(mean_dod, 4),
        "battery_stress_score": round(float(total_stress), 4),
        "battery_stress_proxy": round(float(total_stress), 4),
        "forced_charges": float(forced_charges),
        "strandings": float(strandings),
        "fleet_driving_utilization": round(fleet_driving_util, 4),
        "mean_end_soc": round(mean_end_soc, 4),
    }
