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
    """Compute all VoltFleet evaluation KPIs from simulation entities."""
    total_energy_used = sum(v.energy_used_kwh for v in vans)
    total_energy_charged = sum(v.energy_charged_kwh for v in vans)
    total_grid_energy = sum(getattr(v, "grid_energy_kwh", v.energy_charged_kwh) for v in vans)
    total_cost_inr = sum(v.cost_inr for v in vans)
    total_drive_min = sum(v.drive_minutes for v in vans)
    total_queue_min = sum(v.queue_minutes for v in vans)
    total_stress = sum(v.stress_score for v in vans)

    active_jobs = [j for j in jobs if j.status != "SPLIT"]
    done_jobs = [j for j in active_jobs if j.status == "DONE"]
    late_jobs = [j for j in active_jobs if j.status == "LATE_DONE"]
    failed_jobs = [j for j in active_jobs if j.status == "FAILED"]
    delivered_count = len(done_jobs) + len(late_jobs)
    total_jobs = len(active_jobs)

    lateness_values = [max(0.0, j.completed_time - j.deadline) for j in late_jobs if j.completed_time is not None]
    mean_lateness = float(sum(lateness_values) / len(lateness_values)) if lateness_values else 0.0

    on_time_rate = float(len(done_jobs) / total_jobs) if total_jobs > 0 else 1.0
    kwh_per_delivery = float(total_energy_used / delivered_count) if delivered_count > 0 else 0.0

    total_plugs = sum(len(c.plugs) for c in chargers)
    plug_util = (
        float(total_plug_busy_minutes / (total_plugs * total_day_minutes))
        if total_plugs > 0 and total_day_minutes > 0
        else 0.0
    )

    min_soc_reached = min((v.min_soc_reached for v in vans), default=1.0)
    mean_dod = (
        float(sum(1.0 - v.min_soc_reached for v in vans) / len(vans))
        if vans
        else 0.0
    )
    fleet_driving_util = (
        float(total_drive_min / (len(vans) * total_day_minutes))
        if vans and total_day_minutes > 0
        else 0.0
    )
    mean_end_soc = (
        float(sum(v.soc for v in vans) / len(vans))
        if vans
        else 0.0
    )

    return {
        "total_energy_kwh": round(float(total_energy_used), 4),
        "total_energy_charged_kwh": round(float(total_energy_charged), 4),
        "total_grid_energy_kwh": round(float(total_grid_energy), 4),
        "kwh_per_delivery": round(kwh_per_delivery, 4),
        "energy_cost_inr": round(float(total_cost_inr), 2),
        "on_time_rate": round(on_time_rate, 4),
        "mean_lateness_min": round(mean_lateness, 2),
        "total_jobs": float(total_jobs),
        "done_jobs": float(len(done_jobs)),
        "late_done_jobs": float(len(late_jobs)),
        "unserved_jobs": float(len(failed_jobs)),
        "charger_queue_minutes": round(float(total_queue_min), 2),
        "plug_utilization": round(plug_util, 4),
        "peak_concurrent_charging_kw": round(float(peak_concurrent_charging_kw), 2),
        "min_soc_reached": round(float(min_soc_reached), 4),
        "mean_depth_of_discharge": round(mean_dod, 4),
        "battery_stress_score": round(float(total_stress), 4),
        "forced_charges": float(forced_charges),
        "strandings": float(strandings),
        "fleet_driving_utilization": round(fleet_driving_util, 4),
        "mean_end_soc": round(mean_end_soc, 4),
    }
