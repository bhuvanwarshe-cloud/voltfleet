"""Deterministic feasibility & decomposition rules engine and unified safety margin policy."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from voltfleet.sim.charging import estimate_charge_minutes_and_cost
from voltfleet.sim.config import FleetConfig, VoltFleetConfig
from voltfleet.sim.energy import leg_energy_kwh, leg_time_min


def compute_planning_reserve_kwh(
    usable_capacity_kwh: float,
    trip_energy_kwh: float,
    fleet_cfg: FleetConfig,
) -> float:
    """Unified planning reserve: max(10% floor, planning_reserve_frac * cap + uncertainty_buffer)."""
    floor_kwh = 0.10 * usable_capacity_kwh
    cfg_base = float(fleet_cfg.planning_reserve_frac) * usable_capacity_kwh
    uncertainty_buffer = (
        float(fleet_cfg.uncertainty_k) * max(0.0, float(trip_energy_kwh))
        + float(fleet_cfg.uncertainty_fixed_soc) * usable_capacity_kwh
    )
    return float(max(floor_kwh, cfg_base + uncertainty_buffer))


def compute_emergency_margin_kwh(usable_capacity_kwh: float, fleet_cfg: FleetConfig) -> float:
    """Emergency margin used strictly for forced diversions to a charger."""
    return float(fleet_cfg.emergency_margin_frac) * usable_capacity_kwh


@dataclass
class VanJobAssessment:
    van_id: str
    eligible: bool
    mode: str  # "direct" | "charge_then_deliver" | "via_charger" | "excluded"
    reason_code: str
    charger_id: Optional[str] = None
    target_soc: Optional[float] = None
    eta_min: Optional[float] = None
    estimated_energy_kwh: float = 0.0
    estimated_charge_cost_inr: float = 0.0
    late_risk: bool = False
    explanation: str = ""


@dataclass
class JobDecompositionDecision:
    job_id: str
    overall_status: str  # ELIGIBLE | SPLIT_PARALLEL | SPLIT_MULTI_TRIP | DEFERRED_NO_ENERGY | UNSERVICEABLE_WEIGHT | UNSERVICEABLE_DEADLINE | LATE_RISK
    decomposition: str  # single | parallel_split | multi_trip | none
    reason_codes: List[str] = field(default_factory=list)
    eligible_vans: List[str] = field(default_factory=list)
    parts: List[Dict[str, Any]] = field(default_factory=list)
    best_eta_min: Optional[float] = None
    late_risk: bool = False
    explanation: str = ""
    van_assessments: Dict[str, VanJobAssessment] = field(default_factory=dict)


def _estimate_leg(
    sim: Any,
    from_key: int,
    to_key: int,
    van: Any,
    payload_kg: float,
    at_t: float,
) -> Tuple[float, float]:
    dist = sim.geo.dist(from_key, to_key)
    zone = sim.geo.zone(from_key)
    v_max = van.vehicle_type_cfg.max_speed_kmh if getattr(van, "vehicle_type_cfg", None) is not None else 65.0
    if sim.traffic.profile_data is not None:
        speed = sim.traffic.speed_kmh(at_t, zone, vehicle_max_kmh=v_max)
        t_min = sim.traffic.travel_time_min(dist, at_t, zone, vehicle_max_kmh=v_max)
    else:
        tf = sim.traffic.factor(at_t, zone)
        speed = min(v_max, 22.0 / max(0.25, tf))
        t_min = leg_time_min(sim.geo.time(from_key, to_key), tf)
    tf_now = sim.traffic.factor(at_t, zone)
    e_kwh = leg_energy_kwh(
        dist,
        van.base_kwh_per_km,
        payload_kg,
        tf_now,
        sim.cfg.energy,
        van.consumption_scale,
        vehicle_physics=getattr(van, "vehicle_type_cfg", None),
        speed_kmh=speed,
    )
    return e_kwh, t_min


def _best_charge_then_deliver_for_van(
    sim: Any,
    van: Any,
    pickup_key: int,
    drop_key: int,
    weight_kg: float,
    deadline: float,
    start_t: float,
) -> Optional[Tuple[str, float, float, float, float]]:
    """Return (charger_id, target_soc, finish_t, total_trip_e, charge_cost_inr) or None."""
    best: Optional[Tuple[str, float, float, float, float]] = None
    best_finish = float("inf")
    for ch in sim.operational_chargers():
        if not ch.accepts_van(van):
            continue
        e_vc, t_vc = _estimate_leg(sim, van.node_key, ch.node_key, van, 0.0, start_t)
        chg_reserve = compute_planning_reserve_kwh(van.usable_capacity_kwh, e_vc, sim.cfg.fleet)
        if van.energy_kwh - e_vc < chg_reserve - 1e-9:
            # Allow emergency margin only if van is already below planning reserve
            em_margin = compute_emergency_margin_kwh(van.usable_capacity_kwh, sim.cfg.fleet)
            if van.energy_kwh - e_vc < em_margin - 1e-9:
                continue

        e_at_c = van.energy_kwh - e_vc
        t_arr_c = start_t + t_vc
        e_cp, t_cp = _estimate_leg(sim, ch.node_key, pickup_key, van, 0.0, t_arr_c)
        e_pd, t_pd = _estimate_leg(sim, pickup_key, drop_key, van, weight_kg, t_arr_c + t_cp)
        e_dc = sim.min_energy_to_nearest_working_charger(drop_key, van)
        if math.isinf(e_dc):
            continue

        trip_e = e_cp + e_pd
        post_reserve = compute_planning_reserve_kwh(van.usable_capacity_kwh, trip_e, sim.cfg.fleet)
        needed_kwh = trip_e + e_dc + post_reserve
        target_soc = min(
            sim.cfg.charging.useful_soc_limit,
            max(0.50, (needed_kwh / max(van.usable_capacity_kwh, 1e-9)) + 0.02),
        )
        if target_soc * van.usable_capacity_kwh < needed_kwh - 1e-6:
            continue

        best_plug = max(
            (
                pl
                for pl in ch.plugs
                if pl.plug_type in getattr(van, "accepted_plugs", ("AC", "DC"))
                and ((pl.plug_type == "DC" and van.max_dc_kw > 0) or (pl.plug_type == "AC" and van.max_ac_kw > 0))
            ),
            key=lambda pl: min(pl.power_kw, van.max_dc_kw if pl.plug_type == "DC" else van.max_ac_kw),
            default=None,
        )
        if best_plug is None:
            continue

        taper_s = van.vehicle_type_cfg.taper_start_soc if getattr(van, "vehicle_type_cfg", None) else None
        taper_e = van.vehicle_type_cfg.taper_end_power_frac if getattr(van, "vehicle_type_cfg", None) else None
        chg_min, chg_cost = estimate_charge_minutes_and_cost(
            start_t_min=t_arr_c,
            start_energy_kwh=e_at_c,
            usable_capacity_kwh=van.usable_capacity_kwh,
            target_soc=target_soc,
            plug_kw=best_plug.power_kw,
            plug_type=best_plug.plug_type,
            van_max_ac_kw=van.max_ac_kw,
            van_max_dc_kw=van.max_dc_kw,
            tariff=sim.cfg.tariff,
            charging_cfg=sim.cfg.charging,
            stress_cfg=sim.cfg.stress,
            site_available_kw=ch.available_site_kw(),
            taper_start_soc=taper_s,
            taper_end_power_frac=taper_e,
        )
        q_wait = 0.0 if ch.free_plugs_for(van) else (len(ch.queue) + 1) * 15.0 / max(1, len(ch.plugs))
        finish_t = (
            t_arr_c
            + q_wait
            + chg_min
            + t_cp
            + sim.cfg.operating_day.pickup_load_min
            + t_pd
            + sim.cfg.operating_day.drop_service_min
        )
        if finish_t < best_finish:
            best_finish = finish_t
            best = (ch.id, round(target_soc, 3), round(finish_t, 2), round(trip_e, 3), round(chg_cost, 2))
    return best


def _assess_single_van_for_weight(
    sim: Any,
    van: Any,
    pickup_key: int,
    drop_key: int,
    weight_kg: float,
    deadline: float,
    start_t: float,
) -> VanJobAssessment:
    if van.state == "BROKEN":
        return VanJobAssessment(
            van_id=van.id,
            eligible=False,
            mode="excluded",
            reason_code="VEH_BROKEN",
            explanation=f"{van.id} is currently broken down.",
        )
    if weight_kg > van.payload_kg:
        return VanJobAssessment(
            van_id=van.id,
            eligible=False,
            mode="excluded",
            reason_code="VEH_EXCLUDED_PAYLOAD",
            explanation=f"{van.id} payload limit ({van.payload_kg:.0f}kg) < {weight_kg:.0f}kg.",
        )

    free_t, start_node, start_soc = sim.predict_van_availability(van)
    avail_t = max(start_t, free_t)
    avail_e = start_soc * van.usable_capacity_kwh

    # Temporarily evaluate from van's predicted available state
    e1, t1 = _estimate_leg(sim, start_node, pickup_key, van, 0.0, avail_t)
    t_load_done = avail_t + t1 + sim.cfg.operating_day.pickup_load_min
    e2, t2 = _estimate_leg(sim, pickup_key, drop_key, van, weight_kg, t_load_done)
    e_dc = sim.min_energy_to_nearest_working_charger(drop_key, van)

    if math.isinf(e_dc):
        return VanJobAssessment(
            van_id=van.id,
            eligible=False,
            mode="excluded",
            reason_code="NO_REACHABLE_CHARGER",
            explanation=f"No operational compatible charger reachable from drop for {van.id}.",
        )

    trip_e = e1 + e2
    reserve_kwh = compute_planning_reserve_kwh(van.usable_capacity_kwh, trip_e, sim.cfg.fleet)
    if (avail_e - (trip_e + e_dc)) >= reserve_kwh - 1e-9:
        eta = round(t_load_done + t2 + sim.cfg.operating_day.drop_service_min, 2)
        late = eta > deadline + 1e-9
        return VanJobAssessment(
            van_id=van.id,
            eligible=True,
            mode="direct",
            reason_code="LATE_RISK" if late else "FEASIBLE_DIRECT",
            eta_min=eta,
            estimated_energy_kwh=round(trip_e, 3),
            late_risk=late,
            explanation=f"{van.id} can deliver directly (ETA {eta:.0f}m, trip {trip_e:.2f} kWh).",
        )

    # Fallback 2a: Charge-then-deliver (only if van is idle/available now so node_key matches)
    ctd = _best_charge_then_deliver_for_van(sim, van, pickup_key, drop_key, weight_kg, deadline, avail_t)
    if ctd is not None:
        cid, tgt_soc, finish_t, trip_ctd_e, chg_cost = ctd
        late = finish_t > deadline + 1e-9
        return VanJobAssessment(
            van_id=van.id,
            eligible=True,
            mode="charge_then_deliver",
            reason_code="LATE_RISK" if late else "FEASIBLE_CHARGE_THEN_DELIVER",
            charger_id=cid,
            target_soc=tgt_soc,
            eta_min=finish_t,
            estimated_energy_kwh=trip_ctd_e,
            estimated_charge_cost_inr=chg_cost,
            late_risk=late,
            explanation=f"{van.id} needs charge at {cid} to {tgt_soc*100:.0f}% first (ETA {finish_t:.0f}m).",
        )

    return VanJobAssessment(
        van_id=van.id,
        eligible=False,
        mode="excluded",
        reason_code="VEH_EXCLUDED_ENERGY",
        estimated_energy_kwh=round(trip_e, 3),
        explanation=f"{van.id} lacks battery + planning reserve even with charging.",
    )


def evaluate_job_feasibility(sim: Any, job: Any) -> JobDecompositionDecision:
    """Run full deterministic payload -> energy -> decomposition -> deadline -> safe-return cascade for a job."""
    vans = [sim.vans[vid] for vid in sim.van_order]
    max_fleet_payload = max((v.payload_kg for v in vans), default=0.0)

    # 1. Weight / divisibility check at intake
    if job.weight_kg > max_fleet_payload and not getattr(job, "divisible", False):
        return JobDecompositionDecision(
            job_id=job.id,
            overall_status="UNSERVICEABLE_WEIGHT",
            decomposition="none",
            reason_codes=["UNSERVICEABLE_WEIGHT"],
            eligible_vans=[],
            explanation=(
                f"Order {job.id} ({job.weight_kg:.1f} kg) is indivisible and exceeds max fleet vehicle "
                f"capacity ({max_fleet_payload:.1f} kg)."
            ),
        )

    assessments: Dict[str, VanJobAssessment] = {}
    if job.weight_kg <= max_fleet_payload:
        for v in vans:
            assessments[v.id] = _assess_single_van_for_weight(
                sim, v, job.pickup_key, job.drop_key, job.weight_kg, job.deadline, max(sim.t, job.release_time)
            )

        eligible = [a for a in assessments.values() if a.eligible]
        if eligible:
            # Prefer on-time direct, then on-time charge_then_deliver, then earliest ETA
            eligible.sort(key=lambda a: (a.late_risk, 0 if a.mode == "direct" else 1, a.eta_min or 1e9))
            best = eligible[0]
            all_late = all(a.late_risk for a in eligible)
            rcodes = ["LATE_RISK", best.reason_code] if all_late else [best.reason_code]
            return JobDecompositionDecision(
                job_id=job.id,
                overall_status="LATE_RISK" if all_late else "ELIGIBLE",
                decomposition="single",
                reason_codes=list(dict.fromkeys(rcodes)),
                eligible_vans=[a.van_id for a in eligible],
                parts=[
                    {
                        "part_id": job.id,
                        "van_id": best.van_id,
                        "weight_kg": job.weight_kg,
                        "mode": best.mode,
                        "charger_id": best.charger_id,
                        "target_soc": best.target_soc,
                        "eta_min": best.eta_min,
                    }
                ],
                best_eta_min=best.eta_min,
                late_risk=all_late,
                explanation=best.explanation,
                van_assessments=assessments,
            )

    # 2. Divisible job decomposition (by payload or energy)
    if getattr(job, "divisible", False):
        active_vans = [v for v in vans if v.state != "BROKEN"]
        if active_vans:
            # Try parallel split across K=2..min(4, len(active_vans)) vans sorted by payload/SoC
            ranked = sorted(active_vans, key=lambda v: (v.payload_kg, v.energy_kwh), reverse=True)
            for n_parts in range(2, min(4, len(ranked)) + 1):
                chosen_vans = ranked[:n_parts]
                # Allocate weights proportionally capped at each van's payload_kg
                cap_sum = sum(v.payload_kg for v in chosen_vans)
                if cap_sum + 1e-6 < job.weight_kg:
                    continue
                part_weights = [round(job.weight_kg * (v.payload_kg / cap_sum), 1) for v in chosen_vans]
                part_weights[-1] = round(job.weight_kg - sum(part_weights[:-1]), 1)
                if any(w <= 0.0 or w > v.payload_kg + 1e-6 for w, v in zip(part_weights, chosen_vans)):
                    continue
                part_evals = [
                    _assess_single_van_for_weight(
                        sim, v, job.pickup_key, job.drop_key, w, job.deadline, max(sim.t, job.release_time)
                    )
                    for v, w in zip(chosen_vans, part_weights)
                ]
                if all(pe.eligible for pe in part_evals):
                    max_eta = max(pe.eta_min or 0.0 for pe in part_evals)
                    late = max_eta > job.deadline + 1e-9
                    rc = ["SPLIT_PARALLEL", "LATE_RISK"] if late else ["SPLIT_PARALLEL"]
                    return JobDecompositionDecision(
                        job_id=job.id,
                        overall_status="LATE_RISK" if late else "SPLIT_PARALLEL",
                        decomposition="parallel_split",
                        reason_codes=rc,
                        eligible_vans=[v.id for v in chosen_vans],
                        parts=[
                            {
                                "part_id": f"{job.id}_P{idx+1}",
                                "van_id": v.id,
                                "weight_kg": w,
                                "mode": pe.mode,
                                "charger_id": pe.charger_id,
                                "target_soc": pe.target_soc,
                                "eta_min": pe.eta_min,
                            }
                            for idx, (v, w, pe) in enumerate(zip(chosen_vans, part_weights, part_evals))
                        ],
                        best_eta_min=round(max_eta, 2),
                        late_risk=late,
                        explanation=f"Divisible {job.id} ({job.weight_kg:.0f}kg) split in parallel across {[v.id for v in chosen_vans]} (ETA {max_eta:.0f}m).",
                        van_assessments=assessments,
                    )

            # Single-van multi-trip sequential split at pickup hub
            best_v = ranked[0]
            n_trips = int(math.ceil(job.weight_kg / max(best_v.payload_kg, 1e-6)))
            if 2 <= n_trips <= 4:
                w_trip = round(job.weight_kg / n_trips, 1)
                first_eval = _assess_single_van_for_weight(
                    sim, best_v, job.pickup_key, job.drop_key, w_trip, job.deadline, max(sim.t, job.release_time)
                )
                if first_eval.eligible:
                    _, t_back = _estimate_leg(sim, job.drop_key, job.pickup_key, best_v, 0.0, first_eval.eta_min or sim.t)
                    _, t_leg = _estimate_leg(sim, job.pickup_key, job.drop_key, best_v, w_trip, first_eval.eta_min or sim.t)
                    trip_cycle = t_back + sim.cfg.operating_day.pickup_load_min + t_leg + sim.cfg.operating_day.drop_service_min
                    total_eta = (first_eval.eta_min or sim.t) + (n_trips - 1) * trip_cycle
                    if total_eta <= sim.day_end:
                        late = total_eta > job.deadline + 1e-9
                        rc = ["SPLIT_MULTI_TRIP", "LATE_RISK"] if late else ["SPLIT_MULTI_TRIP"]
                        return JobDecompositionDecision(
                            job_id=job.id,
                            overall_status="LATE_RISK" if late else "SPLIT_MULTI_TRIP",
                            decomposition="multi_trip",
                            reason_codes=rc,
                            eligible_vans=[best_v.id],
                            parts=[
                                {
                                    "part_id": f"{job.id}_T{k+1}",
                                    "van_id": best_v.id,
                                    "weight_kg": w_trip if k < n_trips - 1 else round(job.weight_kg - w_trip * (n_trips - 1), 1),
                                    "mode": first_eval.mode if k == 0 else "direct",
                                    "eta_min": round((first_eval.eta_min or sim.t) + k * trip_cycle, 2),
                                }
                                for k in range(n_trips)
                            ],
                            best_eta_min=round(total_eta, 2),
                            late_risk=late,
                            explanation=f"Divisible {job.id} scheduled as {n_trips} sequential hub trips on {best_v.id} (ETA {total_eta:.0f}m).",
                            van_assessments=assessments,
                        )

    # 3. Determine why all vans failed (no charger vs energy deferral vs deadline)
    reason_codes = list(dict.fromkeys(a.reason_code for a in assessments.values()))
    has_operational_charger = len(sim.operational_chargers()) > 0
    if "NO_REACHABLE_CHARGER" in reason_codes or not has_operational_charger:
        return JobDecompositionDecision(
            job_id=job.id,
            overall_status="UNSERVICEABLE_DEADLINE",
            decomposition="none",
            reason_codes=reason_codes or ["NO_REACHABLE_CHARGER"],
            eligible_vans=[],
            explanation=f"Order {job.id} currently unserviceable: no reachable operational charger for safe return.",
            van_assessments=assessments,
        )

    return JobDecompositionDecision(
        job_id=job.id,
        overall_status="DEFERRED_NO_ENERGY",
        decomposition="none",
        reason_codes=reason_codes or ["DEFERRED_NO_ENERGY"],
        eligible_vans=[],
        explanation=f"Order {job.id} deferred: all eligible vans lack energy + planning reserve right now.",
        van_assessments=assessments,
    )
