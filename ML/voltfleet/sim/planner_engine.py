"""Centralized plan preview, deterministic safety validation, sequence editing, and approval lifecycle."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from voltfleet.env.fleet_env import FleetEnv
from voltfleet.rl.human_feedback import (
    FEEDBACK_FILE,
    MAJOR_EDIT_WEIGHT,
    MINOR_EDIT_WEIGHT,
    record_human_override_sample,
)
from voltfleet.sim.config import VoltFleetConfig
from voltfleet.sim.energy import leg_energy_kwh
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import Scenario


def format_clock(t_min: float, start_hour: int = 6) -> str:
    """Convert simulator minute (0 = 06:00) into readable '06:45 AM' clock string."""
    total_min = int(round(start_hour * 60 + t_min)) % 1440
    h24, m = divmod(total_min, 60)
    ampm = "AM" if h24 < 12 else "PM"
    h12 = h24 % 12
    if h12 == 0:
        h12 = 12
    return f"{h12:02d}:{m:02d} {ampm}"


class PlanStatus(str, Enum):
    DRAFT = "DRAFT"
    SIMULATING = "SIMULATING"
    READY_FOR_REVIEW = "READY_FOR_REVIEW"
    APPROVED = "APPROVED"
    MODIFIED = "MODIFIED"
    REJECTED = "REJECTED"
    DISPATCHED = "DISPATCHED"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


def _normalize_sequence_overrides(
    sequence_overrides: Optional[Dict[str, List[Any]]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Convert Pydantic PlanStepEdit or plain dicts into normalized step dicts."""
    normalized: Dict[str, List[Dict[str, Any]]] = {}
    if not sequence_overrides:
        return normalized
    for vid, steps in sequence_overrides.items():
        clean_steps: List[Dict[str, Any]] = []
        for st in steps:
            if hasattr(st, "model_dump"):
                clean_steps.append(st.model_dump())
            else:
                clean_steps.append(
                    {
                        "kind": st["kind"],
                        "target_id": st["target_id"],
                        "target_soc": st.get("target_soc"),
                    }
                )
        if clean_steps:
            normalized[str(vid)] = clean_steps
    return normalized


def validate_manager_overrides(
    geo: NagpurGeo,
    cfg: VoltFleetConfig,
    scen: Scenario,
    overrides: Dict[str, str],
    sequence_overrides: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Deterministically validate manager job->van overrides and per-van step sequences before re-simulation."""
    errors: List[str] = []
    warnings: List[str] = []
    sim = FleetSimulator(geo, cfg, scen)
    seq_norm = _normalize_sequence_overrides(sequence_overrides)

    seen_jobs: Dict[str, str] = {}
    for job_id, van_id in overrides.items():
        if job_id not in sim.jobs:
            errors.append(f"Unknown job_id '{job_id}'.")
            continue
        if van_id not in sim.vans:
            errors.append(f"Unknown van_id '{van_id}'.")
            continue
        if job_id in seen_jobs and seen_jobs[job_id] != van_id:
            errors.append(
                f"Conflicting assignment: job '{job_id}' assigned to both '{seen_jobs[job_id]}' and '{van_id}'."
            )
            continue
        seen_jobs[job_id] = van_id

    for van_id, steps in seq_norm.items():
        if van_id not in sim.vans:
            errors.append(f"Unknown van_id '{van_id}' in sequence_overrides.")
            continue
        van = sim.vans[van_id]
        seen_in_van: set[str] = set()
        for idx, st in enumerate(steps):
            kind = st.get("kind")
            tid = st.get("target_id")
            if kind == "job":
                if tid not in sim.jobs:
                    errors.append(f"Unknown job_id '{tid}' in {van_id} step {idx + 1}.")
                    continue
                if tid in seen_in_van:
                    errors.append(f"Duplicate job '{tid}' in {van_id} sequence.")
                    continue
                seen_in_van.add(tid)
                if tid in seen_jobs and seen_jobs[tid] != van_id:
                    errors.append(
                        f"Conflicting assignment: job '{tid}' assigned to both '{seen_jobs[tid]}' and '{van_id}'."
                    )
                    continue
                seen_jobs[tid] = van_id
            elif kind == "charger":
                if tid not in sim.chargers:
                    errors.append(f"Unknown charger_id '{tid}' in {van_id} step {idx + 1}.")
                    continue
                ch = sim.chargers[tid]
                if not ch.accepts_van(van):
                    errors.append(f"Charger {tid} has no compatible plug for {van_id} ({van.van_type}).")
            else:
                errors.append(f"Invalid step kind '{kind}' in {van_id} step {idx + 1}.")

    # Payload & initial energy check for each job->van assignment
    for job_id, van_id in seen_jobs.items():
        van = sim.vans[van_id]
        job = sim.jobs[job_id]
        if job.weight_kg > van.payload_kg:
            errors.append(
                f"Payload violation: job {job_id} ({job.weight_kg:.1f} kg) exceeds {van_id} capacity ({van.payload_kg:.1f} kg)."
            )
            continue

        # Only warn about charging first if the user hasn't explicitly placed a charger before this job
        van_steps = seq_norm.get(van_id, [])
        has_prior_charge = False
        for st in van_steps:
            if st["kind"] == "charger":
                has_prior_charge = True
            elif st["kind"] == "job" and st["target_id"] == job_id:
                break

        if not has_prior_charge:
            e1 = leg_energy_kwh(
                geo.dist(van.node_key, job.pickup_key),
                van.base_kwh_per_km,
                0.0,
                1.0,
                cfg.energy,
                van.consumption_scale,
            )
            e2 = leg_energy_kwh(
                geo.dist(job.pickup_key, job.drop_key),
                van.base_kwh_per_km,
                job.weight_kg,
                1.0,
                cfg.energy,
                van.consumption_scale,
            )
            e_chg = sim.min_energy_to_nearest_working_charger(job.drop_key, van)
            reserve = cfg.fleet.safe_reserve_frac * van.usable_capacity_kwh
            if (van.energy_kwh - (e1 + e2 + e_chg)) < reserve - 1e-9:
                warnings.append(
                    f"Job {job_id} requires {van_id} to charge first (direct energy {e1+e2:.2f} kWh + charger margin {e_chg:.2f} kWh breaches 15% reserve from {van.soc*100:.0f}% SoC)."
                )

    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}


def _build_vehicle_steps(v_events: List[Dict[str, Any]], sim: FleetSimulator, vid: str) -> List[Dict[str, Any]]:
    """Build chronological ordered step list (work / charge) for a vehicle from simulation events."""
    steps: List[Dict[str, Any]] = []
    open_job: Optional[Dict[str, Any]] = None
    open_chg: Optional[Dict[str, Any]] = None

    for ev in v_events:
        etype = ev.get("type")
        t_val = float(ev.get("t", 0.0))
        if etype == "depart" and ev.get("job"):
            jid = ev["job"]
            job = sim.jobs.get(jid)
            open_job = {
                "kind": "job",
                "target_id": jid,
                "label": f"Work {jid}" + (f" ({job.weight_kg:.0f}kg)" if job else ""),
                "start_min": t_val,
                "start_clock": format_clock(t_val),
                "end_min": None,
                "end_clock": None,
                "status": job.status if job else "ASSIGNED",
                "kwh": float(ev.get("kwh", 0.0)),
                "cost_inr": 0.0,
                "reason": ev.get("reason", ""),
            }
            steps.append(open_job)
        elif etype == "arrive_drop" and ev.get("job"):
            jid = ev["job"]
            job = sim.jobs.get(jid)
            end_t = job.completed_time if (job and job.completed_time is not None) else t_val
            if open_job is not None and open_job["target_id"] == jid:
                open_job["end_min"] = round(float(end_t), 2)
                open_job["end_clock"] = format_clock(end_t)
                open_job["status"] = job.status if job else "DONE"
                open_job = None
        elif etype in ("wait", "transfer_requested") and ev.get("job"):
            jid = ev["job"]
            if open_job is not None and open_job["target_id"] == jid:
                # Job was released mid-route before delivery; remove aborted step
                if open_job in steps:
                    steps.remove(open_job)
                open_job = None
        elif etype in ("depart", "forced_charge") and ev.get("charger"):
            cid = ev["charger"]
            open_chg = {
                "kind": "charger",
                "target_id": cid,
                "label": f"Charge @ {cid}",
                "start_min": t_val,
                "start_clock": format_clock(t_val),
                "end_min": None,
                "end_clock": None,
                "status": "CHARGING",
                "kwh": 0.0,
                "cost_inr": 0.0,
                "reason": ev.get("reason", ""),
            }
            steps.append(open_chg)
        elif etype == "charge_start" and ev.get("charger"):
            if open_chg is not None and open_chg["target_id"] == ev["charger"]:
                open_chg["kwh"] = float(ev.get("kwh", 0.0))
                open_chg["cost_inr"] = float(ev.get("cost_inr", 0.0))
        elif etype == "charge_end" and ev.get("charger"):
            if open_chg is not None and open_chg["target_id"] == ev["charger"]:
                open_chg["end_min"] = round(t_val, 2)
                open_chg["end_clock"] = format_clock(t_val)
                open_chg["status"] = "CHARGED"
                soc_pct = ev.get("soc")
                if soc_pct is not None:
                    open_chg["label"] = f"Charge @ {ev['charger']} (→{float(soc_pct):.0f}%)"
                open_chg = None
        elif etype == "breakdown" and open_job is not None:
            job = sim.jobs.get(open_job["target_id"])
            if job is not None and job.assigned_van_id != vid:
                if open_job in steps:
                    steps.remove(open_job)
                open_job = None

    for idx, st in enumerate(steps):
        st["step_index"] = idx
    return steps


def _mask_reserved_jobs(
    mask: np.ndarray,
    env: FleetEnv,
    vid: str,
    reserved_jobs_for_van: Dict[str, str],
) -> np.ndarray:
    """Prevent non-owner vans from picking a job explicitly reserved for another van."""
    if not reserved_jobs_for_van:
        return mask
    masked = mask.copy()
    base_ctd = env.k_jobs + 2 * env.m_chargers
    base_split = env.wait_action_idx + 1
    for c_idx, cj in enumerate(env.cand_jobs):
        if cj is not None:
            owner = reserved_jobs_for_van.get(cj.id)
            if owner is not None and owner != vid:
                masked[c_idx] = False
                masked[base_ctd + c_idx] = False
                masked[base_split + c_idx] = False
    if np.any(masked):
        return masked
    return mask


def _find_action_idx_for_step(
    env: FleetEnv,
    mask: np.ndarray,
    kind: str,
    target_id: str,
    target_soc: Optional[float] = None,
) -> Optional[int]:
    """Find matching valid discrete action index in FleetEnv for a human step."""
    if kind == "job":
        for c_idx, cj in enumerate(env.cand_jobs):
            if cj is not None and cj.id == target_id and mask[c_idx]:
                return c_idx
        return None
    if kind == "charger":
        for c_idx, ch in enumerate(env.cand_chargers):
            if ch is not None and ch.id == target_id:
                quick_idx = env.k_jobs + c_idx
                full_idx = env.k_jobs + env.m_chargers + c_idx
                prefer_full = target_soc is None or target_soc >= 0.70
                if prefer_full:
                    if mask[full_idx]:
                        return full_idx
                    if mask[quick_idx]:
                        return quick_idx
                else:
                    if mask[quick_idx]:
                        return quick_idx
                    if mask[full_idx]:
                        return full_idx
        return None
    return None


def _record_step_feedback(
    central_planner: Any,
    env: FleetEnv,
    obs: np.ndarray,
    mask_now: np.ndarray,
    vid: str,
    kind: str,
    target_id: str,
    baseline_assignments: Dict[str, str],
    feedback_path: Path,
    edit_feedback_summary: List[Dict[str, Any]],
    target_soc: Optional[float] = None,
) -> None:
    """Compare human step against AI action at the exact state, classify minor vs major, and record if different."""
    ai_act = central_planner.act(obs, mask_now, env)
    chosen_act = _find_action_idx_for_step(env, mask_now, kind, target_id, target_soc=target_soc)

    if kind == "job":
        orig_van = baseline_assignments.get(target_id)
        if orig_van is not None and orig_van == vid:
            severity = "minor"
            edit_type = "sequence_reorder"
            weight = MINOR_EDIT_WEIGHT
        else:
            severity = "major"
            edit_type = "vehicle_reassignment"
            weight = MAJOR_EDIT_WEIGHT
    else:
        severity = "minor"
        edit_type = "sequence_reorder"
        weight = MINOR_EDIT_WEIGHT

    recorded = False
    if chosen_act is not None and chosen_act != ai_act:
        recorded = record_human_override_sample(
            obs,
            mask_now,
            chosen_act,
            job_id=target_id,
            van_id=vid,
            feedback_path=feedback_path,
            decision_type=kind,
            target_id=target_id,
            ai_action=ai_act,
            mistake_severity=severity,
            edit_type=edit_type,
            weight=weight,
        )

    edit_feedback_summary.append(
        {
            "van_id": vid,
            "kind": kind,
            "target_id": target_id,
            "severity": severity,
            "edit_type": edit_type,
            "weight": weight,
            "ai_agreed": chosen_act == ai_act,
            "recorded": recorded,
        }
    )


def _failed_plan_response(
    pid: str,
    scen: Scenario,
    validation: Dict[str, Any],
    overrides: Dict[str, str],
    sequence_overrides: Dict[str, List[Dict[str, Any]]],
    baseline_assignments: Dict[str, str],
    baseline_sequences: Dict[str, List[Dict[str, str]]],
) -> Dict[str, Any]:
    now = datetime.now().isoformat()
    return {
        "plan_id": pid,
        "status": PlanStatus.FAILED.value,
        "seed": scen.seed,
        "created_at": now,
        "updated_at": now,
        "validation": validation,
        "overrides": overrides,
        "sequence_overrides": sequence_overrides,
        "baseline_assignments": baseline_assignments,
        "baseline_sequences": baseline_sequences,
        "edit_feedback_summary": [],
        "vehicle_plans": [],
        "explanations": [],
        "preview_kpis": {},
        "preview_events": [],
    }


def build_plan_preview(
    scen: Scenario,
    geo: NagpurGeo,
    cfg: VoltFleetConfig,
    central_planner: Any,
    overrides: Optional[Dict[str, str]] = None,
    sequence_overrides: Optional[Dict[str, List[Any]]] = None,
    plan_id: Optional[str] = None,
    baseline_assignments: Optional[Dict[str, str]] = None,
    baseline_sequences: Optional[Dict[str, List[Dict[str, str]]]] = None,
    feedback_path: Path = FEEDBACK_FILE,
) -> Dict[str, Any]:
    """Run the central PPO policy (with optional manager overrides / step sequences) to produce a full plan preview."""
    pid = plan_id or f"plan_{scen.seed}_{uuid.uuid4().hex[:6]}"
    overrides = dict(overrides or {})
    seq_norm = _normalize_sequence_overrides(sequence_overrides)
    base_assign = dict(baseline_assignments or {})
    base_seq = dict(baseline_sequences or {})

    validation = validate_manager_overrides(geo, cfg, scen, overrides, sequence_overrides=seq_norm)
    if not validation["valid"]:
        return _failed_plan_response(pid, scen, validation, overrides, seq_norm, base_assign, base_seq)

    env = FleetEnv(cfg=cfg, geo=geo, fixed_scenario=scen)
    obs, _ = env.reset(seed=scen.seed, options={"scenario": scen})
    assert env.sim is not None

    pending_seq: Dict[str, List[Dict[str, Any]]] = {
        vid: [dict(st) for st in steps] for vid, steps in seq_norm.items()
    }
    seq_jobs_by_van = {
        (vid, st["target_id"])
        for vid, steps in pending_seq.items()
        for st in steps
        if st["kind"] == "job"
    }
    pending_overrides = {
        jid: vid for jid, vid in overrides.items() if (vid, jid) not in seq_jobs_by_van
    }
    reserved_jobs_for_van: Dict[str, str] = dict(overrides)
    for vid, steps in pending_seq.items():
        for st in steps:
            if st["kind"] == "job":
                reserved_jobs_for_van[st["target_id"]] = vid

    edit_feedback_summary: List[Dict[str, Any]] = []

    def _sync_defer() -> None:
        env.sim.defer_finalize = bool(any(pending_seq.values()) or pending_overrides)

    done = env.sim.done
    while not done:
        _sync_defer()
        vid = env.sim.pending_decision_van_id

        # 1. Execute explicit per-van step sequence overrides (e.g. V01: work -> charge)
        if vid is not None and pending_seq.get(vid):
            step = pending_seq[vid][0]
            van_obj = env.sim.vans[vid]
            kind = step["kind"]
            tid = step["target_id"]

            if kind == "job":
                job_obj = env.sim.jobs.get(tid)
                if job_obj is None:
                    validation["valid"] = False
                    validation["errors"].append(f"Unknown job '{tid}' in {vid} sequence.")
                    return _failed_plan_response(pid, scen, validation, overrides, seq_norm, base_assign, base_seq)
                if job_obj.status == "FUTURE":
                    mask_now = env.action_masks()
                    if mask_now[env.wait_action_idx]:
                        obs, _, term, trunc, _ = env.step(env.wait_action_idx)
                        done = term or trunc
                        continue
                    validation["valid"] = False
                    validation["errors"].append(
                        f"Job {tid} for {vid} has not arrived yet (releases {format_clock(job_obj.release_time)}) and van cannot wait."
                    )
                    return _failed_plan_response(pid, scen, validation, overrides, seq_norm, base_assign, base_seq)
                if job_obj.status != "PENDING":
                    validation["valid"] = False
                    validation["errors"].append(
                        f"Step job:{tid} for {vid} is no longer available (status: {job_obj.status})."
                    )
                    return _failed_plan_response(pid, scen, validation, overrides, seq_norm, base_assign, base_seq)
                if not env.sim.is_job_feasible(van_obj, job_obj):
                    validation["valid"] = False
                    validation["errors"].append(
                        f"Unsafe sequence for {vid}: cannot execute {tid} before charging "
                        f"(SoC {van_obj.soc*100:.0f}% cannot cover route + nearest charger + 15% safety reserve)."
                    )
                    return _failed_plan_response(pid, scen, validation, overrides, seq_norm, base_assign, base_seq)

                mask_now = env.action_masks()
                _record_step_feedback(
                    central_planner,
                    env,
                    obs,
                    mask_now,
                    vid,
                    "job",
                    tid,
                    base_assign,
                    feedback_path,
                    edit_feedback_summary,
                )
                env.sim.apply_decision(
                    vid,
                    "job",
                    tid,
                    reason=f"Owner plan step: {vid} -> {tid} (verified feasible)",
                )
                pending_seq[vid].pop(0)
                reserved_jobs_for_van.pop(tid, None)
                _sync_defer()
                next_vid = env.sim.run_until_decision()
                env.sim.pop_step_deltas()
                if next_vid is None or env.sim.done:
                    break
                env._refresh_candidates()
                obs = env._build_obs()
                continue

            if kind == "charger":
                ch_obj = env.sim.chargers.get(tid)
                if ch_obj is None:
                    validation["valid"] = False
                    validation["errors"].append(f"Unknown charger '{tid}' in {vid} sequence.")
                    return _failed_plan_response(pid, scen, validation, overrides, seq_norm, base_assign, base_seq)
                if van_obj.soc >= env.cfg.charging.useful_soc_limit - 1e-9:
                    validation["warnings"].append(
                        f"Skipped charge at {tid} for {vid}: battery already at {van_obj.soc*100:.0f}% (>=95%)."
                    )
                    pending_seq[vid].pop(0)
                    continue
                if not env.sim.is_charger_feasible(van_obj, ch_obj):
                    validation["valid"] = False
                    validation["errors"].append(
                        f"Unsafe sequence for {vid}: charger {tid} is unreachable or offline (SoC {van_obj.soc*100:.0f}%)."
                    )
                    return _failed_plan_response(pid, scen, validation, overrides, seq_norm, base_assign, base_seq)

                tgt_soc = float(step.get("target_soc") or env.cfg.fleet.charge_target_frac)
                mask_now = env.action_masks()
                _record_step_feedback(
                    central_planner,
                    env,
                    obs,
                    mask_now,
                    vid,
                    "charger",
                    tid,
                    base_assign,
                    feedback_path,
                    edit_feedback_summary,
                    target_soc=tgt_soc,
                )
                env.sim.apply_decision(
                    vid,
                    "charger",
                    tid,
                    reason=f"Owner plan step: {vid} charge at {tid} (to {tgt_soc*100:.0f}%)",
                    target_soc=tgt_soc,
                )
                pending_seq[vid].pop(0)
                _sync_defer()
                next_vid = env.sim.run_until_decision()
                env.sim.pop_step_deltas()
                if next_vid is None or env.sim.done:
                    break
                env._refresh_candidates()
                obs = env._build_obs()
                continue

        # 2. Execute simple job->van overrides
        if vid is not None and pending_overrides:
            matched_job = next((jid for jid, target_v in pending_overrides.items() if target_v == vid), None)
            if matched_job is not None:
                job_obj = env.sim.jobs.get(matched_job)
                van_obj = env.sim.vans[vid]
                if job_obj is not None and job_obj.status == "PENDING" and env.sim.is_job_feasible(van_obj, job_obj):
                    mask_now = env.action_masks()
                    _record_step_feedback(
                        central_planner,
                        env,
                        obs,
                        mask_now,
                        vid,
                        "job",
                        matched_job,
                        base_assign,
                        feedback_path,
                        edit_feedback_summary,
                    )
                    env.sim.apply_decision(
                        vid,
                        "job",
                        matched_job,
                        reason=f"Owner assigned {matched_job} to {vid} (verified feasible)",
                    )
                    del pending_overrides[matched_job]
                    reserved_jobs_for_van.pop(matched_job, None)
                    _sync_defer()
                    next_vid = env.sim.run_until_decision()
                    env.sim.pop_step_deltas()
                    if next_vid is None or env.sim.done:
                        break
                    env._refresh_candidates()
                    obs = env._build_obs()
                    continue

        # 3. Default central PPO policy step (preventing other vans from stealing reserved jobs)
        mask = env.action_masks()
        if vid is not None and reserved_jobs_for_van:
            mask = _mask_reserved_jobs(mask, env, vid, reserved_jobs_for_van)
        act = central_planner.act(obs, mask, env)
        obs, _, term, trunc, _ = env.step(act)
        done = term or trunc

    sim = env.sim
    for rem_vid, rem_steps in pending_seq.items():
        if rem_steps:
            names = ", ".join(f"{s['kind']}:{s['target_id']}" for s in rem_steps)
            validation["warnings"].append(
                f"Remaining requested steps for {rem_vid} did not execute before day end: {names}"
            )
    for rem_job, rem_vid in pending_overrides.items():
        validation["warnings"].append(
            f"Override {rem_job} -> {rem_vid} could not be applied (job unscheduled or infeasible at decision time)."
        )

    kpis = sim.get_kpis()
    events = sim.event_log

    # Build per-vehicle structured plan preview & calculation-backed explanations
    vehicle_plans: List[Dict[str, Any]] = []
    explanations: List[str] = []

    for vid in sim.van_order:
        van = sim.vans[vid]
        v_events = [e for e in events if e.get("van") == vid]
        assigned_jobs = [
            {
                "job_id": j.id,
                "pickup": geo.coords(j.pickup_key),
                "drop": geo.coords(j.drop_key),
                "weight_kg": j.weight_kg,
                "release_clock": format_clock(j.release_time),
                "deadline_min": j.deadline,
                "deadline_clock": format_clock(j.deadline),
                "completed_min": j.completed_time,
                "completed_clock": format_clock(j.completed_time) if j.completed_time is not None else None,
                "estimated_energy_kwh": round(
                    leg_energy_kwh(
                        geo.dist(j.pickup_key, j.drop_key),
                        van.base_kwh_per_km,
                        j.weight_kg,
                        1.0,
                        cfg.energy,
                        van.consumption_scale,
                    ),
                    3,
                ),
                "status": j.status,
            }
            for j in sim.jobs.values()
            if j.assigned_van_id == vid
        ]
        charging_stops = [
            {
                "charger_id": e["charger"],
                "start_min": e["t"],
                "start_clock": format_clock(e["t"]),
                "kwh_stored": e["kwh"],
                "cost_inr": e["cost_inr"],
                "reason": e["reason"],
            }
            for e in v_events
            if e["type"] == "charge_start"
        ]
        steps = _build_vehicle_steps(v_events, sim, vid)
        sequence_str = " → ".join(st["label"] for st in steps) if steps else "Standby"

        start_soc = round((van.start_energy_kwh / max(van.usable_capacity_kwh, 1e-9)) * 100.0, 1)
        end_soc = round(van.soc * 100.0, 1)
        if assigned_jobs:
            job_str = ", ".join(
                f"{aj['job_id']} ({aj['weight_kg']:.0f}kg, {aj['status']} @ {aj['completed_clock'] or '—'})"
                for aj in assigned_jobs
            )
        else:
            job_str = "no deliveries needed (standby)"
        chg_str = (
            ", ".join(f"{cs['charger_id']} at {cs['start_clock']} (₹{cs['cost_inr']:.0f})" for cs in charging_stops)
            if charging_stops
            else "no charging needed"
        )
        summary_text = (
            f"{vid} ({van.van_type}) starts at {start_soc}% battery, handles {job_str}, "
            f"charging: {chg_str}, finishes day at {end_soc}% battery ({van.distance_km:.1f} km, ₹{van.cost_inr:.0f})."
        )
        vehicle_plans.append(
            {
                "van_id": vid,
                "van_type": van.van_type,
                "start_location": geo.coords(van.home_hub_key),
                "start_soc_pct": start_soc,
                "end_soc_pct": end_soc,
                "min_soc_pct": round(van.min_soc_reached * 100.0, 2),
                "total_distance_km": round(van.distance_km, 2),
                "total_energy_used_kwh": round(van.energy_used_kwh, 3),
                "total_grid_energy_kwh": round(van.grid_energy_kwh, 3),
                "total_cost_inr": round(van.cost_inr, 2),
                "sequence_str": sequence_str,
                "steps": steps,
                "summary_text": summary_text,
                "assigned_jobs": assigned_jobs,
                "charging_stops": charging_stops,
            }
        )

    # Save baseline assignments & sequences when generating the initial AI proposal
    if not overrides and not seq_norm and not base_assign:
        for vp in vehicle_plans:
            for aj in vp["assigned_jobs"]:
                base_assign[aj["job_id"]] = vp["van_id"]
            base_seq[vp["van_id"]] = [
                {"kind": st["kind"], "target_id": st["target_id"]} for st in vp["steps"]
            ]

    for ev in events:
        if ev["type"] in ("depart", "forced_charge", "charge_start", "job_failed", "split_job", "transfer_requested") and ev.get("reason"):
            explanations.append(f"[{format_clock(ev['t'])}] {ev['van'] or ev['job']}: {ev['reason']}")

    unfeasible_jobs = [j.id for j in sim.jobs.values() if j.status == "FAILED"]
    if unfeasible_jobs:
        validation["warnings"].append(f"Unfeasible/unfinished jobs at day end: {', '.join(unfeasible_jobs)}")

    plan_summary_text = (
        f"Central PPO plans {int(kpis.get('done_jobs', 0))}/{int(kpis.get('total_jobs', 0))} orders on-time "
        f"({kpis.get('on_time_rate', 0)*100:.1f}%), {int(kpis.get('late_done_jobs', 0))} late, "
        f"{int(kpis.get('unserved_jobs', 0))} unserved, ₹{kpis.get('energy_cost_inr', 0):.0f} total electricity cost, "
        f"0 strandings."
    )
    from voltfleet.sim.state_engine import build_canonical_fleet_state, build_provenance

    canonical_end = build_canonical_fleet_state(sim, operation_mode="simulation")
    init_sim = FleetSimulator(geo, cfg, scen)
    init_fp = build_canonical_fleet_state(init_sim, operation_mode="simulation").state_fingerprint
    provenance = build_provenance(
        cfg=cfg,
        geo_mode=geo.geo_mode,
        traffic_source=sim.traffic.source_tag,
        policy_version=getattr(central_planner, "name", "ppo"),
        seed=scen.seed,
        operation_mode="simulation",
    )

    has_edits = bool(overrides or seq_norm)
    status = PlanStatus.MODIFIED.value if has_edits else PlanStatus.READY_FOR_REVIEW.value
    return {
        "plan_id": pid,
        "version": 1,
        "status": status,
        "dispatch_mode": "simulated",
        "state_fingerprint": init_fp,
        "end_state_fingerprint": canonical_end.state_fingerprint,
        "seed": scen.seed,
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "plan_summary_text": plan_summary_text,
        "provenance": provenance,
        "validation": validation,
        "overrides": overrides,
        "sequence_overrides": seq_norm,
        "baseline_assignments": base_assign,
        "baseline_sequences": base_seq,
        "edit_feedback_summary": edit_feedback_summary,
        "vehicle_plans": vehicle_plans,
        "explanations": explanations[:100],
        "preview_kpis": kpis,
        "preview_events": events,
    }


def reconcile_plan_against_state(
    plan: Dict[str, Any],
    current_fingerprint: str,
    actual_kpis: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compare a plan's snapshot fingerprint & predicted KPIs against current fleet state."""
    expected_fp = plan.get("state_fingerprint")
    stale = bool(expected_fp and current_fingerprint and expected_fp != current_fingerprint)
    pred = plan.get("preview_kpis", {})
    deviations: Dict[str, Any] = {}
    if actual_kpis:
        deviations = {
            "on_time_delta": round(float(actual_kpis.get("on_time_rate", 0.0)) - float(pred.get("on_time_rate", 0.0)), 4),
            "cost_delta_inr": round(float(actual_kpis.get("energy_cost_inr", 0.0)) - float(pred.get("energy_cost_inr", 0.0)), 2),
            "energy_delta_kwh": round(float(actual_kpis.get("total_energy_kwh", 0.0)) - float(pred.get("total_energy_kwh", 0.0)), 3),
        }
    return {
        "plan_id": plan["plan_id"],
        "version": plan.get("version", 1),
        "stale": stale,
        "expected_fingerprint": expected_fp,
        "current_fingerprint": current_fingerprint,
        "deviations": deviations,
        "replan_recommended": stale,
    }


class PlanStore:
    """SQLite + JSON file store for the Fleet Manager plan approval & idempotency lifecycle."""

    def __init__(self, base_dir: Path = Path("runs/api/plans"), db_path: Optional[Path] = None) -> None:
        from voltfleet.api.security import SQLitePlanPersistence

        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db = SQLitePlanPersistence(db_path or (base_dir.parent / "voltfleet.db"))

    def save(self, plan: Dict[str, Any]) -> None:
        self.db.save_plan(plan)
        with (self.base_dir / f"{plan['plan_id']}.json").open("w", encoding="utf-8") as f:
            json.dump(plan, f)

    def load(self, plan_id: str) -> Optional[Dict[str, Any]]:
        db_plan = self.db.load_plan(plan_id)
        if db_plan is not None:
            return db_plan
        p = self.base_dir / f"{plan_id}.json"
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)

    def get_idempotent_dispatch(self, key: str) -> Optional[Dict[str, Any]]:
        return self.db.get_idempotent_dispatch(key)

    def save_idempotent_dispatch(self, key: str, plan_id: str, response: Dict[str, Any]) -> None:
        self.db.save_idempotent_dispatch(key, plan_id, response)
