"""Rolling-horizon fleet-wide assignment & charging planner baseline (with optional non-causal oracle mode)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from voltfleet.planners.base import BasePlanner
from voltfleet.sim.charging import price_per_kwh
from voltfleet.sim.energy import leg_energy_kwh, leg_time_min
from voltfleet.sim.feasibility import compute_planning_reserve_kwh


class RollingHorizonPlanner(BasePlanner):
    """Fleet-wide bipartite assignment + time-window + energy/charging rolling-horizon planner.

    When `oracle=True`, future unreleased jobs are visible in the horizon (labeled non-causal upper bound).
    Uses `scipy.optimize.linear_sum_assignment` over predicted van availability and pending jobs.
    """

    def __init__(self, oracle: bool = False, replan_interval_min: float = 5.0) -> None:
        self.oracle = oracle
        self.replan_interval_min = replan_interval_min
        self.name = "rolling_horizon_oracle" if oracle else "rolling_horizon"

    def _best_charger(self, sim: Any, van: Any) -> Optional[Any]:
        best_ch = None
        best_score = float("inf")
        for cid in sim.charger_order:
            ch = sim.chargers[cid]
            if not sim.is_charger_feasible(van, ch):
                continue
            tf = sim.traffic.factor(sim.t, sim.geo.zone(van.node_key))
            t_ch = leg_time_min(sim.geo.time(van.node_key, ch.node_key), tf)
            q_wait = 0.0 if ch.free_plugs_for(van) else (len(ch.queue) + 1) * 15.0 / max(1, len(ch.plugs))
            is_dc = any(p.plug_type == "DC" for p in ch.plugs)
            price = price_per_kwh(sim.t + t_ch, "DC" if is_dc else "AC", sim.cfg.tariff)
            score = t_ch + q_wait + 0.5 * price
            if score < best_score:
                best_score = score
                best_ch = ch
        return best_ch

    def _assign_fleet(self, sim: Any) -> Dict[str, str]:
        """Solve fleet-wide van-to-job minimum-cost bipartite matching over current/predicted availability."""
        vans = [sim.vans[vid] for vid in sim.van_order if sim.vans[vid].state != "BROKEN"]
        if self.oracle:
            jobs = [j for j in sim.jobs.values() if j.status in ("PENDING", "FUTURE")]
        else:
            jobs = sim.pending_jobs()
        if not vans or not jobs:
            return {}

        # Sort jobs by deadline/urgency and keep top N_vans * 3 to keep assignment fast
        jobs = sorted(jobs, key=lambda j: (0 if j.priority == "urgent" else 1, j.deadline))[: max(12, len(vans) * 3)]

        big_m = 1e6
        cost = np.full((len(vans), len(jobs)), big_m, dtype=np.float64)

        for i, v in enumerate(vans):
            free_t, start_node, end_soc = sim.predict_van_availability(v)
            avail_t = max(sim.t, free_t)
            avail_e = end_soc * v.usable_capacity_kwh
            for k, j in enumerate(jobs):
                if j.weight_kg > v.payload_kg:
                    continue
                eff_start = max(avail_t, j.release_time)
                tf1 = sim.traffic.factor(eff_start, sim.geo.zone(start_node))
                d1 = sim.geo.dist(start_node, j.pickup_key)
                t1 = leg_time_min(sim.geo.time(start_node, j.pickup_key), tf1)
                e1 = leg_energy_kwh(
                    d1, v.base_kwh_per_km, 0.0, tf1, sim.cfg.energy, v.consumption_scale,
                    vehicle_physics=getattr(v, "vehicle_type_cfg", None),
                )
                tf2 = sim.traffic.factor(eff_start + t1 + sim.cfg.operating_day.pickup_load_min, sim.geo.zone(j.pickup_key))
                d2 = sim.geo.dist(j.pickup_key, j.drop_key)
                t2 = leg_time_min(sim.geo.time(j.pickup_key, j.drop_key), tf2)
                e2 = leg_energy_kwh(
                    d2, v.base_kwh_per_km, j.weight_kg, tf2, sim.cfg.energy, v.consumption_scale,
                    vehicle_physics=getattr(v, "vehicle_type_cfg", None),
                )
                e_chg = sim.min_energy_to_nearest_working_charger(j.drop_key, v)
                reserve_kwh = compute_planning_reserve_kwh(v.usable_capacity_kwh, e1 + e2, sim.cfg.fleet)
                # Penalize if van must charge first, or block if completely infeasible even after charge
                needs_charge = (avail_e - (e1 + e2 + e_chg)) < reserve_kwh - 1e-9
                if needs_charge and v.id == sim.pending_decision_van_id and not sim.is_job_feasible(v, j):
                    # Still allow estimating with a +25m charge penalty only if van isn't strictly better off letting another van take it
                    charge_pen = 35.0
                elif needs_charge:
                    charge_pen = 35.0
                else:
                    charge_pen = 0.0

                finish_t = eff_start + t1 + sim.cfg.operating_day.pickup_load_min + t2 + j.service_time + charge_pen
                lateness = max(0.0, finish_t - j.deadline)
                late_pen = 0.0 if lateness <= 1e-9 else (600.0 + 4.0 * lateness)
                urg_bonus = -20.0 if j.priority == "urgent" else 0.0
                e_cost = (e1 + e2) * price_per_kwh(eff_start, "AC", sim.cfg.tariff)
                # Encourage fast turnaround + low slack wastage + low energy cost
                wait_for_release = max(0.0, j.release_time - avail_t)
                cost[i, k] = (finish_t - sim.t) + 0.15 * max(0.0, j.deadline - finish_t) + 0.25 * e_cost + late_pen + urg_bonus + 0.5 * wait_for_release

        row_ind, col_ind = linear_sum_assignment(cost)
        assignments: Dict[str, str] = {}
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < big_m * 0.5:
                assignments[vans[r].id] = jobs[c].id
        return assignments

    def decide_sim(self, sim: Any, van: Any) -> Tuple[str, Optional[str], str]:
        assignments = self._assign_fleet(sim)
        matched_jid = assignments.get(van.id)
        if matched_jid is not None:
            job = sim.jobs[matched_jid]
            if job.status == "PENDING" and sim.is_job_feasible(van, job):
                return "job", job.id, f"{self.name}: matched {van.id} -> {job.id}"
            if job.status == "FUTURE" and self.oracle:
                # If oracle matched an upcoming job releasing soon, wait briefly
                if (job.release_time - sim.t) <= 15.0:
                    return "wait", None, f"{self.name}: waiting for upcoming {job.id}"

        # Fallback to best feasible job directly available for this van
        feasible = [j for j in sim.pending_jobs() if sim.is_job_feasible(van, j)]
        if feasible:
            feasible.sort(key=lambda j: (0 if j.priority == "urgent" else 1, sim.geo.time(van.node_key, j.pickup_key) + sim.geo.time(j.pickup_key, j.drop_key)))
            return "job", feasible[0].id, f"{self.name}: fallback feasible {feasible[0].id}"

        is_peak = 720.0 <= sim.t < 960.0
        if (van.soc < 0.55 and not is_peak) or van.soc < 0.35:
            ch = self._best_charger(sim, van)
            if ch is not None:
                return "charger", ch.id, f"{self.name}: charging at {ch.id} (SoC {van.soc*100:.0f}%)"

        return "wait", None, f"{self.name}: waiting"

    def act(self, obs: np.ndarray, mask: np.ndarray, env: Any) -> int:
        sim = env.sim
        van = sim.vans[sim.pending_decision_van_id]
        assignments = self._assign_fleet(sim)
        matched_jid = assignments.get(van.id)
        if matched_jid is not None:
            for idx, cj in enumerate(env.cand_jobs):
                if cj is not None and cj.id == matched_jid and mask[idx]:
                    return idx
            base_ctd = env.k_jobs + 2 * env.m_chargers
            for idx, cj in enumerate(env.cand_jobs):
                if cj is not None and cj.id == matched_jid and mask[base_ctd + idx]:
                    return base_ctd + idx

        # Fallback: nearest masked job, then charge_then_job, then charger, then wait
        best_idx = None
        best_t = float("inf")
        for idx, cj in enumerate(env.cand_jobs):
            if cj is not None and mask[idx]:
                t = sim.geo.time(van.node_key, cj.pickup_key) + sim.geo.time(cj.pickup_key, cj.drop_key)
                if t < best_t:
                    best_t = t
                    best_idx = idx
        if best_idx is not None:
            return best_idx

        base_ctd = env.k_jobs + 2 * env.m_chargers
        for idx, opt in enumerate(env.cand_charge_then_job):
            if opt is not None and mask[base_ctd + idx]:
                return base_ctd + idx

        ch = self._best_charger(sim, van)
        if ch is not None:
            for idx, cand_c in enumerate(env.cand_chargers):
                if cand_c is not None and cand_c.id == ch.id:
                    if mask[env.k_jobs + env.m_chargers + idx]:
                        return env.k_jobs + env.m_chargers + idx
                    if mask[env.k_jobs + idx]:
                        return env.k_jobs + idx

        if mask[env.wait_action_idx]:
            return env.wait_action_idx
        return int(np.flatnonzero(mask)[0])
