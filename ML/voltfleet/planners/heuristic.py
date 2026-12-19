"""Earliest-deadline + travel-time + off-peak queue-aware heuristic planner."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from voltfleet.planners.base import BasePlanner
from voltfleet.sim.charging import price_per_kwh
from voltfleet.sim.energy import leg_energy_kwh, leg_time_min


class HeuristicPlanner(BasePlanner):
    """On-time-first EDF + travel-time + tariff/queue-aware heuristic using unified feasibility."""

    name = "heuristic"

    @staticmethod
    def _estimate_charger_wait(ch: Any) -> float:
        n_plugs = max(1, len(ch.plugs))
        free_count = sum(1 for p in ch.plugs if p.occupied_by is None)
        if free_count > 0:
            return 0.0
        return (len(ch.queue) + 1) * 15.0 / n_plugs

    def _best_charger(
        self, sim: Any, van: Any, candidates: Optional[list] = None
    ) -> Optional[Tuple[int, Any, float]]:
        pool = candidates if candidates is not None else [sim.chargers[cid] for cid in sim.charger_order]
        best = None
        best_score = float("inf")
        for idx, ch in enumerate(pool):
            if ch is None or not sim.is_charger_feasible(van, ch):
                continue
            tf = sim.traffic.factor(sim.t, sim.geo.zone(van.node_key))
            travel_t = leg_time_min(sim.geo.time(van.node_key, ch.node_key), tf)
            q_wait = self._estimate_charger_wait(ch)
            is_dc = any(p.plug_type == "DC" for p in ch.plugs)
            price = price_per_kwh(sim.t + travel_t, "DC" if is_dc else "AC", sim.cfg.tariff)
            score = travel_t + q_wait + 0.5 * price
            if score < best_score:
                best_score = score
                best = (idx, ch, score)
        return best

    def _score_job(self, sim: Any, van: Any, job: Any) -> Tuple[float, float, bool]:
        tf = sim.traffic.factor(sim.t, sim.geo.zone(van.node_key))
        d1 = sim.geo.dist(van.node_key, job.pickup_key)
        t1 = leg_time_min(sim.geo.time(van.node_key, job.pickup_key), tf)
        e1 = leg_energy_kwh(
            d1, van.base_kwh_per_km, 0.0, tf, sim.cfg.energy, van.consumption_scale,
            vehicle_physics=getattr(van, "vehicle_type_cfg", None),
        )

        t_drop_start = sim.t + t1 + sim.cfg.operating_day.pickup_load_min
        tf2 = sim.traffic.factor(t_drop_start, sim.geo.zone(job.pickup_key))
        d2 = sim.geo.dist(job.pickup_key, job.drop_key)
        t2 = leg_time_min(sim.geo.time(job.pickup_key, job.drop_key), tf2)
        e2 = leg_energy_kwh(
            d2, van.base_kwh_per_km, job.weight_kg, tf2, sim.cfg.energy, van.consumption_scale,
            vehicle_physics=getattr(van, "vehicle_type_cfg", None),
        )

        finish_t = t_drop_start + t2 + job.service_time
        slack = job.deadline - finish_t
        on_time = finish_t <= job.deadline + 1e-9
        soc_after = (van.energy_kwh - (e1 + e2)) / max(van.usable_capacity_kwh, 1e-9)
        trip_t = t1 + t2
        est_cost = (e1 + e2) * price_per_kwh(sim.t, "AC", sim.cfg.tariff)
        urgent_bonus = -12.0 if job.priority == "urgent" else 0.0

        # Prioritize on-time saveable jobs with short trip time and tight slack, keeping energy cost tie-break
        miss_pen = 0.0 if on_time else 500.0 + abs(slack)
        score = miss_pen + trip_t + 0.25 * max(0.0, slack) + 0.20 * est_cost + urgent_bonus
        return score, soc_after, on_time

    def decide_sim(self, sim: Any, van: Any) -> Tuple[str, Optional[str], str]:
        is_peak = 720.0 <= sim.t < 960.0
        feasible_jobs = [j for j in sim.pending_jobs() if sim.is_job_feasible(van, j)]

        if feasible_jobs:
            scored = [(self._score_job(sim, van, j), j) for j in feasible_jobs]
            scored.sort(key=lambda x: x[0][0])
            (best_score, _, on_time), best_job = scored[0]
            # Only pre-charge instead of delivering if van is very low (<25%), off-peak, and job isn't urgent
            if van.soc < 0.25 and not is_peak and best_job.priority != "urgent" and not on_time:
                chg = self._best_charger(sim, van)
                if chg is not None:
                    _, ch, _ = chg
                    return "charger", ch.id, f"Heuristic: low SoC {van.soc*100:.0f}% off-peak charge at {ch.id}"
            return "job", best_job.id, f"Heuristic: job {best_job.id} (score {best_score:.1f})"

        if (van.soc < 0.50 and not is_peak) or van.soc < 0.30:
            chg = self._best_charger(sim, van)
            if chg is not None:
                _, ch, _ = chg
                return "charger", ch.id, f"Heuristic: idle charge at {ch.id} (SoC {van.soc*100:.0f}%)"

        return "wait", None, "Heuristic: waiting for jobs / off-peak"

    def act(self, obs: np.ndarray, mask: np.ndarray, env: Any) -> int:
        sim = env.sim
        van = sim.vans[sim.pending_decision_van_id]
        k = env.k_jobs
        is_peak = 720.0 <= sim.t < 960.0

        valid_jobs = [(idx, job) for idx, job in enumerate(env.cand_jobs) if job is not None and mask[idx]]
        if valid_jobs:
            scored = [(self._score_job(sim, van, j), idx, j) for idx, j in valid_jobs]
            scored.sort(key=lambda x: x[0][0])
            (_, _, on_time), best_idx, best_job = scored[0]
            if van.soc < 0.25 and not is_peak and best_job.priority != "urgent" and not on_time:
                chg = self._best_charger(sim, van, candidates=env.cand_chargers)
                if chg is not None and mask[k + chg[0]]:
                    return k + chg[0]
            return best_idx

        base_ctd = env.k_jobs + 2 * env.m_chargers
        for idx, opt in enumerate(env.cand_charge_then_job):
            if opt is not None and mask[base_ctd + idx]:
                return base_ctd + idx

        if (van.soc < 0.50 and not is_peak) or van.soc < 0.35:
            chg = self._best_charger(sim, van, candidates=env.cand_chargers)
            if chg is not None:
                if mask[k + env.m_chargers + chg[0]]:
                    return k + env.m_chargers + chg[0]
                if mask[k + chg[0]]:
                    return k + chg[0]

        if mask[env.wait_action_idx]:
            return env.wait_action_idx
        valid = np.flatnonzero(mask)
        return int(valid[0])
