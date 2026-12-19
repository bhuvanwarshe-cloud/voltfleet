"""Earliest-deadline-first + off-peak queue-aware heuristic planner."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from voltfleet.planners.base import BasePlanner
from voltfleet.sim.charging import price_per_kwh
from voltfleet.sim.energy import leg_energy_kwh, leg_time_min


class HeuristicPlanner(BasePlanner):
    """EDF weighted by energy, with queue-aware and off-peak charging."""

    name = "heuristic"

    @staticmethod
    def _estimate_charger_wait(sim: Any, ch: Any) -> float:
        # Rough queue wait: 15 min per queued van divided by plug count
        n_plugs = max(1, len(ch.plugs))
        free_count = sum(1 for p in ch.plugs if p.occupied_by is None)
        if free_count > 0:
            return 0.0
        return (len(ch.queue) + 1) * 15.0 / n_plugs

    def _best_charger(self, sim: Any, van: Any, candidates: Optional[list] = None) -> Optional[Tuple[int, Any, float]]:
        pool = candidates if candidates is not None else [sim.chargers[cid] for cid in sim.charger_order]
        best = None
        best_score = float("inf")
        for idx, ch in enumerate(pool):
            if ch is None or not sim.is_charger_feasible(van, ch):
                continue
            tf = sim.traffic.factor(sim.t, sim.geo.zone(van.node_key))
            travel_t = leg_time_min(sim.geo.time(van.node_key, ch.node_key), tf)
            q_wait = self._estimate_charger_wait(sim, ch)
            # Prefer DC if low SoC, otherwise penalize peak DC price slightly
            is_dc = any(p.plug_type == "DC" for p in ch.plugs)
            price = price_per_kwh(sim.t + travel_t, "DC" if is_dc else "AC", sim.cfg.tariff)
            score = travel_t + q_wait + 0.5 * price
            if score < best_score:
                best_score = score
                best = (idx, ch, score)
        return best

    def _score_job(self, sim: Any, van: Any, job: Any) -> Tuple[float, float]:
        tf = sim.traffic.factor(sim.t, sim.geo.zone(van.node_key))
        d1 = sim.geo.dist(van.node_key, job.pickup_key)
        t1 = leg_time_min(sim.geo.time(van.node_key, job.pickup_key), tf)
        e1 = leg_energy_kwh(d1, van.base_kwh_per_km, 0.0, tf, sim.cfg.energy, van.consumption_scale)

        d2 = sim.geo.dist(job.pickup_key, job.drop_key)
        t2 = leg_time_min(sim.geo.time(job.pickup_key, job.drop_key), tf)
        e2 = leg_energy_kwh(d2, van.base_kwh_per_km, job.weight_kg, tf, sim.cfg.energy, van.consumption_scale)

        finish_t = sim.t + t1 + sim.cfg.operating_day.pickup_load_min + t2 + job.service_time
        slack = job.deadline - finish_t
        soc_after = (van.energy_kwh - (e1 + e2)) / max(van.usable_capacity_kwh, 1e-9)
        urgent_bonus = -30.0 if job.priority == "urgent" else 0.0
        # Lower score is better: prioritize tight slack + low energy
        score = slack + 10.0 * (e1 + e2) + urgent_bonus
        return score, soc_after

    def decide_sim(self, sim: Any, van: Any) -> Tuple[str, Optional[str], str]:
        is_peak = 720.0 <= sim.t < 960.0
        feasible_jobs = [j for j in sim.pending_jobs() if sim.is_job_feasible(van, j)]

        if feasible_jobs:
            scored = [(self._score_job(sim, van, j), j) for j in feasible_jobs]
            scored.sort(key=lambda x: x[0][0])
            (best_score, soc_after), best_job = scored[0]

            # If SoC after best job drops below 30% and we have a charger, charge first unless urgent & off-peak
            if soc_after < 0.30 and van.soc < 0.45:
                chg = self._best_charger(sim, van)
                if chg is not None:
                    _, ch, _ = chg
                    return "charger", ch.id, f"Heuristic: post-job SoC {soc_after*100:.0f}% < 30%, charging at {ch.id}"
            return "job", best_job.id, f"Heuristic: EDF+energy job {best_job.id} (score {best_score:.1f})"

        # No feasible jobs: charge if SoC < 50% and off-peak, or SoC < 30% anytime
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
        m = env.m_chargers
        is_peak = 720.0 <= sim.t < 960.0

        valid_jobs = [(idx, job) for idx, job in enumerate(env.cand_jobs) if job is not None and mask[idx]]
        if valid_jobs:
            scored = [(self._score_job(sim, van, j), idx, j) for idx, j in valid_jobs]
            scored.sort(key=lambda x: x[0][0])
            (_, soc_after), best_idx, _ = scored[0]
            if soc_after < 0.30 and van.soc < 0.45:
                chg = self._best_charger(sim, van, candidates=env.cand_chargers)
                if chg is not None and mask[k + chg[0]]:
                    return k + chg[0]
            return best_idx

        if (van.soc < 0.50 and not is_peak) or van.soc < 0.30:
            chg = self._best_charger(sim, van, candidates=env.cand_chargers)
            if chg is not None and mask[k + chg[0]]:
                return k + chg[0]

        if mask[env.wait_action_idx]:
            return env.wait_action_idx
        valid = np.flatnonzero(mask)
        return int(valid[0])
