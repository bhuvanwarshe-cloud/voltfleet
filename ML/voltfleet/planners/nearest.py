"""Nearest-job + charge-when-low baseline planner."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from voltfleet.planners.base import BasePlanner


class NearestPlanner(BasePlanner):
    """Chooses the nearest feasible job; charges at nearest charger when SoC < 20%."""

    name = "nearest"

    def decide_sim(self, sim: Any, van: Any) -> Tuple[str, Optional[str], str]:
        feasible_chargers = [
            sim.chargers[cid]
            for cid in sim.charger_order
            if sim.is_charger_feasible(van, sim.chargers[cid])
        ]
        if van.soc < 0.20 and feasible_chargers:
            best_ch = min(feasible_chargers, key=lambda c: sim.geo.time(van.node_key, c.node_key))
            return "charger", best_ch.id, f"Nearest: SoC {van.soc*100:.0f}% < 20%, charging at {best_ch.id}"

        feasible_jobs = [j for j in sim.pending_jobs() if sim.is_job_feasible(van, j)]
        if feasible_jobs:
            best_job = min(
                feasible_jobs,
                key=lambda j: sim.geo.time(van.node_key, j.pickup_key)
                + sim.geo.time(j.pickup_key, j.drop_key),
            )
            return "job", best_job.id, f"Nearest: picked closest job {best_job.id}"

        if van.soc < 0.50 and feasible_chargers:
            best_ch = min(feasible_chargers, key=lambda c: sim.geo.time(van.node_key, c.node_key))
            return "charger", best_ch.id, f"Nearest: no jobs, top-up at {best_ch.id}"

        return "wait", None, "Nearest: waiting for jobs"

    def act(self, obs: np.ndarray, mask: np.ndarray, env: Any) -> int:
        sim = env.sim
        van = sim.vans[sim.pending_decision_van_id]
        k = env.k_jobs
        m = env.m_chargers

        # Check low SoC charge
        if van.soc < 0.20:
            best_idx = None
            best_t = float("inf")
            for idx, ch in enumerate(env.cand_chargers):
                act_idx = k + idx
                if ch is not None and mask[act_idx]:
                    t = sim.geo.time(van.node_key, ch.node_key)
                    if t < best_t:
                        best_t = t
                        best_idx = act_idx
            if best_idx is not None:
                return best_idx

        # Nearest valid job among candidates
        best_job_idx = None
        best_job_t = float("inf")
        for idx, job in enumerate(env.cand_jobs):
            if job is not None and mask[idx]:
                t = sim.geo.time(van.node_key, job.pickup_key) + sim.geo.time(job.pickup_key, job.drop_key)
                if t < best_job_t:
                    best_job_t = t
                    best_job_idx = idx
        if best_job_idx is not None:
            return best_job_idx

        # Fallback charge if below 50%
        if van.soc < 0.50:
            for idx, ch in enumerate(env.cand_chargers):
                act_idx = k + idx
                if ch is not None and mask[act_idx]:
                    return act_idx

        if mask[env.wait_action_idx]:
            return env.wait_action_idx
        valid = np.flatnonzero(mask)
        return int(valid[0])
