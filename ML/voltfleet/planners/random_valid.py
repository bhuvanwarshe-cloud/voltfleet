"""Uniformly random valid action baseline planner."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from voltfleet.planners.base import BasePlanner


class RandomValidPlanner(BasePlanner):
    name = "random_valid"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def decide_sim(self, sim: Any, van: Any) -> Tuple[str, Optional[str], str]:
        options: list[Tuple[str, Optional[str]]] = [("wait", None)]
        for j in sim.pending_jobs():
            if sim.is_job_feasible(van, j):
                options.append(("job", j.id))
        for cid in sim.charger_order:
            ch = sim.chargers[cid]
            if sim.is_charger_feasible(van, ch):
                options.append(("charger", ch.id))
        choice = options[int(self.rng.integers(0, len(options)))]
        return choice[0], choice[1], f"RandomValid: {choice[0]} {choice[1] or ''}".strip()

    def act(self, obs: np.ndarray, mask: np.ndarray, env: Any) -> int:
        valid = np.flatnonzero(mask)
        return int(self.rng.choice(valid))
