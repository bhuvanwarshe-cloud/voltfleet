"""Base planner interface supporting both Gym env and direct simulator execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple

import numpy as np


class BasePlanner(ABC):
    name: str = "base"

    @abstractmethod
    def act(self, obs: np.ndarray, mask: np.ndarray, env: Any) -> int:
        """Select a discrete action index given observation, action mask, and env."""

    def decide_sim(self, sim: Any, van: Any) -> Tuple[str, Optional[str], str]:
        """Direct simulator decision callback: returns (decision_type, target_id, reason)."""
        raise NotImplementedError
