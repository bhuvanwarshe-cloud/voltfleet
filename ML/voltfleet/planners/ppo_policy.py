"""MaskablePPO inference wrapper with VecNormalize observation normalization."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np

from voltfleet.planners.base import BasePlanner


class PPOPlanner(BasePlanner):
    """Loads a trained sb3-contrib MaskablePPO model and optional VecNormalize stats."""

    name = "ppo"

    def __init__(
        self,
        model_path: str | Path,
        vecnorm_path: Optional[str | Path] = None,
        deterministic: bool = True,
    ) -> None:
        from sb3_contrib import MaskablePPO

        self.model_path = Path(model_path)
        self.vecnorm_path = Path(vecnorm_path) if vecnorm_path is not None else None
        self.model = MaskablePPO.load(str(model_path), device="cpu")
        self.deterministic = deterministic
        self.obs_rms = None
        self.clip_obs = 10.0

        if self.vecnorm_path is not None and self.vecnorm_path.exists():
            with self.vecnorm_path.open("rb") as f:
                vn = pickle.load(f)
            self.obs_rms = vn.obs_rms
            self.clip_obs = float(getattr(vn, "clip_obs", 10.0))

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_rms is None:
            return obs
        norm = (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8)
        return np.clip(norm, -self.clip_obs, self.clip_obs).astype(np.float32)

    def act(self, obs: np.ndarray, mask: np.ndarray, env: Any = None) -> int:
        norm_obs = self.normalize_obs(obs)
        action, _ = self.model.predict(
            norm_obs, action_masks=mask, deterministic=self.deterministic
        )
        return int(action)
