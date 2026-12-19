"""Permutation-invariant DeepSets feature extractor for variable-size fleets in VoltFleet RL."""

from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class DeepSetsFleetExtractor(BaseFeaturesExtractor):
    """Permutation-invariant encoder for the 15x16 fleet vehicle slots + standard MLP for remaining features.

    Observation layout of FleetEnv (v1_409 or v2_extended):
      [0:10]      -> active van block (10 floats)
      [10:250]    -> MAX_FLEET_SLOTS (15) * 16 van slots; slot[..., 0] is active mask bit
      [250:]      -> time/traffic (11) + jobs (13*K) + chargers (9*M) + global (8) [+ optional v2_extended]
    """

    MAX_FLEET_SLOTS = 15
    VAN_SLOT_DIM = 16
    FLEET_OFFSET = 10
    FLEET_BLOCK_LEN = MAX_FLEET_SLOTS * VAN_SLOT_DIM

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        fleet_embed_dim: int = 64,
        context_embed_dim: int = 128,
    ) -> None:
        features_dim = fleet_embed_dim + context_embed_dim
        super().__init__(observation_space, features_dim=features_dim)
        total_dim = int(observation_space.shape[0])
        ctx_dim = total_dim - self.FLEET_BLOCK_LEN

        self.van_encoder = nn.Sequential(
            nn.Linear(self.VAN_SLOT_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, fleet_embed_dim),
            nn.ReLU(),
        )
        self.fleet_post = nn.Sequential(
            nn.Linear(fleet_embed_dim * 2, fleet_embed_dim),
            nn.ReLU(),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(ctx_dim, 192),
            nn.ReLU(),
            nn.Linear(192, context_embed_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        pre = observations[:, : self.FLEET_OFFSET]
        fleet_flat = observations[:, self.FLEET_OFFSET : self.FLEET_OFFSET + self.FLEET_BLOCK_LEN]
        post = observations[:, self.FLEET_OFFSET + self.FLEET_BLOCK_LEN :]

        fleet = fleet_flat.view(-1, self.MAX_FLEET_SLOTS, self.VAN_SLOT_DIM)
        mask = fleet[:, :, :1].clamp(0.0, 1.0)
        encoded = self.van_encoder(fleet) * mask
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = encoded.sum(dim=1) / denom
        max_pool = (encoded - (1.0 - mask) * 1e6).max(dim=1).values
        fleet_repr = self.fleet_post(torch.cat([mean_pool, max_pool], dim=-1))

        ctx = torch.cat([pre, post], dim=-1)
        ctx_repr = self.context_encoder(ctx)
        return torch.cat([ctx_repr, fleet_repr], dim=-1)
