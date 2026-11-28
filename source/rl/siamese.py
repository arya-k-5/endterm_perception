"""
The deep Siamese actor-critic of Zhu et al., "Target-driven Visual Navigation in Indoor Scenes
using Deep Reinforcement Learning" (ICRA 2017, arXiv:1609.05143), Fig. 4, as one skrl model
that plays both the policy and the value role:

    observation (4 x 2048) --\
                              fc 512 + ReLU, shared weights (the Siamese layer)
    goal        (4 x 2048) --/          |  concatenate -> 1024
                               fc 512 + ReLU (fusion, "generic" layer)
                               fc 512 + ReLU (the paper's scene-specific layer; one here)
                              /                 \\
                    policy logits (4)        value (1)

The ResNet-50 that makes the 2048-D features is frozen and lives in the environment
(rl/encoder.py), as in the paper. What differs: the paper gave every training scene its own
scene-specific layer and heads; the evaluation mazes here are unseen, so there is one shared
set. The CHECKIN logit starts at `checkin_bias` (-3, about 2% of the probability) so random
early stops do not end every episode in its first few steps.
"""

from __future__ import annotations

import torch
from skrl.models.torch import CategoricalMixin, DeterministicMixin, Model
from target_env import CHECKIN, SLOTS
from torch import nn


def _layer(n_in: int, n_out: int, gain: float = 2**0.5) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class SiameseActorCritic(CategoricalMixin, DeterministicMixin, Model):
    def __init__(
        self,
        observation_space,
        action_space,
        device=None,
        *,
        feature_dim: int = 2048,
        hidden: int = 512,
        checkin_bias: float = -3.0,
    ) -> None:
        Model.__init__(
            self, observation_space=observation_space, action_space=action_space, device=device
        )
        CategoricalMixin.__init__(self, unnormalized_log_prob=True, role="policy")
        DeterministicMixin.__init__(self, role="value")
        self.feature_dim = feature_dim
        self.split = SLOTS * feature_dim
        assert observation_space.shape[0] == 2 * self.split, "observation is history + goal"
        self.siamese = nn.Sequential(_layer(self.split, hidden), nn.ReLU())
        self.fusion = nn.Sequential(_layer(2 * hidden, hidden), nn.ReLU())
        self.scene = nn.Sequential(_layer(hidden, hidden), nn.ReLU())
        self.policy_head = _layer(hidden, action_space.n, gain=0.01)
        self.value_head = _layer(hidden, 1, gain=1.0)
        with torch.no_grad():
            self.policy_head.bias[CHECKIN] = checkin_bias
        self.to(self.device)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        obs, goal = x[:, : self.split], x[:, self.split :]
        both = torch.cat([self.siamese(obs), self.siamese(goal)], dim=1)
        return self.scene(self.fusion(both))

    def act(self, inputs, *, role: str = ""):
        if role == "policy":
            return CategoricalMixin.act(self, inputs, role=role)
        return DeterministicMixin.act(self, inputs, role=role)

    def compute(self, inputs, role=""):
        h = self.trunk(inputs["observations"])
        if role == "policy":
            return self.policy_head(h), {}
        return self.value_head(h), {}

    def logits(self, observations: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self.trunk(observations))
