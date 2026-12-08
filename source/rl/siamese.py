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
from target_env import CHECKIN, GOAL_VECTOR_DIM, SLOTS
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


class GuidedSiameseLSTM(CategoricalMixin, DeterministicMixin, Model):
    """The guided variant: Zhu et al.'s Siamese layer and fusion layer unchanged, then memory.

        observation (4 x 2048) --\
                                  fc 512 + ReLU, shared (Siamese)
        goal photos (4 x 2048) --/        |  concatenate -> fc 512 + ReLU (fusion)
        goal vector (6) -> fc 64 + ReLU   |
        previous action (one-hot) --------+-> LSTM 512 -> policy logits, value

    The LSTM remembers what the four-frame window forgets (where it has been, which turns led
    nowhere). Its state is cleared where the observation's episode-start flag is set, so
    training sequences that cross an episode boundary (a check-in or a time limit) do not
    leak memory between episodes. One model plays both PPO roles, as skrl's PPO_RNN allows.
    """

    def __init__(
        self,
        observation_space,
        action_space,
        device=None,
        *,
        num_envs: int = 1,
        feature_dim: int = 2048,
        hidden: int = 512,
        sequence_length: int = 32,
        checkin_bias: float = -3.0,
    ) -> None:
        Model.__init__(
            self, observation_space=observation_space, action_space=action_space, device=device
        )
        CategoricalMixin.__init__(self, unnormalized_log_prob=True, role="policy")
        DeterministicMixin.__init__(self, role="value")
        self.feature_dim = feature_dim
        self.split = SLOTS * feature_dim
        self.n_actions = int(action_space.n)
        extra = observation_space.shape[0] - 2 * self.split
        assert extra == GOAL_VECTOR_DIM + self.n_actions + 1, "goal vector, action, start flag"
        self.num_envs = num_envs
        self.hidden = hidden
        self.sequence_length = sequence_length
        self.siamese = nn.Sequential(_layer(self.split, hidden), nn.ReLU())
        self.fusion = nn.Sequential(_layer(2 * hidden, hidden), nn.ReLU())
        self.goal_embed = nn.Sequential(_layer(GOAL_VECTOR_DIM, 64), nn.ReLU())
        self.lstm = nn.LSTM(hidden + 64 + self.n_actions, hidden, batch_first=True)
        self.policy_head = _layer(hidden, self.n_actions, gain=0.01)
        self.value_head = _layer(hidden, 1, gain=1.0)
        with torch.no_grad():
            self.policy_head.bias[CHECKIN] = checkin_bias
        self.to(self.device)

    def get_specification(self):
        size = (1, self.num_envs, self.hidden)
        return {"rnn": {"sequence_length": self.sequence_length, "sizes": [size, size]}}

    def features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(LSTM input, episode-start flag) per row."""
        obs, goal = x[:, : self.split], x[:, self.split : 2 * self.split]
        extra = x[:, 2 * self.split :]
        gvec = extra[:, :GOAL_VECTOR_DIM]
        action = extra[:, GOAL_VECTOR_DIM : GOAL_VECTOR_DIM + self.n_actions]
        start = extra[:, -1]
        fused = self.fusion(torch.cat([self.siamese(obs), self.siamese(goal)], dim=1))
        return torch.cat([fused, self.goal_embed(gvec), action], dim=1), start

    def recur(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor], length: int):
        """Rows of `x` as sequences of `length` steps (one step when length is 1); `state` is
        the (1, rows, H) state at every row, of which each sequence's first is used."""
        inp, start = self.features(x)
        h, c = state
        if length > 1:
            inp = inp.view(-1, length, inp.shape[-1])
            start = start.view(-1, length)
            h = h.view(1, -1, length, self.hidden)[:, :, 0].contiguous()
            c = c.view(1, -1, length, self.hidden)[:, :, 0].contiguous()
        else:
            inp, start = inp.unsqueeze(1), start.unsqueeze(1)
        outputs = []
        for t in range(inp.shape[1]):
            keep = (1.0 - start[:, t]).view(1, -1, 1)
            h, c = h * keep, c * keep
            out, (h, c) = self.lstm(inp[:, t : t + 1], (h, c))
            outputs.append(out)
        return torch.cat(outputs, dim=1).reshape(-1, self.hidden), (h, c)

    def act(self, inputs, *, role: str = ""):
        if role == "policy":
            return CategoricalMixin.act(self, inputs, role=role)
        return DeterministicMixin.act(self, inputs, role=role)

    def compute(self, inputs, role=""):
        # skrl passes "terminated" only when it trains on stored sequences
        length = self.sequence_length if "terminated" in inputs else 1
        h, c = inputs["rnn"]
        out, (h, c) = self.recur(inputs["observations"], (h, c), length)
        head = self.policy_head if role == "policy" else self.value_head
        return head(out), {"rnn": [h, c]}

    def initial_state(self, rows: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(1, rows, self.hidden, device=self.device)
        return z, z.clone()

    def step(self, observations: torch.Tensor, state):
        """One decision for each row (the agent's use): (logits, new state)."""
        out, state = self.recur(observations, state, 1)
        return self.policy_head(out), state
