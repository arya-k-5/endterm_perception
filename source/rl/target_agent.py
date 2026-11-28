"""
The trained target-driven policy (Zhu et al., ICRA 2017) as an ordinary SDK agent: frames in,
movements out, a CHECKIN when the policy chooses to stop. It never sees a pose or a map.

    uv run --group rl source/rl/target_agent.py --local 11
    uv run --group rl source/rl/play.py --policy models/target_policy.pt --local 11   # same

`TargetDrivenAgent.start(targets)` and `.decide(frame)` are the same agent without the SDK,
which is how rl/evaluate_rl.py drives it on the simulator.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # source/, for cli

import numpy as np
import torch
from encoder import make_encoder
from gymnasium import spaces
from siamese import SiameseActorCritic
from target_env import (
    ACTION_NAMES,
    CHECKIN,
    History,
    TaskConfig,
    goal_input,
    observation_space,
)
from vis_nav_sdk import Action, Agent, Observation, SessionInfo

POLICY = Path("models") / "target_policy.pt"
ARCH = "zhu2017-siamese"


def save_policy(path: Path, model: SiameseActorCritic, cfg: TaskConfig, encoder_name: str,
                extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": ARCH,
            "encoder": encoder_name,
            "feature_dim": model.feature_dim,
            "task": cfg.__dict__.copy(),
            "model": model.state_dict(),
            **(extra or {}),
        },
        path,
    )


def is_target_policy(path: Path) -> bool:
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(blob, dict) and blob.get("arch") == ARCH


class TargetDrivenAgent(Agent):
    def __init__(
        self,
        policy_path: Path = POLICY,
        *,
        device: str = "auto",
        sample: bool = True,
        seed: int = 0,
        max_ticks: int | None = None,
        encoder=None,
    ) -> None:
        if not policy_path.exists():
            raise SystemExit(f"no policy at {policy_path}; train one with rl/train_target.py")
        blob = torch.load(policy_path, map_location="cpu", weights_only=False)
        assert blob.get("arch") == ARCH, f"{policy_path} is not a target-driven policy"
        self.cfg = TaskConfig(**blob["task"])
        self.encoder = encoder or make_encoder(blob["encoder"], device)
        self.device = self.encoder.device
        self.model = SiameseActorCritic(
            observation_space(blob["feature_dim"]),
            spaces.Discrete(len(ACTION_NAMES)),
            self.device,
            feature_dim=blob["feature_dim"],
        )
        self.model.load_state_dict(blob["model"])
        self.model.eval()
        self.sample = sample
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.max_ticks = max_ticks
        self.history = History()
        self.goal: torch.Tensor | None = None
        self.ticks = 0
        self.decisions = 0
        self.last = "-"
        self._first: np.ndarray | None = None

    # -- the agent without the SDK

    def start(self, targets: list[np.ndarray]) -> None:
        feats = self.encoder.encode(np.stack(targets))
        self.goal = goal_input(feats, self.cfg.goal_views)
        self.history = History()
        self.ticks = 0
        self.decisions = 0

    @torch.no_grad()
    def decide(self, frame: np.ndarray) -> tuple[int, int] | None:
        """The movement and its ticks for this frame, or None to check in."""
        assert self.goal is not None, "start() first"
        feature = self.encoder.encode(frame)[0]
        if not self.history.frames:
            self.history.reset(feature)
        else:
            self.history.push(feature)
        obs = torch.cat([self.history.vector(), self.goal]).unsqueeze(0)
        logits = self.model.logits(obs)[0].float().cpu()
        if self.sample:
            choice = int(torch.multinomial(logits.softmax(0), 1, generator=self.generator))
        else:
            choice = int(logits.argmax())
        self.last = ACTION_NAMES[choice]
        self.decisions += 1
        move = self.cfg.command(choice)
        if choice == CHECKIN or move is None:
            return None
        if self.max_ticks is not None and self.ticks + move[1] > self.max_ticks:
            self.last = "CHECKIN (budget)"
            return None
        self.ticks += move[1]
        return move

    # -- vis_nav_sdk.Agent

    def setup(self, info: SessionInfo) -> None:
        self.max_ticks = self.max_ticks or info.limits.max_steps
        self.start(list(info.targets))

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        move = self.decide(obs.image)
        if move is None:
            return Action.CHECKIN
        return Action(move[0]), move[1]

    def hud(self) -> list[str]:
        return [f"target-driven: {self.last}   decision {self.decisions}, {self.ticks} ticks"]


def main() -> None:
    import cli
    from vis_nav_sdk import run

    parser = cli.parser(__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    args = parser.parse_args()
    agent = TargetDrivenAgent(args.policy, sample=not args.greedy)
    run(agent, cli.challenge(args), **cli.run_options(args))


if __name__ == "__main__":
    main()
