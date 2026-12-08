"""
The trained target-driven policies as ordinary SDK agents: frames in, movements out, a CHECKIN
when the policy chooses to stop.

    uv run --group rl source/rl/target_agent.py --local 11                  # either policy
    uv run --group rl source/rl/target_agent.py --policy models/guided_policy.pt --local 11

TargetDrivenAgent   Zhu et al. (ICRA 2017) as published: the last four frames and the four goal
                    photos, nothing else. It never sees a pose or a map. (models/target_policy.pt)
GuidedTargetAgent   the same Siamese network with an LSTM, fine moves, and the goal vector: where
                    the goal is relative to the robot. That comes from a tracker:
                      NavTracker    the classical agent (source/nav) -- the map built from the
                                    exploration data, the goal located from its photos, the
                                    robot tracked frame by frame. What a real run uses.
                      TruthTracker  the simulator's true poses: an upper bound, local only.
                    (models/guided_policy.pt)

`start(targets)` and `decide(frame)` are the agents without the SDK, which is how
rl/evaluate_rl.py drives them on the simulator.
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
from siamese import GuidedSiameseLSTM, SiameseActorCritic
from target_env import (
    ACTION_NAMES,
    CHECKIN,
    LEFT,
    LEFT_FINE,
    RIGHT,
    RIGHT_FINE,
    History,
    TaskConfig,
    goal_input,
    goal_vector,
    guided_extras,
    observation_space,
)
from vis_nav_sdk import Action, Agent, Observation, SessionInfo

ROOT = Path(__file__).resolve().parents[2]
POLICY = Path("models") / "target_policy.pt"
GUIDED_POLICY = Path("models") / "guided_policy.pt"
ARCH = "zhu2017-siamese"
GUIDED_ARCH = "zhu2017-siamese-lstm-guided"


def save_policy(path: Path, model, cfg: TaskConfig, encoder_name: str,
                extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    guided = isinstance(model, GuidedSiameseLSTM)
    torch.save(
        {
            "arch": GUIDED_ARCH if guided else ARCH,
            "encoder": encoder_name,
            "feature_dim": model.feature_dim,
            "task": cfg.__dict__.copy(),
            "model": model.state_dict(),
            **(extra or {}),
        },
        path,
    )


def policy_arch(path: Path) -> str | None:
    """ARCH, GUIDED_ARCH, or None for anything else (e.g. rl/train.py's policies)."""
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return None
    arch = blob.get("arch") if isinstance(blob, dict) else None
    return arch if arch in (ARCH, GUIDED_ARCH) else None


def is_target_policy(path: Path) -> bool:
    return policy_arch(path) is not None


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
            spaces.Discrete(self.cfg.num_actions),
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


# -- the guided variant


class TruthTracker:
    """The simulator's true poses (local runs only): the goal vector without localization
    error, an upper bound for the guided policy."""

    def __init__(self, world) -> None:
        self.world = world

    def start(self, targets) -> None:
        pass

    def sent(self, action: int, ticks: int) -> None:
        pass

    def observe(self, frame: np.ndarray) -> None:
        pass

    def poses(self):
        return self.world.pose(), self.world.target


class NavTracker:
    """The classical agent's localization (source/nav, unchanged) as the guided policy's
    goal vector: the goal pose located from its photos on the exploration map, and the robot
    tracked from each frame and the command sent before it."""

    def __init__(self, emap) -> None:
        from nav.navigator import Navigator

        self.nav = Navigator(emap)

    @classmethod
    def from_data(cls, data_dir: Path, cache_dir: Path | None = None) -> NavTracker:
        """Build (or load the cached) map, as source/my_agent.py does."""
        from nav import sfm

        data_dir = Path(data_dir)
        return cls(sfm.build(data_dir, cache_dir or ROOT / "cache" / f"map-{data_dir.name}"))

    def start(self, targets) -> None:
        self.nav.start(list(targets))

    def sent(self, action: int, ticks: int) -> None:
        if action in (LEFT, LEFT_FINE):
            self.nav.pending = (0.0, float(ticks))
        elif action in (RIGHT, RIGHT_FINE):
            self.nav.pending = (0.0, -float(ticks))
        else:
            self.nav.pending = (float(ticks), 0.0)

    def observe(self, frame: np.ndarray) -> None:
        self.nav._track(frame)  # noqa: SLF001 -- the navigator's tracker without its control

    def poses(self):
        if self.nav.goal is None:
            return None
        p = self.nav.pose
        return (p.x, p.y, p.th), self.nav.goal.pose


class GuidedTargetAgent(Agent):
    def __init__(
        self,
        policy_path: Path = GUIDED_POLICY,
        tracker=None,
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
        assert blob.get("arch") == GUIDED_ARCH, f"{policy_path} is not a guided policy"
        self.cfg = TaskConfig(**blob["task"])
        self.encoder = encoder or make_encoder(blob["encoder"], device)
        self.device = self.encoder.device
        self.model = GuidedSiameseLSTM(
            observation_space(blob["feature_dim"], self.cfg.extra_dim),
            spaces.Discrete(self.cfg.num_actions),
            self.device,
            feature_dim=blob["feature_dim"],
            hidden=blob.get("hidden", 512),
        )
        self.model.load_state_dict(blob["model"])
        self.model.eval()
        self.tracker = tracker
        self.sample = sample
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.max_ticks = max_ticks
        self.history = History()
        self.goal: torch.Tensor | None = None
        self.state = self.model.initial_state()
        self.prev_action: int | None = None
        self.ticks = 0
        self.decisions = 0
        self.last = "-"
        self.gvec = np.zeros(6, dtype=np.float32)

    def start(self, targets: list[np.ndarray]) -> None:
        assert self.tracker is not None, "a GuidedTargetAgent needs a tracker"
        feats = self.encoder.encode(np.stack(targets))
        self.goal = goal_input(feats, self.cfg.goal_views)
        self.history = History()
        self.state = self.model.initial_state()
        self.prev_action = None
        self.ticks = 0
        self.decisions = 0
        self.tracker.start(targets)

    @torch.no_grad()
    def decide(self, frame: np.ndarray) -> tuple[int, int] | None:
        """The movement and its ticks for this frame, or None to check in."""
        assert self.goal is not None, "start() first"
        self.tracker.observe(frame)
        poses = self.tracker.poses()
        # no goal estimate: a zero vector (training never shows one, so expect little)
        self.gvec = goal_vector(*poses) if poses is not None else np.zeros(6, np.float32)
        feature = self.encoder.encode(frame)[0]
        if not self.history.frames:
            self.history.reset(feature)
        else:
            self.history.push(feature)
        extras = torch.as_tensor(
            guided_extras(self.gvec, self.prev_action, self.cfg.num_actions), device=self.device
        )
        obs = torch.cat([self.history.vector(), self.goal, extras]).unsqueeze(0)
        logits, self.state = self.model.step(obs, self.state)
        logits = logits[0].float().cpu()
        if self.sample:
            choice = int(torch.multinomial(logits.softmax(0), 1, generator=self.generator))
        else:
            choice = int(logits.argmax())
        self.last = ACTION_NAMES[choice]
        self.decisions += 1
        self.prev_action = choice
        move = self.cfg.command(choice)
        if choice == CHECKIN or move is None:
            return None
        if self.max_ticks is not None and self.ticks + move[1] > self.max_ticks:
            self.last = "CHECKIN (budget)"
            return None
        self.ticks += move[1]
        self.tracker.sent(choice, move[1])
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
        d = float(self.gvec[0]) * 6.0
        bearing = float(np.degrees(np.arctan2(self.gvec[2], self.gvec[1])))
        return [f"guided: {self.last}   decision {self.decisions}, {self.ticks} ticks",
                f"goal {d:.2f} m at {bearing:+.0f} deg (from the classical tracker)"]


def main() -> None:
    import cli
    from vis_nav_sdk import run

    parser = cli.parser(__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    parser.add_argument("--data", default=None, help="exploration data (guided policy)")
    args = parser.parse_args()
    if policy_arch(args.policy) == GUIDED_ARCH:
        tracker = NavTracker.from_data(cli.exploration_data(args, args.data))
        agent = GuidedTargetAgent(args.policy, tracker, sample=not args.greedy)
    else:
        agent = TargetDrivenAgent(args.policy, sample=not args.greedy)
    run(agent, cli.challenge(args), **cli.run_options(args))


if __name__ == "__main__":
    main()
