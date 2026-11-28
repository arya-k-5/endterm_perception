"""
The task of the target-driven policy (Zhu et al., ICRA 2017) on the local simulator: N mazes
stepped together, every frame through one frozen encoder, so a step is one batched forward pass.

    Zhu, Mottaghi, Kolve, Lim, Gupta, Fei-Fei, Farhadi. "Target-driven Visual Navigation in
    Indoor Scenes using Deep Reinforcement Learning." ICRA 2017. arXiv:1609.05143.

observation   float32 (8 * D,): the encoder features of the last four frames (oldest first),
              then of the four goal photos (views 0, 90, 180, 270 degrees; or view 0 four
              times with goal_views=1). D = 2048 for ResNet-50. Both halves are the 4 x D input
              the paper's Siamese layer takes.
action        Discrete(4): FORWARD (forward_ticks, 7 = 0.21 m, one cell), LEFT and RIGHT
              (turn_ticks, 8 = 27.5 degrees), CHECKIN (ends the episode: the learned stop).
reward        "geodesic" (default): the decrease of a potential, the geodesic distance to the
              goal in metres plus, within heading_radius of it, the heading error in radians
              times heading_weight; -0.01 per step; +10 on a successful CHECKIN (within 0.2 m
              and 20 degrees, the evaluation's success). "sparse": the paper's reward, -0.01
              per step and +10 on success, nothing else.
episode       ends on CHECKIN or after max_decisions. Reset draws a maze from the training seeds
              and a fresh motion-noise seed; easy_fraction of the environments use a nearer
              target (easy_range metres from the spawn), a curriculum the paper did not need.

The true pose is read only for the reward and the statistics; the policy sees features.
"""

from __future__ import annotations

import contextlib
import dataclasses
import multiprocessing as mp
from collections import deque
from collections.abc import Sequence

import numpy as np
import torch

try:
    import gymnasium as gym
    from gymnasium import spaces
    from gymnasium.vector import AutoresetMode
except ImportError:  # pragma: no cover
    raise SystemExit("rl/target_env.py needs gymnasium: run `uv sync --group rl`") from None

import vis_nav_sim as sim

FORWARD, LEFT, RIGHT, CHECKIN = range(4)
ACTION_NAMES = ("FORWARD", "LEFT", "RIGHT", "CHECKIN")
SLOTS = 4
"""Frames in the history and goal photos per input: the paper's four."""

SUCCESS_DISTANCE_M = 0.2
SUCCESS_HEADING_DEG = 20.0
"""The evaluation's success (source/evaluate.py), stricter than the rubric's 30 degrees."""

EVAL_SEEDS = range(7, 31)
"""Never trained on: the evaluation mazes."""


def seeds_arg(text: str) -> list[int]:
    """'100-299' or '7,8,11' or '20-30,7' -> a list of seeds."""
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


@dataclasses.dataclass
class TaskConfig:
    forward_ticks: int = 7
    turn_ticks: int = 8
    goal_views: int = 4
    max_decisions: int = 400
    reward: str = "geodesic"
    success_bonus: float = 10.0
    step_penalty: float = 0.01
    heading_weight: float = 0.2
    heading_radius: float = 0.3

    def command(self, action: int) -> tuple[int, int] | None:
        """The simulator movement and its ticks for an action; None for CHECKIN."""
        if action == FORWARD:
            return sim.FORWARD, self.forward_ticks
        if action == LEFT:
            return sim.LEFT, self.turn_ticks
        if action == RIGHT:
            return sim.RIGHT, self.turn_ticks
        return None


def observation_space(feature_dim: int) -> spaces.Box:
    return spaces.Box(-np.inf, np.inf, shape=(2 * SLOTS * feature_dim,), dtype=np.float32)


def goal_input(goal_features: torch.Tensor, goal_views: int) -> torch.Tensor:
    """(4, D) features of the four goal photos -> the (4 * D,) goal half of the input."""
    if goal_views == 1:
        goal_features = goal_features[:1].expand(SLOTS, -1)
    return goal_features.reshape(-1)


class History:
    """The last four frame features; at the start of an episode, the first frame four times."""

    def __init__(self) -> None:
        self.frames: deque[torch.Tensor] = deque(maxlen=SLOTS)

    def reset(self, feature: torch.Tensor) -> None:
        self.frames.clear()
        self.frames.extend([feature] * SLOTS)

    def push(self, feature: torch.Tensor) -> None:
        self.frames.append(feature)

    def vector(self) -> torch.Tensor:
        return torch.cat(list(self.frames))


# -- geodesic distance on the maze grid


def distance_field(occupancy: np.ndarray, goal_cell: tuple[int, int], cell: float) -> np.ndarray:
    """Metres from every free cell to `goal_cell` through free cells, 4-connected; inf in walls."""
    rows, cols = occupancy.shape
    field = np.full((rows, cols), np.inf)
    field[goal_cell] = 0.0
    queue = deque([goal_cell])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if (
                0 <= rr < rows
                and 0 <= cc < cols
                and not occupancy[rr, cc]
                and field[rr, cc] == np.inf
            ):
                field[rr, cc] = field[r, c] + cell
                queue.append((rr, cc))
    return field


def geodesic(field: np.ndarray, x: float, y: float, cell: float) -> float:
    """Geodesic metres from (x, y): the best of the 3 x 3 cells around it, each its field value
    plus the straight line to its centre. World x = col * cell, y = row * cell."""
    r0, c0 = int(round(y / cell)), int(round(x / cell))
    best = np.inf
    for r in range(max(r0 - 1, 0), min(r0 + 2, field.shape[0])):
        for c in range(max(c0 - 1, 0), min(c0 + 2, field.shape[1])):
            if np.isfinite(field[r, c]):
                best = min(best, field[r, c] + float(np.hypot(x - c * cell, y - r * cell)))
    return float(best)



# -- the mazes: simulators, reward and episode bookkeeping (in a worker process or in-process)


class Mazes:
    """A few simulators and their episodes. Rendering slows to seconds a frame with more than
    about four simulators in one process (seen on Apple Metal), so TargetNavVecEnv gives each
    worker process at most `sims_per_worker` of these."""

    def __init__(
        self,
        seeds: Sequence[int],
        easy: Sequence[bool],
        cfg: TaskConfig,
        *,
        easy_range: tuple[float, float],
        motion_noise: bool,
        rng_seed: int,
        textures: sim.Textures | None = None,
    ) -> None:
        self.seeds = list(seeds)
        self.easy = list(easy)
        self.cfg = cfg
        self.rng = np.random.default_rng(rng_seed)
        textures = textures or sim.Textures.find()
        noise = sim.DEFAULT_NOISE if motion_noise else None
        self.sims = []
        for hard_or_easy in self.easy:
            knobs = {}
            if hard_or_easy:
                knobs = {"target_min_distance": easy_range[0], "target_max_distance": easy_range[1]}
            seed = int(self.rng.choice(self.seeds))
            self.sims.append(sim.Simulator(textures, seed, motion_noise=noise, **knobs))
        n = len(self.sims)
        self._fields: dict[tuple[int, bool], np.ndarray] = {}
        self.potential = np.zeros(n)
        self.returns = np.zeros(n)
        self.decisions = np.zeros(n, dtype=int)

    def _field(self, i: int) -> np.ndarray:
        world = self.sims[i]
        key = (world.seed, self.easy[i])
        if key not in self._fields:
            self._fields[key] = distance_field(world.occupancy, world.target_cell, world.cell_size)
        return self._fields[key]

    def _potential(self, i: int) -> float:
        if self.cfg.reward == "sparse":
            return 0.0
        world = self.sims[i]
        x, y, _ = world.pose()
        d = geodesic(self._field(i), x, y, world.cell_size)
        _, heading = world.distance_heading()
        if d <= self.cfg.heading_radius:
            d += self.cfg.heading_weight * np.radians(heading)
        return -d

    def _new_episode(self, i: int) -> tuple[np.ndarray, list[np.ndarray]]:
        world = self.sims[i]
        frame = world.reset(
            seed=int(self.rng.choice(self.seeds)), motion_seed=int(self.rng.integers(0, 2**31))
        )
        self.decisions[i] = 0
        self.returns[i] = 0.0
        self.potential[i] = self._potential(i)
        return frame, world.targets()

    def reset(self) -> list[tuple[np.ndarray, list[np.ndarray]]]:
        return [self._new_episode(i) for i in range(len(self.sims))]

    def step(self, actions: Sequence[int]) -> list[tuple]:
        """Per simulator: (frame, reward, terminated, truncated, finished record or None,
        the new episode's four goal photos or None)."""
        out = []
        for i, action in enumerate(actions):
            world = self.sims[i]
            self.decisions[i] += 1
            reward = -self.cfg.step_penalty
            move = self.cfg.command(int(action))
            terminated = truncated = success = False
            frame = None
            if move is None:
                distance, heading = world.distance_heading()
                success = distance <= SUCCESS_DISTANCE_M and heading <= SUCCESS_HEADING_DEG
                reward += self.cfg.success_bonus if success else 0.0
                terminated = True
            else:
                frame = world.step(*move)[-1]
                potential = self._potential(i)
                reward += potential - self.potential[i]
                self.potential[i] = potential
                truncated = bool(self.decisions[i] >= self.cfg.max_decisions)
            self.returns[i] += reward
            record = targets = None
            if terminated or truncated:
                distance, heading = world.distance_heading()
                record = {
                    "maze": world.seed,
                    "easy": self.easy[i],
                    "return": float(self.returns[i]),
                    "decisions": int(self.decisions[i]),
                    "checkin": terminated,
                    "success": success,
                    "distance": distance,
                    "heading": heading,
                    "spl": world.spl() if success else 0.0,
                }
                frame, targets = self._new_episode(i)
            out.append((frame, reward, terminated, truncated, record, targets))
        return out


def _serve(conn, kwargs: dict) -> None:
    mazes = Mazes(**kwargs)
    conn.send("ready")
    while True:
        command, payload = conn.recv()
        if command == "reset":
            conn.send(mazes.reset())
        elif command == "step":
            conn.send(mazes.step(payload))
        else:
            conn.close()
            return


# -- the vectorized environment


class TargetNavVecEnv(gym.vector.VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(
        self,
        seeds: Sequence[int],
        num_envs: int,
        encoder,
        cfg: TaskConfig | None = None,
        *,
        easy_fraction: float = 0.5,
        easy_range: tuple[float, float] = (1.0, 4.0),
        motion_noise: bool = True,
        rng_seed: int = 0,
        sims_per_worker: int = 4,
        workers: bool = True,
        textures: sim.Textures | None = None,
    ) -> None:
        """`workers=False` keeps every simulator in this process (tests, a few envs)."""
        bad = sorted(set(seeds) & set(EVAL_SEEDS))
        if bad:
            raise ValueError(f"seeds {bad} are evaluation mazes (7-30); train on others")
        self.num_envs = num_envs
        self.encoder = encoder
        self.device = encoder.device
        self.cfg = cfg or TaskConfig()
        # Easy envs spread evenly (every other one at 0.5), so each worker has both kinds.
        f = easy_fraction
        easy = [int((i + 1) * f + 1e-9) > int(i * f + 1e-9) for i in range(num_envs)]
        size = num_envs if not workers else sims_per_worker
        self.groups = [list(range(k, min(k + size, num_envs))) for k in range(0, num_envs, size)]
        self.easy = easy
        self.local: list[Mazes] = []
        self.conns = []
        self.procs = []
        for g, ids in enumerate(self.groups):
            kwargs = dict(
                seeds=list(seeds), easy=[easy[i] for i in ids], cfg=self.cfg,
                easy_range=easy_range, motion_noise=motion_noise, rng_seed=rng_seed * 1000 + g,
            )
            if not workers:
                self.local.append(Mazes(**kwargs, textures=textures))
                continue
            ctx = mp.get_context("spawn")
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_serve, args=(child, kwargs), daemon=True)
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)
        for conn in self.conns:
            assert conn.recv() == "ready"

        self.histories = [History() for _ in range(num_envs)]
        self.goals: list[torch.Tensor | None] = [None] * num_envs
        self.decisions = np.zeros(num_envs, dtype=int)
        self.finished: list[dict] = []
        """One record per finished episode; the training loop reads and clears it."""

        self.single_observation_space = observation_space(encoder.feature_dim)
        self.single_action_space = spaces.Discrete(len(ACTION_NAMES))
        batch = gym.vector.utils.batch_space
        self.observation_space = batch(self.single_observation_space, num_envs)
        self.action_space = batch(self.single_action_space, num_envs)

    def _call(self, command: str, payloads: list) -> list[list]:
        if self.local:
            return [
                getattr(m, command)(*([] if p is None else [p]))
                for m, p in zip(self.local, payloads, strict=True)
            ]
        for conn, payload in zip(self.conns, payloads, strict=True):
            conn.send((command, payload))
        return [conn.recv() for conn in self.conns]

    def _observation(self, i: int) -> torch.Tensor:
        goal = goal_input(self.goals[i], self.cfg.goal_views)
        return torch.cat([self.histories[i].vector(), goal])

    def _encode(self, frames: list, fresh: dict[int, list[np.ndarray]]) -> torch.Tensor:
        """One batch: every env's new frame and the four goal photos of each new episode."""
        order = sorted(fresh)
        feats = self.encoder.encode(np.stack(frames + [g for i in order for g in fresh[i]]))
        n = len(frames)
        for k, i in enumerate(order):
            self.goals[i] = feats[n + SLOTS * k : n + SLOTS * (k + 1)]
        for i in range(self.num_envs):
            if i in fresh:
                self.histories[i].reset(feats[i])
            else:
                self.histories[i].push(feats[i])
        return torch.stack([self._observation(i) for i in range(self.num_envs)])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        frames: list = [None] * self.num_envs
        fresh = {}
        results_by_group = self._call("reset", [None] * len(self.groups))
        for ids, results in zip(self.groups, results_by_group, strict=True):
            for i, (frame, targets) in zip(ids, results, strict=True):
                frames[i] = frame
                fresh[i] = targets
        self.decisions[:] = 0
        return self._encode(frames, fresh), {}

    def step(self, actions):
        actions = np.asarray(actions.cpu() if torch.is_tensor(actions) else actions).reshape(-1)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = np.zeros(self.num_envs, dtype=bool)
        frames: list = [None] * self.num_envs
        fresh: dict[int, list[np.ndarray]] = {}
        payloads = [[int(actions[i]) for i in ids] for ids in self.groups]
        for ids, results in zip(self.groups, self._call("step", payloads), strict=True):
            for i, (frame, reward, term, trunc, record, targets) in zip(ids, results, strict=True):
                frames[i], rewards[i], terminated[i], truncated[i] = frame, reward, term, trunc
                self.decisions[i] += 1
                if record is not None:
                    self.finished.append(record)
                    fresh[i] = targets
                    self.decisions[i] = 0
        return self._encode(frames, fresh), rewards, terminated, truncated, {}

    def close_extras(self, **kwargs) -> None:
        for conn in self.conns:
            with contextlib.suppress(BrokenPipeError, OSError):
                conn.send(("close", None))
        for proc in self.procs:
            proc.join(timeout=5)
        self.conns, self.procs, self.local = [], [], []
