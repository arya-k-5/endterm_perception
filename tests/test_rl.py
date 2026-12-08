"""The target-driven RL policy (source/rl/): task, network, agent. Needs `uv sync --group rl`;
skipped without torch/gymnasium/skrl. The pixel encoder stands in for ResNet-50 (no download)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("skrl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / "rl"))

import torch  # noqa: E402
from encoder import PixelEncoder  # noqa: E402
from gymnasium import spaces  # noqa: E402
from siamese import GuidedSiameseLSTM, SiameseActorCritic  # noqa: E402
from target_env import (  # noqa: E402
    CHECKIN,
    CURRICULUM,
    FORWARD,
    GOAL_VECTOR_DIM,
    GUIDED,
    LEFT,
    LEFT_FINE,
    NUDGE,
    SLOTS,
    TargetNavVecEnv,
    TaskConfig,
    distance_field,
    geodesic,
    goal_input,
    goal_vector,
    guided_extras,
    observation_space,
    seeds_arg,
)


def _textures():
    sim = pytest.importorskip("vis_nav_sim")
    try:
        return sim.Textures.find(download=False)
    except FileNotFoundError:
        pytest.skip("no texture pack")


def test_seeds_arg():
    assert seeds_arg("7,8,11") == [7, 8, 11]
    assert seeds_arg("20-23,7") == [20, 21, 22, 23, 7]


def test_geodesic_goes_round_walls():
    grid = np.array(
        [
            [0, 0, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=bool,
    )
    field = distance_field(grid, (2, 0), 0.2)
    assert field[0, 0] == pytest.approx(6 * 0.2)  # around the wall, not 0.4 through it
    assert np.isinf(field[1, 0])
    assert geodesic(field, 0.0, 0.0, 0.2) == pytest.approx(1.2)
    assert geodesic(field, 0.0, 0.4, 0.2) == pytest.approx(0.0)


def test_actions():
    cfg = TaskConfig()
    assert cfg.command(FORWARD)[1] == 7
    assert cfg.command(LEFT)[1] == 8
    assert cfg.command(CHECKIN) is None


def test_goal_input_tiles_view_zero():
    feats = torch.arange(4 * 3, dtype=torch.float32).view(4, 3)
    assert goal_input(feats, 4).tolist() == feats.flatten().tolist()
    assert goal_input(feats, 1).tolist() == feats[0].repeat(4).tolist()


def test_network_shapes_and_checkin_bias():
    d = 16
    model = SiameseActorCritic(observation_space(d), spaces.Discrete(4), "cpu", feature_dim=d)
    x = torch.randn(5, 2 * SLOTS * d)
    logits, _ = model.compute({"observations": x}, role="policy")
    value, _ = model.compute({"observations": x}, role="value")
    assert logits.shape == (5, 4) and value.shape == (5, 1)
    probs = logits.softmax(1)
    assert (probs[:, CHECKIN] < 0.05).all()  # early random stops are rare
    actions, out = model.act({"observations": x}, role="policy")
    assert actions.shape == (5, 1) and out["log_prob"].shape == (5, 1)


def test_env_refuses_evaluation_mazes():
    with pytest.raises(ValueError, match="evaluation"):
        TargetNavVecEnv([100, 20], 1, PixelEncoder("cpu"), workers=False)


def test_env_steps_and_checkin_autoresets():
    env = TargetNavVecEnv(
        [100, 101], 2, PixelEncoder("cpu"), TaskConfig(max_decisions=3), workers=False,
        textures=_textures(),
    )
    obs, _ = env.reset(seed=0)
    assert obs.shape == (2, 2 * SLOTS * PixelEncoder.feature_dim)
    obs, rew, term, trunc, _ = env.step(np.array([FORWARD, CHECKIN]))
    assert obs.shape[0] == 2 and not term[0] and term[1]
    assert len(env.finished) == 1 and env.finished[0]["checkin"]
    assert env.decisions[1] == 0  # the second env started a new episode
    assert env.easy == [False, True]  # easy_fraction 0.5: every other env
    env.step(np.array([LEFT, FORWARD]))
    _, _, term, trunc, _ = env.step(np.array([FORWARD, FORWARD]))
    assert trunc[0] and not term[0]


def test_env_in_worker_processes():
    _textures()
    env = TargetNavVecEnv([100, 101, 102], 3, PixelEncoder("cpu"), sims_per_worker=2)
    try:
        assert [len(g) for g in env.groups] == [2, 1]
        obs, _ = env.reset()
        obs, rew, term, _, _ = env.step(np.array([FORWARD, LEFT, CHECKIN]))
        assert obs.shape[0] == 3 and term.tolist() == [False, False, True]
    finally:
        env.close()


def test_agent_round_trip(tmp_path):
    from target_agent import TargetDrivenAgent, is_target_policy, save_policy

    d = PixelEncoder.feature_dim
    model = SiameseActorCritic(observation_space(d), spaces.Discrete(4), "cpu", feature_dim=d)
    path = tmp_path / "p.pt"
    save_policy(path, model, TaskConfig(), "pixels")
    assert is_target_policy(path)
    agent = TargetDrivenAgent(path, device="cpu", max_ticks=20)
    rng = np.random.default_rng(0)
    agent.start([rng.integers(0, 255, (240, 320, 3), dtype=np.uint8) for _ in range(4)])
    moves = [agent.decide(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)) for _ in range(6)]
    assert any(m is None for m in moves)  # the 20-tick budget forces a check-in
    assert agent.ticks <= 20


def test_training_loop_runs(tmp_path):
    """Two PPO updates of 2 envs x 4 decisions: the loop runs and saves, nothing is learned."""
    _textures()
    import train_target
    from target_agent import is_target_policy

    out = tmp_path / "p.pt"
    train_target.main(
        ["--encoder", "pixels", "--device", "cpu", "--envs", "2", "--sims-per-worker", "0",
         "--rollouts", "4", "--env-steps", "16", "--out", str(out), "--runs", str(tmp_path)]
    )
    assert is_target_policy(out)
    rows = (tmp_path / "p_log.csv").read_text().splitlines()
    assert rows[0].startswith("update,") and len(rows) == 3



# -- the guided variant


def _guided_obs(rows: int, d: int, start: list[bool]) -> torch.Tensor:
    feats = torch.randn(rows, 2 * SLOTS * d)
    extras = torch.stack([
        torch.as_tensor(guided_extras(np.ones(GOAL_VECTOR_DIM), None if s else FORWARD, 7))
        for s in start
    ])
    return torch.cat([feats, extras], dim=1)


def test_guided_task():
    cfg = GUIDED
    assert cfg.num_actions == 7 and cfg.extra_dim == GOAL_VECTOR_DIM + 7 + 1
    assert cfg.command(NUDGE)[1] == 2 and cfg.command(LEFT_FINE)[1] == 3
    assert TaskConfig().num_actions == 4 and TaskConfig().extra_dim == 0  # the paper's task
    assert CURRICULUM[0][1] <= 1.0 and CURRICULUM[-1] == (4.0, 12.0)


def test_goal_vector_in_robot_frame():
    v = goal_vector((0.0, 0.0, np.pi / 2), (0.0, 1.0, np.pi / 2))  # straight ahead, aligned
    assert v[0] == pytest.approx(1 / 6) and v[1] == pytest.approx(1.0)
    assert v[3] == pytest.approx(1.0) and v[4] == pytest.approx(0.0, abs=1e-6)
    v = goal_vector((0.0, 0.0, 0.0), (0.0, 1.0, np.pi))  # on the left, facing back
    assert v[2] == pytest.approx(1.0) and v[3] == pytest.approx(-1.0)
    e = guided_extras(v, None, 7)
    assert e.shape == (GOAL_VECTOR_DIM + 8,) and e[-1] == 1.0 and e[GOAL_VECTOR_DIM:-1].sum() == 0


def test_guided_network_and_memory_reset():
    d = 16
    model = GuidedSiameseLSTM(observation_space(d, GUIDED.extra_dim), spaces.Discrete(7), "cpu",
                              num_envs=3, feature_dim=d, sequence_length=4)
    h = model.initial_state(3)
    x = _guided_obs(3, d, [True, False, False])
    logits, out = model.compute({"observations": x, "rnn": list(h)}, role="policy")
    assert logits.shape == (3, 7) and out["rnn"][0].shape == (1, 3, 512)
    assert (logits.softmax(1)[:, CHECKIN] < 0.05).all()
    # a set start flag clears the memory: the same output as from a zero state
    busy = [torch.randn(1, 1, 512), torch.randn(1, 1, 512)]
    x1 = _guided_obs(1, d, [True])
    a, _ = model.step(x1, busy)
    b, _ = model.step(x1, model.initial_state(1))
    assert torch.allclose(a, b)
    # training on stored sequences: 2 sequences of 4 steps
    xs = _guided_obs(8, d, [True, False, False, False, False, True, False, False])
    states = [torch.zeros(1, 8, 512), torch.zeros(1, 8, 512)]
    v, _ = model.compute({"observations": xs, "rnn": states,
                          "terminated": torch.zeros(8, 1, dtype=torch.bool)}, role="value")
    assert v.shape == (8, 1)


def test_guided_env_extras_penalty_and_curriculum():
    env = TargetNavVecEnv(
        [100, 101], 2, PixelEncoder("cpu"), GUIDED, workers=False, textures=_textures(),
        easy_fraction=0.5, easy_range=CURRICULUM[0],
    )
    d = PixelEncoder.feature_dim
    obs, _ = env.reset(seed=0)
    assert obs.shape == (2, 2 * SLOTS * d + GUIDED.extra_dim)
    assert obs[:, -1].tolist() == [1.0, 1.0]  # episode start
    obs, rew, term, _, _ = env.step(np.array([NUDGE, CHECKIN]))
    assert obs[0, -1] == 0.0 and obs[0, 2 * SLOTS * d + GOAL_VECTOR_DIM + NUDGE] == 1.0
    rec = env.finished[0]
    if not rec["success"]:  # a miss costs at least the base penalty
        assert rew[1] <= -GUIDED.wrong_checkin_base
    assert obs[1, -1] == 1.0  # a new episode after the check-in
    world = env.local[0].sims[1]
    sx, sy, _ = world.spawn
    gx, gy, _ = world.target
    assert np.hypot(gx - sx, gy - sy) <= CURRICULUM[0][1] + 0.3
    env.set_easy_range(CURRICULUM[2])
    _, rew, _, trunc, _ = env.step(np.array([FORWARD, FORWARD]))
    assert trunc[1] and rew[1] == 0.0 and not trunc[0]  # the remade env starts over


def test_guided_agent_with_truth_tracker(tmp_path):
    from target_agent import GUIDED_ARCH, GuidedTargetAgent, TruthTracker, policy_arch, save_policy

    sim = pytest.importorskip("vis_nav_sim")
    textures = _textures()
    d = PixelEncoder.feature_dim
    model = GuidedSiameseLSTM(observation_space(d, GUIDED.extra_dim), spaces.Discrete(7), "cpu",
                              feature_dim=d)
    path = tmp_path / "g.pt"
    save_policy(path, model, GUIDED, "pixels")
    assert policy_arch(path) == GUIDED_ARCH
    world = sim.Simulator(textures, 100)
    agent = GuidedTargetAgent(path, TruthTracker(world), device="cpu", max_ticks=30)
    agent.start(list(world.targets()))
    frame = world.initial_frame()
    for _ in range(20):
        move = agent.decide(frame)
        if move is None:
            break
        frame = world.step(*move)[-1]
    assert agent.ticks <= 30 and agent.gvec[0] > 0


def test_guided_training_loop_runs(tmp_path):
    """Recurrent PPO on 2 envs: two updates of 8 decisions in sequences of 4."""
    _textures()
    import train_target
    from target_agent import GUIDED_ARCH, policy_arch

    out = tmp_path / "g.pt"
    train_target.main(
        ["--variant", "guided", "--encoder", "pixels", "--device", "cpu", "--envs", "2",
         "--sims-per-worker", "0", "--rollouts", "8", "--sequence-length", "4",
         "--minibatches", "2", "--env-steps", "32", "--out", str(out), "--runs", str(tmp_path),
         "--advance-episodes", "1", "--advance-at", "0.0", "--max-decisions", "3"]
    )
    assert policy_arch(out) == GUIDED_ARCH
    blob = torch.load(out, weights_only=False)
    assert blob["level"] >= 1  # advance-at 0: the curriculum moved on
    rows = (tmp_path / "g_log.csv").read_text().splitlines()
    assert len(rows) == 3 and rows[0].endswith("level,easy_range")
