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
from siamese import SiameseActorCritic  # noqa: E402
from target_env import (  # noqa: E402
    CHECKIN,
    FORWARD,
    LEFT,
    SLOTS,
    TargetNavVecEnv,
    TaskConfig,
    distance_field,
    geodesic,
    goal_input,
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
