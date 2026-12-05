"""
How far the robot can move between two consecutive frames, as a function of the ticks between
them (one tick drives 0.03 m or turns 0.06 rad, with per-tick noise).

Datasets differ: the local recordings have a frame every 5 ticks, the server's practice mazes
one every tick, and the final maze (4x the midterm's area or side, ~27.8k frames) one every
2-3 or ~9. The tracker's search ranges and plausibility limits come from here. Limits never go
below their values at 5 ticks (known good locally and on the server's 1-tick data), so they
only widen for sparser frames; priors (starting guesses) scale with the interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TICK_M = 0.03
TICK_RAD = 0.06
REFERENCE_TICKS = 5
"""The local recordings' interval, at which every limit below was tuned."""


@dataclass(frozen=True)
class Interval:
    ticks: float = REFERENCE_TICKS

    @property
    def forward_prior(self) -> float:
        """Typical forward motion of a FORWARD-labelled frame (labels are approximate)."""
        return 0.9 * TICK_M * self.ticks

    @property
    def turn_prior(self) -> float:
        return 0.8 * TICK_RAD * self.ticks

    @property
    def max_step_m(self) -> float:
        return max(0.2, 0.04 * self.ticks)

    @property
    def max_step_rad(self) -> float:
        """Collisions in the drives spin the robot by up to ~1 rad between frames."""
        return max(1.0, 1.5 * TICK_RAD * self.ticks)

    @property
    def wrong_way_rad(self) -> float:
        """How far a LEFT/RIGHT frame can turn the other way: its other ticks, at most."""
        return max(0.25, TICK_RAD * (self.ticks - 1) + 0.01)

    @property
    def dx_range(self) -> tuple[float, float]:
        return (-0.02, max(0.17, 0.034 * self.ticks))

    @property
    def wide_dx(self) -> tuple[float, ...]:
        return tuple(np.linspace(0.0, max(0.15, TICK_M * self.ticks), 4))

    @property
    def wide_turn(self) -> float:
        return self.max_step_rad

    @property
    def label_turn_guess(self) -> float:
        return 0.6 * TICK_RAD * self.ticks

    @property
    def label_turn_tol(self) -> float:
        return max(0.25, 0.05 * self.ticks)

    def label_prior(self, label: str) -> tuple[float, float, float]:
        return {
            "FORWARD": (self.forward_prior, 0.0, 0.0),
            "BACKWARD": (-self.forward_prior, 0.0, 0.0),
            "LEFT": (0.0, 0.0, self.turn_prior),
            "RIGHT": (0.0, 0.0, -self.turn_prior),
        }.get(label, (0.0, 0.0, 0.0))


DEFAULT = Interval()
