"""
Following a plan with forward moves and turns on the spot, by ticks.

The route is a list of waypoints: the cells where the plan turns, then the goal. The robot aims
straight at the next waypoint (turns of up to MAX_TURN_TICKS), then drives in chunks of up to
MAX_FORWARD_TICKS, re-localising after each. Aiming at the waypoint rather than back at the
segment's centre line means a sideways offset is taken out on the way, and the small angle left
at the waypoint is absorbed by the next corner's turn: no ticks spent turning in and back out.
(The straight line from inside the corridor to the waypoint stays inside it.)

Ticks are what the score counts, and a tick turns 0.06 rad, so heading errors under TURN_TOL are
left alone (the estimate is good to ~1 deg; a tighter tolerance made it turn left and right for
ever, each turn overshooting the tolerance the other way). It never turns back on the turn just
made: if the heading then looks off the other way, it drives on (and at the goal, checks in).
Close to a waypoint it stops steering and just finishes the distance. It never backs up.

The rubric pays fully within 0.1 m and 10 deg, so the goal tolerances are a few cm and degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .trajectory import wrap

TICK_M = 0.03
TICK_RAD = 0.06
MAX_FORWARD_TICKS = 5
MAX_TURN_TICKS = 5
TURN_TOL = 0.05
WAYPOINT_M = 0.015
NO_STEER_M = 0.10
"""Within this of a waypoint, keep the heading and finish the distance."""
GOAL_HEADING_TOL = np.radians(4)
AHEAD_RAD = np.radians(45)
"""Within NO_STEER_M of a waypoint that is more than this off the heading, it counts as reached:
driving on would move sideways or away."""
REARRIVE_M = 0.08
"""Once arrived, the final phase holds unless the estimate moves this far from the goal."""
FINAL_REVERSE_RAD = np.radians(8)
"""At the goal a turn may reverse the last one if the heading error exceeds this (a tick's
overshoot leaves ~2 deg; the rubric pays fully within 10 deg)."""


@dataclass
class Command:
    label: str
    """FORWARD, LEFT, RIGHT or CHECKIN."""
    ticks: int = 0


class Controller:
    def __init__(self, waypoints: np.ndarray, goal: np.ndarray, start: np.ndarray) -> None:
        self.goal = np.asarray(goal, float)
        wps = [np.asarray(w, float) for w in waypoints]
        while len(wps) > 1 and np.hypot(*(wps[0] - start[:2])) < WAYPOINT_M:
            wps.pop(0)
        self.waypoints = wps
        self.i = 0
        self.seg_start = np.asarray(start[:2], float)
        self.last_turn: str | None = None
        """The last command if it was a turn (cleared by a forward move)."""
        self.arrived = False

    def done(self) -> bool:
        return self.i >= len(self.waypoints)

    def decide(self, pose: np.ndarray) -> Command:
        if self.arrived:
            # once at the goal, stay in the final phase: a 1 cm correction of the estimate must
            # not send the robot driving again (maze 11 drove 11 cm off and checked in 51 deg out)
            if float(np.hypot(*(self.goal[:2] - pose[:2]))) <= REARRIVE_M:
                return self._final(pose)
            self.arrived = False
        while True:
            last = self.i == len(self.waypoints) - 1
            target = self.waypoints[self.i]
            seg = target - self.seg_start
            n = float(np.hypot(*seg))
            u = seg / n if n > 1e-6 else np.array([np.cos(pose[2]), np.sin(pose[2])])
            along = float(np.dot(target - pose[:2], u))  # left to go along the segment
            to_go = target - pose[:2]
            dist = float(np.hypot(*to_go))
            bearing_err = float(wrap(np.arctan2(to_go[1], to_go[0]) - pose[2]))
            # reached: past it along the segment, or close and not ahead (driving on would only
            # move sideways or away from it)
            reached = along <= WAYPOINT_M or (dist <= NO_STEER_M and abs(bearing_err) > AHEAD_RAD)
            if not reached:
                break
            if last:
                self.arrived = True
                return self._final(pose)
            self.seg_start = target
            self.i += 1
        if dist > NO_STEER_M and abs(bearing_err) > TURN_TOL:
            cmd = self._turn(bearing_err)
            if cmd is not None:
                return cmd
        self.last_turn = None
        return Command("FORWARD", int(np.clip(round(along / TICK_M), 1, MAX_FORWARD_TICKS)))

    def _final(self, pose: np.ndarray) -> Command:
        e = float(wrap(self.goal[2] - pose[2]))
        if abs(e) > GOAL_HEADING_TOL and round(abs(e) / TICK_RAD) >= 1:
            # the goal heading is worth points: a reversal is allowed when the error is more
            # than a tick's overshoot could leave
            cmd = self._turn(e, allow_reverse=abs(e) > FINAL_REVERSE_RAD)
            if cmd is not None:
                return cmd
        return Command("CHECKIN")

    def _turn(self, e: float, allow_reverse: bool = False) -> Command | None:
        """A turn towards ``e``, or None if that would undo the turn just made."""
        label = "LEFT" if e > 0 else "RIGHT"
        if self.last_turn is not None and self.last_turn != label and not allow_reverse:
            return None
        n = int(np.clip(round(abs(e) / TICK_RAD), 1, MAX_TURN_TICKS))
        self.last_turn = label
        return Command(label, n)
