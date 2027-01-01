"""What the add-on commands, step by step: the slow forward move, the push that holds, the pull.

What it is: the rule of the add-on for GR00T (ROADMAP F8; no command line),
once per step on top of GR00T's targets. The robot runs it (addon_run.py), and
train_addon.py runs the same code over the recordings (addon_replay.py).
Runs on: any machine.
Imports: numpy; beside this file addon_stages.py (the live switch) and
tactile_corrector.py (the order of the network's inputs).
Tested by: tests/test_addon_live.py.

By the stage the wrist picture shows, and the skins (owner, 2026-12-31):
  in front of the latch  nothing touched, the fingertips still for a second:
                         the command goes on 15 mm a second from where it
                         stands, until the skins touch, for 3 cm at most
  pressing               touching, the handle in: the command goes on to the
                         push network's lead and stays there, however weak a
                         later reading, until the picture shows the handle
                         out, for 2 s at most
  the door's pull        touching, the handle out: sideways and back over
                         GR00T's target, never forward
Everywhere else GR00T's target goes through as it is; so it does after a push
or a move that reached nothing, until the fingertips are 1 cm away from there.

A move or a push does not end because GR00T goes back: it cannot feel that
nothing was pressed yet, and in simulation a policy without touch lifted
before the click (sheet 19). The push counts from the measured fingertips, not
from GR00T's target: at 400 N/m the arm runs ahead of its command, so on the
robot that target stands behind the fingertips, and a push added to it let go
with it (sheet 36, the check). It grows 30 mm a second instead of jumping: on
a small arm model, under the 20 mm cap, a jump hit the latch's end stop with
over 20 N in 39 to 72 % of the presses, this in 1 to 6 % with a latch that
gives at 4.5 to 7.5 N and in 12 to 15 % with one at 8 to 12 N. And while the
skins lose the touch for a moment, as when the latch gives, the command waits
at the fingertips: standing on ahead it drove them into the end stop with 17
and 21 N there, waiting with 9 and 11.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_stages as st  # noqa: E402 - beside this file
import tactile_corrector as tc  # noqa: E402 - beside this file

NOTHING, FORWARD, PUSH, WAIT, PULL = range(5)  # what the add-on does in a step
# where GR00T's targets along the fingertips stand in tactile_corrector.features' motion block
PLAN_ALONG = tuple(3 * (len(tc.PAST) + k) + 2 for k in range(len(tc.PLAN)))


@dataclass(frozen=True)
class Rule:
    """The rule's settings, saved with the add-on; lengths in mm, times in s."""

    fps: float = 15.0
    cap_mm: float = 20.0  # the robot's push cap (max_push_lead_m): the farthest the command leads
    side_mm: float = 15.0  # added sideways, and back in the door's pull, at most
    still_s: float = 1.0  # the fingertips stand still: over so long
    still_mm: float = 2.0  # they moved less than this
    forward_mm_s: float = 15.0  # the slow forward move
    far_mm: float = 30.0  # it ends this far on; they stop within 3 cm of the latch (owner)
    forward_s: float = 5.0  # or after so long: blocked, and the skins do not feel it
    grow_mm_s: float = 30.0  # the push grows so fast
    press_s: float = 2.0  # and lasts so long
    gap_s: float = 0.3  # a touch or an "at the latch" that comes back within this goes on
    away_mm: float = 10.0  # after a push or a move that reached nothing: rest until so far away

    def steps(self, seconds: float) -> int:
        """That long, in steps."""
        return max(1, round(seconds * self.fps))


def over_plan(added: np.ndarray, act: np.ndarray, side_mm: float) -> np.ndarray:
    """What goes on top of GR00T's target: [n, 3], mm, TCP frame (z: along the fingertips).

    Sideways in a push; sideways and back in the door's pull, held to side_mm
    as one length; nothing in every other act.
    """
    pull = act == PULL
    extra = np.where((pull | (act == PUSH))[:, None], added, 0.0)
    extra[:, 2] = np.where(pull, np.minimum(added[:, 2], 0.0), 0.0)
    size = np.linalg.norm(extra, axis=1, keepdims=True)
    return extra * np.minimum(1.0, side_mm / np.maximum(size, 1e-9))


def leads(act: np.ndarray, plan: np.ndarray, added: np.ndarray, rule: Rule) -> np.ndarray:
    """Where each act's command stands, seen from the fingertips: [n, 3], mm, TCP frame.

    plan: GR00T's targets, seen from there. added: what the push network says;
    its z is in a push the lead over the fingertips, in the door's pull what
    goes on top of GR00T's target. The push here is at its full lead; how it
    grows and holds, and the slow forward move, are `Live.command`'s.
    """
    out = plan + over_plan(added, act, rule.side_mm)
    out[:, 2] = np.where(act == PUSH, np.maximum(added[:, 2], 0.0), out[:, 2])
    out[:, 2] = np.where(act == WAIT, 0.0, np.minimum(out[:, 2], rule.cap_mm))
    return out


def reads(motion: np.ndarray, out: np.ndarray) -> np.ndarray:
    """The push network's motion block from tactile_corrector.features': [n, 19].

    While the handle is in, how far along GR00T's targets stand is hidden (0):
    on the robot they stand elsewhere than in training. The last column says
    whether the handle is out.
    """
    hidden = motion.copy()
    hidden[np.ix_(~out, PLAN_ALONG)] = 0.0
    return np.c_[hidden, out]


class Live:
    """The rule over one episode: `act`, then `command`, once per step; `reset` between episodes."""

    def __init__(self, rule: Rule) -> None:
        """Start with the handle in and nothing tried yet."""
        self.rule, self.stage = rule, st.Follower()
        self.reset()

    def reset(self) -> None:
        """A new episode."""
        self.stage.reset()
        self._pressing = 0  # steps in this push
        self._asked = 0.0  # the farthest lead the push network asked for in it
        self._apart = self._off = 10**6  # steps since the last touch, the last "at the latch"
        self._failed: np.ndarray | None = None  # where a push or a move reached nothing
        self.leave()

    @property
    def rests(self) -> bool:
        """A push or a move reached nothing: GR00T goes on alone until it is away from there."""
        return self._failed is not None

    def leave(self) -> None:
        """The slow forward move is over: the next one waits again."""
        self._seen: list[np.ndarray] = []  # where the fingertips have been in front of the latch
        self._began: np.ndarray | None = None  # where the move began, or GR00T last led
        self._moving = 0  # its steps since then
        self._led = False  # GR00T's own target was the farther one

    def act(self, p: np.ndarray, touch: bool, pos: np.ndarray) -> int:
        """What to do now: from the picture's reading, the skins and the fingertips' place, mm."""
        at, out = self.stage.step(p)
        pos, gap = np.array(pos, dtype=float), self.rule.steps(self.rule.gap_s)
        self._apart = 0 if touch else self._apart + 1
        self._off = 0 if at else self._off + 1
        at = self._off <= gap  # a wrong reading now and then does not count
        if out:
            return PULL if touch else NOTHING
        if self._failed is not None:
            if np.linalg.norm(pos - self._failed) <= self.rule.away_mm:
                return NOTHING
            self._failed = None
        if self._apart > gap:
            self._pressing = 0
        if self._pressing or (touch and at):
            self.leave()
            self._asked = self._asked if self._pressing else 0.0
            self._pressing += 1
            if self._pressing > self.rule.steps(self.rule.press_s):
                return self._give_up(pos)
            return PUSH if touch else WAIT
        if touch or not at:
            self.leave()
            return NOTHING
        return self._in_front(pos)

    def _give_up(self, pos: np.ndarray) -> int:
        """This push or move reached nothing: GR00T has to go on from here."""
        self._pressing, self._failed = 0, pos
        self.leave()
        return NOTHING

    def _in_front(self, pos: np.ndarray) -> int:
        """At the latch with nothing touched: go on slowly, once the fingertips stand still."""
        wait = self.rule.steps(self.rule.still_s)
        self._seen = [*self._seen, pos][-(wait + 1) :]
        if self._began is None:
            if len(self._seen) <= wait:
                return NOTHING
            if max(np.linalg.norm(pos - q) for q in self._seen) >= self.rule.still_mm:
                return NOTHING
            self._began = pos
        if self._led:  # what GR00T went by itself does not count
            self._began, self._moving, self._led = pos, 0, False
        self._moving += 1
        far = np.linalg.norm(pos - self._began) > self.rule.far_mm
        if far or self._moving > self.rule.steps(self.rule.forward_s):
            return self._give_up(pos)
        return FORWARD

    def command(
        self, act: int, plan: np.ndarray, added: np.ndarray, last: np.ndarray
    ) -> np.ndarray:
        """Where the next command stands, seen from the fingertips now: [3], mm, TCP frame.

        plan: GR00T's target, seen from there; added: what the push network says
        (read in a push and in the door's pull only); last: the command sent
        last, seen from there.
        """
        rule = self.rule
        if act == WAIT:
            return np.array([last[0], last[1], min(last[2], 0.0)])
        rows = (np.asarray(x, dtype=float)[None] for x in (plan, added))
        out = leads(np.array([act]), *rows, rule)[0]
        if act == FORWARD:
            go = last[2] + rule.forward_mm_s / rule.fps
            self._led = bool(out[2] >= go)
            out[2] = max(out[2], go)
        if act == PUSH:
            self._asked = max(self._asked, out[2])
            out[2] = min(self._asked, last[2] + rule.grow_mm_s / rule.fps)
        out[2] = min(out[2], rule.cap_mm)
        return out
