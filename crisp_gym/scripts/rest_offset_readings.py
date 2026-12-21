"""What rest_offset_live.py makes of the arm's motion: readings, nudges and pulls.

It sits beside rest_offset_live.py, which runs it on the robot (RUN_SHEETS
sheet 24); nothing here needs ROS. Positions are command − measured in the base
frame, mm, the sign of rest_offset.py: an arm moved along +x reads lower in x.

The readings are taken so that nobody types while holding the arm:

* Nudges read themselves. Once the arm has been at least `move_mm` from where
  it comes to rest and then stays still for `settle_s`, the reading is taken
  there and named after where it came back from, the far end of its last
  excursion: the axis most along and the side (+x when it was further along
  +x, as after a push along +x). A motion not mainly along one axis is
  "unclear".
* With the robot's external joint torques (the env's `ext_torque` sensor), an
  arm held still by a hand is not settled: the reading waits for the hand to
  come off, and says so once. The torques are compared with their level in
  the first seconds, hands off; they move about 1 Nm with where the arm rests,
  so a hand is a change over `hand_nm`. Without them, a hold of `settle_s`
  counts as settled.
* Pulls with a scale: the forces are typed first ("5 10 15"); each hold further
  out along the pull than the last (still for `pull_hold_s`, the torques
  `pull_hand_nm` off their level when the forces were typed) takes the next
  force. The direction comes from the motion, or is typed ("+x 5 10 15").
* Notes ("cables held") are read `countdown_s` after Enter; Enter alone, now.

Each reading also keeps the joint angles and the external torques, so that the
forces can later be estimated from the robot's own torque sensing.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

AXES = ("x", "y", "z")
MOVING_MM_S = 2.0  # a reading taken while the TCP drifts faster than this is flagged
LABEL = re.compile(r"^([+-])([xyz])(?:\s*(\d+(?:\.\d*)?)\s*n?)?$", re.IGNORECASE)
AXIS_FIRST = re.compile(r"^([+-])([xyz])(.*)$")
NEWTONS = re.compile(r"^\d+(?:\.\d*)?n?$")


@dataclass
class Tuning:
    """How the readings are taken; rest_offset_live.py fills it from the command line."""

    window_s: float = 1.0  # a reading is the median over this long
    print_every_s: float = 1.0  # a live line at most this often while the arm moves (0: never)
    quiet_s: float = 10.0  # and this often while it is still
    settle_s: float = 1.5  # still this long after a move: the nudge is read
    still_mm: float = 0.3  # still: no axis spans more than this
    move_mm: float = 3.0  # a move: at least this far from where the arm last rested
    pull_hold_s: float = 1.5  # a pull is read once held still this long
    pull_still_mm: float = 0.6  # a held pull spans no more than this
    pull_step_mm: float = 1.0  # each force is held this much further out than the last (or start)
    pull_timeout_s: float = 60.0  # forces not held within this long are dropped
    countdown_s: float = 3.0  # a note is read this long after Enter
    hand_nm: float = 2.0  # a hand is on the arm when an external torque changes by more
    pull_hand_nm: float = 0.5  # a pull is on: a change over this from when forces were typed


@dataclass
class Sample:
    """One look at the arm: when, where the TCP is, where it is told to be, what it feels."""

    t: float  # s
    measured: np.ndarray  # TCP position, base frame, m
    command: np.ndarray  # commanded position, base frame, m
    q: np.ndarray | None = None  # joint angles, rad
    tau: np.ndarray | None = None  # external joint torques, Nm

    @classmethod
    def of(cls, t: float, state: tuple) -> Sample:
        """From `(measured, command[, q[, tau]])`, as `read_state()` returns it."""
        measured, command, *more = state
        extra = [None if v is None else np.array(v, float) for v in more]
        return cls(float(t), np.array(measured, float), np.array(command, float), *extra)

    @property
    def gap_mm(self) -> np.ndarray:
        """Command − measured, base frame, mm."""
        return (self.command - self.measured) * 1000.0


def _by_axis(values) -> dict:  # noqa: ANN001
    return {ax: float(v) for ax, v in zip(AXES, values, strict=True)}


def _sign(sign: int) -> str:
    return "+" if sign > 0 else "-"


def parse_label(text: str) -> dict:
    """What a typed label names: a nudge, a pull with its force, or a note."""
    found = LABEL.match(text.strip().replace("−", "-"))
    if found is None:
        return {"kind": "note"}
    sign = 1 if found.group(1) == "+" else -1
    axis = found.group(2).lower()
    if found.group(3) is None:
        return {"kind": "nudge", "axis": axis, "sign": sign}
    return {"kind": "pull", "axis": axis, "sign": sign, "newtons": float(found.group(3))}


def parse_line(text: str) -> dict:
    """What a typed line asks for, under "do".

    quit (q), a reading now (Enter alone), forces for a pull ("5 10 15", or
    "+x 5 10" to fix the direction too), a nudge named by hand ("+x"), or a
    note read after the countdown (anything else).
    """
    clean = text.strip().replace("−", "-").lower()
    if clean in ("q", "quit", "exit"):
        return {"do": "quit"}
    if not clean:
        return {"do": "reading"}
    axis = sign = None
    rest = clean
    found = AXIS_FIRST.match(clean)
    if found:
        sign, axis, rest = (1 if found.group(1) == "+" else -1), found.group(2), found.group(3)
    tokens = [t for t in re.split(r"[\s,]+", rest) if t and t != "n"]
    if tokens and all(NEWTONS.match(t) for t in tokens):
        forces = [float(t.rstrip("n")) for t in tokens]
        return {"do": "pulls", "forces": forces, "axis": axis, "sign": sign}
    if found and not tokens:
        return {"do": "nudge", "axis": axis, "sign": sign}
    return {"do": "note"}


def _window(samples: list[Sample], window_s: float) -> list[Sample]:
    end = samples[-1].t
    return [s for s in samples if s.t >= end - window_s - 1e-9]


def _drift_mm_s(recent: list[Sample]) -> float:
    """How fast the TCP drifted over `recent`, mm/s (0 for a single sample)."""
    duration = recent[-1].t - recent[0].t
    if duration <= 0:
        return 0.0
    return float(np.linalg.norm(recent[-1].measured - recent[0].measured) * 1000.0 / duration)


def _median_gap(samples: list[Sample]) -> np.ndarray:
    return np.median([s.gap_mm for s in samples], axis=0)


def _still(samples: list[Sample], seconds: float, span_mm: float) -> bool:
    """The arm stayed within `span_mm` on every axis over the last `seconds`, watched that long."""
    recent = _window(samples, seconds)
    if recent[-1].t - recent[0].t < 0.9 * seconds:
        return False
    return bool(np.all(np.ptp([s.gap_mm for s in recent], axis=0) <= span_mm))


def direction(move_mm, dominance: float = 2.0) -> tuple[str, int, bool]:  # noqa: ANN001
    """The axis a move went along most, its sign (+1: along +axis), and whether mainly along it."""
    move = np.asarray(move_mm, float)
    first, second = np.argsort(np.abs(move))[::-1][:2]
    sign = 1 if move[first] < 0 else -1  # command − measured falls as the arm moves along +axis
    return AXES[first], sign, bool(abs(move[first]) >= dominance * abs(move[second]))


class HandGauge:
    """Whether a hand is on the arm: the external joint torques against their hands-off level."""

    def __init__(self, baseline, threshold_nm: float):  # noqa: ANN001
        """`baseline`: the torques with no hand on, Nm (None: no sensor, so never sure)."""
        self.baseline = None if baseline is None else np.array(baseline, float)
        self.threshold_nm = threshold_nm

    @classmethod
    def from_samples(
        cls, samples: list[Sample], threshold_nm: float, last_s: float = 2.0
    ) -> HandGauge:
        """The level over the last `last_s` seconds of `samples` (none without torques)."""
        taus = [s.tau for s in _window(samples, last_s) if s.tau is not None]
        return cls(np.median(taus, axis=0) if taus else None, threshold_nm)

    def changes_nm(self, samples: list[Sample]) -> list[float]:
        """Each sample's largest torque change from the level, Nm; empty when unknown."""
        if self.baseline is None:
            return []
        return [float(np.max(np.abs(s.tau - self.baseline))) for s in samples if s.tau is not None]

    def touched(self, samples: list[Sample]) -> bool | None:
        """A hand on the arm at any time over `samples`; None when it cannot tell."""
        changes = self.changes_nm(samples)
        return max(changes) > self.threshold_nm if changes else None

    def pressing(self, samples: list[Sample]) -> bool | None:
        """A hand on the arm for most of `samples`; None when it cannot tell."""
        changes = self.changes_nm(samples)
        return float(np.median(changes)) > self.threshold_nm if changes else None


def take_reading(
    samples: list[Sample],
    label: str,
    window_s: float,
    hand: HandGauge | None = None,
    **fields: object,
) -> dict:
    """The median gap over the last `window_s` seconds, under `label`.

    `fields` say what the reading is (kind, axis, sign, newtons...); without them
    the label is read. The joint angles and external torques over the window,
    and how far the torques were from their hands-off level, come along.
    """
    recent = _window(samples, window_s)
    gaps = np.array([s.gap_mm for s in recent])
    spread = np.percentile(gaps, 90, axis=0) - np.percentile(gaps, 10, axis=0)
    reading = {
        "label": label.strip(),
        **(fields or parse_label(label)),
        "t_s": float(recent[-1].t),
        "samples": len(recent),
        "gap_mm": _by_axis(np.median(gaps, axis=0)),
        "spread_mm": float(spread.max()),
        "drift_mm_s": _drift_mm_s(recent),
    }
    for key, attr in (("q_rad", "q"), ("ext_torque_nm", "tau")):
        values = [getattr(s, attr) for s in recent if getattr(s, attr) is not None]
        if values:
            reading[key] = [float(v) for v in np.median(values, axis=0)]
    changes = hand.changes_nm(recent) if hand is not None else []
    if changes:
        reading["hand_nm"] = float(np.median(changes))
    return reading


def last_approach(
    trail: np.ndarray, here: np.ndarray, reach_mm: float, tol_mm: float = 1.0
) -> np.ndarray | None:
    """Where the arm came back from to rest at `here`: the far end of its last excursion − here.

    Back from the end of `trail` (mm, oldest first): the last point `reach_mm`
    or more from `here`, then on back while the distance stays within `tol_mm`
    of the most yet. None if the arm was never that far.
    """
    dist = np.linalg.norm(trail - here, axis=1) if len(trail) else np.zeros(0)
    far = np.flatnonzero(dist >= reach_mm)
    if far.size == 0:
        return None
    best = i = far[-1]
    while i > 0 and dist[i - 1] >= dist[best] - tol_mm:
        i -= 1
        best = i if dist[i] > dist[best] else best
    return trail[best] - here


class NudgeDetector:
    """Spots an arm that was moved and has come to rest again: a nudge, named from its approach."""

    def __init__(self, tuning: Tuning, hand: HandGauge):
        """No rest known yet: the first still spell sets it."""
        self.tuning, self.hand = tuning, hand
        self.rest: np.ndarray | None = None  # where the arm last rested, mm
        self.trail: list[np.ndarray] = []  # where it has been since, mm
        self.told = False  # that a hand holds it still, said once per still spell

    def rebase(self) -> None:
        """Forget where the arm rested: its next rest is a new start, not a nudge."""
        self.rest, self.trail = None, []

    def feed(self, samples: list[Sample]) -> dict | None:
        """The move once the arm has come to rest after one; {"held_nm"} once while a hand holds it."""
        tn = self.tuning
        if self.rest is not None:
            self.trail.append(samples[-1].gap_mm)
        if not _still(samples, tn.settle_s, tn.still_mm):
            self.told = False
            return None
        here = _median_gap(_window(samples, tn.window_s))
        came = None if self.rest is None else last_approach(np.array(self.trail), here, tn.move_mm)
        window = _window(samples, tn.settle_s)
        if self.hand.touched(window):  # held still by a hand: wait for it to come off
            if came is None or self.told:
                return None
            self.told = True
            return {"held_nm": max(self.hand.changes_nm(window))}
        if came is None:  # a first rest, or resting on
            self.rest, self.trail = here, []
            return None
        axis, sign, clear = direction(came)
        move = {
            "axis": axis,
            "sign": sign,
            "clear": clear,
            "from_mm": _by_axis(self.rest),
            "back_from_mm": _by_axis(here + came),
        }
        self.rest, self.trail = here, []
        return move


class PullPlan:
    """Forces typed before a pull; each hold further out than the last takes the next."""

    def __init__(self, forces, start_mm, started_t, tuning, hand, axis=None, sign=None):  # noqa: ANN001
        """`start_mm`: where the arm was when the forces were typed; `axis`, `sign` if typed too."""
        self.forces = list(forces)
        self.start = np.array(start_mm, float)
        self.last_t = started_t
        self.axis, self.sign = axis, sign
        self.reached: float | None = None  # how far out along the pull the last force held, mm
        self.tuning, self.hand = tuning, hand

    def feed(self, samples: list[Sample]) -> dict | None:
        """The next force, once held: newtons, axis, sign, along_mm; else None."""
        tn = self.tuning
        if not _still(samples, tn.pull_hold_s, tn.pull_still_mm):
            return None
        if self.hand.pressing(_window(samples, tn.pull_hold_s)) is False:
            return None  # still, but nobody pulling: let go, or stuck
        move = _median_gap(_window(samples, tn.window_s)) - self.start
        if self.axis is None:
            if np.max(np.abs(move)) < tn.pull_step_mm:
                return None
            self.axis, self.sign, _ = direction(move)
        along = float(-self.sign * move[AXES.index(self.axis)])
        # Friction holds the arm until the pull gives way: from the near edge of the band,
        # 5 N may move it only a few mm. So the first force needs only the same step.
        if along < (0.0 if self.reached is None else self.reached) + tn.pull_step_mm:
            return None
        self.reached, self.last_t = along, samples[-1].t
        newtons = self.forces.pop(0)
        return {"newtons": newtons, "axis": self.axis, "sign": self.sign, "along_mm": along}

    def expired(self, t: float) -> bool:
        """Nothing held for the timeout: the forces left are dropped."""
        return t - self.last_t > self.tuning.pull_timeout_s


def _gaps(gap: dict) -> str:
    return "  ".join(f"{ax} {gap[ax]:7.2f}" for ax in AXES)


def live_line(recent: list[Sample], hand: HandGauge | None = None) -> str:
    """The median gap over `recent`, the TCP's drift and how far the torques are from hands off."""
    gap = _by_axis(_median_gap(recent))
    line = f"   live      {_gaps(gap)} mm   drift {_drift_mm_s(recent):.1f} mm/s"
    changes = hand.changes_nm(recent) if hand is not None else []
    if changes:
        line += f"   torque change {np.median(changes):.1f} Nm"
    return line


class LivePrinter:
    """A live line while the arm moves, at most every `print_every_s`; while still, every `quiet_s`."""

    def __init__(self, tuning: Tuning, hand: HandGauge | None = None):
        """Nothing printed yet: the first line is due at once."""
        self.tuning, self.hand = tuning, hand
        self.last_t: float | None = None
        self.last_gap: np.ndarray | None = None

    def line(self, samples: list[Sample]) -> str | None:
        """The line due now, if one is."""
        tn = self.tuning
        if tn.print_every_s <= 0:
            return None
        recent = _window(samples, tn.window_s)
        gap, t = _median_gap(recent), samples[-1].t
        if self.last_t is not None:
            since = t - self.last_t
            moved = np.max(np.abs(gap - self.last_gap)) >= 0.5 or _drift_mm_s(recent) > 1.0
            if since < tn.print_every_s or (since < tn.quiet_s and not moved):
                return None
        self.last_t, self.last_gap = t, gap
        return live_line(recent, self.hand)


def reading_line(number: int, r: dict) -> str:
    """One reading, as printed when it is taken."""
    named = {"nudge": "nudge", "note": "note", "unclear": "unclear: not mainly along one axis"}
    kind = f"pull {r.get('newtons', 0):g} N" if r["kind"] == "pull" else named[r["kind"]]
    if r.get("auto"):
        kind += ", from the motion"
    line = (
        f'   reading {number} "{r["label"]}" ({kind}): {_gaps(r["gap_mm"])} mm'
        f"   spread {r['spread_mm']:.2f} mm   drift {r['drift_mm_s']:.1f} mm/s"
    )
    if "hand_nm" in r:
        line += f"   torque change {r['hand_nm']:.1f} Nm"
    if r["drift_mm_s"] > MOVING_MM_S:
        line += "\n      the arm was still moving: take it again once it is still"
    return line


class Loop:
    """The readings, as the arm is watched and lines are typed; rest_offset_live.run drives it."""

    def __init__(self, tuning: Tuning, readings: list, out: Callable, hand=None, history=()):  # noqa: ANN001
        """`history`: the samples watched before, so where the arm rests is known at once."""
        self.tuning, self.readings, self.out = tuning, readings, out
        self.hand = hand or HandGauge(None, tuning.hand_nm)
        self.samples: deque[Sample] = deque(history)
        self.nudges = NudgeDetector(tuning, self.hand)
        self.printer = LivePrinter(tuning, self.hand)
        self.plan: PullPlan | None = None
        self.note: tuple[str, float] | None = None  # a note's label and when its reading starts
        longest = max(tuning.settle_s, tuning.pull_hold_s, tuning.countdown_s + tuning.window_s)
        self.keep_s = max(5.0, 2 * tuning.window_s, longest + 2.0)

    def tick(self, sample: Sample) -> None:
        """Take in one sample: a live line, a note due, a pull held, or a nudge settled."""
        self.samples.append(sample)
        while self.samples[0].t < sample.t - self.keep_s:
            self.samples.popleft()
        recent = list(self.samples)
        line = self.printer.line(recent)
        if line is not None:
            self.out(line)
        self._note_due(recent)
        if self.plan is not None:
            self._pull(recent)
            return
        move = self.nudges.feed(recent)
        if move is None:
            return
        if "held_nm" in move:
            held = f"{move['held_nm']:.1f} Nm"
            self.out(f"   still, but the torques read a hand ({held}): not read until it is off")
            return
        clear = move.pop("clear")
        label = f"{_sign(move['sign'])}{move['axis']}" + ("" if clear else "?")
        kind = "nudge" if clear else "unclear"
        self._add(
            take_reading(
                recent, label, self.tuning.window_s, self.hand, kind=kind, auto=True, **move
            )
        )

    def typed(self, text: str) -> bool:
        """Act on a typed line; False ends the readings."""
        asked, recent = parse_line(text), list(self.samples)
        if asked["do"] == "quit":
            return False
        if asked["do"] in ("reading", "nudge"):  # read now
            self._add(take_reading(recent, text, self.tuning.window_s, self.hand))
        elif asked["do"] == "pulls":
            tn = self.tuning
            here = _median_gap(_window(recent, tn.window_s))
            at_typing = HandGauge.from_samples(recent, tn.pull_hand_nm, tn.window_s)
            plan = PullPlan(
                asked["forces"], here, recent[-1].t, tn, at_typing, asked["axis"], asked["sign"]
            )
            self.plan = plan  # the nudges wait until it is done
            forces = ", ".join(f"{f:g}" for f in plan.forces)
            self.out(
                f"   pulls at {forces} N: pull slowly to {plan.forces[0]:g} N, hold still until it is read"
            )
        else:
            self.note = (text.strip(), recent[-1].t + self.tuning.countdown_s)
            self.out(f'   "{text.strip()}": read in {self.tuning.countdown_s:g} s, get ready')
        return True

    def _note_due(self, recent: list[Sample]) -> None:
        if self.note is None or recent[-1].t < self.note[1] + self.tuning.window_s - 1e-9:
            return
        label, _ = self.note
        self.note = None
        self._add(take_reading(recent, label, self.tuning.window_s, self.hand, kind="note"))

    def _pull(self, recent: list[Sample]) -> None:
        plan = self.plan
        held = plan.feed(recent)
        if held is not None:
            label = f"{_sign(held['sign'])}{held['axis']} {held['newtons']:g}"
            self._add(
                take_reading(
                    recent, label, self.tuning.window_s, plan.hand, kind="pull", auto=True, **held
                )
            )
            if plan.forces:
                self.out(f"   now on to {plan.forces[0]:g} N, without easing off")
            else:
                self.out("   all forces read: let go slowly")
        elif plan.expired(recent[-1].t):
            left = ", ".join(f"{f:g}" for f in plan.forces)
            self.out(f"   nothing held for {self.tuning.pull_timeout_s:g} s: {left} N dropped")
            plan.forces.clear()
        if not plan.forces:
            self.plan = None
            self.nudges.rebase()  # where the arm comes to rest next is a new start, not a nudge

    def _add(self, reading: dict) -> None:
        self.readings.append(reading)
        self.out(reading_line(len(self.readings), reading))
