"""What push_cap_live.py makes of the arm held under the push cap: holds, scale readings, the level.

What it is: the readings of RUN_SHEETS sheet 32 (ROADMAP F3, the robot check of
the push cap). Runs on: the robot PC, inside push_cap_live.py; nothing here needs
ROS. Imports: numpy, and audit_command_residual.py beside it (the FR3
Jacobian). Tested by: tests/test_push_cap_live.py.

Along the fingertips (the measured TCP's z, as the push cap measures it), mm:

* back: how far the arm sits behind the command it holds (held - measured), how
  far a hand or the scale has pulled it. At rest at home the Franka sits 4 to
  18 mm ahead of its command (RUN_SHEETS sheet 24), so back is negative there.
* lead: how far the command sent sits ahead of the arm (sent - measured), what
  the controller pushes with. The cap holds it to the cap.
* push: the force along the fingertips from the joint torques, their level at
  rest (hands off, after the controller took over) removed; the sign of
  inspect_tactile.arm_force: positive is the arm pulling toward its command,
  against the scale.

A hold: the arm still for `hold_s` (no axis spans more than `still_mm`), at
least `move_mm` from where it rests. It is read once (medians over `window_s`)
and printed; the number typed next is the scale's reading for it, in N or with
kg. Another number replaces it, and `-` says there was none. The next hold needs
the arm `move_mm` away from this one first, or back at rest.

The summary: the holds the cap did not reach give the stiffness from the scale
and the push at no lead (a line through them); the holds past the cap give the
level the cap holds, beside what the line gives there; every hold with both
gives how far the joint torques read from the scale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import audit_command_residual as audit  # beside this file
import numpy as np

G = 9.81  # m/s²: a scale reading in kg to N
MIN_SIGMA = 0.03  # the Jacobian's smallest singular value under which the push is noise
FORCE = re.compile(r"^(\d+(?:\.\d*)?)\s*(n|kg)?$", re.IGNORECASE)
LINE_AT_MM = (20, 30, 40)  # the leads the summary gives the line's force at (sheet 32's caps)


@dataclass
class Settings:
    """How holds are read; push_cap_live.py fills it from the command line."""

    hold_s: float = 1.5  # a hold: the arm still this long
    still_mm: float = 0.6  # still: no axis spans more than this
    move_mm: float = 3.0  # held: this far from rest; the next hold, this far from the last
    window_s: float = 1.0  # a hold's numbers are medians over this long
    print_every_s: float = 1.0  # a live line this often while the arm is away from rest (0: never)
    quiet_s: float = 10.0  # and this often at rest


@dataclass
class Sample:
    """One tick: where the arm is, the command held and the one sent, and the push."""

    t: float
    measured: np.ndarray  # m, base frame
    z: np.ndarray  # the measured TCP's z: where the fingertips point
    sent: np.ndarray  # m, the command sent this tick
    hold: np.ndarray  # m, the command held
    cut: bool  # the cap pulled the command back this tick
    q: np.ndarray | None = None
    tau: np.ndarray | None = None
    push_n: float | None = None
    good: bool | None = None

    @property
    def back_mm(self) -> float:
        """How far the arm sits behind the held command along the fingertips."""
        return float((self.hold - self.measured) @ self.z * 1e3)

    @property
    def lead_mm(self) -> float:
        """How far the command sent sits ahead of the arm along the fingertips."""
        return float((self.sent - self.measured) @ self.z * 1e3)


def _array(values) -> np.ndarray | None:  # noqa: ANN001
    return None if values is None else np.asarray(values, dtype=np.float64)


def push_along_fingertips(q, tau, rest, position, matrix) -> tuple[float, bool]:  # noqa: ANN001
    """The push along the fingertips from the joint torques less `rest`; whether J is good."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = matrix, position
    dtau = np.asarray(tau, dtype=np.float64) - np.asarray(rest, dtype=np.float64)
    wrench, sigma = audit.tcp_wrench_from_joint_torque(_array(q)[None], dtau[None], T[None])
    return float(wrench[0, 2]), bool(sigma[0] > MIN_SIGMA)


def sample_of(t: float, state: tuple, hold, cut: bool, rest=None) -> Sample:  # noqa: ANN001
    """A Sample from push_cap_live's `read_state()`: TCP position and matrix, sent, q, tau."""
    position, matrix, sent, q, tau = state
    matrix = np.asarray(matrix, dtype=np.float64)
    s = Sample(t, _array(position), matrix[:, 2], _array(sent), _array(hold), bool(cut))
    s.q, s.tau = _array(q), _array(tau)
    if rest is not None and s.q is not None and s.tau is not None:
        s.push_n, s.good = push_along_fingertips(s.q, s.tau, rest, s.measured, matrix)
    return s


def _window(samples: list[Sample], seconds: float) -> list[Sample]:
    end = samples[-1].t
    return [s for s in samples if s.t >= end - seconds - 1e-9]


def _still(samples: list[Sample], seconds: float, span_mm: float) -> bool:
    """Still for `seconds`: the history is that long and no axis spans more than span_mm."""
    if not samples or samples[-1].t - samples[0].t < seconds - 1e-9:
        return False
    position = np.array([s.measured for s in _window(samples, seconds)]) * 1e3
    return bool((position.max(axis=0) - position.min(axis=0)).max() <= span_mm)


def at_rest(samples: list[Sample], window_s: float) -> dict:
    """Where the arm rests against its command, hands off: medians over the last window_s."""
    recent = _window(samples, window_s)
    tau = [s.tau for s in recent if s.tau is not None]
    return {
        "measured_m": np.median([s.measured for s in recent], axis=0).tolist(),
        "back_mm": float(np.median([s.back_mm for s in recent])),
        "lead_mm": float(np.median([s.lead_mm for s in recent])),
        "tau_nm": np.median(tau, axis=0).tolist() if tau else None,
    }


def take_reading(samples: list[Sample]) -> dict:
    """A hold's numbers: medians over the samples, and how often the cap cut."""
    pushes = [s.push_n for s in samples if s.push_n is not None]
    goods = [s.good for s in samples if s.good is not None]
    share = float(np.mean([s.cut for s in samples]))
    return {
        "t_s": samples[-1].t,
        "back_mm": float(np.median([s.back_mm for s in samples])),
        "lead_mm": float(np.median([s.lead_mm for s in samples])),
        "push_n": float(np.median(pushes)) if pushes else None,
        "good": bool(all(goods)) if goods else None,
        "cap_share": share,
        "capped": share >= 0.5,
        "scale_n": None,
    }


class HoldDetector:
    """Reads a hold once (the arm still, away from rest), then waits for the arm to move on."""

    def __init__(self, settings: Settings, rest_position) -> None:  # noqa: ANN001
        """`rest_position`: where the arm rests with hands off, m."""
        self.settings, self.rest = settings, np.asarray(rest_position, dtype=np.float64)
        self.last: np.ndarray | None = None  # where the last hold was read

    def feed(self, samples: list[Sample]) -> dict | None:
        """The reading of a hold that has just become one, else None."""
        s, now = self.settings, samples[-1]
        away = np.linalg.norm(now.measured - self.rest) * 1e3 >= s.move_mm
        if self.last is not None:
            if away and np.linalg.norm(now.measured - self.last) * 1e3 < s.move_mm:
                return None
            self.last = None
        if not away or not _still(samples, s.hold_s, s.still_mm):
            return None
        self.last = now.measured.copy()
        return take_reading(_window(samples, s.window_s))


def parse_line(text: str) -> dict:
    """A typed line: a scale reading (16.5, 16.5 N, 1.68kg), -, q, Enter alone, or a note."""
    text = text.strip()
    if text.lower() in ("q", "quit"):
        return {"kind": "end"}
    if not text:
        return {"kind": "now"}
    if text in ("-", "x"):
        return {"kind": "skip"}
    match = FORCE.match(text)
    if match:
        value, unit = float(match.group(1)), (match.group(2) or "n").lower()
        return {"kind": "force", "n": value * G if unit == "kg" else value}
    return {"kind": "note", "text": text}


def live_line(s: Sample) -> str:
    """The arm now, along the fingertips."""
    push = "" if s.push_n is None else f", push {s.push_n:.1f} N"
    cap = ", the cap acting" if s.cut else ""
    return f"   live: {s.back_mm:.1f} mm back, the command {s.lead_mm:.1f} mm ahead{push}{cap}"


def hold_line(r: dict) -> str:
    """A hold as it is read, and what to do next."""
    cap = " (the cap acting)" if r["capped"] else ""
    push = "" if r["push_n"] is None else f", the joint torques {r['push_n']:.1f} N"
    return (
        f"hold {r['n']}: {r['back_mm']:.1f} mm back, the command {r['lead_mm']:.1f} mm ahead"
        f"{cap}{push}: let go slowly, then type what the scale read (N, or 1.6kg)"
    )


class Loop:
    """Holds and typed lines, sample by sample; holds and notes are appended as they come."""

    def __init__(self, settings: Settings, rest_position, holds, notes, out, history=()):  # noqa: ANN001
        """`holds`, `notes`: lists to append to; `history`: the samples before, hands off."""
        self.settings, self.holds, self.notes = settings, holds, notes
        self.out: Callable = out
        self.detector = HoldDetector(settings, rest_position)
        self.rest = np.asarray(rest_position, dtype=np.float64)
        self.samples = list(history)
        self.keep_s = max(settings.hold_s, settings.window_s) + 1.0
        self.printed_t = -np.inf

    def tick(self, sample: Sample) -> None:
        """Take one sample: read a hold, or print a live line when one is due."""
        self.samples.append(sample)
        while self.samples[0].t < sample.t - self.keep_s:
            self.samples.pop(0)
        reading = self.detector.feed(self.samples)
        if reading is not None:
            reading["n"] = len(self.holds) + 1
            self.holds.append(reading)
            self.out(hold_line(reading))
            self.printed_t = sample.t
            return
        away = np.linalg.norm(sample.measured - self.rest) * 1e3 >= self.settings.move_mm
        every = self.settings.print_every_s if away else self.settings.quiet_s
        if every > 0 and sample.t - self.printed_t >= every:
            self.out(live_line(sample))
            self.printed_t = sample.t

    def typed(self, text: str) -> bool:
        """Act on a typed line; False ends the readings."""
        parsed, now = parse_line(text), self.samples[-1].t if self.samples else None
        kind = parsed["kind"]
        if kind == "end":
            return False
        if kind == "now":
            if self.samples:
                self.out(live_line(self.samples[-1]))
        elif kind == "note":
            self.notes.append({"t_s": now, "text": parsed["text"]})
            self.out(f"   note: {parsed['text']}")
        elif not self.holds:
            what = f"{parsed['n']:.1f} N" if kind == "force" else "-"
            self.out(
                f"   no hold to give {what} to: hold the arm still "
                f"{self.settings.hold_s:g} s first (kept as a note)"
            )
            self.notes.append({"t_s": now, "text": text.strip()})
        else:
            self._reading(self.holds[-1], parsed)
        return True

    def _reading(self, hold: dict, parsed: dict) -> None:
        was = hold["scale_n"]
        if parsed["kind"] == "skip":
            hold["scale_n"], hold["no_reading"] = None, True
            self.out(f"hold {hold['n']}: no scale reading")
            return
        hold["scale_n"] = parsed["n"]
        hold.pop("no_reading", None)
        again = "" if was is None else f" (was {was:.1f} N)"
        self.out(f"hold {hold['n']}: the scale {parsed['n']:.1f} N{again}")


def _spread(values: list[float]) -> dict | None:
    if not values:
        return None
    v = np.asarray(values, dtype=np.float64)
    return {
        "n": len(v),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def summary(holds: list[dict], cap_mm: float | None) -> dict:
    """The line under the cap, the level past it, and the joint torques against the scale."""
    read = [h for h in holds if h.get("scale_n") is not None]
    under = [h for h in read if not h["capped"]]
    over = [h for h in read if h["capped"]]
    line = {"n": len(under), "n_per_m": None, "at_zero_n": None, "at_mm": None}
    leads = [h["lead_mm"] / 1e3 for h in under]
    if len(under) >= 2 and np.ptp(leads) > 0:
        k, at_zero = np.polyfit(leads, [h["scale_n"] for h in under], 1)
        line.update(n_per_m=float(k), at_zero_n=float(at_zero))
        line["at_mm"] = {str(mm): float(at_zero + k * mm / 1e3) for mm in LINE_AT_MM}
    level = None
    if over:
        pushes = [h["push_n"] for h in over if h["push_n"] is not None]
        level = {
            **_spread([h["scale_n"] for h in over]),
            "lead_mm": float(np.median([h["lead_mm"] for h in over])),
            "push_n": float(np.median(pushes)) if pushes else None,
            "line_n": None,
        }
        level["scale_n"] = level.pop("median")
        if line["n_per_m"] is not None:
            level["line_n"] = line["at_zero_n"] + line["n_per_m"] * level["lead_mm"] / 1e3
    diffs = [h["push_n"] - h["scale_n"] for h in read if h["push_n"] is not None]
    return {
        "holds": len(holds),
        "with_scale": len(read),
        "cap_mm": cap_mm,
        "under_cap": line,
        "level": level,
        "torques_minus_scale_n": _spread(diffs),
    }


def describe(s: dict) -> list[str]:
    """The summary as lines."""
    cap_mm, u, lv, d = s["cap_mm"], s["under_cap"], s["level"], s["torques_minus_scale_n"]
    lines = [f"== {s['holds']} hold(s), {s['with_scale']} with a scale reading"]
    where = "with no cap" if cap_mm is None else f"under the cap ({cap_mm:g} mm)"
    if u["n_per_m"] is None:
        lines.append(
            f"   {where}: {u['n']} hold(s) read, too few for a line (2 at different leads)"
        )
    else:
        lines.append(
            f"   {where}: a line through the scale's readings: {u['n_per_m']:.0f} N/m and "
            f"{u['at_zero_n']:+.1f} N at no lead ({u['n']} holds)"
        )
        at = [f"{force:.1f} N at {mm} mm" for mm, force in u["at_mm"].items()]
        lines.append(f"   the line gives {', '.join(at)}")
    if cap_mm is None:
        lines.append("   no cap: no level to read")
    elif lv is None:
        lines.append(f"   past the cap: no hold read; pull back beyond {cap_mm:g} mm and hold")
    else:
        text = (
            f"   past the cap: the scale held {lv['scale_n']:.1f} N ({lv['min']:.1f} to "
            f"{lv['max']:.1f}, {lv['n']} holds) with the command {lv['lead_mm']:.1f} mm ahead"
        )
        if lv["line_n"] is not None:
            text += f"; the line under the cap gives {lv['line_n']:.1f} N there"
        lines.append(text)
    if d is None:
        lines.append("   the joint torques: nothing to compare (no external joint torques)")
    else:
        lines.append(
            f"   the joint torques read {d['median']:+.1f} N from the scale (median; "
            f"{d['min']:+.1f} to {d['max']:+.1f}, {d['n']} holds)"
        )
    return lines
