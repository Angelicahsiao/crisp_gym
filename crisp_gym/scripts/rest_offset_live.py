#!/usr/bin/env python3
"""On the robot: hold the command at home and read where the arm sits against it.

The live counterpart of `rest_offset.py` (RUN_SHEETS sheet 24). It starts the
arm the way the streamed-teleop recorder starts every episode: home to the env
config's `open_pose` (no noise), then `env.reset()`, which sets the command at
the arm's measured pose and switches on the Cartesian impedance controller.
Nothing commands the arm after that: the command stays where it was set.

What it prints, command − measured in the base frame, mm (the sign of
`rest_offset.py`; the recordings rest at about x −5.7 mm):

* the first seconds after the controller took over: does the arm move off a
  command set at its own pose?
* a live line every second, and a reading each time Enter is pressed (the
  median over the last second), under the label typed before it:
    +x, -x, +y, ...   after a nudge along that axis, once the arm is still
    +x 5, -x 10, ...  while holding a pull along that axis with a scale, in N
    anything else     a note, e.g. "cables held"
* at the end (q or Ctrl-D): for each axis nudged both ways, the steady part
  (the midpoint) and the friction band (half the distance between the two);
  for each pull direction, the stiffness from force against displacement; for
  each axis pulled both ways, the steady force and the friction in N.

It moves the robot only to home it, as the recorder does before every
episode. It needs ROS and crisp_py; `--help` works without them.
"""

from __future__ import annotations

import argparse
import json
import re
import select
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

AXES = ("x", "y", "z")
MARKS_S = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)  # the first seconds are shown at these times
MOVING_MM_S = 2.0  # a reading taken while the TCP drifts faster than this is flagged
LABEL = re.compile(r"^([+-])([xyz])(?:\s*(\d+(?:\.\d*)?)\s*n?)?$", re.IGNORECASE)
READY = """   ready: the command is held where it was set. For a reading, type a label, then Enter:
     +x, -x, +y, -y, +z, -z   after a nudge along that axis, once the arm is still
     +x 5, -x 10, ...         while holding a pull along that axis with the scale, in N
     anything else            a note (e.g. cables held); Enter alone is a plain reading
     q, or Ctrl-D             end, with a summary"""


@dataclass
class Sample:
    """One look at the arm: when, where the TCP is, where it is told to be."""

    t: float  # s
    measured: np.ndarray  # TCP position, base frame, m
    command: np.ndarray  # commanded position, base frame, m

    @property
    def gap_mm(self) -> np.ndarray:
        """Command − measured, base frame, mm."""
        return (self.command - self.measured) * 1000.0


def _by_axis(values) -> dict:  # noqa: ANN001
    return {ax: float(v) for ax, v in zip(AXES, values, strict=True)}


def parse_label(text: str) -> dict:
    """What a typed label asks for: a nudge, a pull with its force, or a note."""
    found = LABEL.match(text.strip().replace("−", "-"))
    if found is None:
        return {"kind": "note"}
    sign = 1 if found.group(1) == "+" else -1
    axis = found.group(2).lower()
    if found.group(3) is None:
        return {"kind": "nudge", "axis": axis, "sign": sign}
    return {"kind": "pull", "axis": axis, "sign": sign, "newtons": float(found.group(3))}


def _window(samples: list[Sample], window_s: float) -> list[Sample]:
    end = samples[-1].t
    return [s for s in samples if s.t >= end - window_s - 1e-9]


def _drift_mm_s(recent: list[Sample]) -> float:
    """How fast the TCP drifted over `recent`, mm/s (0 for a single sample)."""
    duration = recent[-1].t - recent[0].t
    if duration <= 0:
        return 0.0
    return float(np.linalg.norm(recent[-1].measured - recent[0].measured) * 1000.0 / duration)


def take_reading(samples: list[Sample], label: str, window_s: float) -> dict:
    """The median gap over the last `window_s` seconds, under `label`."""
    recent = _window(samples, window_s)
    gaps = np.array([s.gap_mm for s in recent])
    spread = np.percentile(gaps, 90, axis=0) - np.percentile(gaps, 10, axis=0)
    return {
        "label": label.strip(),
        **parse_label(label),
        "t_s": float(recent[-1].t),
        "samples": len(recent),
        "gap_mm": _by_axis(np.median(gaps, axis=0)),
        "spread_mm": float(spread.max()),
        "drift_mm_s": _drift_mm_s(recent),
    }


def watch(
    read_pose: Callable, now: Callable, sleep: Callable, seconds: float, period_s: float
) -> list[Sample]:
    """Sample the arm for `seconds` (at least once); returns the samples."""
    samples: list[Sample] = []
    start = now()
    while True:
        measured, command = read_pose()
        samples.append(Sample(now(), np.array(measured, float), np.array(command, float)))
        if samples[-1].t - start >= seconds:
            return samples
        sleep(period_s)


def watch_summary(samples: list[Sample], marks: tuple = MARKS_S) -> dict:
    """The gap at each mark after the first sample, and how far the TCP and the command moved."""
    t0, duration = samples[0].t, samples[-1].t - samples[0].t
    times = [m for m in marks if m <= duration + 1e-9]
    if duration > times[-1] + 0.05:
        times.append(duration)
    rows = []
    for mark in times:
        nearest = min(samples, key=lambda s: abs(s.t - t0 - mark))
        rows.append({"t_s": float(mark), "gap_mm": _by_axis(nearest.gap_mm)})
    moved = (samples[-1].measured - samples[0].measured) * 1000.0
    command_moved = np.linalg.norm(samples[-1].command - samples[0].command) * 1000.0
    return {
        "marks": rows,
        "tcp_moved_mm": _by_axis(moved),
        "command_moved_mm": float(command_moved),
    }


def nudge_summary(readings: list[dict]) -> dict:
    """For each axis nudged both ways: the steady part and the friction band, mm.

    After a nudge along +axis the arm comes back, and static friction stops it
    on the + side of where the steady force alone would hold it; after a nudge
    along −axis, on the − side. The midpoint is the steady part, half the
    distance between them the friction band. In command − measured the + side
    reads lower, so `overshot` marks an arm that came back past the middle,
    which friction cannot do (let go more gently).
    """
    out = {}
    for axis in AXES:
        sides = {
            sign: [
                r["gap_mm"][axis]
                for r in readings
                if r["kind"] == "nudge" and r["axis"] == axis and r["sign"] == sign
            ]
            for sign in (1, -1)
        }
        if not sides[1] or not sides[-1]:
            continue
        plus, minus = float(np.mean(sides[1])), float(np.mean(sides[-1]))
        out[axis] = {
            "after_plus_mm": plus,
            "after_minus_mm": minus,
            "nudges": [len(sides[1]), len(sides[-1])],
            "steady_mm": (plus + minus) / 2,
            "band_mm": abs(minus - plus) / 2,
            "overshot": plus > minus,
        }
    return out


def pull_summary(readings: list[dict]) -> dict:
    """The stiffness per pull direction; the steady force and friction per axis pulled both ways.

    Pulled slowly outward along d with force P, the arm stops where
    P = K·s + F0, s being its displacement along d from the command. Friction
    F_f opposes the motion and the steady force F_st pushes along +axis, so
    F0 = F_f − F_st pulling along +axis and F_f + F_st along −axis.
    """
    points: dict[str, list] = {}
    for r in readings:
        if r["kind"] != "pull":
            continue
        key = ("+" if r["sign"] > 0 else "-") + r["axis"]
        along_mm = -r["sign"] * r["gap_mm"][r["axis"]]
        points.setdefault(key, []).append((r["newtons"], along_mm))
    directions = {}
    for key, pts in points.items():
        force = np.array([p[0] for p in pts])
        along_m = np.array([p[1] for p in pts]) / 1000.0
        if np.unique(force).size < 2:
            continue
        fit = {"readings": len(pts), "stiffness_n_m": None, "at_zero_n": None}
        if np.ptp(along_m) >= 1e-4:  # it moved at least 0.1 mm between the forces
            stiffness, at_zero = np.polyfit(along_m, force, 1)
            fit.update(stiffness_n_m=float(stiffness), at_zero_n=float(at_zero))
        directions[key] = fit
    axes = {}
    for axis in AXES:
        plus, minus = directions.get("+" + axis), directions.get("-" + axis)
        if plus is None or minus is None or None in (plus["at_zero_n"], minus["at_zero_n"]):
            continue
        axes[axis] = {
            "steady_force_n": (minus["at_zero_n"] - plus["at_zero_n"]) / 2,  # along +axis
            "friction_n": (minus["at_zero_n"] + plus["at_zero_n"]) / 2,
            "stiffness_n_m": (plus["stiffness_n_m"] + minus["stiffness_n_m"]) / 2,
        }
    return {"directions": directions, "axes": axes}


def _gaps(gap: dict) -> str:
    return "  ".join(f"{ax} {gap[ax]:7.2f}" for ax in AXES)


def live_line(samples: list[Sample], window_s: float) -> str:
    """The median gap over the last window and the TCP's drift, on one line."""
    recent = _window(samples, window_s)
    gap = _by_axis(np.median([s.gap_mm for s in recent], axis=0))
    return f"   live      {_gaps(gap)} mm   drift {_drift_mm_s(recent):.1f} mm/s"


def reading_line(number: int, r: dict) -> str:
    """One reading, as printed when Enter is pressed."""
    kind = {"nudge": "nudge", "note": "note"}.get(r["kind"], f"pull {r.get('newtons', 0):g} N")
    line = (
        f'   reading {number} "{r["label"]}" ({kind}): {_gaps(r["gap_mm"])} mm'
        f"   spread {r['spread_mm']:.2f} mm   drift {r['drift_mm_s']:.1f} mm/s"
    )
    if r["drift_mm_s"] > MOVING_MM_S:
        line += "\n      the arm was still moving: take it again once it is still"
    return line


def describe_watch(w: dict) -> str:
    """The first seconds after the controller took over."""
    lines = [
        "   after the controller took over, command − measured, base frame, mm:",
        "        t s        x        y        z",
    ]
    for row in w["marks"]:
        g = row["gap_mm"]
        lines.append(f"     {row['t_s']:6.2f}  {g['x']:7.2f}  {g['y']:7.2f}  {g['z']:7.2f}")
    m = w["tcp_moved_mm"]
    lines.append(
        f"   the TCP moved {m['x']:+.2f} / {m['y']:+.2f} / {m['z']:+.2f} mm (x / y / z); "
        f"the command moved {w['command_moved_mm']:.2f} mm"
    )
    return "\n".join(lines)


def describe_summary(report: dict) -> str:
    """The nudges and the pulls, summed up."""
    nudges, pulls = report["nudges"], report["pulls"]
    lines = [f"== {len(report['readings'])} reading(s)"]
    if nudges:
        lines.append("   nudged both ways (steady part = midpoint, band = half the distance), mm:")
    for axis, n in nudges.items():
        lines.append(
            f"     {axis}   after +{axis} {n['after_plus_mm']:7.2f} ({n['nudges'][0]})"
            f"   after -{axis} {n['after_minus_mm']:7.2f} ({n['nudges'][1]})"
            f"   steady {n['steady_mm']:7.2f}   band {n['band_mm']:5.2f}"
            + ("   OVERSHOT: the + side reads higher" if n["overshot"] else "")
        )
    if pulls["directions"]:
        lines.append("   pulled with the scale (force against displacement along the pull):")
    for key, f in pulls["directions"].items():
        if f["stiffness_n_m"] is None:
            lines.append(f"     {key}   {f['readings']} readings   did not move between the forces")
            continue
        lines.append(
            f"     {key}   {f['readings']} readings   {f['stiffness_n_m']:6.0f} N/m"
            f"   {f['at_zero_n']:+.2f} N at zero displacement"
        )
    for axis, a in pulls["axes"].items():
        lines.append(
            f"     {axis} both ways: steady force along +{axis} {a['steady_force_n']:+.2f} N,"
            f" friction {a['friction_n']:.2f} N, {a['stiffness_n_m']:.0f} N/m"
        )
        if axis in nudges:
            force = -nudges[axis]["steady_mm"] / 1000.0 * a["stiffness_n_m"]
            lines.append(f"     {axis}: the nudges' steady part at that stiffness: {force:+.2f} N")
    if len(lines) == 1:
        lines.append("   no axis nudged both ways, no direction pulled at two forces")
    return "\n".join(lines)


def run(
    read_pose: Callable,
    poll_line: Callable,
    now: Callable,
    readings: list,
    *,
    window_s: float,
    print_every_s: float,
    out: Callable = print,
) -> list:
    """Sample until q or the end of input; take a reading for every line typed.

    `poll_line()` waits up to one sample period and returns None when nothing
    was typed, the line (with its newline) when one was, and "" at the end of
    input, as `readline` does. Readings are appended to `readings`, so the ones
    taken survive an interruption.
    """
    keep_s = max(5.0, 2 * window_s)
    samples: deque[Sample] = deque()
    last_print = None
    while True:
        measured, command = read_pose()
        sample = Sample(now(), np.array(measured, float), np.array(command, float))
        samples.append(sample)
        while samples[0].t < sample.t - keep_s:
            samples.popleft()
        if print_every_s > 0 and (last_print is None or sample.t - last_print >= print_every_s):
            out(live_line(list(samples), window_s))
            last_print = sample.t
        line = poll_line()
        if line is None:
            continue
        if line == "" or line.strip().lower() in ("q", "quit", "exit"):
            return readings
        readings.append(take_reading(list(samples), line, window_s))
        out(reading_line(len(readings), readings[-1]))


def session(env, args, *, poll_line: Callable, now: Callable, sleep: Callable, out=print) -> dict:  # noqa: ANN001
    """Home, set the command at the arm's pose, watch the first seconds, then take readings."""
    from crisp_gym.config.home import home_for_env

    report = {"env": args.follower_config, "home": args.home, "readings": []}
    env.wait_until_ready()
    if args.home != "none":
        out(f"   homing to {args.home}, the recorder's start pose")
        env.home(home_config=home_for_env(env, args.home, noise=0.0))
    env.reset()  # the command at the arm's pose, then the impedance controller: an episode's start

    def read_pose() -> tuple:
        return env.robot.end_effector_pose.position, env.robot.target_pose.position

    out(f"   watching {args.watch_s:g} s: do not touch the arm")
    samples = watch(read_pose, now, sleep, args.watch_s, 1.0 / args.rate)
    report["after_switch"] = watch_summary(samples)
    out(describe_watch(report["after_switch"]))
    out(READY)
    try:
        run(
            read_pose,
            poll_line,
            now,
            report["readings"],
            window_s=args.window_s,
            print_every_s=args.print_every_s,
            out=out,
        )
    except KeyboardInterrupt:
        out("   interrupted: the readings so far")
    report["nudges"] = nudge_summary(report["readings"])
    report["pulls"] = pull_summary(report["readings"])
    out(describe_summary(report))
    return report


def stdin_poller(period_s: float) -> Callable:
    """Wait up to `period_s` for a typed line: None if none came, "" at the end of input."""

    def poll() -> str | None:
        ready, _, _ = select.select([sys.stdin], [], [], period_s)
        return sys.stdin.readline() if ready else None

    return poll


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(
        description="On the robot: home, hold the command where the arm is (as every recorded "
        "episode starts), and read command − measured while you nudge or pull the gripper "
        "(RUN_SHEETS sheet 24). Moves the arm only to home it."
    )
    parser.add_argument(
        "--follower-config",
        default="dric_franka_oakw_umi",
        help="the env config you record with (default: the recorder's, dric_franka_oakw_umi)",
    )
    parser.add_argument("--follower-namespace", default="", help="the robot's ROS namespace")
    parser.add_argument(
        "--home",
        default="open_pose",
        help="a named home pose of the env config, or 'none' to hold wherever the arm is "
        "(default: open_pose, where the recorder starts every episode)",
    )
    parser.add_argument(
        "--with-cameras",
        action="store_true",
        help="start the env's cameras too (not needed; without them it does not wait for them)",
    )
    parser.add_argument(
        "--watch-s", type=float, default=3.0, help="seconds watched after the controller takes over"
    )
    parser.add_argument(
        "--window-s", type=float, default=1.0, help="a reading is the median over this many seconds"
    )
    parser.add_argument("--rate", type=float, default=30.0, help="samples per second")
    parser.add_argument(
        "--print-every-s", type=float, default=1.0, help="a live line this often (0: never)"
    )
    parser.add_argument("--json", help="also write the readings and the summary here")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run a session on the robot, then write the report."""
    args = parse_args(argv)
    from crisp_gym.envs.manipulator_env import make_env  # ROS from here on

    overrides = {} if args.with_cameras else {"camera_configs": []}
    env = make_env(
        env_type=args.follower_config,
        control_type="cartesian",
        namespace=args.follower_namespace,
        **overrides,
    )
    try:
        period = 1.0 / args.rate
        report = session(
            env, args, poll_line=stdin_poller(period), now=time.monotonic, sleep=time.sleep
        )
    finally:
        env.close()
        import rclpy  # as the recorder ends

        if rclpy.ok():
            rclpy.shutdown()
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
