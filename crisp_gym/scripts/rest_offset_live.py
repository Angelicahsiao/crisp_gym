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
  command set at its own pose? With the env's `ext_torque` sensor, also the
  external joint torques then, hands off.
* readings, taken so that nobody types while holding the arm (how is in
  `rest_offset_readings.py`, beside this file): a nudge is read once the arm
  has come to rest and is named from the motion; for pulls with a scale the
  forces are typed first ("5 10 15") and each hold is read; a typed note is
  read a few seconds after Enter; Enter alone reads at once.
* at the end (q, Ctrl-D or Ctrl-C): for each axis nudged both ways, the steady
  part (the midpoint) and the friction band (half the distance between the
  two); for each pull direction, the stiffness from force against
  displacement; for each axis pulled both ways, the steady force and the
  friction in N.

`--log` copies everything printed to a file as it goes, so no `tee` is needed
and Ctrl-C loses nothing. It moves the robot only to home it, as the recorder
does before every episode. It needs ROS and crisp_py; `--help` works without.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import select
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import rest_offset_readings as rr  # beside this file

AXES = rr.AXES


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
    tau = w.get("at_rest", {}).get("ext_torque_nm")
    if tau is not None:
        lines.append(
            "   external joint torques then, hands off, Nm: " + " ".join(f"{v:+.2f}" for v in tau)
        )
    return "\n".join(lines)


def describe_summary(report: dict) -> str:
    """The nudges and the pulls, summed up."""
    nudges, pulls = report["nudges"], report["pulls"]
    lines = [f"== {len(report['readings'])} reading(s)"]
    moved = [r for r in report["readings"] if r.get("auto") and r["kind"] in ("nudge", "unclear")]
    if moved:
        unclear = sum(r["kind"] == "unclear" for r in moved)
        lines.append(f"   {len(moved)} nudge(s) read from the motion, {unclear} unclear (left out)")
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
    if not nudges and not pulls["directions"]:
        lines.append("   no axis nudged both ways, no direction pulled at two forces")
    return "\n".join(lines)


def ready_text(tuning: rr.Tuning, hand: rr.HandGauge) -> str:
    """What to do now, with the times the readings use."""
    if hand.baseline is None:
        hands = (
            "   no external torque sensor: let go at once after a nudge, or a hold reads as a rest"
        )
    else:
        hands = (
            f"   a hand on the arm shows as an external torque change over {tuning.hand_nm:g} Nm"
        )
    return "\n".join(
        [
            "   ready: the command is held where it was set. Nothing to type for nudges:",
            "     push the gripper about 1 cm along an axis and let go; once the arm has been",
            f"     still for {tuning.settle_s:g} s it is read and named from the motion (+x, -y, ...)",
            "     5 10 15        forces for a pull with the scale, typed first: pull slowly to",
            f"                    each, hold still {tuning.pull_hold_s:g} s until it is read",
            f"     anything else  a note (e.g. cables held), read {tuning.countdown_s:g} s after Enter",
            "     Enter alone    a reading now;   q, or Ctrl-D: end, with a summary",
            hands,
        ]
    )


def run(
    read_state: Callable,
    poll_line: Callable,
    now: Callable,
    readings: list,
    tuning: rr.Tuning,
    *,
    history: list = (),
    hand: rr.HandGauge | None = None,
    out: Callable = print,
) -> list:
    """Sample until q or the end of input; readings come from the motion and from typed lines.

    `poll_line()` waits up to one sample period and returns None when nothing
    was typed, the line (with its newline) when one was, and "" at the end of
    input, as `readline` does. Readings are appended to `readings`, so the ones
    taken survive an interruption.
    """
    loop = rr.Loop(tuning, readings, out, hand, history)
    while True:
        loop.tick(rr.Sample.of(now(), read_state()))
        line = poll_line()
        if line is None:
            continue
        if line == "" or not loop.typed(line):
            return readings


def state_reader(env, sensor_name: str) -> Callable:  # noqa: ANN001
    """`read_state()` for `env`: the TCP, the command, the joint angles, the torques.

    The torques are the external joint torques from the env's sensor of that
    name, or None if the env has none.
    """
    sensors = [
        s for s in getattr(env, "sensors", []) if getattr(s.config, "name", None) == sensor_name
    ]

    def read_state() -> tuple:
        tau = None
        if sensors:
            try:
                tau = sensors[0].value
            except ValueError:  # no message yet
                tau = None
        robot = env.robot
        return robot.end_effector_pose.position, robot.target_pose.position, robot.joint_values, tau

    return read_state


def tuning_from(args: argparse.Namespace) -> rr.Tuning:
    """The readings' settings from the command line, the defaults for any not on it."""
    fields = dataclasses.fields(rr.Tuning)
    return rr.Tuning(**{f.name: getattr(args, f.name) for f in fields if hasattr(args, f.name)})


def session(env, args, *, poll_line: Callable, now: Callable, sleep: Callable, out=print) -> dict:  # noqa: ANN001
    """Home, set the command at the arm's pose, watch the first seconds, then take readings."""
    from crisp_gym.config.home import home_for_env

    tuning = tuning_from(args)
    report = {"env": args.follower_config, "home": args.home, "readings": []}
    env.wait_until_ready()
    if args.home != "none":
        out(f"   homing to {args.home}, the recorder's start pose")
        env.home(home_config=home_for_env(env, args.home, noise=0.0))
    env.reset()  # the command at the arm's pose, then the impedance controller: an episode's start
    read_state = state_reader(env, getattr(args, "torque_sensor", "ext_torque"))
    out(f"   watching {args.watch_s:g} s: do not touch the arm")
    samples = rr.watch(read_state, now, sleep, args.watch_s, 1.0 / args.rate)
    hand = rr.HandGauge.from_samples(samples, tuning.hand_nm)
    report["after_switch"] = rr.watch_summary(samples)
    report["after_switch"]["at_rest"] = rr.take_reading(samples, "hands off", 1.0, kind="note")
    out(describe_watch(report["after_switch"]))
    out(ready_text(tuning, hand))
    try:
        run(
            read_state,
            poll_line,
            now,
            report["readings"],
            tuning,
            history=samples,
            hand=hand,
            out=out,
        )
    except KeyboardInterrupt:
        out("   interrupted: the readings so far")
    report["nudges"] = nudge_summary(report["readings"])
    report["pulls"] = pull_summary(report["readings"])
    out(describe_summary(report))
    return report


class Output:
    """print() that also copies every line to a log file as it goes.

    A terminal that goes away (Ctrl-C under `| tee` closes the pipe) stops the
    printing, not the log, so the readings, the summary and the JSON still get
    written.
    """

    def __init__(self, log_path: str | None = None, stream=None):  # noqa: ANN001
        """`log_path`: the file lines are appended to, its folder made (None: no log)."""
        self.stream = sys.stdout if stream is None else stream
        self.log = None
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.log = open(log_path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115

    def __call__(self, text: str) -> None:
        """Print `text` and log it."""
        if self.log is not None:
            self.log.write(text + "\n")
        if self.stream is None:
            return
        try:
            print(text, file=self.stream, flush=True)
        except BrokenPipeError:
            if self.stream is sys.stdout:  # so that Python's exit does not complain about it either
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            self.stream = None

    def close(self) -> None:
        """Close the log."""
        if self.log is not None:
            self.log.close()
            self.log = None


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
        "--torque-sensor",
        default="ext_torque",
        help="the env's sensor of external joint torques, which tells a hand on the arm",
    )
    numbers = [
        ("--watch-s", 3.0, "seconds watched after the controller takes over"),
        ("--window-s", 1.0, "a reading is the median over this many seconds"),
        ("--rate", 30.0, "samples per second"),
        ("--print-every-s", 1.0, "a live line at most this often while the arm moves (0: never)"),
        ("--quiet-s", 10.0, "and this often while it is still"),
        ("--settle-s", 1.5, "a nudge is read once the arm has been still this long"),
        ("--still-mm", 0.3, "still: no axis moves more than this"),
        ("--move-mm", 3.0, "a nudge moves the arm at least this far"),
        ("--pull-hold-s", 1.5, "a pull is read once held still this long"),
        ("--countdown-s", 3.0, "a typed note is read this long after Enter"),
        ("--hand-nm", 1.0, "an external torque change over this means a hand is on the arm"),
    ]
    for flag, default, text in numbers:
        parser.add_argument(flag, type=float, default=default, help=f"{text} (default {default:g})")
    parser.add_argument("--log", help="copy everything printed here as it goes (appended)")
    parser.add_argument("--json", help="also write the readings and the summary here")
    return parser.parse_args(argv)


def write_report(report: dict, path: str, out: Callable) -> None:
    """The report as JSON, its folder made."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2))
    out(f"wrote {path}")


def main(argv: list[str] | None = None) -> int:
    """Run a session on the robot, then write the report."""
    args = parse_args(argv)
    out = Output(args.log)
    out(f"== rest_offset_live {time.strftime('%Y-%m-%d %H:%M:%S')}  {args.follower_config}")
    from crisp_gym.envs.manipulator_env import make_env  # ROS from here on

    overrides = {} if args.with_cameras else {"camera_configs": []}
    env = make_env(
        env_type=args.follower_config,
        control_type="cartesian",
        namespace=args.follower_namespace,
        **overrides,
    )
    report = None
    try:
        period = 1.0 / args.rate
        report = session(
            env, args, poll_line=stdin_poller(period), now=time.monotonic, sleep=time.sleep, out=out
        )
    finally:
        if report is not None and args.json:
            write_report(report, args.json, out)
        env.close()
        import rclpy  # as the recorder ends

        if rclpy.ok():
            rclpy.shutdown()
        out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
