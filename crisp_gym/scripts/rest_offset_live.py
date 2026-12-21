#!/usr/bin/env python3
"""On the robot: hold the command where the arm is and read where it sits against it.

The live counterpart of `rest_offset.py` (RUN_SHEETS sheet 24). It starts the
arm the way the streamed-teleop recorder starts every episode: home to the env
config's `open_pose` (no noise; `--home none` stays where the arm is, e.g. where
a press starts), then `env.reset()`, which sets the command at the arm's
measured pose and switches on the Cartesian impedance controller. Nothing
commands the arm after that: the command stays where it was set.

What it prints, command − measured in the base frame, mm (the sign of
`rest_offset.py`; the recordings rest at about x −5.7 mm):

* the first seconds after the controller took over: does the arm move off a
  command set at its own pose? With the env's `ext_torque` sensor, also the
  external joint torques then, hands off.
* readings, taken so that nobody types while holding the arm (how is in
  `rest_offset_readings.py`, beside this file): a nudge is read once the arm
  has come to rest and is named after where it came back from; for pulls with
  a scale the forces are typed first ("5 10 15") and each hold is read; a
  typed note is read a few seconds after Enter; Enter alone reads at once.
* at the end (q, Ctrl-D or Ctrl-C), from `rest_offset_summary.py`: per axis,
  every rest with the hands off and the friction band they bound; per pull
  direction, the stiffness from force against displacement; per axis pulled
  both ways, the steady force and the friction in N.

`--record DIR` keeps each run in a new folder of its own under DIR: the log of
everything printed, the report (readings, what was typed and when, the
summary) and every sample (`samples.csv`), each written as it goes, so Ctrl-C
loses nothing and no run overwrites another. It moves the robot only to home
it, as the recorder does before every episode. It needs ROS and crisp_py;
`--help` works without.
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

import rest_offset_readings as rr  # beside this file
import rest_offset_summary as rs  # beside this file

AXES = rr.AXES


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
            "     push the gripper about 3 cm along an axis, let it come back slowly under your",
            "     hand until it stops pulling, and let go; once the arm has been still for"
            f" {tuning.settle_s:g} s",
            "     it is read and named after where it came back from (+x, -y, ...)",
            "     5 10 15        forces for a pull with the scale, typed first (+x 5 10 15 fixes",
            f"                    the direction): pull slowly to each, hold still {tuning.pull_hold_s:g} s",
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
    keep: Callable | None = None,
    typed: list | None = None,
) -> list:
    """Sample until q or the end of input; readings come from the motion and from typed lines.

    `poll_line()` waits up to one sample period and returns None when nothing
    was typed, the line (with its newline) when one was, and "" at the end of
    input, as `readline` does. Readings are appended to `readings`, so the ones
    taken survive an interruption; `keep` gets every sample, and `typed` each
    line with the time of the sample before it.
    """
    loop = rr.Loop(tuning, readings, out, hand, history)
    while True:
        sample = rr.Sample.of(now(), read_state())
        if keep is not None:
            keep(sample)
        loop.tick(sample)
        line = poll_line()
        if line is None:
            continue
        if line and typed is not None:
            typed.append({"t_s": sample.t, "text": line.strip()})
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


def session(
    env,  # noqa: ANN001
    args: argparse.Namespace,
    *,
    poll_line: Callable,
    now: Callable,
    sleep: Callable,
    out: Callable = print,
    keep: Callable | None = None,
) -> dict:
    """Home, set the command at the arm's pose, watch the first seconds, then take readings."""
    from crisp_gym.config.home import home_for_env

    tuning = tuning_from(args)
    report = {"env": args.follower_config, "home": args.home, "tuning": dataclasses.asdict(tuning)}
    report.update(readings=[], typed=[])
    env.wait_until_ready()
    if args.home != "none":
        out(f"   homing to {args.home}, the recorder's start pose")
        env.home(home_config=home_for_env(env, args.home, noise=0.0))
    env.reset()  # the command at the arm's pose, then the impedance controller: an episode's start
    read_state = state_reader(env, getattr(args, "torque_sensor", "ext_torque"))
    out(f"   watching {args.watch_s:g} s: do not touch the arm")
    samples = rs.watch(read_state, now, sleep, args.watch_s, 1.0 / args.rate, keep)
    hand = rr.HandGauge.from_samples(samples, tuning.hand_nm)
    report["after_switch"] = rs.watch_summary(samples)
    report["after_switch"]["at_rest"] = rr.take_reading(samples, "hands off", 1.0, kind="note")
    out(rs.describe_watch(report["after_switch"]))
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
            keep=keep,
            typed=report["typed"],
        )
    except KeyboardInterrupt:
        out("   interrupted: the readings so far")
    report["rests"] = rs.rest_summary(report["readings"], report["after_switch"])
    report["pulls"] = rs.pull_summary(report["readings"])
    out(rs.describe_summary(report))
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


def _cells(values, count: int, digits: int) -> list[str]:  # noqa: ANN001
    """`count` CSV cells for `values`, blank where there is none."""
    given = [] if values is None else [f"{v:.{digits}f}" for v in values][:count]
    return given + [""] * (count - len(given))


class SampleLog:
    """Every sample to a CSV file as it is taken; a file already there is never overwritten.

    The columns: the time (s, the clock of the readings' t_s), the TCP and the
    command (base frame, m), the gap (command − measured, mm), the joint angles
    (rad) and the external joint torques (Nm), blank where there are none.
    """

    def __init__(self, path: str):
        """`path`: a new CSV file, its folder made."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "x", buffering=1, encoding="utf-8")  # noqa: SIM115
        self.joints: tuple[int, int] | None = None  # columns for the joint angles and torques

    def __call__(self, sample: rr.Sample) -> None:
        """Write one sample (the header first)."""
        if self.joints is None:
            self.joints = tuple(7 if v is None else len(v) for v in (sample.q, sample.tau))
            header = ["t_s"] + [f"{what}_{ax}_m" for what in ("measured", "command") for ax in AXES]
            header += [f"gap_{ax}_mm" for ax in AXES]
            header += [f"q{i + 1}_rad" for i in range(self.joints[0])]
            header += [f"tau{i + 1}_nm" for i in range(self.joints[1])]
            self.file.write(",".join(header) + "\n")
        row = [f"{sample.t:.6f}", *_cells(sample.measured, 3, 6), *_cells(sample.command, 3, 6)]
        row += _cells(sample.gap_mm, 3, 3) + _cells(sample.q, self.joints[0], 5)
        row += _cells(sample.tau, self.joints[1], 3)
        self.file.write(",".join(row) + "\n")

    def close(self) -> None:
        """Close the file."""
        self.file.close()


def new_folder(base: str) -> Path:
    """A folder under `base` named by the date and time, never one already there."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    folder, n = Path(base) / stamp, 1
    while folder.exists():
        n += 1
        folder = Path(base) / f"{stamp}_{n}"
    folder.mkdir(parents=True)
    return folder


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
        ("--hand-nm", 2.0, "at a rest, an external torque change over this means a hand"),
        ("--pull-hand-nm", 0.5, "a pull is on: a change over this from when forces were typed"),
    ]
    for flag, default, text in numbers:
        parser.add_argument(flag, type=float, default=default, help=f"{text} (default {default:g})")
    parser.add_argument(
        "--record",
        help="keep this run in a new folder under this one, named by the date and time: "
        "log.txt, report.json and samples.csv (every sample), each written as it goes",
    )
    parser.add_argument("--log", help="copy everything printed here as it goes (appended)")
    parser.add_argument("--json", help="also write the readings and the summary here")
    parser.add_argument("--samples", help="write every sample to this new CSV file as it goes")
    return parser.parse_args(argv)


def write_report(report: dict, path: str, out: Callable) -> None:
    """The report as JSON, its folder made."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2))
    out(f"wrote {path}")


def main(argv: list[str] | None = None) -> int:
    """Run a session on the robot, then write the report."""
    args = parse_args(argv)
    folder = new_folder(args.record) if args.record else None
    if folder is not None:
        args.log = args.log or str(folder / "log.txt")
        args.json = args.json or str(folder / "report.json")
        args.samples = args.samples or str(folder / "samples.csv")
    out = Output(args.log)
    out(f"== rest_offset_live {time.strftime('%Y-%m-%d %H:%M:%S')}  {args.follower_config}")
    if folder is not None:
        out(f"   recording into {folder}: log.txt, report.json, samples.csv")
    keep = SampleLog(args.samples) if args.samples else None
    from crisp_gym.envs.manipulator_env import make_env  # ROS from here on

    overrides = {} if args.with_cameras else {"camera_configs": []}
    env = make_env(
        env_type=args.follower_config,
        control_type="cartesian",
        namespace=args.follower_namespace,
        **overrides,
    )
    report = None
    started = {"wall": time.strftime("%Y-%m-%d %H:%M:%S"), "t_s": time.monotonic()}
    try:
        period = 1.0 / args.rate
        report = session(
            env,
            args,
            poll_line=stdin_poller(period),
            now=time.monotonic,
            sleep=time.sleep,
            out=out,
            keep=keep,
        )
        report["started"] = started  # the clock every t_s is on, against the wall clock
    finally:
        if report is not None and args.json:
            write_report(report, args.json, out)
        if keep is not None:
            keep.close()
        env.close()
        import rclpy  # as the recorder ends

        if rclpy.ok():
            rclpy.shutdown()
        out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
