#!/usr/bin/env python3
"""On the robot: hold the command as the deploy env steps it, push cap on, and read a scale.

What it is: the robot check of the push cap (RUN_SHEETS sheet 32, ROADMAP F3
step 4). Runs on: the robot PC. Imports: numpy and scipy, push_cap_readings.py
and rest_offset_live.py beside it, and crisp_gym.util.safety at the top; ROS
(crisp_gym.envs, rclpy) only after parsing, so --help works without it.
Tested by: tests/test_push_cap_live.py.

It starts the arm as the recorder starts every episode: home to the env
config's `open_pose` (no noise; `--home none` stays where the arm is), then
`env.reset()`, which sets the command at the arm's measured pose and switches
on the Cartesian impedance controller. Then it holds that command, 15 times a
second, through what ManipulatorCartesianEnv.step does to a target, in its
order: the step limit against the command sent last (`--step-mm`,
`--step-deg`, the deploy envs' 30 mm and 5 deg), the push cap against the
measured fingertips (`--cap-mm`; 0 for none), the env's workspace box, then
`robot.set_target`. It calls those functions, not env.step, so the env files
on the robot PC need nothing new, and the command cannot drift as relative
actions would. The cap's own warning goes into the log.

You pull the gripper back along the fingertips with the luggage scale and hold
it still; once the arm has been still 1.5 s the hold is read and printed: how
far back the arm is, how far the command leads it, and the push from the
external joint torques (their level at rest, hands off, removed). Let go
slowly and type what the scale read: 16.5, 16.5 N or 1.68kg (how holds and
readings pair is in push_cap_readings.py). Under the cap the scale should
follow the lead at the controller's stiffness; past the cap it should level
off, and that level is the most the cap lets the arm push with.

At the end (q, Ctrl-D or Ctrl-C): the stiffness and the push at no lead from
the holds under the cap, the level past it, how far the joint torques read
from the scale, and how often the cap acted. `--record DIR` keeps each run in
a new folder under DIR: log.txt, report.json and samples.csv, each written as
it goes, so Ctrl-C loses nothing and no run overwrites another. The arm moves
on its own only to home; after that only a hand moves it, and the command
only ever moves back toward the arm. It needs ROS and crisp_py.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import push_cap_readings as pr  # noqa: E402 - beside this file
from rest_offset_live import Output, new_folder, stdin_poller, write_report  # noqa: E402

from crisp_gym.util.safety import PushLeadCap, limit_target_step  # noqa: E402

AXES = ("x", "y", "z")


def hold_step(robot, hold, cap: PushLeadCap, max_step_m, max_step_deg, box=None) -> bool:  # noqa: ANN001
    """Send `hold` as the deploy env sends a target: the step limit, the cap, the box.

    The step limit measures from the command sent last, as env.step does, so
    with the cap acting the command walks back toward the hold at most one
    step per tick and the cap trims it again. True if the cap cut this tick.
    """
    previous = robot.target_pose
    position, orientation, _, _ = limit_target_step(
        previous.position,
        previous.orientation,
        hold.position,
        hold.orientation,
        max_step_m,
        max_step_deg,
    )
    cuts = cap.cuts
    position = cap(position, robot)
    if box is not None:
        position = box(position)
    robot.set_target(pose=type(previous)(position=position, orientation=orientation))
    return cap.cuts > cuts


def state_reader(env, sensor_name: str) -> tuple[Callable, bool]:  # noqa: ANN001
    """`read_state()`: the TCP position and rotation matrix, the command, q, and the torques.

    The torques are the external joint torques from the env's sensor of that
    name, None if it has sent nothing yet. Also: whether the env has that sensor.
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
        pose = robot.end_effector_pose
        command = robot.target_pose.position
        return pose.position, pose.orientation.as_matrix(), command, robot.joint_values, tau

    return read_state, bool(sensors)


class _ToOut(logging.Handler):
    def __init__(self, out: Callable) -> None:
        super().__init__(logging.INFO)
        self.out = out

    def emit(self, record: logging.LogRecord) -> None:
        self.out(f"   {record.getMessage()}")


@contextmanager
def safety_messages_to(out: Callable) -> Iterator[None]:
    """The step limit's and the push cap's warnings go to `out` (and the log), not stderr."""
    logger = logging.getLogger("crisp_gym.util.safety")
    handler, propagate = _ToOut(out), logger.propagate
    logger.addHandler(handler)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.propagate = propagate


def settings_from(args: argparse.Namespace) -> pr.Settings:
    """The hold settings from the command line."""
    return pr.Settings(**{f.name: getattr(args, f.name) for f in dataclasses.fields(pr.Settings)})


def watch(step: Callable, sleep: Callable, seconds: float, period: float) -> list:
    """Hold the command `seconds`, hands off, and return the samples."""
    samples = [step()]
    while samples[-1].t - samples[0].t < seconds - 1e-9:
        sleep(period)
        samples.append(step())
    return samples


def ready_text(args: argparse.Namespace, rest: dict, z, torques: bool) -> str:  # noqa: ANN001
    """Where the arm rests, the cap, and what to do now."""
    ahead = -rest["back_mm"]
    side = "ahead of" if ahead >= 0 else "behind"
    cap = "no cap" if not args.cap_mm else f"the cap {args.cap_mm:g} mm"
    lines = [
        f"   the fingertips point along base ({z[0]:+.2f}, {z[1]:+.2f}, {z[2]:+.2f}): pull the "
        "opposite way",
        f"   at rest, hands off: the arm sits {abs(ahead):.1f} mm {side} the command along them",
        f"   ready: the command is held, {cap}, the step limit {args.step_mm:g} mm, "
        f"{args.step_deg:g} deg",
        "     pull the gripper back with the scale, slowly, to a place and hold it still: after "
        f"{args.hold_s:g} s",
        "     'hold N' prints; let it come back slowly, then type what the scale read:",
        "     16.5, 16.5 N or 1.68kg   the scale for the last hold (typed again: replaces it)",
        "     -                         no reading for the last hold",
        "     anything else a note;  Enter alone: where the arm is;  q or Ctrl-D: end, with a summary",
    ]
    if not torques:
        lines.append(f"   no external joint torques ('{args.torque_sensor}'): holds get no push")
    return "\n".join(lines)


def cap_line(cap: dict) -> str:
    """How often the cap acted."""
    if cap["mm"] is None:
        return "   no cap: the command stayed where it was set"
    return f"   the cap acted in {cap['cuts']} of {cap['steps']} steps (the cap: {cap['mm']:g} mm)"


def _start(env, args: argparse.Namespace, out: Callable):  # noqa: ANN001, ANN202
    """Home, then set the command at the arm's pose: an episode's start. The held pose."""
    from crisp_gym.config.home import home_for_env

    env.wait_until_ready()
    if args.home != "none":
        out(f"   homing to {args.home}, the recorder's start pose")
        env.home(home_config=home_for_env(env, args.home, noise=0.0))
    env.reset()  # the command at the arm's pose, then the impedance controller
    return env.robot.target_pose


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
    """Home, set the command at the arm, watch hands off, then hold it and read each hold."""
    settings, cap_mm = settings_from(args), args.cap_mm or None
    cap = PushLeadCap(None if cap_mm is None else cap_mm / 1e3)
    limits = (args.step_mm / 1e3 or None, args.step_deg or None)
    report = {"env": args.follower_config, "home": args.home}
    report["settings"] = {**dataclasses.asdict(settings), **_numbers(args)}
    report.update(holds=[], notes=[], typed=[])
    hold = _start(env, args, out)
    z = hold.orientation.as_matrix()[:, 2]
    report["hold"] = {"position_m": [float(v) for v in hold.position], "z": z.tolist()}
    read_state, torques = state_reader(env, args.torque_sensor)
    box = getattr(env, "clip_position_for_safety", None)
    rest_tau = None

    def step() -> pr.Sample:
        cut = hold_step(env.robot, hold, cap, *limits, box=box)
        sample = pr.sample_of(now(), read_state(), hold.position, cut, rest_tau)
        if keep is not None:
            keep(sample)
        return sample

    with safety_messages_to(out):
        out(f"   watching {args.watch_s:g} s: do not touch the arm")
        samples = watch(step, sleep, args.watch_s, 1.0 / args.rate)
        report["at_rest"] = pr.at_rest(samples, settings.window_s)
        rest_tau = report["at_rest"]["tau_nm"]
        out(ready_text(args, report["at_rest"], z, torques and rest_tau is not None))
        loop = pr.Loop(
            settings,
            report["at_rest"]["measured_m"],
            report["holds"],
            report["notes"],
            out,
            samples,
        )
        try:
            while True:
                sample = step()
                loop.tick(sample)
                line = poll_line()
                if line is None:
                    continue
                if line:
                    report["typed"].append({"t_s": sample.t, "text": line.strip()})
                if line == "" or not loop.typed(line):
                    break
        except KeyboardInterrupt:
            out("   interrupted: the holds so far")
    report["cap"] = {"mm": cap_mm, "cuts": cap.cuts, "steps": cap.steps}
    report["summary"] = pr.summary(report["holds"], cap_mm)
    for text in pr.describe(report["summary"]):
        out(text)
    out(cap_line(report["cap"]))
    return report


def _numbers(args: argparse.Namespace) -> dict:
    names = ("cap_mm", "step_mm", "step_deg", "rate", "watch_s", "torque_sensor")
    return {name: getattr(args, name) for name in names}


def _cells(values, count: int, digits: int) -> list[str]:  # noqa: ANN001
    given = [] if values is None else [f"{v:.{digits}f}" for v in values][:count]
    return given + [""] * (count - len(given))


def _flag(value: bool | None) -> str:
    return "" if value is None else str(int(value))


class SampleLog:
    """Every sample to a new CSV file as it is taken; a file already there is never overwritten.

    The columns: the time (s, the clock of the holds' t_s); the TCP, the
    command sent and the command held (base frame, m); the fingertip direction;
    back and lead (mm) and whether the cap cut; the push (N, blank while the
    rest is taken) and whether the Jacobian was good; the joint angles (rad)
    and the external joint torques (Nm), blank where there are none.
    """

    def __init__(self, path: str) -> None:
        """`path`: a new CSV file, its folder made."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "x", buffering=1, encoding="utf-8")  # noqa: SIM115
        self.joints: tuple[int, int] | None = None

    def __call__(self, s: pr.Sample) -> None:
        """Write one sample (the header first)."""
        if self.joints is None:
            self.joints = tuple(7 if v is None else len(v) for v in (s.q, s.tau))
            header = ["t_s"] + [f"{w}_{ax}_m" for w in ("measured", "sent", "hold") for ax in AXES]
            header += [f"z_{ax}" for ax in AXES] + ["back_mm", "lead_mm", "cut", "push_n", "good"]
            header += [f"q{i + 1}_rad" for i in range(self.joints[0])]
            header += [f"tau{i + 1}_nm" for i in range(self.joints[1])]
            self.file.write(",".join(header) + "\n")
        row = [f"{s.t:.6f}", *_cells(s.measured, 3, 6), *_cells(s.sent, 3, 6)]
        row += _cells(s.hold, 3, 6) + _cells(s.z, 3, 5)
        row += [f"{s.back_mm:.3f}", f"{s.lead_mm:.3f}", _flag(s.cut)]
        row += ["" if s.push_n is None else f"{s.push_n:.3f}", _flag(s.good)]
        row += _cells(s.q, self.joints[0], 5) + _cells(s.tau, self.joints[1], 3)
        self.file.write(",".join(row) + "\n")

    def close(self) -> None:
        """Close the file."""
        self.file.close()


def _millimetres(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text}: give 0 (none) or a positive number")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(
        description="On the robot: home, hold the command where the arm is through the deploy "
        "env's step limit and the push cap, and read the force the cap lets the arm push with "
        "against a scale (RUN_SHEETS sheet 32). Moves the arm only to home it."
    )
    parser.add_argument(
        "--cap-mm",
        type=_millimetres,
        required=True,
        help="the push cap: how far the command may lead the fingertips, mm (0: no cap)",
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
        "--with-cameras", action="store_true", help="start the env's cameras too (not needed)"
    )
    parser.add_argument(
        "--torque-sensor",
        default="ext_torque",
        help="the env's sensor of external joint torques (default ext_torque)",
    )
    numbers = [
        ("--step-mm", _millimetres, 30.0, "the step limit, mm per tick (0: none)"),
        ("--step-deg", _millimetres, 5.0, "the step limit, degrees per tick (0: none)"),
        ("--rate", float, 15.0, "ticks per second, the env's control rate"),
        ("--watch-s", float, 3.0, "seconds watched hands off after the controller takes over"),
        ("--hold-s", float, 1.5, "a hold is read once the arm has been still this long"),
        ("--still-mm", float, 0.6, "still: no axis moves more than this"),
        ("--move-mm", float, 3.0, "a hold is this far from rest, and the next this far on"),
        ("--window-s", float, 1.0, "a hold's numbers are medians over this many seconds"),
        ("--print-every-s", float, 1.0, "a live line this often away from rest (0: never)"),
        ("--quiet-s", float, 10.0, "and this often at rest"),
    ]
    for flag, kind, default, text in numbers:
        parser.add_argument(flag, type=kind, default=default, help=f"{text} (default {default:g})")
    parser.add_argument(
        "--record",
        help="keep this run in a new folder under this one, named by the date and time: "
        "log.txt, report.json and samples.csv (every sample), each written as it goes",
    )
    parser.add_argument("--log", help="copy everything printed here as it goes (appended)")
    parser.add_argument("--json", help="also write the holds and the summary here")
    parser.add_argument("--samples", help="write every sample to this new CSV file as it goes")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run a session on the robot, then write the report."""
    args = parse_args(argv)
    folder = new_folder(args.record) if args.record else None
    if folder is not None:
        args.log = args.log or str(folder / "log.txt")
        args.json = args.json or str(folder / "report.json")
        args.samples = args.samples or str(folder / "samples.csv")
    out = Output(args.log)
    cap = f"{args.cap_mm:g} mm" if args.cap_mm else "off"
    out(f"== push_cap_live {time.strftime('%Y-%m-%d %H:%M:%S')}  {args.follower_config}  cap {cap}")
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
        report = session(
            env,
            args,
            poll_line=stdin_poller(1.0 / args.rate),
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
