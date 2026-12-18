"""crisp_gym/scripts/rest_offset_live.py: hold the command at home and read the arm against it.

RUN_SHEETS sheet 24 runs it on the Franka. Here a fake arm stands in for the
robot, with a known steady force, friction and stiffness: it settles off a
command set at its own pose, comes back from nudges to either edge of its
friction band, and gives under a scale's pull. The script has to read back
what the fake was given: the drift in the first seconds, the steady part and
the band from the nudges, and the stiffness, steady force and friction from
the pulls.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import rest_offset_live as live  # noqa: E402

K = 250.0  # N/m the fake arm delivers
STEADY = 2.0  # N, pushes the arm along +x
FRICTION = 0.5  # N, static friction along every axis
COMMAND = np.array([0.45, 0.0, 0.40])  # m, where the command is set
SIDE = np.array([0.0, 0.0004, 0.0001])  # m, a small constant y and z offset
PERIOD = 1 / 30
HOME = [0.1, -0.2, 0.3, -2.0, 0.0, 2.0, 0.7]


def _rest_x(after: str) -> float:
    """Where the TCP stops along x, from the command, m."""
    return {"start": STEADY, "+x": STEADY + FRICTION, "-x": STEADY - FRICTION}[after] / K


def _pull_x(sign: int, newtons: float) -> float:
    """Where the TCP holds along x while pulled slowly outward, from the command, m."""
    if sign > 0:  # P = K s − F_st + F_f
        return (newtons + STEADY - FRICTION) / K
    return -(newtons - STEADY - FRICTION) / K  # along −x: P = K s' + F_st + F_f, s' = −s


class Clock:
    """Fake time: `sleep` and an empty poll advance it."""

    def __init__(self):
        self.t = 100.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class Arm:
    """The TCP sits `x_at(t)` along x from a fixed command, plus SIDE."""

    def __init__(self, clock, x_at):
        self.clock, self.x_at = clock, x_at

    def read_pose(self):
        offset = SIDE + np.array([self.x_at(self.clock.t), 0.0, 0.0])
        return COMMAND + offset, COMMAND.copy()


def _scripted(clock, lines):
    """poll_line: each (time, text) once the clock reaches it; otherwise one period passes."""
    pending = list(lines)

    def poll():
        if pending and clock.t >= pending[0][0]:
            return pending.pop(0)[1]
        clock.t += PERIOD
        return None

    return poll


def _settling(start):
    """The arm leaves a command set at its own pose: 0 → STEADY/K in about 0.3 s."""
    return lambda t: _rest_x("start") * (1 - np.exp(-max(t - start, 0.0) / 0.1))


def _reading(label, x_m):
    samples = [live.Sample(t, COMMAND + SIDE + [x_m, 0, 0], COMMAND) for t in (0.0, 0.5, 1.0)]
    return live.take_reading(samples, label, 1.0)


@pytest.mark.parametrize(
    ("text", "parsed"),
    [
        ("+x", {"kind": "nudge", "axis": "x", "sign": 1}),
        ("-y\n", {"kind": "nudge", "axis": "y", "sign": -1}),
        ("−z", {"kind": "nudge", "axis": "z", "sign": -1}),  # a typographic minus
        ("+x 10", {"kind": "pull", "axis": "x", "sign": 1, "newtons": 10.0}),
        ("-Z 4.9 N", {"kind": "pull", "axis": "z", "sign": -1, "newtons": 4.9}),
        ("-x15", {"kind": "pull", "axis": "x", "sign": -1, "newtons": 15.0}),
        ("cables held", {"kind": "note"}),
        ("", {"kind": "note"}),
        ("x", {"kind": "note"}),
    ],
)
def test_labels_are_read_as_nudges_pulls_or_notes(text, parsed):
    assert live.parse_label(text) == parsed


def test_a_reading_is_the_median_of_the_last_window_only():
    old = [live.Sample(t, COMMAND + [0.009, 0, 0], COMMAND) for t in np.arange(0, 2, PERIOD)]
    new = [live.Sample(t, COMMAND + [0.003, 0, 0], COMMAND) for t in np.arange(2, 4, PERIOD)]
    reading = live.take_reading(old + new, "  +x \n", 1.0)
    assert reading["label"] == "+x" and reading["kind"] == "nudge"
    assert reading["gap_mm"]["x"] == pytest.approx(-3.0)
    assert reading["drift_mm_s"] == pytest.approx(0.0, abs=1e-9)
    assert 30 <= reading["samples"] <= 31  # one second at 30 Hz, both ends counted

    drifting = [live.Sample(t, COMMAND + [0.005 * t, 0, 0], COMMAND) for t in np.arange(0, 2, 0.1)]
    moving = live.take_reading(drifting, "+x", 1.0)
    assert moving["drift_mm_s"] == pytest.approx(5.0)
    assert "still moving" in live.reading_line(1, moving)
    assert "still moving" not in live.reading_line(1, reading)


def test_the_first_seconds_show_the_arm_leaving_a_command_set_at_its_own_pose():
    clock = Clock()
    arm = Arm(clock, _settling(clock.t))
    samples = live.watch(arm.read_pose, clock.now, clock.sleep, 3.0, PERIOD)
    summary = live.watch_summary(samples)

    assert [row["t_s"] for row in summary["marks"]] == list(live.MARKS_S)
    assert summary["marks"][0]["gap_mm"]["x"] == pytest.approx(0.0, abs=1e-6)
    assert summary["marks"][-1]["gap_mm"]["x"] == pytest.approx(-8.0, abs=0.01)
    assert summary["marks"][-1]["gap_mm"]["y"] == pytest.approx(-0.4)
    assert summary["tcp_moved_mm"]["x"] == pytest.approx(8.0, abs=0.01)
    assert summary["command_moved_mm"] == 0.0
    text = live.describe_watch(summary)
    assert "the TCP moved +8.00" in text and "the command moved 0.00 mm" in text

    longer = live.watch_summary(samples + [live.Sample(clock.t + 2.0, *arm.read_pose())])
    assert longer["marks"][-1]["t_s"] == pytest.approx(5.0, abs=0.05)


def test_nudges_give_the_steady_part_and_the_friction_band():
    readings = [_reading("+x", _rest_x("+x")), _reading("-x", _rest_x("-x"))] * 2
    readings += [_reading("+y", 0.0), _reading("cables held", 0.0)]  # y nudged one way only
    summary = live.nudge_summary(readings)

    assert list(summary) == ["x"]
    x = summary["x"]
    assert x["after_plus_mm"] == pytest.approx(-10.0)
    assert x["after_minus_mm"] == pytest.approx(-6.0)
    assert x["steady_mm"] == pytest.approx(-STEADY / K * 1000)  # −8 mm
    assert x["band_mm"] == pytest.approx(FRICTION / K * 1000)  # 2 mm
    assert x["nudges"] == [2, 2] and not x["overshot"]

    swapped = [_reading("+x", _rest_x("-x")), _reading("-x", _rest_x("+x"))]
    assert live.nudge_summary(swapped)["x"]["overshot"]


def test_pulls_give_the_stiffness_the_steady_force_and_the_friction():
    readings = [
        _reading(f"{'+' if sign > 0 else '-'}x {newtons}", _pull_x(sign, newtons))
        for sign in (1, -1)
        for newtons in (5, 10, 15)
    ]
    readings.append(_reading("+y 10", 0.0))  # one force only: no line
    summary = live.pull_summary(readings)

    assert set(summary["directions"]) == {"+x", "-x"}
    for key in ("+x", "-x"):
        assert summary["directions"][key]["stiffness_n_m"] == pytest.approx(K)
        assert summary["directions"][key]["readings"] == 3
    assert summary["directions"]["+x"]["at_zero_n"] == pytest.approx(FRICTION - STEADY)
    assert summary["directions"]["-x"]["at_zero_n"] == pytest.approx(FRICTION + STEADY)
    assert summary["axes"]["x"]["steady_force_n"] == pytest.approx(STEADY)
    assert summary["axes"]["x"]["friction_n"] == pytest.approx(FRICTION)

    stuck = live.pull_summary([_reading("+z 5", 0.0), _reading("+z 10", 0.0)])
    assert stuck["directions"]["+z"]["stiffness_n_m"] is None
    assert stuck["axes"] == {}


def test_q_and_the_end_of_input_end_the_readings():
    for last in ("q\n", ""):
        clock = Clock()
        arm = Arm(clock, lambda t: _rest_x("start"))
        poll = _scripted(clock, [(clock.t + 1.5, "\n"), (clock.t + 2.5, last)])
        printed = []
        readings = live.run(
            arm.read_pose, poll, clock.now, [], window_s=1.0, print_every_s=1.0, out=printed.append
        )
        assert [r["label"] for r in readings] == [""]
        assert readings[0]["gap_mm"]["x"] == pytest.approx(-8.0)
        assert sum(line.startswith("   live") for line in printed) == 3  # at 0, 1 and 2 s


class FakeEnv:
    """The parts of a ManipulatorCartesianEnv a session uses, around a fake arm.

    `reset` sets the command where the arm is; from then on the arm follows
    `after_reset(t)` along x, or settles to the steady force's offset.
    """

    def __init__(self, arm, after_reset=None):
        self.arm, self.after_reset, self.calls = arm, after_reset, []
        self.config = SimpleNamespace(named_home_configs={"open_pose": HOME})
        self.robot = _FakeRobot(arm)

    def wait_until_ready(self):
        self.calls.append("ready")

    def home(self, home_config=None, blocking=True):
        self.calls.append(("home", list(home_config)))

    def reset(self):
        self.calls.append("reset")
        self.arm.x_at = self.after_reset or _settling(self.arm.clock.t)


class _FakeRobot:
    nq = 7
    config = SimpleNamespace(home_config=[0.0] * 7)

    def __init__(self, arm):
        self.arm = arm

    @property
    def end_effector_pose(self):
        return SimpleNamespace(position=self.arm.read_pose()[0])

    @property
    def target_pose(self):
        return SimpleNamespace(position=self.arm.read_pose()[1])


def _args(**changes):
    args = dict(
        follower_config="dric_franka_oakw_umi",
        home="open_pose",
        watch_s=3.0,
        window_s=1.0,
        rate=30.0,
        print_every_s=1.0,
    )
    args.update(changes)
    return SimpleNamespace(**args)


def test_a_session_homes_holds_watches_and_sums_up():
    clock = Clock()
    start = clock.t
    plan = [("+x", 5.0, _rest_x("+x")), ("-x", 8.0, _rest_x("-x"))]
    plan += [(f"+x {n}", 11.0 + 2 * i, _pull_x(1, n)) for i, n in enumerate((5, 10, 15))]
    plan += [(f"-x {n}", 17.0 + 2 * i, _pull_x(-1, n)) for i, n in enumerate((5, 10, 15))]
    settled = _settling(start)

    def x_at(t):  # settling, then each step held from 1.5 s before its line is typed
        held = [x for _, at, x in plan if t >= start + at - 1.5]
        return held[-1] if held else settled(t)

    arm = Arm(clock, lambda t: 0.0)
    env = FakeEnv(arm, after_reset=x_at)
    lines = [(start + at, label + "\n") for label, at, _ in plan] + [(start + 24.0, "q\n")]
    printed = []
    report = live.session(
        env,
        _args(),
        poll_line=_scripted(clock, lines),
        now=clock.now,
        sleep=clock.sleep,
        out=printed.append,
    )

    assert env.calls == ["ready", ("home", HOME), "reset"]
    assert json.loads(json.dumps(report)) == report  # --json writes it as it is
    assert report["after_switch"]["tcp_moved_mm"]["x"] == pytest.approx(8.0, abs=0.01)
    assert [r["label"] for r in report["readings"]] == [label for label, _, _ in plan]
    assert report["nudges"]["x"]["steady_mm"] == pytest.approx(-8.0)
    assert report["nudges"]["x"]["band_mm"] == pytest.approx(2.0)
    assert report["pulls"]["axes"]["x"]["steady_force_n"] == pytest.approx(STEADY)
    assert report["pulls"]["axes"]["x"]["friction_n"] == pytest.approx(FRICTION)
    text = "\n".join(printed)
    assert "homing to open_pose" in text and "ready: the command is held" in text
    assert "steady force along +x +2.00 N, friction 0.50 N, 250 N/m" in text
    assert "the nudges' steady part at that stiffness: +2.00 N" in text


def test_home_none_holds_wherever_the_arm_is_and_an_empty_session_says_so():
    clock = Clock()
    env = FakeEnv(Arm(clock, lambda t: 0.0))
    printed = []
    report = live.session(
        env,
        _args(home="none", watch_s=0.5),
        poll_line=lambda: "",
        now=clock.now,
        sleep=clock.sleep,
        out=printed.append,
    )
    assert env.calls == ["ready", "reset"]
    assert report["readings"] == [] and report["nudges"] == {}
    assert "no axis nudged both ways" in printed[-1]
