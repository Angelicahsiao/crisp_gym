"""crisp_gym/scripts/rest_offset_live.py: hold the command at home and read the arm against it.

RUN_SHEETS sheet 24 runs it on the Franka. Here a fake env stands in for the
robot, with a known steady force, friction and stiffness: it settles off a
command set at its own pose, comes back from nudges to either edge of its
friction band, gives under a scale's pull, and its torque sensor feels a hand
on it. The script has to read back what the fake was given: the drift in the
first seconds, the steady part and the band from the rests, and the
stiffness, steady force and friction from the pulls, with nothing typed while
the arm is held; its log has to outlive a terminal that goes away; and with
`--record` each run keeps its log, its report and every sample in a folder of
its own.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import rest_offset_live as live  # noqa: E402
import rest_offset_readings as rr  # noqa: E402

K = 250.0  # N/m the fake arm delivers
STEADY = 2.0  # N, pushes the arm along +x
FRICTION = 0.5  # N, static friction along every axis
COMMAND = np.array([0.45, 0.0, 0.40])  # m
Q = [0.1, -0.2, 0.3, -2.0, 0.0, 2.0, 0.7]  # rad
TAU_OFF = np.array([0.2, -0.8, 0.1, 0.5, 0.0, 0.1, 0.0])  # Nm, the torques with no hand on
HAND = np.array([0.0, 2.5, 0.0, -1.5, 0.0, 0.3, 0.0])  # Nm, what a hand on the arm adds
PERIOD = 1 / 30
HOME = [0.1, -0.2, 0.3, -2.0, 0.0, 2.0, 0.7]
# where the arm rests along +x from the command, mm: at first, after a +x nudge, after a −x nudge
REST, AFTER_PLUS, AFTER_MINUS = (
    1000 * f / K for f in (STEADY, STEADY + FRICTION, STEADY - FRICTION)
)


def x(mm):
    return [mm, 0.0, 0.0]


def pulled(sign, newtons):
    """Where a slow pull of `newtons` along sign·x holds the arm, mm along x."""
    if sign > 0:  # P = K s − F_st + F_f
        return 1000 * (newtons + STEADY - FRICTION) / K
    return -1000 * (newtons - STEADY - FRICTION) / K


class Timeline:
    """Where the arm is from the command (mm) and whether a hand is on it, over time."""

    def __init__(self, place=None):
        self.steps = [(0.0, np.array(x(REST) if place is None else place, float), False)]

    @property
    def end(self):
        return self.steps[-1][0]

    def to(self, seconds, place, hand=False):
        self.steps.append((self.end + seconds, np.array(place, float), hand))
        return self

    def stay(self, seconds, hand=False):
        return self.to(seconds, self.steps[-1][1], hand)

    def state(self, t):
        """(measured, command, q, tau) at `t` s, as the env's read_state gives them."""
        place, hand = self.steps[-1][1], self.steps[-1][2]
        for (t0, p0, _), (t1, p1, on) in zip(self.steps, self.steps[1:]):
            if t <= t1:
                place, hand = p0 + min(max((t - t0) / (t1 - t0), 0.0), 1.0) * (p1 - p0), on
                break
        return COMMAND + place / 1000.0, COMMAND.copy(), Q, TAU_OFF + HAND if hand else TAU_OFF


class Clock:
    """Fake time: `sleep` and an empty poll advance it."""

    def __init__(self):
        self.t = 100.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class FakeEnv:
    """The parts of a ManipulatorCartesianEnv a session uses; the arm follows a timeline from reset."""

    def __init__(self, clock, timeline, torques=True):
        self.clock, self.timeline, self.calls, self.t_reset = clock, timeline, [], None
        self.config = SimpleNamespace(named_home_configs={"open_pose": HOME})
        self.robot = _FakeRobot(self)
        self.sensors = [_FakeSensor(self)] if torques else []

    def state(self):
        return self.timeline.state(0.0 if self.t_reset is None else self.clock.t - self.t_reset)

    def wait_until_ready(self):
        self.calls.append("ready")

    def home(self, home_config=None, blocking=True):
        self.calls.append(("home", list(home_config)))

    def reset(self):
        self.calls.append("reset")
        self.t_reset = self.clock.t


class _FakeRobot:
    nq = 7
    config = SimpleNamespace(home_config=[0.0] * 7)

    def __init__(self, env):
        self.env = env

    @property
    def end_effector_pose(self):
        return SimpleNamespace(position=self.env.state()[0])

    @property
    def target_pose(self):
        return SimpleNamespace(position=self.env.state()[1])

    @property
    def joint_values(self):
        return np.array(self.env.state()[2])


class _FakeSensor:
    config = SimpleNamespace(name="ext_torque")

    def __init__(self, env):
        self.env, self.ready = env, True

    @property
    def value(self):
        if not self.ready:
            raise ValueError("Sensor value is not available yet.")
        return self.env.state()[3]


def _scripted(clock, lines, since):
    """poll_line: each (seconds after since(), text) once it is due; otherwise one period passes."""
    pending = list(lines)

    def poll():
        if pending and clock.t - since() >= pending[0][0]:
            line = pending.pop(0)[1]
            if isinstance(line, BaseException):
                raise line
            return line
        clock.t += PERIOD
        return None

    return poll


def _args(**changes):
    args = dict(follower_config="dric_oakcam_franka_umi", home="open_pose", watch_s=3.0, rate=30.0)
    args.update(changes)
    return SimpleNamespace(**args)


def test_q_and_the_end_of_input_end_the_readings():
    for last in ("q\n", ""):
        clock, timeline = Clock(), Timeline()
        poll = _scripted(clock, [(1.5, "\n"), (2.5, last)], lambda: 100.0)
        printed = []
        readings = live.run(
            lambda: timeline.state(clock.t - 100.0),
            poll,
            clock.now,
            [],
            rr.Tuning(),
            out=printed.append,
        )
        assert [r["label"] for r in readings] == [""]
        assert readings[0]["gap_mm"]["x"] == pytest.approx(-REST)
        assert sum(line.startswith("   live") for line in printed) == 1  # still: the next at 10 s


def test_a_session_homes_holds_watches_and_reads_nudges_and_pulls_with_nothing_typed_meanwhile():
    timeline = Timeline(x(0.0)).to(0.3, x(REST)).stay(4.7)  # settles off the command it was given
    for sign, back in ((1, AFTER_PLUS), (-1, AFTER_MINUS)):
        out = timeline.steps[-1][1] + [sign * 12.0, 0, 0]
        timeline.to(0.5, out, hand=True).to(0.2, x(back)).stay(2.5)  # nudged, let go
    lines = []
    for sign, back in ((1, AFTER_PLUS), (-1, AFTER_MINUS)):
        lines.append((timeline.end - 0.5, "5 10 15\n"))  # typed with the arm at rest
        for newtons in (5, 10, 15):
            timeline.to(1.0, x(pulled(sign, newtons)), hand=True).stay(2.0, hand=True)
        timeline.to(0.5, x(back)).stay(2.5)
    lines.append((timeline.end, "q\n"))
    clock = Clock()
    env = FakeEnv(clock, timeline)
    printed = []
    poll = _scripted(clock, lines, lambda: env.t_reset)
    report = live.session(
        env, _args(), poll_line=poll, now=clock.now, sleep=clock.sleep, out=printed.append
    )

    assert env.calls == ["ready", ("home", HOME), "reset"]
    assert json.loads(json.dumps(report)) == report  # --json writes it as it is
    assert report["after_switch"]["tcp_moved_mm"]["x"] == pytest.approx(REST, abs=0.01)
    assert report["after_switch"]["at_rest"]["ext_torque_nm"] == pytest.approx(TAU_OFF)
    assert report["after_switch"]["at_rest"]["q_rad"] == pytest.approx(Q)
    labels = [r["label"] for r in report["readings"]]
    assert labels == ["+x", "-x", "+x 5", "+x 10", "+x 15", "-x 5", "-x 10", "-x 15"]
    assert report["rests"]["x"]["steady_mm"] == pytest.approx(-REST)
    assert report["rests"]["x"]["band_mm"] == pytest.approx(AFTER_PLUS - REST)
    assert [t["text"] for t in report["typed"]] == ["5 10 15", "5 10 15", "q"]
    assert report["tuning"]["hand_nm"] == 2.0 and report["tuning"]["pull_hand_nm"] == 0.5
    assert report["pulls"]["axes"]["x"]["steady_force_n"] == pytest.approx(STEADY)
    assert report["pulls"]["axes"]["x"]["friction_n"] == pytest.approx(FRICTION)
    text = "\n".join(printed)
    assert "homing to open_pose" in text and "ready: the command is held" in text
    assert "external joint torques then, hands off, Nm: +0.20 -0.80 +0.10 +0.50" in text
    assert "push the gripper about 3 cm along an axis, let it come back slowly" in text
    assert "a hand on the arm shows as an external torque change over 2 Nm" in text
    assert "2 nudge(s) read from the motion, 0 unclear" in text
    assert "x   -10.00 (1 +x)  -8.00 (start)  -6.00 (2 -x)" in text
    assert "steady force along +x +2.00 N, friction 0.50 N, 250 N/m" in text
    assert "the rests' steady part at that stiffness: +2.00 N" in text


def test_ctrl_c_keeps_the_readings_and_the_summary():
    clock = Clock()
    env = FakeEnv(clock, Timeline())
    lines = [(4.0, "\n"), (5.0, KeyboardInterrupt())]
    printed = []
    try:
        report = live.session(
            env,
            _args(),
            poll_line=_scripted(clock, lines, lambda: env.t_reset),
            now=clock.now,
            sleep=clock.sleep,
            out=printed.append,
        )
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C ended the session and took the readings and the summary with it")
    assert [r["label"] for r in report["readings"]] == [""]
    assert "   interrupted: the readings so far" in printed
    assert printed[-1].startswith("== 1 reading(s)")


def test_home_none_holds_wherever_the_arm_is_and_without_a_torque_sensor_says_so():
    clock = Clock()
    env = FakeEnv(clock, Timeline(x(0.0)), torques=False)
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
    assert report["readings"] == [] and report["rests"] == {}
    assert "ext_torque_nm" not in report["after_switch"]["at_rest"]
    assert "no external torque sensor: let go at once after a nudge" in "\n".join(printed)
    assert "fewer than two rests and no direction pulled at two forces" in printed[-1]


def test_the_state_reader_takes_the_torques_from_the_named_sensor_once_it_has_any():
    env = FakeEnv(Clock(), Timeline())
    measured, command, q, tau = live.state_reader(env, "ext_torque")()
    assert np.allclose(measured - command, [REST / 1000, 0, 0]) and q == pytest.approx(Q)
    assert tau == pytest.approx(TAU_OFF)
    assert live.state_reader(env, "ft_sensor")()[3] is None
    env.sensors[0].ready = False
    assert live.state_reader(env, "ext_torque")()[3] is None


def test_the_command_line_sets_the_tuning_and_leaves_the_rest_at_its_defaults():
    tuning = live.tuning_from(live.parse_args(["--settle-s", "2", "--pull-hand-nm", "0.3"]))
    assert tuning.settle_s == 2.0 and tuning.pull_hand_nm == 0.3 and tuning.hand_nm == 2.0
    assert tuning.pull_still_mm == rr.Tuning().pull_still_mm and tuning.window_s == 1.0


def _robot_pc(monkeypatch, env, lines):
    """main() against `env`: make_env and rclpy faked, the clock and the keyboard scripted."""
    made, closed = {}, []

    def make_env(**kwargs):
        made.update(kwargs)
        return env

    env.close = lambda: closed.append("env")
    rclpy = SimpleNamespace(ok=lambda: True, shutdown=lambda: closed.append("rclpy"))
    envs = SimpleNamespace(make_env=make_env)
    monkeypatch.setitem(sys.modules, "crisp_gym.envs.manipulator_env", envs)
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    clock = env.clock
    fake_time = SimpleNamespace(monotonic=clock.now, sleep=clock.sleep, strftime=lambda fmt: "now")
    monkeypatch.setattr(live, "time", fake_time)
    poll = _scripted(clock, lines, lambda: env.t_reset)
    monkeypatch.setattr(live, "stdin_poller", lambda period: poll)
    return made, closed


def test_main_logs_everything_and_writes_the_json_though_ctrl_c_ended_it(tmp_path, monkeypatch):
    env = FakeEnv(Clock(), Timeline())
    made, closed = _robot_pc(monkeypatch, env, [(4.0, "\n"), (5.0, KeyboardInterrupt())])
    log, report = tmp_path / "outputs" / "live.txt", tmp_path / "outputs" / "live.json"
    argv = ["--follower-config", "dric_oakcam_franka_umi", "--log", str(log), "--json", str(report)]

    try:
        assert live.main(argv) == 0
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C ended main before the summary")
    assert made == {
        "env_type": "dric_oakcam_franka_umi",
        "control_type": "cartesian",
        "namespace": "",
        "camera_configs": [],
    }
    assert closed == ["env", "rclpy"]
    assert [r["label"] for r in json.loads(report.read_text())["readings"]] == [""]
    text = log.read_text()
    assert text.startswith("== rest_offset_live now  dric_oakcam_franka_umi\n")
    assert "interrupted: the readings so far" in text and "== 1 reading(s)" in text
    assert text.endswith(f"wrote {report}\n")


def test_main_closes_the_env_and_keeps_the_log_when_the_robot_never_got_ready(
    tmp_path, monkeypatch
):
    env = FakeEnv(Clock(), Timeline())
    env.wait_until_ready = lambda: (_ for _ in ()).throw(TimeoutError("no joint states"))
    made, closed = _robot_pc(monkeypatch, env, [])
    log, report = tmp_path / "live.txt", tmp_path / "live.json"

    with pytest.raises(TimeoutError):
        live.main(["--log", str(log), "--json", str(report), "--with-cameras"])
    assert "camera_configs" not in made and closed == ["env", "rclpy"]
    assert not report.exists() and log.read_text().startswith("== rest_offset_live now")


def test_the_log_keeps_every_line_and_outlives_a_terminal_that_went_away(tmp_path):
    class Pipe:
        def __init__(self):
            self.text, self.broken = "", False

        def write(self, text):
            if self.broken:
                raise BrokenPipeError
            self.text += text

        def flush(self):
            pass

    pipe, log = Pipe(), tmp_path / "made" / "live.txt"
    out = live.Output(str(log), stream=pipe)
    out("one")
    pipe.broken = True  # Ctrl-C took tee with it
    out("two")
    out("three")
    out.close()
    assert log.read_text() == "one\ntwo\nthree\n" and pipe.text == "one\n"
    again = live.Output(str(log), stream=Pipe())
    again("four")
    again.close()
    assert log.read_text() == "one\ntwo\nthree\nfour\n"  # a second run appends


def test_record_keeps_the_log_the_report_and_every_sample_in_a_new_folder_each_run(
    tmp_path, monkeypatch
):
    base = tmp_path / "outputs" / "sheet24"
    for _ in range(2):
        env = FakeEnv(Clock(), Timeline())
        _robot_pc(monkeypatch, env, [(4.0, "cables held\n"), (8.5, "q\n")])
        assert (
            live.main(["--follower-config", "dric_oakcam_franka_umi", "--record", str(base)]) == 0
        )
    assert sorted(p.name for p in base.iterdir()) == ["now", "now_2"]  # nothing overwritten

    folder = base / "now"
    report = json.loads((folder / "report.json").read_text())
    assert report["started"] == {"wall": "now", "t_s": 100.0}  # the clock of every t_s
    assert [r["label"] for r in report["readings"]] == ["cables held"]
    assert [t["text"] for t in report["typed"]] == ["cables held", "q"]
    assert report["typed"][0]["t_s"] == pytest.approx(104.0, abs=PERIOD)
    rows = (folder / "samples.csv").read_text().splitlines()
    assert rows[0].split(",") == (
        ["t_s"]
        + [f"{what}_{ax}_m" for what in ("measured", "command") for ax in "xyz"]
        + [f"gap_{ax}_mm" for ax in "xyz"]
        + [f"q{i}_rad" for i in range(1, 8)]
        + [f"tau{i}_nm" for i in range(1, 8)]
    )
    data = np.array([[float(v) for v in row.split(",")] for row in rows[1:]])
    assert data[0, 0] == pytest.approx(100.0) and data[-1, 0] == pytest.approx(108.5, abs=PERIOD)
    assert np.all(np.diff(data[:, 0]) <= PERIOD + 1e-5)  # every sample, the first seconds too
    assert np.allclose(data[:, 1:4], COMMAND + [REST / 1000, 0, 0]) and np.allclose(
        data[:, 7], -REST
    )
    assert np.allclose(data[:, 10:17], Q) and np.allclose(data[:, 17:], TAU_OFF)
    assert np.min(np.abs(data[:, 0] - report["readings"][0]["t_s"])) < 1e-5
    log = (folder / "log.txt").read_text()
    assert f"recording into {folder}" in log and log.endswith(f"wrote {folder / 'report.json'}\n")
    with pytest.raises(FileExistsError):  # a samples file is never overwritten
        live.SampleLog(str(folder / "samples.csv"))
