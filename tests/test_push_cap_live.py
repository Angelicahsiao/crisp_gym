"""crisp_gym/scripts/push_cap_live.py and push_cap_readings.py: the push cap's level with a scale.

RUN_SHEETS sheet 32 runs it on the Franka. Here a fake env stands in for the
robot: an FR3 at the recorder's home (the fingertips along base +x), a
400 N/m controller, a steady 2 N that rests the arm 5 mm ahead of its command,
and a hand that pulls the gripper back along the fingertips to set places and
holds it there. The joint torques it reports are the controller's push through
the FR3 Jacobian, 1.5 N high while a hand holds the arm. The script has to hold
the command as the deploy env steps it (the step limit, then the cap), read each
hold by itself, give each typed scale reading to its hold, and give back the
stiffness and the steady force under the cap, the level past it, and how far
the joint torques read from the scale.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import audit_command_residual as audit  # noqa: E402
import push_cap_live as live  # noqa: E402
import push_cap_readings as pr  # noqa: E402
import rest_offset_live  # noqa: E402

HOME = [
    0.4246407298371954,
    -0.01130037897899503,
    -0.3321400257658427,
    -2.6908276789742325,
    0.09774443531853239,
    4.257101518895322,
    -0.013673332419279224,
]
Q = np.array(HOME)
_, _FLANGE = audit.fr3_joint_frames(Q[None])
R0 = Rotation.from_matrix(_FLANGE[0, :3, :3])
Z = _FLANGE[0, :3, 2]  # where the fingertips point: base +x at this home
SIDE = _FLANGE[0, :3, 0]  # across them
HOLD = _FLANGE[0, :3, 3] + 0.2 * Z  # the command reset() sets: the TCP, m
K = 400.0  # N/m the fake controller delivers
STEADY = 2.0  # N along the fingertips, always: the arm rests STEADY / K ahead of its command
REST = -1000 * STEADY / K  # mm back from the command at rest: -5, ahead of it
HELD = 1.5  # N the joint torques read high while a hand holds the arm
TAU_OFF = np.array([0.3, -1.1, 0.2, 0.6, 0.0, 0.1, -0.2])  # Nm, besides the controller's
PERIOD = 1 / 15


def scale(lead_mm):
    """What the scale reads with the command `lead_mm` ahead: the controller and the steady push."""
    return K * lead_mm / 1000 + STEADY


@dataclass
class FakePose:
    position: np.ndarray
    orientation: Rotation


class Timeline:
    """How far back along the fingertips the arm is (mm) and whether a hand holds it, from reset."""

    def __init__(self):
        self.steps = [(0.0, 0.0, False)]

    @property
    def end(self):
        return self.steps[-1][0]

    def to(self, seconds, back, hand=False):
        self.steps.append((self.end + seconds, float(back), hand))
        return self

    def stay(self, seconds, hand=False):
        return self.to(seconds, self.steps[-1][1], hand)

    def at(self, t):
        back, hand = self.steps[-1][1], self.steps[-1][2]
        for (t0, b0, _), (t1, b1, on) in zip(self.steps, self.steps[1:]):
            if t <= t1:
                back, hand = b0 + min(max((t - t0) / (t1 - t0), 0.0), 1.0) * (b1 - b0), on
                break
        return back, hand


def settled():
    """Set at the arm's pose, the arm settles 5 mm ahead of it, as the real one does."""
    return Timeline().to(0.3, REST).stay(2.7)


def pull(timeline, back, seconds=1.0):
    """A hand pulls the arm back to `back` mm, holds it 2.5 s, lets it come back, and waits 1 s."""
    return timeline.to(seconds, back, hand=True).stay(2.5, hand=True).to(0.5, REST).stay(1.0)


class Clock:
    def __init__(self):
        self.t = 100.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class FakeEnv:
    """The parts of a ManipulatorCartesianEnv the session uses; a hand moves the arm from reset."""

    def __init__(self, clock, timeline, torques=True):
        self.clock, self.timeline, self.calls, self.t_reset = clock, timeline, [], None
        self.config = SimpleNamespace(named_home_configs={"open_pose": HOME})
        self.robot = _FakeRobot(self)
        self.sensors = [_FakeSensor(self)] if torques else []

    def at(self):
        return self.timeline.at(0.0 if self.t_reset is None else self.clock.t - self.t_reset)

    def measured(self):
        return HOLD - self.at()[0] / 1000 * Z

    def wait_until_ready(self):
        self.calls.append("ready")

    def home(self, home_config=None, blocking=True):
        self.calls.append(("home", list(home_config)))

    def reset(self):
        self.calls.append("reset")
        self.t_reset = self.clock.t
        self.robot.target = FakePose(self.measured(), R0)  # the command at the arm's pose


class _FakeRobot:
    nq = 7
    config = SimpleNamespace(home_config=[0.0] * 7)

    def __init__(self, env):
        self.env, self.sent = env, []
        self.target = FakePose(HOLD + 0.05 * SIDE, R0)  # wherever it was before reset

    @property
    def end_effector_pose(self):
        return FakePose(self.env.measured(), R0)

    @property
    def target_pose(self):
        return FakePose(self.target.position.copy(), self.target.orientation)

    @property
    def joint_values(self):
        return Q.copy()

    def set_target(self, pose=None):
        self.target = FakePose(np.array(pose.position, dtype=float), pose.orientation)
        self.sent.append(self.target.position.copy())


class _FakeSensor:
    config = SimpleNamespace(name="ext_torque")

    def __init__(self, env):
        self.env = env

    @property
    def value(self):
        """The torques the robot exerts: its controller's push along the fingertips, via J^T."""
        measured = self.env.measured()
        push = K * (self.env.robot.target.position - measured) @ Z + HELD * self.env.at()[1]
        J = audit.fr3_jacobian_at(Q[None], measured[None])[0]
        return J.T @ np.concatenate([push * Z, np.zeros(3)]) + TAU_OFF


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


def _session(timeline, lines, cap_mm="40", torques=True, extra=()):
    clock = Clock()
    env = FakeEnv(clock, timeline, torques=torques)
    printed = []
    args = live.parse_args(["--cap-mm", cap_mm, *extra])
    poll = _scripted(clock, lines, lambda: env.t_reset)
    report = live.session(
        env, args, poll_line=poll, now=clock.now, sleep=clock.sleep, out=printed.append
    )
    return env, report, "\n".join(printed)


def test_holding_steps_like_the_deploy_env_the_step_limit_first_then_the_cap():
    env = FakeEnv(Clock(), Timeline())
    env.reset()  # the command at the arm, HOLD
    ahead_and_aside = FakePose(HOLD + 0.060 * Z + 0.025 * SIDE, R0)  # a 65 mm step, 60 mm ahead

    cut = live.hold_step(env.robot, ahead_and_aside, live.PushLeadCap(0.040), 0.030, 5.0)
    step = env.robot.target.position - HOLD
    # cut to 30 mm along the step first, so it leads by 27.7 mm, under the cap: the cap
    # first would have left 40 mm ahead and 25 mm aside, then 25.4 and 15.9 mm
    assert not cut
    assert step @ Z == pytest.approx(0.060 * 30 / 65)
    assert step @ SIDE == pytest.approx(0.025 * 30 / 65)

    env.timeline.steps = [(0.0, 60.0, True)]  # a hand now holds the arm 60 mm back
    env.robot.target = FakePose(HOLD - 0.020 * Z, R0)  # where the cap put the command last
    cap = live.PushLeadCap(0.040)
    assert live.hold_step(env.robot, FakePose(HOLD, R0), cap, 0.030, 5.0)
    assert env.robot.target.position == pytest.approx(HOLD - 0.020 * Z)  # 40 mm ahead of the arm
    assert (cap.cuts, cap.steps) == (1, 1)
    assert not live.hold_step(env.robot, FakePose(HOLD, R0), live.PushLeadCap(None), None, None)
    assert env.robot.target.position == pytest.approx(HOLD)  # no cap, no step limit: as held


def test_a_session_reads_the_stiffness_under_the_cap_and_the_level_past_it():
    timeline = settled()
    lines = []
    for back, typed in ((10, "6\n"), (20, "10 N\n"), (60, "1.835kg\n"), (80, "18\n")):
        pull(timeline, back, seconds=1.0 if back < 40 else 1.5)
        lines.append((timeline.end - 0.5, typed))  # typed with the arm back at rest
    lines.append((timeline.end, "q\n"))
    env, report, text = _session(timeline, lines)

    assert env.calls == ["ready", ("home", HOME), "reset"]
    assert json.loads(json.dumps(report)) == report  # --json writes it as it is
    assert report["at_rest"]["back_mm"] == pytest.approx(REST, abs=0.01)
    holds = report["holds"]
    assert [h["n"] for h in holds] == [1, 2, 3, 4]
    assert [h["back_mm"] for h in holds] == pytest.approx([10, 20, 60, 80], abs=0.01)
    assert [h["lead_mm"] for h in holds] == pytest.approx([10, 20, 40, 40], abs=0.01)
    assert [h["capped"] for h in holds] == [False, False, True, True]
    assert [h["scale_n"] for h in holds] == pytest.approx([6, 10, 18.0014, 18], abs=1e-3)
    pushes = [scale(lead) + HELD for lead in (10, 20, 40, 40)]
    assert [h["push_n"] for h in holds] == pytest.approx(pushes, abs=0.01)  # rest removed

    s = report["summary"]
    assert s["under_cap"]["n"] == 2
    assert s["under_cap"]["n_per_m"] == pytest.approx(K, rel=1e-3)
    assert s["under_cap"]["at_zero_n"] == pytest.approx(STEADY, abs=0.01)
    assert s["torques_minus_scale_n"]["median"] == pytest.approx(HELD, abs=0.01)
    assert s["level"]["n"] == 2 and s["level"]["scale_n"] == pytest.approx(18.0, abs=0.01)
    assert s["level"]["lead_mm"] == pytest.approx(40, abs=0.01)
    assert s["level"]["line_n"] == pytest.approx(scale(40), abs=0.01)  # the line, at the cap
    assert 0 < report["cap"]["cuts"] < report["cap"]["steps"]

    sent = np.array(env.robot.sent) - HOLD
    along = sent @ Z
    assert along.max() <= 1e-9  # never past the held command
    assert np.allclose(sent - np.outer(along, Z), 0)  # moved only along the fingertips
    assert text.count("Push cap acted (first time this episode)") == 1  # the env's warning
    assert "hold 3: 60.0 mm back, the command 40.0 mm ahead (the cap acting)" in text
    assert "hold 3: the scale 18.0 N" in text and "the cap acted in" in text
    assert "400 N/m and +2.0 N at no lead" in text
    assert "the line gives 10.0 N at 20 mm, 14.0 N at 30 mm, 18.0 N at 40 mm" in text
    assert s["under_cap"]["at_mm"] == {
        "20": pytest.approx(10),
        "30": pytest.approx(14),
        "40": pytest.approx(18),
    }


def test_with_no_cap_the_command_stays_where_it_was_set():
    timeline = pull(pull(settled(), 30), 60)
    lines = [(timeline.end - 0.5, "q\n")]
    env, report, text = _session(timeline, lines, cap_mm="0")

    assert np.allclose(np.array(env.robot.sent), HOLD)
    holds = report["holds"]
    assert [h["lead_mm"] for h in holds] == pytest.approx([30, 60], abs=0.01)
    assert [h["capped"] for h in holds] == [False, False]
    assert report["cap"] == {"mm": None, "cuts": 0, "steps": report["cap"]["steps"]}
    assert report["summary"]["level"] is None
    assert "no cap" in text and "Push cap acted" not in text


@pytest.mark.parametrize(
    "typed, parsed",
    [
        ("16.5\n", {"kind": "force", "n": 16.5}),
        ("16.5 N\n", {"kind": "force", "n": 16.5}),
        ("16.5n", {"kind": "force", "n": 16.5}),
        ("1.6kg\n", {"kind": "force", "n": 1.6 * pr.G}),
        ("1.6 KG", {"kind": "force", "n": 1.6 * pr.G}),
        ("q\n", {"kind": "end"}),
        ("\n", {"kind": "now"}),
        ("-\n", {"kind": "skip"}),
        ("cables held\n", {"kind": "note", "text": "cables held"}),
    ],
)
def test_typed_lines(typed, parsed):
    got = pr.parse_line(typed)
    assert set(got) == set(parsed) and got["kind"] == parsed["kind"]
    if "n" in parsed:
        assert got["n"] == pytest.approx(parsed["n"])
    else:
        assert got == parsed


def test_a_reading_goes_to_the_last_hold_and_a_second_one_replaces_it():
    timeline = settled()
    lines = [(timeline.end + 0.5, "5\n")]  # before any hold
    pull(timeline, 10)
    pull(timeline, 20)
    lines += [(timeline.end - 0.6, "9\n"), (timeline.end - 0.4, "10\n")]
    pull(timeline, 30)
    lines += [(timeline.end - 0.5, "-\n"), (timeline.end, "q\n")]
    _, report, text = _session(timeline, lines)

    assert "no hold to give 5.0 N to" in text
    assert [h["scale_n"] for h in report["holds"]] == [None, 10.0, None]
    assert [h.get("no_reading", False) for h in report["holds"]] == [False, False, True]
    assert "hold 2: the scale 10.0 N (was 9.0 N)" in text
    assert [n["text"] for n in report["notes"]] == ["5"]


def test_without_a_torque_sensor_the_holds_have_no_push_and_the_summary_says_so():
    timeline = pull(settled(), 10)
    lines = [(timeline.end - 0.5, "6\n"), (timeline.end, "q\n")]
    _, report, text = _session(timeline, lines, torques=False)

    assert report["holds"][0]["push_n"] is None and report["at_rest"]["tau_nm"] is None
    assert report["summary"]["torques_minus_scale_n"] is None
    assert "no external joint torques" in text


def test_ctrl_c_keeps_the_holds_and_the_summary():
    timeline = pull(settled(), 10)
    lines = [(timeline.end - 0.5, "6\n"), (timeline.end, KeyboardInterrupt())]
    _, report, text = _session(timeline, lines)

    assert [h["scale_n"] for h in report["holds"]] == [6.0]
    assert "interrupted: the holds so far" in text and "== 1 hold(s)" in text


def test_the_command_line():
    args = live.parse_args(["--cap-mm", "40"])
    assert (args.cap_mm, args.step_mm, args.step_deg, args.rate) == (40.0, 30.0, 5.0, 15.0)
    assert (args.home, args.follower_config, args.torque_sensor) == (
        "open_pose",
        "dric_franka_oakw_umi",
        "ext_torque",
    )
    assert pr.Settings() == live.settings_from(args)
    for bad in (["--cap-mm", "-5"], ["--cap-mm", "nan"], []):
        with pytest.raises(SystemExit):
            live.parse_args(bad)


def _robot_pc(monkeypatch, env, lines):
    """main() against `env`: make_env and rclpy faked, the clock and the keyboard scripted."""
    made, closed = {}, []

    def make_env(**kwargs):
        made.update(kwargs)
        return env

    env.close = lambda: closed.append("env")
    rclpy = SimpleNamespace(ok=lambda: True, shutdown=lambda: closed.append("rclpy"))
    monkeypatch.setitem(
        sys.modules, "crisp_gym.envs.manipulator_env", SimpleNamespace(make_env=make_env)
    )
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    clock = env.clock
    fake_time = SimpleNamespace(monotonic=clock.now, sleep=clock.sleep, strftime=lambda fmt: "now")
    monkeypatch.setattr(live, "time", fake_time)
    monkeypatch.setattr(rest_offset_live, "time", fake_time)
    poll = _scripted(clock, lines, lambda: env.t_reset)
    monkeypatch.setattr(live, "stdin_poller", lambda period: poll)
    return made, closed


def test_record_keeps_the_log_the_report_and_every_sample_in_a_new_folder(tmp_path, monkeypatch):
    base = tmp_path / "outputs" / "sheet32"
    timeline = pull(settled(), 60, seconds=1.5)
    for _ in range(2):
        env = FakeEnv(Clock(), timeline)
        made, closed = _robot_pc(
            monkeypatch, env, [(timeline.end - 0.5, "18\n"), (timeline.end, "q\n")]
        )
        argv = ["--follower-config", "dric_oakcam_franka_umi", "--cap-mm", "40"]
        assert live.main([*argv, "--record", str(base)]) == 0
    assert sorted(p.name for p in base.iterdir()) == ["now", "now_2"]  # nothing overwritten
    assert made == {
        "env_type": "dric_oakcam_franka_umi",
        "control_type": "cartesian",
        "namespace": "",
        "camera_configs": [],
    }
    assert closed == ["env", "rclpy"]

    folder = base / "now"
    report = json.loads((folder / "report.json").read_text())
    assert report["settings"]["cap_mm"] == 40.0 and report["settings"]["step_mm"] == 30.0
    assert [h["scale_n"] for h in report["holds"]] == [18.0]
    assert report["started"] == {"wall": "now", "t_s": 100.0}
    rows = (folder / "samples.csv").read_text().splitlines()
    header = rows[0].split(",")
    assert header[:4] == ["t_s", "measured_x_m", "measured_y_m", "measured_z_m"]
    for name in ("back_mm", "lead_mm", "cut", "push_n", "q7_rad", "tau7_nm"):
        assert name in header
    data = [dict(zip(header, row.split(","))) for row in rows[1:]]
    assert max(float(d["lead_mm"]) for d in data) == pytest.approx(40, abs=0.01)
    assert max(float(d["back_mm"]) for d in data) == pytest.approx(60, abs=0.01)
    assert {d["cut"] for d in data} == {"0", "1"}
    log = (folder / "log.txt").read_text()
    assert log.startswith("== push_cap_live now  dric_oakcam_franka_umi  cap 40 mm\n")
    assert log.endswith(f"wrote {folder / 'report.json'}\n")
