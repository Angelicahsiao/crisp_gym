"""crisp_gym/scripts/addon_log.py: the rows of a robot run, and the report read back from them.

Checked on made-up episodes written as policy/addon_policy.py writes them.
Pinned: each episode gets its own file in a new folder, every row is on disk at
once, and a full disk ends the log, not the run; what is told of an episode:
the rate and its longest gap, when the picture showed the latch and the handle
out, touches on the way, every slow forward move and every push with how far
ahead the command went, how hard the arm pushed and how it ended; an episode
in which the add-on only watched, or failed, says so; the push in newtons is
the one the recordings were read with (inspect_tactile.arm_force); the command
line finds the newest run.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_live as lv  # noqa: E402
import addon_log as al  # noqa: E402
import audit_command_residual as audit  # noqa: E402
import inspect_tactile as it  # noqa: E402

from crisp_gym.util.rot6d import mat_to_rot6d  # noqa: E402

RULE = lv.Rule()
ABOUT = {"addon": "outputs/addon3", "planner": "outputs/groot", "rule": vars(RULE)}
TILT = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # the fingertips along +x
PLACE = np.array([0.5, -0.1, 0.4])
WAY, AT, OUT = (0.9, 0.1, 0.0), (0.1, 0.9, 0.0), (0.0, 0.05, 0.95)


def _told(act=lv.NOTHING, stage=WAY, touch=False, out=False, rests=False, lead=-4.0, plan=-4.0):
    """What addon_run.Run.step tells of a frame."""
    row = {"act": act, "stage": np.array(stage), "touch": touch, "out": out, "rests": rests}
    row |= {"felt": 300.0 * bool(touch), "needs": 120.0, "said": np.zeros(3)}
    return row | {"plan": np.array([1.0, 2.0, plan]), "lead": np.array([1.0, 2.0, lead])}


class Robot:
    """Writes frames as the policy does, 15 a second, the fingertips going on `step_mm` a frame."""

    def __init__(self, log):
        self.log, self.t, self.x = log, 100.0, 0.0

    def go(self, told, frames=1, step_mm=0.0, drives="add-on", gap=1 / 15, push_n=None):
        for _ in range(frames):
            self.t, self.x = self.t + gap, self.x + step_mm
            pos = PLACE + self.x / 1e3 * TILT[:, 2]
            z = told["lead"][2] if told and drives == "add-on" else -4.0
            sent = pos + TILT @ np.array([1.0, 2.0, z]) / 1e3
            self.log.frame(
                told, drives=drives, t=self.t, ms=9.0, pos=pos, rot=TILT, sent=sent, push_n=push_n
            )


def _opens(robot, drives="add-on"):
    """An episode: in, a slow move to the touch, a push that opens the latch, the door's pull."""
    go = lambda *a, **k: robot.go(*a, **{"drives": drives, **k})  # noqa: E731
    go(_told(), 30, step_mm=3.0)
    go(_told(stage=AT), 16)
    go(_told(lv.FORWARD, AT, lead=8.0), 12, step_mm=1.0)
    go(_told(lv.PUSH, AT, touch=True, lead=14.0), 10, push_n=9.0)
    go(_told(lv.WAIT, AT, lead=0.0), 2, push_n=3.0)
    go(_told(lv.PUSH, AT, touch=True, lead=18.2), 9, push_n=12.4)
    go(_told(lv.PULL, OUT, touch=True, out=True, lead=-9.0), 45, push_n=-21.0)
    go(_told(stage=OUT, out=True), 15)


def _lines(path, part):
    """The report's lines on one episode."""
    text = "\n".join(al.report(path))
    parts = text.split("\n\n")
    return next(p for p in parts if p.startswith(part))


# ---- the files ----


def test_every_episode_gets_its_own_file_and_every_row_is_on_disk_at_once(tmp_path):
    log = al.Log(tmp_path / "runs", ABOUT)
    for n in (3, 5):
        log.episode()
        robot = Robot(log)
        for k in range(n):
            robot.go(_told())
            rows = al.read(log.folder / f"episode_{log.number:03d}.csv")
            assert len(rows["t_s"]) == k + 1
    assert sorted(p.name for p in log.folder.iterdir()) == [
        "episode_001.csv",
        "episode_002.csv",
        "run.json",
    ]
    assert json.loads((log.folder / "run.json").read_text())["addon"] == "outputs/addon3"
    other = al.Log(tmp_path / "runs", ABOUT)  # a second run in the same second
    other.episode()
    Robot(other).go(_told())
    assert other.folder != log.folder


def test_an_episode_without_a_frame_leaves_no_file(tmp_path):
    log = al.Log(tmp_path, ABOUT)
    log.episode()
    log.episode()
    Robot(log).go(_told())
    log.close()
    assert [p.name for p in log.folder.glob("*.csv")] == ["episode_001.csv"]


def test_a_row_says_what_the_addon_saw_and_what_went_out(tmp_path):
    log = al.Log(tmp_path, ABOUT)
    log.episode()
    robot = Robot(log)
    robot.go(_told(lv.PUSH, AT, touch=True, lead=12.0), push_n=8.25)
    robot.go(_told(touch=None), drives="watch")
    robot.go(None, drives="off")
    rows = al.read(log.folder / "episode_001.csv")
    assert rows["act"].tolist() == ["push", "nothing", ""]
    assert rows["drives"].tolist() == ["add-on", "watch", "off"]
    np.testing.assert_allclose(rows["t_s"], [0.0, 1 / 15, 2 / 15], atol=1e-3)
    np.testing.assert_allclose(rows["touch"], [1.0, np.nan, np.nan])
    np.testing.assert_allclose(rows["lead_z"], [12.0, -4.0, np.nan])
    np.testing.assert_allclose(rows["sent_z"], [12.0, -4.0, -4.0], atol=1e-3)
    np.testing.assert_allclose(rows["push_n"], [8.25, np.nan, np.nan])
    np.testing.assert_allclose([rows[k][0] for k in ("x_m", "y_m", "z_m")], PLACE)
    np.testing.assert_allclose([rows[f"r{i}"][0] for i in range(1, 7)], mat_to_rot6d(TILT))


def test_a_full_disk_ends_the_log_not_the_run(tmp_path, caplog):
    log = al.Log(tmp_path, ABOUT)
    log.episode()
    robot = Robot(log)
    robot.go(_told())

    def full(_):
        raise OSError(28, "No space left on device")

    log.file.close()
    log.file = type("Full", (), {"write": staticmethod(full), "close": lambda self: None})()
    robot.go(_told(), 3)  # no error
    assert sum("No space left" in r.message for r in caplog.records) == 1
    log.episode()  # the next episode tries again
    robot.go(_told())
    assert len(al.read(log.folder / "episode_002.csv")["t_s"]) == 1


# ---- the report ----


def test_what_is_told_of_an_episode_that_opened_the_latch(tmp_path):
    log = al.Log(tmp_path, ABOUT)
    log.episode()
    robot = Robot(log)
    _opens(robot)
    robot.go(_told(stage=OUT, out=True), gap=0.5)
    text = _lines(log.folder, "episode 1 ")
    for said in (
        "episode 1 (the add-on drives): 9.7 s, 140 frames, 14.3 a second, the longest gap 0.50 s",
        "the add-on took 9 ms a frame (median), 9 ms in the slowest of 10",
        "the latch in the picture after 2.0 s, the handle out after 5.3 s",
        "touched in 64 frames, 0 of them on the way",
        "slow move after 3.1 s: 0.8 s, 11 mm on, then a touch",
        "push after 3.9 s: 1.4 s, 18.2 mm ahead, 12.4 N, then the handle was out",
        "the door's pull: 3.0 s",
        "the hardest push 12.4 N",
    ):
        assert said in text, said
    assert all(len(line) <= 100 for line in text.splitlines())


def test_how_a_push_or_a_move_ended_is_told(tmp_path):
    log = al.Log(tmp_path, ABOUT)
    log.episode()
    robot = Robot(log)
    robot.go(_told(lv.FORWARD, AT, lead=5.0), 75, step_mm=0.1)
    robot.go(_told(stage=AT, rests=True), 5)
    robot.go(_told(lv.FORWARD, AT, lead=5.0), 6)
    robot.go(_told(), 5)
    robot.go(_told(lv.PUSH, AT, touch=True, lead=20.0), 30, push_n=13.0)
    robot.go(_told(stage=AT, touch=True, rests=True), 5)
    robot.go(_told(lv.PUSH, AT, touch=True, lead=6.0), 6, push_n=4.0)
    robot.go(_told(stage=WAY), 5)
    robot.go(_told(lv.PUSH, AT, touch=True, lead=6.0), 6)  # no torques: no newtons
    robot.go(None, 5, drives="off")
    robot.go(_told(lv.PUSH, AT, touch=True, lead=6.0), 6)
    lines = _lines(log.folder, "episode 1 ").splitlines()
    moves = [line for line in lines if "slow move" in line]
    pushes = [line for line in lines if "  push after" in line]
    assert moves[0].endswith("5.0 s, 7 mm on, then it gave up")
    assert moves[1].endswith("0.4 s, 0 mm on, then the picture no longer showed the latch")
    assert pushes[0].endswith("2.0 s, 20.0 mm ahead, 13.0 N, then it gave up")
    assert pushes[1].endswith("0.4 s, 6.0 mm ahead, 4.0 N, then the touch was gone")
    assert pushes[2].endswith("0.4 s, 6.0 mm ahead, then the add-on failed")
    assert pushes[3].endswith("0.4 s, 6.0 mm ahead, then the episode ended")
    assert "nothing added in 5 frames: the add-on failed" in "\n".join(lines)


def test_stopped_streams_and_another_rate_are_told(tmp_path):
    log = al.Log(tmp_path, ABOUT)
    log.episode()
    robot = Robot(log)
    robot.go(_told(), 20, gap=1 / 30)
    robot.go(_told(), 9, drives="blind", gap=1 / 30)
    text = _lines(log.folder, "episode 1 ")
    assert "30.0 a second" in text and "it learned from 15 a second" in text
    assert "nothing added in 9 frames: the camera or a skin sent nothing new" in text
    log.episode()
    Robot(log).go(_told(), 40, gap=1 / 14)  # as near as a loop gets
    text = _lines(log.folder, "episode 2 ")
    assert "learned from" not in text and "nothing added" not in text


def test_touches_on_the_way_are_counted(tmp_path):
    log = al.Log(tmp_path, ABOUT)
    log.episode()
    Robot(log).go(_told(touch=True), 7)
    assert "touched in 7 frames, 7 of them on the way" in _lines(log.folder, "episode 1 ")


def test_an_episode_it_only_watched_says_what_it_would_have_done(tmp_path):
    log = al.Log(tmp_path, ABOUT)
    log.episode()
    _opens(Robot(log), drives="watch")
    text = _lines(log.folder, "episode 1 ")
    assert text.startswith("episode 1 (the add-on watches, GR00T drives alone): ")
    # what it asked for, and what GR00T's own command did
    assert "push after 3.9 s: 1.4 s, 18.2 mm ahead asked, -4.0 sent, 12.4 N" in text


def test_the_last_lines_count_over_the_episodes(tmp_path):
    log = al.Log(tmp_path, ABOUT)
    for opens in (True, False, True):
        log.episode()
        robot = Robot(log)
        if opens:
            _opens(robot)
        else:
            robot.go(_told(lv.PUSH, AT, touch=True, lead=20.0), 30, push_n=14.6)
            robot.go(_told(rests=True), 10)
    lines = al.report(log.folder)
    assert lines[0].startswith("a run of 3 episodes, the add-on outputs/addon3, its cap 20 mm")
    assert "the handle seen out in 2 of 3 episodes" in lines[-2]
    assert "3 pushes, 2 of them until the handle was out" in lines[-2]
    assert lines[-1].endswith("the hardest push 14.6 N, in episode 2")


def test_the_command_line_finds_the_newest_run(tmp_path, capsys):
    for stamp, n in (("20270105_101500", 2), ("20270105_113000", 1)):
        log = al.Log(tmp_path, {**ABOUT, "addon": stamp})
        for _ in range(n):
            log.episode()
            Robot(log).go(_told(), 3)
        log.close()
        log.folder.rename(tmp_path / stamp)
    assert al.main([str(tmp_path)]) == 0
    assert "the add-on 20270105_113000" in capsys.readouterr().out
    assert al.main([str(tmp_path / "20270105_101500")]) == 0
    assert "a run of 2 episodes" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no run"):
        al.main([str(tmp_path / "elsewhere")])


# ---- newtons ----


def test_the_push_in_newtons_is_the_recordings(tmp_path):
    rng = np.random.default_rng(4)
    home = np.array([0.42, -0.01, -0.33, -2.69, 0.10, 4.26, -0.01])
    n = 40
    q = home + np.cumsum(rng.normal(0, 2e-3, (n, 7)), axis=0)
    _, flange = audit.fr3_joint_frames(q)
    pos, rot = flange[:, :3, 3] + 0.2 * flange[:, :3, 2], flange[:, :3, :3]
    tau = rng.normal(0, 0.05, (n, 7)) + [0.3, -1.1, 0.2, 0.6, 0.0, 0.1, -0.2]
    push = np.zeros((n, 3))
    push[20:, 2] = np.linspace(2.0, 15.0, 20)  # along the fingertips
    for i in range(n):
        J = audit.fr3_jacobian_at(q[i : i + 1], pos[i : i + 1])[0]
        tau[i] += J[:3].T @ rot[i] @ push[i]
    cols = {
        it.JOINTS_KEY: q,
        it.EXT_TORQUE_KEY: tau,
        it.POSE_KEY: np.c_[pos, [mat_to_rot6d(r) for r in rot]],
        "episode": np.zeros(n, int),
    }
    want = it.arm_force(cols)["push_tcp"][:, 2]
    force = al.Force()
    for _ in range(2):  # the second time after a reset
        got = [force.step(q[i], tau[i], pos[i], rot[i]) for i in range(n)]
        assert got[:9] == [None] * 9
        np.testing.assert_allclose(got[9:], want[9:], atol=1e-9)
        assert got[-1] == pytest.approx(15.0, abs=1.5)
        force.reset()
