"""align_to_demo.py: the target, the error, the keyboard jog and the live loop.

The loop is driven with a fake robot, camera, window and key sequence, and a
stand-in tracker with RoboTracker's contract, so it runs without ROS, a GPU or
a display. Needs numpy and scipy; drawing and the loop also need opencv.

Run: python -m pytest tests/test_align_to_demo.py -v
"""

from __future__ import annotations

import importlib.util
import sys
import time
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("align_to_demo", REPO / "crisp_gym" / "scripts" / "align_to_demo.py")
al = importlib.util.module_from_spec(SPEC)
sys.modules["align_to_demo"] = al  # dataclasses look their module up while it loads
SPEC.loader.exec_module(al)

needs_cv2 = pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="needs opencv")
H, W = 480, 640
POINTS = ["button_a", "button_b", "door_a", "door_b"]


def _target(visible=(True, True, True, False)):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    xy = np.array([[200.0, 250.0], [215.0, 260.0], [400.0, 100.0], [420.0, 380.0]])
    return al.AlignTarget(image=image, points=list(POINTS), xy=xy, visible=np.array(visible))


# ── the target ────────────────────────────────────────────────────────────────


def test_a_target_is_the_tracked_positions_at_the_chosen_frame(tmp_path):
    T = 10
    tracks = np.stack([np.stack([[100.0 + t, 50.0], [300.0, 200.0 + t]]) for t in range(T)])
    visible = np.ones((T, 2), bool)
    visible[4, 1] = False
    np.savez(tmp_path / "ep.npz", tracks=tracks, visible=visible,
             points=np.array(["button_a", "door_a"]), image_size=np.array([H // 2, W // 2]))
    image = np.zeros((H, W, 3), np.uint8)  # tracks were made at half size: positions are rescaled
    t = al.target_from_tracks(image, tmp_path / "ep.npz", 4, source={"episode": 7})
    np.testing.assert_allclose(t.xy[0], al.scale_xy([[104.0, 50.0]], (H // 2, W // 2), (H, W))[0], atol=1e-4)
    assert t.visible.tolist() == [True, False] and t.points == ["button_a", "door_a"]
    sub = al.target_from_tracks(image, tmp_path / "ep.npz", 4, points=["button_a"])
    assert sub.points == ["button_a"]
    t.save(tmp_path / "t.npz")
    back = al.AlignTarget.load(tmp_path / "t.npz")
    np.testing.assert_allclose(back.xy, t.xy)
    assert back.points == t.points and back.source == {"episode": 7} and back.image.shape == (H, W, 3)
    with pytest.raises(SystemExit, match="outside"):
        al.target_from_tracks(image, tmp_path / "ep.npz", 10)


def test_a_frame_without_visible_points_is_refused(tmp_path):
    np.savez(tmp_path / "ep.npz", tracks=np.zeros((3, 1, 2)), visible=np.zeros((3, 1), bool),
             points=np.array(["button_a"]), image_size=np.array([H, W]))
    with pytest.raises(SystemExit, match="no point is visible"):
        al.target_from_tracks(np.zeros((H, W, 3), np.uint8), tmp_path / "ep.npz", 1)


# ── the error and the guidance ────────────────────────────────────────────────


def test_the_similarity_fit_recovers_a_known_motion():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 400, (6, 2))
    a = np.radians(10.0)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = 1.2 * src @ R.T + np.array([30.0, -12.0])
    s, angle, shift = al.similarity_fit(src, dst)
    assert s == pytest.approx(1.2, rel=1e-6) and angle == pytest.approx(10.0, abs=1e-6)
    np.testing.assert_allclose(shift, dst.mean(0) - src.mean(0))


def test_the_summary_and_the_words():
    t = _target()
    live = t.xy - np.array([18.0, -5.0])  # the points sit 18 px left of and 5 px below their targets
    live_vis = np.array([True, True, False, True])
    s = al.alignment_summary(live, live_vis, t)
    assert s["seen"] == 2  # door_a not seen live, door_b not in the target
    np.testing.assert_allclose(s["errors"][:2], np.hypot(18, 5))
    assert np.isnan(s["errors"][2]) and np.isnan(s["errors"][3])
    text = al.guidance(s)
    assert "right 18 px" in text and "up 5 px" in text and "x1.00" in text
    assert al.guidance(al.alignment_summary(live, np.zeros(4, bool), t)) == "no point seen in both images"


# ── the keyboard jog ──────────────────────────────────────────────────────────


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# Franka TCP as recorded: x up (world +z), y = world -y, z (approach) = world +x
FRANKA_TCP = Rotation.from_matrix(np.column_stack([[0, 0, 1], [0, -1, 0], [1, 0, 0]]))


def _jogger(**kw):
    clock = Clock()
    j = al.Jogger(np.array([0.44, 0.0, 0.43]), FRANKA_TCP, clock=clock, **kw)
    return j, clock


def test_keys_move_and_turn_in_the_tcp_frame():
    j, clock = _jogger(preset=2)  # 5 mm / 2 deg
    new, _ = j.press("w", j.pos, j.rot)  # forward = TCP +z = world +x for this mount
    np.testing.assert_allclose(new[0], [0.445, 0.0, 0.43], atol=1e-9)
    clock.t += 1
    new, _ = j.press("r", j.pos, j.rot)  # TCP +x = world up
    np.testing.assert_allclose(new[0], [0.445, 0.0, 0.435], atol=1e-9)
    clock.t += 1
    new, _ = j.press("u", j.pos, j.rot)  # turn about the approach axis, in the TCP frame
    np.testing.assert_allclose((FRANKA_TCP.inv() * new[1]).as_rotvec(), [0, 0, np.radians(2)], atol=1e-9)
    assert j.offset()[0] == pytest.approx(np.hypot(0.005, 0.005)) and j.offset()[1] == pytest.approx(2.0)


def test_step_presets():
    j, _ = _jogger()
    assert j.press("1", j.pos, j.rot) == (None, "step 1 mm / 0.5 deg")
    new, _ = j.press("s", j.pos, j.rot)
    assert np.linalg.norm(new[0] - j.start_pos) == pytest.approx(0.001)


def test_presses_closer_than_the_interval_are_ignored():
    j, clock = _jogger(min_interval=0.2)
    assert j.press("w", j.pos, j.rot)[0] is not None
    clock.t += 0.1
    assert j.press("w", j.pos, j.rot) == (None, "")
    clock.t += 0.2
    assert j.press("w", j.pos, j.rot)[0] is not None


def test_the_target_waits_for_the_arm():
    j, clock = _jogger(preset=3, max_lead_m=0.015)  # 10 mm steps
    behind = j.start_pos.copy()  # the arm does not move (contact)
    assert j.press("w", behind, FRANKA_TCP)[0] is not None
    clock.t += 1
    new, msg = j.press("w", behind, FRANKA_TCP)
    assert new is None and "not caught up" in msg
    j.sync(behind, FRANKA_TCP)  # t: re-sync
    clock.t += 1
    assert j.press("w", behind, FRANKA_TCP)[0] is not None


def test_the_session_limits_hold():
    j, clock = _jogger(preset=3, max_offset_m=0.025, max_rot_deg=12.0)
    for _ in range(2):
        assert j.press("w", j.pos, j.rot)[0] is not None
        clock.t += 1
    new, msg = j.press("w", j.pos, j.rot)
    assert new is None and "25 mm from the start" in msg
    for _ in range(2):  # 5 deg each
        assert j.press("j", j.pos, j.rot)[0] is not None
        clock.t += 1
    new, msg = j.press("j", j.pos, j.rot)
    assert new is None and "12 deg" in msg
    j.restart(j.pos, j.rot)  # after homing: a new origin
    clock.t += 1
    assert j.press("w", j.pos, j.rot)[0] is not None


# ── the tracker thread ────────────────────────────────────────────────────────


def _shift_tracker(shift=(10.0, 0.0), vis=0.9, seen=None, fail=False):
    def track(frames, q, qf):
        if fail:
            raise RuntimeError("cuda out of memory")
        if seen is not None:
            seen.append(int(frames[1][0, 0, 0]))
        q = np.asarray(q, np.float32)
        return np.stack([q, q + np.asarray(shift, np.float32)]), np.full((2, len(q)), vis, np.float32)

    return track


def _wait(worker, seq, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        r = worker.latest()
        if r is not None and r["seq"] >= seq:
            return r
        time.sleep(0.01)
    raise AssertionError("the tracker thread did not answer")


@needs_cv2
def test_the_worker_maps_the_match_back_to_live_pixels():
    t = _target()
    w = al.TrackerWorker(t, _shift_tracker(shift=(10.0, 0.0)))
    w.start()
    try:
        live = np.zeros((H, W, 3), np.uint8)
        w.submit(live)
        r = _wait(w, 1)
    finally:
        w.stop()
    q = al.scale_xy(t.xy[:3], (H, W), al.TRACK_SIZE)
    want = al.scale_xy(q + np.array([10.0, 0.0]), al.TRACK_SIZE, (H, W))
    np.testing.assert_allclose(r["xy"][:3], want, atol=1e-3)
    assert r["visible"].tolist() == [True, True, True, False] and np.isnan(r["xy"][3]).all()
    assert r["error"] is None and r["ms"] >= 0


@needs_cv2
def test_the_newest_frame_wins_and_errors_are_reported():
    seen = []
    t = _target()
    w = al.TrackerWorker(t, _shift_tracker(seen=seen))
    for k in range(5):  # all submitted before the thread runs: only the last is matched
        w.submit(np.full((H, W, 3), k, np.uint8))
    w.start()
    try:
        assert _wait(w, 5)["seq"] == 5
    finally:
        w.stop()
    assert seen == [4]
    w2 = al.TrackerWorker(t, _shift_tracker(fail=True))
    w2.start()
    try:
        w2.submit(np.zeros((H, W, 3), np.uint8))
        assert "out of memory" in _wait(w2, 1)["error"]
    finally:
        w2.stop()


# ── the window ────────────────────────────────────────────────────────────────


@needs_cv2
def test_the_view_shows_both_frames_and_a_status_bar():
    t = _target()
    result = {"xy": t.xy + 20, "visible": np.array([True, True, True, False]), "ms": 80.0, "error": None}
    s = al.alignment_summary(result["xy"], result["visible"], t)
    img = al.draw_view(t.image, t, result, s, ["line a", "line b"])
    assert img.shape == (H + 20 * 3 + 10, 2 * W, 3)  # error line + 2 status lines


# ── the live loop ─────────────────────────────────────────────────────────────


class FakeRobot:
    def __init__(self):
        self.pose = types.SimpleNamespace(position=np.array([0.44, 0.0, 0.43]), orientation=FRANKA_TCP)
        self.targets = []

    @property
    def end_effector_pose(self):  # the arm follows its target exactly
        return types.SimpleNamespace(position=self.pose.position.copy(), orientation=self.pose.orientation)

    def set_target(self, pose):
        self.targets.append(pose)
        self.pose = types.SimpleNamespace(position=np.asarray(pose.position, float), orientation=pose.orientation)


class FakeEnv:
    def __init__(self, image):
        cam = types.SimpleNamespace(config=types.SimpleNamespace(camera_name="oakw_cam"), current_image=image)
        self.cameras = [cam]
        self.robot = FakeRobot()
        self.calls = []

    def reset(self):
        self.calls.append("reset")

    def home(self, blocking=True):
        self.calls.append("home")
        self.robot.pose = types.SimpleNamespace(position=np.array([0.40, 0.05, 0.45]), orientation=FRANKA_TCP)

    def clip_position_for_safety(self, p):
        return np.minimum(p, [0.46, 1.0, 1.0])  # a wall at x = 0.46


def _session(keys, **kw):
    shown = []
    it = iter(keys)

    def read_key():
        time.sleep(0.02)  # let the tracker thread run between ticks
        return next(it)

    s = al.AlignSession(_target(), _shift_tracker(), camera_key="observation.images.oakw_cam",
                        make_pose=lambda p, r: types.SimpleNamespace(position=np.asarray(p, float), orientation=r),
                        jog_kwargs={"min_interval": 0.0, "preset": 2}, show=shown.append, read_key=read_key, **kw)
    return s, shown


@needs_cv2
def test_deploy_mode_jogs_then_starts_on_enter():
    env = FakeEnv(_target().image)
    s, shown = _session([None, "w", "w", "a", None, "enter"])
    assert s.run(env, mode="deploy") == "start"
    assert env.calls == ["reset"]
    positions = [np.asarray(p.position) for p in env.robot.targets]
    np.testing.assert_allclose(positions[0], [0.44, 0.0, 0.43])  # holds where it is first
    np.testing.assert_allclose(positions[2], [0.45, 0.0, 0.43], atol=1e-9)  # two steps forward
    np.testing.assert_allclose(positions[3], [0.45, 0.005, 0.43], atol=1e-9)  # a = TCP -y = world +y
    assert len(shown) == 6 and shown[-1].shape[1] == 2 * W


@needs_cv2
def test_the_safety_box_clips_and_homing_needs_confirmation():
    env = FakeEnv(_target().image)
    s, _ = _session(["w"] * 6 + ["h", "n", "h", "y", "w", "q"])
    assert s.run(env, mode="standalone") == "quit"
    xs = [float(p.position[0]) for p in env.robot.targets]
    assert max(xs) == pytest.approx(0.46)  # never past the wall
    assert env.calls == ["reset", "home", "reset"]  # h then n cancelled; h then y homed
    np.testing.assert_allclose(env.robot.targets[-1].position, [0.405, 0.05, 0.45], atol=1e-9)  # jog from home


@needs_cv2
def test_resync_sets_the_target_to_the_measured_pose():
    env = FakeEnv(_target().image)
    s, _ = _session(["w", "t", "q"])
    s.run(env)
    np.testing.assert_allclose(env.robot.targets[-1].position, env.robot.targets[-2].position)


def test_a_missing_camera_is_named():
    env = FakeEnv(np.zeros((H, W, 3), np.uint8))
    s, _ = _session(["q"], )
    s.camera_key = "observation.images.other"
    with pytest.raises(SystemExit, match="no camera observation.images.other"):
        s.run(env)


# ── --terminal: no window ─────────────────────────────────────────────────────


def test_terminal_keys_are_decoded():
    assert al.decode_key(b"w") == al.decode_key(b"W") == "w"
    assert al.decode_key(b"\r") == al.decode_key(b"\n") == "enter"
    assert al.decode_key(b"\x1b") == "esc"
    assert al.decode_key(b"\x1b[A") is None  # an arrow key neither quits nor jogs
    assert al.decode_key(b"") is None


@pytest.mark.skipif(not hasattr(__import__("os"), "openpty"), reason="needs a pseudo-terminal")
def test_terminal_keys_come_one_by_one_and_the_terminal_is_restored():
    import os
    import termios

    master, slave = os.openpty()
    try:
        before = termios.tcgetattr(slave)
        keys = al.TerminalKeys(tick_ms=20, fd=slave)
        keys.open()
        assert not termios.tcgetattr(slave)[3] & termios.ICANON  # no Enter needed
        assert not termios.tcgetattr(slave)[3] & termios.ECHO  # keys are not echoed
        assert keys.read() is None  # nothing typed: one tick, then None
        os.write(master, b"d")
        assert keys.read() == "d"
        os.write(master, b"\x1b[A")
        assert keys.read() is None
        os.write(master, b"\x1b")
        assert keys.read() == "esc"
        os.write(master, b"\r")
        assert keys.read() == "enter"
        keys.close()
        assert termios.tcgetattr(slave) == before
        keys.close()  # twice is harmless
    finally:
        os.close(master)
        os.close(slave)


def test_terminal_mode_needs_a_terminal(monkeypatch):
    r, w = __import__("os").pipe()
    try:
        keys = al.TerminalKeys(fd=r)
        with pytest.raises(SystemExit, match="stdin is not a terminal"):
            keys.open()
    finally:
        __import__("os").close(r)
        __import__("os").close(w)


def test_align_terminal_env_variable(monkeypatch):
    kw = dict(camera_key="observation.images.oakw_cam", make_pose=lambda p, r: None)
    monkeypatch.delenv("ALIGN_TERMINAL", raising=False)
    assert not al.AlignSession(_target(), None, **kw).terminal
    monkeypatch.setenv("ALIGN_TERMINAL", "1")
    assert al.AlignSession(_target(), None, **kw).terminal
    monkeypatch.setenv("ALIGN_TERMINAL", "0")
    assert not al.AlignSession(_target(), None, **kw).terminal


@needs_cv2
def test_terminal_mode_says_where_the_points_must_move_and_what_a_key_did(monkeypatch):
    monkeypatch.delenv("ALIGN_TERMINAL", raising=False)
    env = FakeEnv(_target().image)
    lines, views = [], []
    keys = iter([None] * 15 + ["d"] + [None] * 25 + ["q"])

    def read_key():
        time.sleep(0.02)  # let the tracker thread run between ticks
        return next(keys)

    def track(frames, q, qf):
        # The points follow the arm: 10 camera px right of the target at the start,
        # and 2400 camera px per metre of world y (d = TCP +y = world -y moves them
        # left). The tracker works at 384x512, the camera is 480x640: x 1.25.
        q = np.asarray(q, np.float32)
        dx = (10.0 + 2400.0 * float(env.robot.pose.position[1])) / 1.25
        return np.stack([q, q + np.float32([dx, 0.0])]), np.full((2, len(q)), 0.9, np.float32)

    s = al.AlignSession(_target(), track, camera_key="observation.images.oakw_cam",
                        make_pose=lambda p, r: types.SimpleNamespace(position=np.asarray(p, float), orientation=r),
                        jog_kwargs={"min_interval": 0.0, "preset": 2}, show=views.append, read_key=read_key,
                        terminal=True, say=lines.append, print_every=0.0)
    assert s.run(env, mode="standalone") == "quit"
    text = "\n".join(lines)
    assert "terminal mode" in text and "Enter = log pose, q = quit" in text
    assert "error 10 px (button_a 10, button_b 10, door_a 10) | points must move: left 10 px" in text
    assert "after 'd': points moved left 12 px, error 10 -> 2 px" in text
    assert views == []  # no window, and no view drawn without a log
    np.testing.assert_allclose(env.robot.targets[-1].position, [0.44, -0.005, 0.43], atol=1e-9)


# ── recording: the analysis log ───────────────────────────────────────────────


def _rows(log_dir):
    import json

    (session,) = [d for d in Path(log_dir).iterdir() if d.is_dir()]
    return session, [json.loads(line) for line in (session / "log.jsonl").read_text().splitlines()]


@needs_cv2
def test_the_log_writes_rows_frames_and_the_view(tmp_path):
    log = al.AlignLog(tmp_path, label="episode_0003")
    log.row("track", xy=np.array([[1.0, np.nan]]), visible=np.array([True]), mean=float("nan"))
    name = log.frame(7, np.zeros((H, W, 3), np.uint8))
    for _ in range(3):
        log.view(np.zeros((100, 200, 3), np.uint8))
    log.close()
    session, rows = _rows(tmp_path)
    assert session.name.endswith("_episode_0003")
    assert rows[0]["xy"] == [[1.0, None]] and rows[0]["mean"] is None and rows[0]["type"] == "track"
    assert (session / name).exists() and name == "frames/000007.jpg"
    assert (session / "view.mp4").stat().st_size > 0


# ── recording: LeRobot episodes ───────────────────────────────────────────────


def _obs(k, size=8):
    return {"observation.state.cartesian": np.array([0.001 * k, 0, 0, 1, 0, 0, 0, 1, 0], np.float32),
            "observation.state.gripper": np.array([0.5], np.float32),
            "observation.images.cam": np.full((size, size, 3), k % 255, np.uint8)}


def _counting_obs(size=8):
    state = {"k": 0}

    def get_obs():
        state["k"] += 1
        return _obs(state["k"], size)

    return get_obs


def _until(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)


def test_recorded_actions_are_the_next_samples_pose():
    msgs = []
    rec = al.AlignEpisodeRecorder(msgs.append, _counting_obs(), task="align", fps=200)
    rec.begin()
    _until(lambda: rec.frames >= 6)
    saved, n = rec.end(save=True)
    assert saved and n == len([m for m in msgs if m["type"] == "FRAME"]) >= 6
    frames = [m["data"] for m in msgs if m["type"] == "FRAME"]
    for obs, action, task in frames:
        assert task == "align"
        np.testing.assert_allclose(action[0], obs["observation.state.cartesian"][0] + 0.001, atol=1e-6)
        assert action.shape == (10,) and action[-1] == pytest.approx(0.5)
    assert msgs[-1] == {"type": "SAVE_EPISODE"}


def test_unconfirmed_or_too_short_episodes_are_dropped():
    msgs = []
    rec = al.AlignEpisodeRecorder(msgs.append, _counting_obs(), task="align", fps=200, min_frames=10_000)
    rec.begin()
    _until(lambda: rec.frames >= 3)
    assert rec.end(save=True)[0] is False and msgs[-1] == {"type": "DELETE_EPISODE"}
    assert rec.end(save=True) == (False, 0)  # nothing running
    closed = []
    rec2 = al.AlignEpisodeRecorder(msgs.append, _counting_obs(), task="a", fps=200, close=lambda: closed.append(1))
    rec2.begin()
    rec2.close()
    assert closed == [1] and not rec2.active


class FakeRecorder:
    def __init__(self):
        self.calls, self.active = [], False

    def begin(self):
        self.calls.append("begin")
        self.active = True

    def end(self, save):
        self.calls.append(f"end({save})")
        self.active = False
        return save, 5


@needs_cv2
def test_deploy_saves_the_confirmed_alignment_and_logs_the_session(tmp_path):
    env = FakeEnv(_target().image)
    rec = FakeRecorder()
    s, _ = _session([None, None, "w", None, None, "enter"], log_dir=tmp_path, recorder=rec)
    assert s.run(env, mode="deploy", label="episode_0002") == "start"
    assert rec.calls == ["begin", "end(True)"]
    session, rows = _rows(tmp_path)
    types_ = [r["type"] for r in rows]
    assert types_[0] == "session" and types_[-1] == "end" and "track" in types_
    assert [r["key"] for r in rows if r["type"] == "key"] == ["w", "enter"]
    assert rows[-1]["reason"] == "start"
    assert [r for r in rows if r["type"] == "episode"][0]["saved"] is True
    track = [r for r in rows if r["type"] == "track"][0]
    assert (session / track["frame"]).exists() and len(track["xy"]) == 4
    assert set(track["measured"]) == {"position", "quat_xyzw"}
    assert (session / "view.mp4").exists()


@needs_cv2
def test_standalone_episodes_follow_enter_home_and_quit():
    env = FakeEnv(_target().image)
    rec = FakeRecorder()
    s, _ = _session(["w", "enter", "w", "h", "y", "w", "q"], recorder=rec)
    assert s.run(env, mode="standalone") == "quit"
    # Enter saves and starts a new one; homing drops it and starts again; q drops the last
    assert rec.calls == ["begin", "end(True)", "begin", "end(False)", "begin", "end(False)"]


@pytest.mark.skipif(importlib.util.find_spec("lerobot") is None, reason="needs lerobot")
def test_the_episodes_reach_crisp_gyms_dataset_writer(tmp_path, monkeypatch):
    """The real writer process: frames, save, discard, finalize; read back with lerobot."""
    for name in ("rclpy", "rclpy.executors", "std_msgs", "std_msgs.msg"):  # ROS is not needed to write
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["rclpy.executors"].SingleThreadedExecutor = object
    sys.modules["std_msgs.msg"].String = object
    if str(REPO) not in sys.path:
        monkeypatch.syspath_prepend(str(REPO))
    import lerobot.datasets.dataset_metadata as dm

    import crisp_gym.record.recording_manager as rm

    monkeypatch.setattr(dm, "HF_LEROBOT_HOME", tmp_path)  # where lerobot creates datasets
    monkeypatch.setattr(rm, "HF_LEROBOT_HOME", tmp_path)  # the forked writer inherits both
    cn = ["x", "y", "z"] + [f"rot6d_{i}" for i in range(6)]
    features = {
        "observation.images.cam": {"dtype": "video", "shape": (64, 64, 3), "names": ["height", "width", "channels"]},
        "observation.state.cartesian": {"dtype": "float32", "shape": (9,), "names": cn},
        "observation.state.gripper": {"dtype": "float32", "shape": (1,), "names": ["gripper"]},
        "observation.state": {"dtype": "float32", "shape": (10,), "names": cn + ["gripper"]},
        "action": {"dtype": "float32", "shape": (10,), "names": cn + ["gripper"]},
    }
    root = tmp_path / "local" / "align_ds"
    rec = al.AlignEpisodeRecorder.open_writer(features, "local/align_ds", "align", 30.0, _counting_obs(64),
                                              writer_start_method="fork", writer_startup_timeout=120.0,
                                              vcodec="libsvtav1")  # the recording default is h264_nvenc (GPU)
    rec.begin()
    _until(lambda: rec.frames >= 12)
    saved, n = rec.end(save=True)
    rec.begin()
    _until(lambda: rec.frames >= 4)
    rec.end(save=False)  # discarded
    rec.close()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/align_ds", root=root)
    assert saved and ds.meta.total_episodes == 1 and len(ds) == n
    state = np.stack([np.asarray(ds[i]["observation.state"]) for i in range(len(ds))])
    action = np.stack([np.asarray(ds[i]["action"]) for i in range(len(ds))])
    np.testing.assert_allclose(action[:-1, 0], state[1:, 0], atol=1e-6)  # action[t] = pose[t+1]


# ── export ────────────────────────────────────────────────────────────────────


@needs_cv2
def test_export_writes_the_target_and_a_preview(tmp_path, monkeypatch):
    T = 5
    tracks = np.tile(np.array([[[200.0, 250.0], [400.0, 100.0]]]), (T, 1, 1))
    tdir = tmp_path / "tracks"
    tdir.mkdir()
    np.savez(tdir / "episode_000003.npz", tracks=tracks, visible=np.ones((T, 2), bool),
             points=np.array(["button_a", "door_a"]), image_size=np.array([H, W]))
    fake = types.ModuleType("click_track_points")

    class Source:
        def __init__(self, root, camera, repo_id=None):
            self.root, self.camera = root, camera

        def frame(self, ep, f):
            return np.full((H, W, 3), 90, np.uint8)

    fake.LerobotFrameSource, fake.to_hwc_uint8 = Source, lambda x: x
    monkeypatch.setitem(sys.modules, "click_track_points", fake)
    out = tmp_path / "align" / "target.npz"
    assert al.main(["export", "--root", str(tmp_path), "--tracks", str(tdir), "--episode", "3",
                    "--frame", "2", "--out", str(out)]) == 0
    t = al.AlignTarget.load(out)
    assert t.points == ["button_a", "door_a"] and t.source["frame"] == 2
    assert out.with_suffix(".png").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
