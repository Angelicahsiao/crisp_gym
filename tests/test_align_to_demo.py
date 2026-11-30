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
