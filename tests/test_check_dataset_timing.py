"""check_dataset_timing.py: the lag estimate, frozen stretches, stamps and episode ends.

The pieces are numpy only; the last test builds a small real LeRobot dataset
(skipped without lerobot) with a known camera lead and a camera stall, and
runs the whole script on it.

Run: python -m pytest tests/test_check_dataset_timing.py -v
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "crisp_gym" / "scripts"
SPEC = importlib.util.spec_from_file_location("check_dataset_timing", SCRIPTS / "check_dataset_timing.py")
ct = importlib.util.module_from_spec(SPEC)
sys.modules["check_dataset_timing"] = ct
SPEC.loader.exec_module(ct)


def _signal(n, seed=0):
    """A smooth, positive, irregular speed signal."""
    rng = np.random.default_rng(seed)
    raw = np.convolve(rng.standard_normal(n + 40), np.ones(7) / 7, mode="same")
    return np.abs(raw[20:20 + n]) + 0.05


# ── the lag ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("k", [0, 3, -4, 12])
def test_the_lag_is_the_shift_where_image_change_and_pose_speed_line_up(k):
    s = _signal(400 + 40)
    v = s[20:420]
    img = s[20 + k: 420 + k]  # img[t] = v[t + k]: the images are k frames AHEAD
    lag, r, edge = ct.estimate_lag(img, v, scan=(-8, 20))
    assert lag == pytest.approx(k, abs=0.2) and r > 0.99 and not edge


def test_a_lag_just_beyond_the_scan_is_marked_at_the_edge():
    s = _signal(440)
    lag, _, edge = ct.estimate_lag(s[20 + 6: 420 + 6], s[20:420], scan=(-5, 5))
    assert lag == 5 and edge
    lag, _, edge = ct.estimate_lag(s[20 - 6: 420 - 6], s[20:420], scan=(-5, 5))
    assert lag == -5 and edge


def test_a_flat_signal_gives_no_lag_instead_of_an_error():
    lag, r, edge = ct.estimate_lag(np.ones(100), _signal(100))
    assert np.isnan(lag) and np.isnan(r) and not edge


def test_the_thirds_see_a_delay_that_starts_late_in_the_episode():
    s = _signal(660, seed=3)
    v = s[30:630]
    img = s[30:630].copy()
    img[400:] = s[30 + 400 - 4: 630 - 4]  # from row 400 the images run 4 frames BEHIND
    first, middle, last = ct.thirds(img, v)
    assert first[0] == pytest.approx(0, abs=0.2) and middle[0] == pytest.approx(0, abs=0.2)
    assert last[0] == pytest.approx(-4, abs=0.3)


def test_windows_cover_the_episode_in_steps():
    s = _signal(300)
    wins = ct.windows(s, s, win=90, step=15)
    assert [w[0] for w in wins] == list(range(0, 300 - 90 + 1, 15))
    assert all(lag == pytest.approx(0, abs=0.2) for _, lag, _ in wins)


def test_pose_speed_scales_position_and_rotation_and_ignores_extra_dims():
    t = np.arange(50, dtype=float)
    pose = np.zeros((50, 10))
    pose[:, 0] = t * 0.001          # 1 mm per row
    pose[:, 3] = np.sin(t * 0.1)    # a rotation dim
    pose[:, 9] = np.cos(t)          # the gripper: not part of the pose
    v = ct.pose_speed(pose)
    pose[:, 9] = 0
    np.testing.assert_allclose(ct.pose_speed(pose), v)
    assert v.shape == (49,)
    assert ct.pose_speed(pose[:, :3]).shape == (49,)  # position only works too


# ── frozen frames ─────────────────────────────────────────────────────────────


def _moving_pose(n, mm_per_row=2.0):
    pose = np.zeros((n, 9))
    pose[:, 0] = np.arange(n) * mm_per_row / 1000.0
    return pose


def test_a_camera_stall_while_the_hand_moves_is_found():
    rng = np.random.default_rng(1)
    gray = rng.uniform(0, 255, (300, 12, 16))
    gray[241:246] = gray[240]  # 5 repeated frames after row 240
    gray[100] = gray[99]  # one repeated frame: a single, not a stall
    stalls, singles, typical = ct.frozen_while_moving(ct.image_change(gray), _moving_pose(300))
    assert [(a, b) for a, b, _ in stalls] == [(240, 244)]
    assert singles == 1 and typical == pytest.approx(2.0)
    assert stalls[0][2] == pytest.approx(2.0 * 7, rel=0.01)  # the hand moved 14 mm meanwhile


def test_a_still_image_while_the_hand_stands_still_is_not_a_stall():
    rng = np.random.default_rng(2)
    gray = rng.uniform(0, 255, (200, 12, 16))
    gray[101:106] = gray[100]
    pose = _moving_pose(200)
    pose[100:107] = pose[100]  # the hand stops for those rows
    stalls, singles, _ = ct.frozen_while_moving(ct.image_change(gray), pose)
    assert stalls == [] and singles == 0


def test_runs():
    assert ct.runs([False, True, True, False, True]) == [(1, 2), (4, 4)]
    assert ct.runs([]) == []


# ── stamps and ends ───────────────────────────────────────────────────────────


def test_good_stamps_pass():
    n, fps = 120, 15.0
    assert ct.stamp_problems(np.arange(n) / fps, np.arange(n), fps, video_frames=120.0) == []
    assert ct.stamp_problems(np.arange(n) / fps + 5e-5, np.arange(n), fps) == []  # within the tolerance


def test_bad_stamps_are_named():
    n, fps = 120, 15.0
    ts = np.arange(n) / fps
    gap = ts.copy()
    gap[60:] += 0.2  # 3 frames missing at row 60
    out = ct.stamp_problems(gap, np.arange(n), fps)
    assert len(out) == 1 and "rows 59->60 are 266.7 ms apart (expected 66.7)" in out[0]
    assert "starts at 0.5000 s" in ct.stamp_problems(ts + 0.5, np.arange(n), fps)[0]
    fi = np.arange(n)
    fi[50:] += 1
    assert "frame_index is not 0..119 (1 break(s)" in ct.stamp_problems(ts, fi, fps)[0]
    assert "video covers 125.0 frames for 120 rows" in ct.stamp_problems(ts, np.arange(n), fps, 125.0)[0]
    assert ct.stamp_problems([], [], fps) == ["no rows"]


def test_rows_showing_the_next_episodes_image_are_counted():
    a, b, c, d, e = (np.full((2, 2, 3), i, np.uint8) for i in range(5))
    assert ct.overflow_rows([a, b, c, d], [c, d, e]) == 2
    assert ct.overflow_rows([a, b, c, d], [e, d]) == 0
    assert ct.overflow_rows([a, None], [None, b]) == 0  # rows without an image never match
    assert ct.overflow_rows([a, b], [a, b, c]) == 2


def test_the_default_camera_is_the_only_one(tmp_path):
    (tmp_path / "meta").mkdir()
    info = tmp_path / "meta" / "info.json"
    info.write_text(json.dumps({"features": {"observation.images.oakw_cam": {"dtype": "video"},
                                             "observation.state": {"dtype": "float32"}}}))
    assert ct.default_camera(tmp_path, None) == "observation.images.oakw_cam"
    assert ct.default_camera(tmp_path, "observation.images.other") == "observation.images.other"
    info.write_text(json.dumps({"features": {"observation.images.a": {"dtype": "video"},
                                             "observation.images.b": {"dtype": "image"}}}))
    with pytest.raises(SystemExit, match="2 cameras"):
        ct.default_camera(tmp_path, None)
    with pytest.raises(SystemExit, match="is .* a LeRobot dataset"):
        ct.default_camera(tmp_path / "nothing", None)


def test_evenly_spaced_episodes():
    assert ct.evenly(list(range(97)), 8) == [0, 14, 27, 41, 55, 69, 82, 96]
    assert ct.evenly([3, 5], 8) == [3, 5]


# ── the whole script on a real (small) LeRobot dataset ────────────────────────


def _grating(cycles: float, size: int = 64) -> np.ndarray:
    """A sine grating; moving it by a fraction of a cycle changes the image by an amount that grows with the move."""
    u = np.arange(size)[None, :] / 16.0
    row = 127.5 + 110.0 * np.sin(2 * np.pi * (u + cycles))
    return np.repeat(np.repeat(row, size, 0)[..., None], 3, -1).astype(np.uint8)


def _make_dataset(root: Path, n_episodes=3, rows=150, lead=2, stall=(1, 60, 5), fps=15):
    """Episodes whose image runs ``lead`` frames AHEAD of the pose, with a camera stall planted in one."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.images.cam": {"dtype": "video", "shape": (64, 64, 3), "names": ["height", "width", "channels"]},
        "observation.state.cartesian": {"dtype": "float32", "shape": (9,), "names": None},
        "action": {"dtype": "float32", "shape": (10,), "names": None},
    }
    ds = LeRobotDataset.create(repo_id="local/timing_check", fps=fps, root=root, features=features,
                               use_videos=True)
    for ep in range(n_episodes):
        speed = 0.02 + 0.15 * _signal(rows + lead, seed=10 + ep) / 1.5  # cycles of the grating per row
        cycles = np.concatenate([[0.0], np.cumsum(speed)])[: rows + lead]
        last = None
        for t in range(rows):
            image = _grating(cycles[t + lead])  # the picture is where the pose will be `lead` rows later
            if stall and ep == stall[0] and stall[1] <= t < stall[1] + stall[2]:
                image = last  # the camera repeats its last frame while the hand keeps moving
            last = image
            pose = np.array([cycles[t] * 0.004, 0, 0.4, 1, 0, 0, 0, 1, 0], np.float32)
            ds.add_frame({"observation.images.cam": image, "observation.state.cartesian": pose,
                          "action": np.append(pose, 1.0).astype(np.float32), "task": "timing check"})
        ds.save_episode()
    ds.finalize()
    return root


@pytest.mark.skipif(importlib.util.find_spec("lerobot") is None or importlib.util.find_spec("cv2") is None,
                    reason="needs lerobot and opencv")
def test_the_script_finds_the_planted_camera_lead_and_stall(tmp_path, capsys):
    root = _make_dataset(tmp_path / "ds")
    out = tmp_path / "pictures"
    code = ct.main([str(root), "--episodes", "0", "1", "2", "--windows", "--tail", "5", "--out", str(out)])
    text = capsys.readouterr().out
    assert code == 0, text
    assert "3 episodes, 450 rows, fps 15, camera observation.images.cam" in text
    assert "== stamps" in text and "all fine" in text
    assert "== ends" in text and "all clean" in text
    rows = {int(line.split()[0]): line for line in text.splitlines()
            if line.strip() and line.split()[0].isdigit() and "(r " in line}
    for ep in (0, 1, 2):
        whole = float(rows[ep].split()[2])
        assert whole == pytest.approx(2.0, abs=0.5), rows[ep]  # images 2 frames ahead of the pose
    assert "rows 59-64" in rows[1] and rows[0].rstrip().endswith("never")
    assert "image frozen rows 59-64 (5 frames)" in text
    assert sorted(p.name for p in out.iterdir()) == [f"lag_episode_{e:03d}.png" for e in (0, 1, 2)]


@pytest.mark.skipif(importlib.util.find_spec("lerobot") is None or importlib.util.find_spec("cv2") is None,
                    reason="needs lerobot and opencv")
def test_broken_stamps_fail_the_run(tmp_path, capsys):
    import pyarrow.parquet as pq

    root = _make_dataset(tmp_path / "ds", n_episodes=2, rows=60, stall=None)
    for f in sorted((root / "data").rglob("*.parquet")):  # shift episode 1's timestamps by 0.2 s from row 30
        table = pq.read_table(f)
        ts = table.column("timestamp").to_pylist()
        ep = table.column("episode_index").to_pylist()
        fi = table.column("frame_index").to_pylist()
        ts = [t + (0.2 if e == 1 and i >= 30 else 0.0) for t, e, i in zip(ts, ep, fi)]
        table = table.set_column(table.schema.get_field_index("timestamp"), "timestamp",
                                 __import__("pyarrow").array(ts, table.schema.field("timestamp").type))
        pq.write_table(table, f)
    code = ct.main([str(root), "--checks", "stamps"])
    text = capsys.readouterr().out
    assert code == 1
    assert "episode 1: 1 step(s) not 1/fps: rows 29->30 are 266.7 ms apart" in text
