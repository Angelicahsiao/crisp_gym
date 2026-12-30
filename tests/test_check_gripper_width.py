"""Tests for crisp_gym/scripts/check_gripper_width.py.

Each sensor fault is put into one of a few synthetic episodes whose finger
distance is known; the healthy episodes must stay unmarked. No GPU, no lerobot.

Run: python -m pytest tests/test_check_gripper_width.py -v
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load():
    path = REPO / "crisp_gym" / "scripts" / "check_gripper_width.py"
    spec = importlib.util.spec_from_file_location("check_gripper_width", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclass looks its own module up
    spec.loader.exec_module(mod)
    return mod


cg = _load()
FAULTY = 1


def opening(n=300, phase=0.0):
    """A gripper that is mostly open or closed and moves between the two in about 8 frames."""
    t = np.arange(n) + phase
    return 0.5 + 0.5 * np.tanh(4 * np.sin(2 * np.pi * t / 100))


def make(fault=None, episodes=3, hidden=None):
    """Episodes whose sensor follows the fingers, with ``fault`` applied to episode 1's sensor.

    The image distance is a bent (but rising) function of the opening, as a real
    lens gives, with tracker noise of about a pixel.
    """
    rng = np.random.default_rng(0)
    out = []
    for i in range(episodes):
        w = opening(phase=13 * i)
        px = 60 + 220 * w + 25 * w**2 + rng.normal(0, 1, len(w))
        s = w + rng.normal(0, 0.005, len(w))
        if fault is not None and i == FAULTY:
            s = fault(s)
        if hidden is not None and i == FAULTY:
            px[hidden] = np.nan
        out.append(cg.Episode(i, px, s))
    return out


def test_healthy_sensor_is_ok_although_the_relation_is_not_a_straight_line():
    _, rows = cg.compare(make())
    assert [r["verdict"] for r in rows] == ["ok"] * 3, rows
    assert min(r["r"] for r in rows) > 0.99
    assert max(abs(r["lag_frames"]) for r in rows) < 0.5


def _freeze(s):
    s = s.copy()
    s[90:180] = s[90]
    return s


def _spike(s):
    s = s.copy()
    s[120] += 0.6
    return s


def _drop_out(s):
    s = s.copy()
    s[200:206] = np.nan
    return s


@pytest.mark.parametrize(
    "fault, frames",
    [(_freeze, range(100, 130)), (_spike, [120]), (_drop_out, range(200, 206))],
    ids=["freeze", "spike", "no reading"],
)
def test_local_fault_is_marked_where_it_is_and_only_there(fault, frames):
    clean = make()
    episodes = make(fault)
    _, rows = cg.compare(episodes)
    marked = episodes[FAULTY].differs
    changed = ~(episodes[FAULTY].sensor == clean[FAULTY].sensor)
    assert marked.any() and not (marked & ~changed).any()
    if fault is not _freeze:  # a frozen value is right again whenever the fingers pass it
        assert set(np.flatnonzero(marked)) == set(frames)
    assert [r["verdict"] for r in rows] == ["ok", "CHECK", "ok"]


@pytest.mark.parametrize(
    "fault, reason",
    [
        (lambda s: np.full_like(s, 0.4), "hardly moves"),
        (lambda s: 1 - s, "opposite way"),
        (lambda s: np.roll(s, 5), "5.0 frames late"),
        (lambda s: np.roll(s, -4), "4.0 frames early"),
        (lambda s: s + 0.2, "differs at frame"),
    ],
    ids=["dead", "reversed", "late", "early", "offset"],
)
def test_whole_episode_fault_names_its_reason(fault, reason):
    _, rows = cg.compare(make(fault))
    assert reason in rows[FAULTY]["reason"], rows[FAULTY]
    assert [rows[0]["verdict"], rows[2]["verdict"]] == ["ok", "ok"]


def test_a_fault_does_not_bend_the_finger_line_where_few_frames_cover_the_movement():
    """Short episodes: at some distances only one healthy and one faulty episode have a frame."""
    t = np.arange(32)
    opened = [0.5 + 0.5 * np.cos(0.3 * t + 1.6 * i) for i in range(3)]
    episodes = [cg.Episode(i, 60 + 180 * w, w.copy()) for i, w in enumerate(opened)]
    episodes[1].sensor[8:20] = episodes[1].sensor[8]
    episodes[2].sensor[21] += 0.35
    _, rows = cg.compare(episodes)
    for e, w in zip(episodes, opened):
        np.testing.assert_allclose(e.expected, w, atol=0.02)
    assert [r["verdict"] for r in rows] == ["ok", "CHECK", "CHECK"]


def test_a_sensor_dead_in_every_episode_is_not_taken_as_usual():
    episodes = make()
    for e in episodes:
        e.sensor = np.full_like(e.sensor, 0.4)
    _, rows = cg.compare(episodes)
    assert all("hardly moves" in r["reason"] for r in rows)


def test_the_lag_of_a_slow_grip_is_not_tracker_noise():
    rng = np.random.default_rng(0)
    t = np.arange(400)
    episodes = []
    for i in range(20):
        w = 1 - 0.6 * np.exp(-(((t - 150 - 5 * i) / 60.0) ** 2))
        late = np.r_[w[0], w[:-1]]
        episodes.append(cg.Episode(i, 60 + 200 * w + rng.normal(0, 1.5, 400),
                                   late + rng.normal(0, 0.008, 400)))
    _, rows = cg.compare(episodes)
    assert [r["verdict"] for r in rows] == ["ok"] * 20, rows


def test_an_episode_whose_finger_was_never_found_gives_only_that_reason():
    _, rows = cg.compare(make(hidden=slice(None)))
    assert rows[FAULTY]["reason"] == "the fingers are tracked in only 0% of the frames"
    assert [rows[0]["verdict"], rows[2]["verdict"]] == ["ok", "ok"]


def test_a_quick_grip_one_frame_off_is_timing_not_a_fault():
    _, rows = cg.compare(make(lambda s: np.roll(s, 1)))
    assert rows[FAULTY]["differing_frames"] == 0
    assert rows[FAULTY]["verdict"] == "ok"


def test_a_hidden_frame_during_a_quick_grip_does_not_mark_its_neighbour():
    expected = np.array([1, 1, 1, 0.5, 0, 0, 0], float)
    sensor = np.array([1, 1, 1, 1, 0.5, 0, 0], float)  # one frame late
    assert not cg.differing(sensor, expected, 0.1, 1).any()
    expected[3] = np.nan
    assert not cg.differing(sensor, expected, 0.1, 1).any()


def test_hidden_frames_are_left_out_and_a_mostly_hidden_episode_is_not_called_ok():
    hidden = slice(100, 140)
    episodes = make(lambda s: np.where((np.arange(len(s)) >= 105) & (np.arange(len(s)) < 135), 9, s),
                    hidden=hidden)
    cg.compare(episodes)
    assert not episodes[FAULTY].differs[hidden].any()
    _, rows = cg.compare(make(hidden=slice(0, 200)))
    assert "tracked in only 33%" in rows[FAULTY]["reason"]


def test_finger_distance_is_nan_where_either_point_is_hidden():
    tracks = np.zeros((3, 3, 2), np.float32)
    tracks[:, 2] = (3, 4)
    visible = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]], bool)
    np.testing.assert_allclose(cg.finger_distance(tracks, visible, 0, 2), [5, np.nan, np.nan])


# ── the command line, on files ────────────────────────────────────────────────


def write_dataset(tmp_path, features, columns, episodes, extra_point=False):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    root, tracks = tmp_path / "ds", tmp_path / "tracks"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    tracks.mkdir()
    (root / "meta" / "info.json").write_text(json.dumps({"features": features}))
    parts = []
    for e in episodes:
        n = len(e.sensor)
        parts.append(pd.DataFrame({"episode_index": e.index, "frame_index": np.arange(n),
                                   **{k: list(f(e.sensor)) for k, f in columns.items()}}))
        xy = np.zeros((n, 2, 2), np.float32)
        xy[:, 0, 0], xy[:, 1, 0] = 320 - e.fingers / 2, 320 + e.fingers / 2
        names = ["left_hole", "right_hole"]
        if extra_point:
            xy = np.concatenate([np.full((n, 1, 2), 7, np.float32), xy], axis=1)
            names = ["button_a", *names]
        np.savez(tracks / f"episode_{e.index:06d}.npz", tracks=xy,
                 visible=np.ones(xy.shape[:2], bool), points=np.asarray(names))
    # rows out of order: the script must sort them by frame
    pd.concat(parts).sample(frac=1, random_state=0).to_parquet(
        root / "data" / "chunk-000" / "file-000.parquet")
    return root, tracks


COLUMN = {cg.GRIPPER: {"dtype": "float32", "shape": [1], "names": ["gripper"]}}
VALUES = {cg.GRIPPER: lambda s: s[:, None].astype(np.float32)}


def test_run_writes_pictures_and_summary_and_fails_on_a_bad_episode(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    root, tracks = write_dataset(tmp_path, COLUMN, VALUES, make(_spike))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    out = tmp_path / "out"
    assert cg.main(["--root", str(root), "--tracks", str(tracks), "--out", str(out)]) == 1
    assert {p.name for p in out.iterdir()} == {
        "summary.csv", "all_episodes.png", *(f"episode_{i:06d}.png" for i in range(3))}
    rows = list(csv.DictReader(open(out / "summary.csv")))
    assert [r["verdict"] for r in rows] == ["ok", "CHECK", "ok"]
    assert "frame(s) 120" in rows[1]["reason"]
    assert "look at episode(s) [1]" in capsys.readouterr().out
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_gripper_inside_the_state_vector_and_two_points_out_of_three(tmp_path):
    pytest.importorskip("matplotlib")
    names = ["x", "y", "z", "gripper"]
    features = {cg.STATE: {"dtype": "float32", "shape": [4], "names": names}}
    values = {cg.STATE: lambda s: np.stack([0 * s, 0 * s, 0 * s, s], 1).astype(np.float32)}
    root, tracks = write_dataset(tmp_path, features, values, make(), extra_point=True)
    assert cg.gripper_column(root, None) == (cg.STATE, 3)
    args = ["--root", str(root), "--tracks", str(tracks), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="--points"):
        cg.main(args)
    assert cg.main([*args, "--points", "left_hole", "right_hole"]) == 0


def test_unclear_gripper_column_and_wrong_length_are_refused(tmp_path):
    episodes = make()
    root, tracks = write_dataset(tmp_path, {"tof.grip_mm": {}, "action": {}},
                                 {"tof.grip_mm": lambda s: s}, episodes)
    with pytest.raises(SystemExit, match="tof.grip_mm"):
        cg.gripper_column(root, None)
    assert cg.gripper_column(root, "tof.grip_mm") == ("tof.grip_mm", 0)
    for p in tracks.glob("*.npz"):
        z = dict(np.load(p))
        np.savez(p, **{**z, "tracks": z["tracks"][:-1], "visible": z["visible"][:-1]})
    with pytest.raises(SystemExit, match="no episode of the tracks fits"):
        cg.load_episodes(root, tracks, None, "tof.grip_mm", 0, None)
