"""latch_camera_check.py and latch_approaches.py: can the wrist camera tell where the latch is?

Checked on a small made-up recording: ten episodes in one mp4, each an approach
to a latch that stands somewhere else, a bright spot for the latch whose pixel
says where it is in the TCP frame and whose size says how far. The images are
rendered DELAY_S behind the poses. A small numpy model reads the spot, so
nothing here needs torch (the real model: tests/test_latch_finder.py). Pinned:
the label (the touch in the TCP frame, zero at the touch, z along the
fingertips); the frames used (before the first try, near the latch, every n-th
back from the last), each with its own image; the images' lag behind the
poses; no episode in both the fitted and the scored set; the reading held
before the touch, and farther out; how far it leans toward the place an arm was
heading for beside the latch; the errors against the known truth, a blind
model's too; the least the camera's own error can be, free of the operator's
scatter; the episodes left out by reason; the JSON; nothing written to the
dataset.
"""

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

av = pytest.importorskip("av")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import latch_approaches as ap  # noqa: E402
import latch_camera_check as lc  # noqa: E402

FPS, FRAMES, TOUCH_S = 15, 60, 3.0
KEY = "observation.images.oakw_cam"
V3 = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
H, W = 160, 256  # the video; the check halves it (--height 80)
DELAY_S = 0.1
NO_TRY, MISSED = 4, 7  # episodes without a press to learn from
RETRY, FIRST_TRY_S = 5, 2.0  # an episode whose first try came down 3.6 mm beside the latch
LATER = 8  # from here on the box stands 25 mm further to the side
T0 = 7_000_000_000_000


def _touch(e):
    """Where the latch is in episode e, base frame, mm."""
    side = 25.0 if e >= LATER else 0.0
    return np.array([510.0, -120.0 + 9.0 * np.cos(2.3 * e) - side, 404.0 + 7.0 * np.sin(1.7 * e)])


def _rot(e):
    """The TCP axes as columns: z (the fingertips) along base +x, x up, a small turn about z."""
    a = 0.05 * np.sin(e)
    level = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    turn = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    return level @ turn


def _to_go(t, e):
    """The latch in the TCP frame t s into episode e, mm: stop and go, there at TOUCH_S."""
    left = np.clip(1.0 - t / TOUCH_S, 0.0, 1.0)
    way = np.clip(left + 0.05 * np.sin(2 * np.pi * 4 * left), 0.0, None)  # 4 stops
    return way[..., None] * np.array([25.0 * np.cos(e), 30.0 * np.sin(1.3 * e), 95.0])


def _pose9(t, e):
    R = _rot(e)
    p = _touch(e) - _to_go(t, e) @ R.T
    return np.c_[p / 1e3, np.tile(R[:2, :].reshape(-1), (len(np.atleast_1d(t)), 1))]


def _image(y):
    """A spot 2 px per mm sideways from the middle, growing as the latch comes nearer."""
    rows, cols = np.mgrid[0:H, 0:W]
    r = 6.0 + 1500.0 / (y[2] + 100.0)
    d = np.hypot(cols - (W / 2 + 2.0 * y[1]), rows - (H / 2 + 2.0 * y[0]))
    level = 20 + 200 * np.clip(r - d + 0.5, 0.0, 1.0)
    return np.repeat(level[..., None], 3, axis=2).astype(np.uint8)


def _write_video(path, images):
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=FPS)
        cc = s.codec_context
        cc.width, cc.height, cc.pix_fmt, cc.bit_rate = W, H, "yuv420p", 20_000_000
        for i, image in enumerate(images):
            f = av.VideoFrame.from_ndarray(image, format="rgb24")
            f.pts, f.time_base = i, Fraction(1, FPS)
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def _episode(e):
    """What latch_presses.py --json says of an episode."""
    out = {"episode": e, "start_ns": T0 + e * 10**11, "attempts": {"tries": [0]}, "skins_saw": True}
    out["press"] = {"touch_s": TOUCH_S, "tcp_mm_at_touch": _touch(e).tolist()}
    out["contacts"] = [{"touch_s": TOUCH_S}]
    out["arm_presses"] = [{"start_s": TOUCH_S + 0.5, "skins_of": 0}]
    if e == RETRY:  # the arm's push at 2.3 s, the skins' touch before it
        out["contacts"].insert(0, {"touch_s": FIRST_TRY_S})
        out["arm_presses"] = [{"start_s": 2.3, "skins_of": 0}, {"start_s": 3.5, "skins_of": 1}]
        out["attempts"] = {"tries": [0, 1]}
    if e == NO_TRY:
        out.update(press=None, skins_saw=None, attempts={"tries": []})
    if e == MISSED:
        out.update(press=None, skins_saw=False)
    return out


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    root = tmp_path_factory.mktemp("franka")
    t = np.arange(FRAMES) / FPS
    (root / "tactile_raw").mkdir()
    rows, images = [], []
    for e in range(10):
        start = T0 + e * 10**11 + np.round(t * 1e9).astype(np.int64)
        times = {
            "frame_index": np.arange(FRAMES),
            "data_fn_start_monotonic_ns": start,
            "data_fn_end_monotonic_ns": start + 1_000_000,
        }
        path = root / "tactile_raw" / f"episode_{e:06d}_frames.csv"
        pd.DataFrame(times).to_csv(path, index=False)
        pose = _pose9(t, e)
        images += [_image(y) for y in _to_go(np.clip(t - DELAY_S, 0, None), e)]
        for f in range(FRAMES):
            rows.append(
                {
                    "observation.state.cartesian": pose[f],
                    "extra.tactile.left": np.zeros(72, np.float32),
                    "extra.tactile.right": np.zeros(72, np.float32),
                    "episode_index": e,
                    "frame_index": f,
                }
            )
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)
    meta = root / "meta" / "episodes" / "chunk-000"
    meta.mkdir(parents=True)
    pd.DataFrame(
        {
            "episode_index": np.arange(10),
            f"videos/{KEY}/chunk_index": 0,
            f"videos/{KEY}/file_index": 0,
            f"videos/{KEY}/from_timestamp": np.arange(10) * FRAMES / FPS,
        }
    ).to_parquet(meta / "file-000.parquet")
    features = {k: {"dtype": "float32"} for k in rows[0]} | {KEY: {"dtype": "video"}}
    info = {"fps": FPS, "video_path": V3, "features": features}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    _write_video(root / V3.format(video_key=KEY, chunk_index=0, file_index=0), images)
    path = tmp_path_factory.mktemp("out") / "latch_presses_marked.json"
    eps = [_episode(e) for e in range(10)]
    path.write_text(json.dumps({"dataset": str(root), "fps": FPS, "episodes": eps}))
    return path


class SpotModel:
    """Reads the spot's middle and size, then least squares: what a good finder does, in numpy."""

    def __init__(self, log=None):
        self.log = [] if log is None else log

    @staticmethod
    def _x(images, rows):
        out = []
        for image in images[rows]:
            on = np.clip(image[..., 0].astype(float) - 30.0, 0.0, None)
            r, c = np.mgrid[0 : on.shape[0], 0 : on.shape[1]]
            m = on.sum()
            size = 1.0 / np.sqrt(m)
            out.append([1.0, (r * on).sum() / m, (c * on).sum() / m, size, size**2])
        return np.array(out)

    def fit(self, images, y, rows):
        self.w, *_ = np.linalg.lstsq(self._x(images, rows), y[rows], rcond=None)
        self.log.append({"fitted": set(rows.tolist())})
        return self

    def predict(self, images, rows):
        self.log[-1].setdefault("scored", set(rows.tolist()))  # its first pictures: unseen
        return self._x(images, rows) @ self.w


class BlindModel(SpotModel):
    """Sees nothing: always the mean of the labels it was fitted on."""

    def fit(self, images, y, rows):
        self.mean = y[rows].mean(axis=0)
        return self

    def predict(self, images, rows):
        return np.tile(self.mean, (len(rows), 1))


class MemoryModel(BlindModel):
    """Knows the pictures it was fitted on by heart, and nothing about any other."""

    def fit(self, images, y, rows):
        self.known = dict(zip(rows.tolist(), y[rows], strict=True))
        return super().fit(images, y, rows)

    def predict(self, images, rows):
        return np.array([self.known.get(r, self.mean) for r in rows.tolist()])


ARGS = ["--height", "80", "--folds", "4", "--test-from", str(LATER), "--every", "1"]


@pytest.fixture(scope="module")
def result(report):
    args = lc.build_parser().parse_args([str(report), *ARGS])
    return lc.run(args, make=SpotModel)


def test_the_label_is_the_touch_in_the_tcp_frame():
    t = np.arange(FRAMES) / FPS
    part = {"t": t, "pose": _pose9(t, 3), "keep": np.arange(40, 50), "touch": _touch(3)}
    p, R, y = ap.labels(part, 0.0)
    assert np.allclose(y, _to_go(t[40:50], 3), atol=1e-6)
    assert np.allclose(y[5], 0.0, atol=1e-6)  # frame 45 is the touch
    assert np.allclose(p + np.einsum("nij,nj->ni", R, y), _touch(3), atol=1e-6)
    late = ap.labels(part, 0.2)[2]  # an image 3 frames old goes with the pose of 3 frames ago
    assert np.allclose(late[3:], y[:-3], atol=1e-6)


def test_the_frames_are_the_approach_each_with_its_own_image(report):
    args = lc.build_parser().parse_args([str(report), *ARGS, "--max-mm", "60"])
    data = ap.load(args)
    assert data["images"].shape[1:] == (80, 128, 3)
    assert sorted(p["episode"] for p in data["parts"]) == [0, 1, 2, 3, 5, 6, 8, 9]
    for part in data["parts"]:
        f = part["frame"][part["keep"]]
        gone = _to_go(np.arange(FRAMES) / FPS, part["episode"])
        near = np.linalg.norm(gone, axis=1) <= 60.0
        end = (FIRST_TRY_S if part["episode"] == RETRY else TOUCH_S) * FPS
        assert f.tolist() == [i for i in range(FRAMES) if near[i] and i < end]
        seen = data["images"][part["rows"]]
        assert len(seen) == len(f)
        for i in (0, len(f) // 2, len(f) - 1):  # the spot stands where the late pose puts it
            on = np.clip(seen[i][..., 0].astype(float) - 30.0, 0.0, None)
            c = (np.arange(128) * on).sum() / on.sum()
            y = _to_go(f[i] / FPS - DELAY_S, part["episode"])
            assert c == pytest.approx((W / 2 + 2.0 * y[1]) / 2, abs=0.8)


def test_every_nth_frame_counts_back_from_the_last(report):
    args = lc.build_parser().parse_args([str(report), *ARGS])
    root = Path(json.loads(report.read_text())["dataset"])
    eps = ap.choose(json.loads(report.read_text()))[0][:1]
    whole = ap.approaches(root, eps, {}, args)[0]["keep"].tolist()
    args.every = 3
    assert whole[-1] == 44  # the last frame before the touch
    assert ap.approaches(root, eps, {}, args)[0]["keep"].tolist() == whole[::-1][::3][::-1]
    args.max_mm, skipped = 5.0, {}
    assert ap.approaches(root, eps, skipped, args) == []  # one frame that near: too few
    assert skipped == {"fewer than 5 frames before the first try": [0]}


def test_the_images_delay_behind_the_pose_is_measured_and_used(report, result):
    assert result["delay"]["ms"] == pytest.approx(1e3 * DELAY_S, abs=15)
    assert result["delay"]["corr"] > result["delay"]["corr_at_0"]
    args = lc.build_parser().parse_args([str(report), *ARGS, "--delay-ms", "0"])
    as_recorded = lc.run(args, make=SpotModel)
    assert as_recorded["delay"]["used_ms"] == 0.0

    def along(r):
        off = [np.subtract(e["camera_mm"], e["true_mm"])[:, 2] for e in r["folds"]["episodes"]]
        return np.percentile(np.abs(np.concatenate(off)), 90)

    assert along(result) < 0.7 * along(as_recorded)  # the delay is not the camera's error


def test_no_episode_is_both_fitted_and_scored(report):
    log = []
    args = lc.build_parser().parse_args([str(report), *ARGS])
    lc.run(args, make=lambda: SpotModel(log))
    data = ap.load(args)
    episode = data["episode"]
    assert len(log) == 4 + 1 + 3  # four folds, the later episodes, three thirds
    scored = set()
    for fit in log[:4]:
        assert not set(episode[list(fit["fitted"])]) & set(episode[list(fit["scored"])])
        assert not scored & fit["scored"]
        scored |= fit["scored"]
    assert scored == set(range(len(episode)))  # every frame scored once over the folds
    assert set(episode[list(log[4]["fitted"])]) == {0, 1, 2, 3, 5, 6}
    assert set(episode[list(log[4]["scored"])]) == {8, 9}
    thirds = [set(episode[list(fit["fitted"])]) for fit in log[5:]]
    assert sorted(x for third in thirds for x in third) == [0, 1, 2, 3, 5, 6, 8, 9]  # none twice
    for third, fit in zip(thirds, log[5:], strict=True):
        assert set(episode[list(fit["scored"])]) == set(episode) - third


def test_the_reading_is_the_median_of_the_last_estimates_before_the_touch():
    n = 12
    dist = np.linspace(60.0, 5.0, n)  # 5 mm apart: the last one at 8 mm or more is number 10
    R = np.tile(_rot(1), (n, 1, 1))
    p = _touch(1) - np.c_[np.zeros((n, 2)), dist] @ _rot(1).T
    est = np.einsum("nji,nj->ni", R, _touch(1) + np.array([0.0, 2.0, 0.0]) - p)
    bad = np.ones(n, bool)
    bad[[6, 7, 9]] = False  # three of the five that count, 6 to 10, are good
    est[bad] += 40.0
    got = lc.reading(p, R, est, dist, hold_mm=8.0)
    assert np.allclose(got - _touch(1), [0.0, 2.0, 0.0], atol=1e-6)
    assert lc.reading(p, R, est, np.full(n, 3.0), hold_mm=8.0) is None


def test_the_camera_against_the_guesses_that_need_none(result):
    folds, later = result["folds"]["readings"], result["later"]["readings"]
    for split in (folds, later):
        assert split["camera"]["sideways"]["p90"] < 1.5
        assert split["camera"]["along"]["p90"] < 4.0
    assert folds["camera"]["within"]["2"] == 1.0
    assert folds["camera"]["episodes"] == 8 and later["camera"]["episodes"] == 2
    # the usual spot misses by how far the box was moved
    spot = np.median([_touch(e) for e in (0, 1, 2, 3, 5, 6)], axis=0)
    off = [np.linalg.norm((_touch(e) - spot)[1:]) for e in (8, 9)]
    assert later["usual"]["sideways"]["median"] == pytest.approx(np.median(off), abs=0.3)


def test_a_reading_held_from_farther_out(result):
    for split in ("folds", "later"):
        held, episodes = result[split]["held_from"], result[split]["episodes"]
        assert list(held["camera"]) == ["8", "15", "30", "60"]
        for who, at in held.items():
            assert at["8"]["sideways"] == result[split]["readings"][who]["sideways"]
        # straight ahead misses by how far to the side the arm still was
        for mm in ("8", "30", "60"):
            side = []
            for e in episodes:
                y = np.array(e["true_mm"])
                y = y[np.linalg.norm(y, axis=1) >= float(mm)][-5:]
                side.append(np.hypot(*np.median(y[:, :2], axis=0)))
            got = held["ahead"][mm]["sideways"]["median"]
            assert got == pytest.approx(np.median(side), abs=0.3)
        assert held["ahead"]["60"]["sideways"]["median"] > 5.0
        assert held["camera"]["60"]["sideways"]["p90"] < 1.5  # it sees the latch from there too


def test_a_reading_that_leans_toward_where_the_arm_was_heading(result):
    n, m = 6, 10  # episodes, pictures in each
    first = np.array([[0.0, 0, 0], [0, 1, 0], [0, 6, 0], [0, 0, -8], [0, 4, 4], [3, 0, 0]])
    R = np.stack([_rot(e) for e in range(n)]).repeat(m, axis=0)
    touch = np.stack([_touch(e) for e in range(n)])
    gone = np.tile(np.linspace(70.0, 7.0, m), n)
    aimed = touch + first
    p = aimed.repeat(m, axis=0) - gone[:, None] * R[:, :, 2]
    y = np.einsum("nji,nj->ni", R, touch.repeat(m, axis=0) - p)
    lab = {"p": p, "R": R, "y": y, "dist": np.linalg.norm(y, axis=1)}
    parts = [
        {"episode": e, "touch": touch[e], "first": aimed[e], "rows": np.arange(m * e, m * (e + 1))}
        for e in range(n)
    ]
    for share in (0.0, 0.4, 1.0):
        est = y + share * np.einsum("nji,nj->ni", R, first.repeat(m, axis=0))
        got = lc.lean(lc.misses(est, lab, parts, 8.0), lab, parts)
        # a try 1 mm beside the latch says nothing; one 3 mm short of it was not beside it
        assert got["episodes"] == 3
        assert got["of_the_way"] == pytest.approx(share, abs=1e-6)
    assert lc.lean({}, lab, parts) == {"episodes": 0, "of_the_way": None}
    # in the recording: the episode whose first try came down beside the latch
    lean = result["folds"]["lean"]
    assert lean["camera"]["8"]["episodes"] == 1
    assert abs(lean["camera"]["8"]["of_the_way"]) < 0.3  # it sees the latch
    assert lean["ahead"]["8"]["of_the_way"] > 0.9  # this one knows only the arm


def test_a_model_that_sees_nothing_does_not_look_good(report):
    args = lc.build_parser().parse_args([str(report), *ARGS])
    r = lc.run(args, make=BlindModel)["folds"]
    for mm in ("8", "15", "30", "60"):  # the operator's steering is not the camera's credit
        camera, ahead = (
            r["held_from"][who][mm]["sideways"]["median"] for who in ("camera", "ahead")
        )
        assert camera > 0.8 * ahead
    assert r["readings"]["camera"]["within"]["4"] < 0.5


def test_the_error_on_the_pictures_fitted_on_is_told_apart(report):
    args = lc.build_parser().parse_args([str(report), *ARGS])
    r = lc.run(args, make=MemoryModel)
    for split in ("folds", "later"):
        assert r[split]["fitted"]["sideways"]["p90"] == pytest.approx(0.0, abs=1e-9)
        assert r[split]["readings"]["camera"]["sideways"]["median"] > 4.0
    assert "the model was fitted on, sideways error: 0.0 (0.0)" in lc.describe(r)


def test_the_least_the_cameras_own_error_can_be():
    rng = np.random.default_rng(0)
    n, m, own, scatter = 900, 6, 1.0, 3.0  # episodes, pictures in each, mm per axis
    latch = _touch(0) + rng.normal(0, 8, (n, 3))
    touch = latch + rng.normal(0, scatter, (n, 3))
    episode = np.repeat(np.arange(n), m)
    R = np.stack([_rot(e) for e in episode])
    p = latch[episode] - 40.0 * R[:, :, 2]
    y = np.einsum("nji,nj->ni", R, touch[episode] - p)
    lab = {"p": p, "R": R, "y": y, "dist": np.linalg.norm(y, axis=1)}
    parts = [
        {"episode": e, "touch": touch[e], "rows": np.arange(m * e, m * (e + 1))} for e in range(n)
    ]

    alike = rng.normal(0, 2.0, (n, 3))  # what every model gets wrong the same way

    class OwnError:
        def fit(self, images, y, rows):
            self.off = alike + rng.normal(0, own, (n, 3))  # another for each model and episode
            return self

        def predict(self, images, rows):
            seen = (latch + self.off)[episode[rows]] - p[rows]
            return np.einsum("nji,nj->ni", R[rows], seen)

    data = {"images": np.empty(len(p)), "episode": episode, "parts": parts}
    args = lc.build_parser().parse_args(["-"])
    r = lc.twice(data, lab, OwnError, args)
    half = np.sqrt(2 * np.log(2))  # the median length of a 2-D Gaussian of 1
    assert r["episodes"] == n
    # neither the operator's scatter nor what the models get wrong alike is in it
    assert r["at_least"]["sideways"]["median"] == pytest.approx(half * own, rel=0.1)
    every = half * np.sqrt(own**2 + scatter**2 + 2.0**2)
    assert r["miss"]["sideways"]["median"] == pytest.approx(every, rel=0.1)


def test_the_report_its_json_and_an_untouched_dataset(report, tmp_path, capsys, monkeypatch):
    root = Path(json.loads(report.read_text())["dataset"])

    def digest():
        files = sorted(p for p in root.rglob("*") if p.is_file())
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    before, out = digest(), tmp_path / "new" / "camera.json"
    monkeypatch.setattr(lc, "finder", lambda args: SpotModel)
    assert lc.main([str(report), *ARGS, "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert digest() == before
    assert "8 episodes" in text
    assert f"no try at the latch [{NO_TRY}]" in text and f"the skins missed it [{MISSED}]" in text
    assert all(name in text for name in ("the usual spot", "straight ahead", "worst readings"))
    assert "two models that share no episode" in text and "at least" in text
    assert "held from" in text and "in 1 of the episodes the first try came down 3 mm or" in text
    assert "no first try came down 3 mm or more beside the latch" in text  # in the later two
    saved = json.loads(out.read_text())
    one = saved["folds"]["episodes"][0]
    assert one["episode"] == 0 and len(one["camera_mm"]) == len(one["true_mm"]) == len(
        one["frames"]
    )
    assert np.allclose(one["touch_mm"], _touch(0), atol=0.06)
    assert saved["settings"]["folds"] == 4


def test_a_camera_the_dataset_does_not_have_is_named(report):
    with pytest.raises(SystemExit, match="oakw_cam"):
        lc.main([str(report), *ARGS, "--camera", "observation.images.other"])
