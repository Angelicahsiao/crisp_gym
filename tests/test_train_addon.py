"""crisp_gym/scripts/train_addon.py: the add-on trained on a recording, stage by stage.

Checked on a made-up recording whose answer is known: twelve episodes come in,
push in front of the latch, press by an amount the skins tell, back off and
pull at the door with the same skins; three press beside the latch first. Two
small numpy models stand in for the networks, and a file of numbers for each
video, so all but the last test run without torch and PyAV. Pinned: which
episodes are left out and why; which frames count as which stage; no episode
is read or scored by a model that saw it; with the picture the add-on pushes
in front of the latch and no longer once the handle is out, which the skins
alone cannot tell; what it adds sideways and back stays inside the limit; what
a stage does not allow counts as an error against the operators' command; a
handle taken for out too early is named, and costs the press; standing still
in front of the latch it is told apart whether the push would come or not; the
JSON; nothing written to the dataset; a taken --output stops the run at its
start. With torch: the saved add-on, read back, gives the same commands.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_picture as pic  # noqa: E402
import addon_report as ar  # noqa: E402
import addon_stages as st  # noqa: E402
import train_addon as ta  # noqa: E402
from test_refit_corrector import Ridge, _levels, _rot  # noqa: E402

FPS, FRAMES, EPISODES = 15, 170, 12
KEY = "observation.images.oakw_cam"
MISSED = (3, 7, 10)  # these press beside the latch first
NO_TRY, NO_VIDEO = 5, 8
LAG = 2  # frames the pictures run behind
FRONT_MM = 6.0  # the operators' command over the plan in front of the latch
PULL = np.array([8.0, 0.0, -30.0])


def _way(e, missed=MISSED):
    """(mm along the fingertips, 0 at the latch; the frames of the touches; where the pull starts)."""
    step = np.zeros(FRAMES)
    step[1:51] = 2.0 + 1.5 * np.sin(np.arange(50) + e)  # now fast, now slow
    step[1:51] *= 100.0 / step[1:51].sum()
    touches = [50]
    if e in missed:  # back 58 mm and in again
        step[66:86], step[86:106] = -2.9, 2.9
        touches.append(106)
    off = touches[-1] + 16
    step[off : off + 20] = -2.0  # away, the handle out
    pull = off + 25  # the door does not give: the arm stands as still as in a press
    step[pull + 17 : pull + 24] = -1.0
    return np.cumsum(step) - 100.0, step, touches, pull


def _presses(touches):
    return [{"frames": [t + 1, t + 7, t + 13]} for t in touches]


def _episode(e, front, missed, tail):
    """One episode's columns, and the stage its pictures show."""
    R, frame = _rot(e), np.arange(FRAMES)
    along, step, touches, pull = _way(e, missed)
    lead = np.zeros((FRAMES, 3))
    lead[: touches[-1], 2] = 3.0
    near = np.zeros(FRAMES, bool)
    for t in touches:
        near |= (frame <= t) & (along > -30.0)
    near[touches[0] + 1 : touches[0] + 15] = False
    # the label is the next frame's command over this frame's pose: the plan is in it already
    push = {"always": FRONT_MM, "with the speed": 3.0 * step, "held back": -4.0}[front]
    lead[near, 2] = np.broadcast_to(push, FRAMES)[near]
    left, right = np.zeros((FRAMES, 72)), np.zeros((FRAMES, 72))
    for i, t in enumerate(touches):  # the push is let go at t + 13, the pads leave `tail` later
        lead[t + 1 : t + 15, 2], lead[t + 15 : t + 17, 2] = _levels(100 * i + e)[:14], 0.0
        on = slice(t, t + 14 + tail)
        left[on, 5:9] = 40.0
        right[on, 26] = np.expm1(lead[t + 1 : t + 15 + tail, 2] / 4.0)
    lead[pull : pull + 13] = PULL
    left[pull : pull + 12, 5:9] = 40.0  # as in a press
    right[pull : pull + 12, 26] = np.expm1(7.5 / 4.0)
    shown = np.where(along > -37.0, st.AT, st.AWAY)
    shown[touches[-1] + 8 :] = st.OUT  # it pops out at the hardest push
    pos = np.array([500.0, -100.0 + 5 * e, 400.0]) + along[:, None] * R[:, 2]
    rot6d = np.tile(R[:2].reshape(-1), (FRAMES, 1))
    cols = {
        "observation.state.cartesian": np.c_[pos / 1e3, rot6d],
        "extra.target_cartesian": np.c_[(pos + lead @ R.T) / 1e3, rot6d],
        "extra.tactile.left": left,
        "extra.tactile.right": right,
    }
    return cols, shown, _presses(touches)


def _write(tmp_path, front="always", fooled=(), missed=MISSED, tail=0):
    """The dataset, its "videos" (grey levels, one per frame) and the report on its presses."""
    root = tmp_path / "franka_made_up" / "lerobot"
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta").mkdir()
    folder = root / "videos" / "chunk-000" / KEY
    folder.mkdir(parents=True)
    rng, rows, reports = np.random.default_rng(1), [], []
    for e in range(EPISODES):
        cols, shown, presses = _episode(e, front, missed, tail)
        for f in range(FRAMES):
            row = {k: v[f] for k, v in cols.items()}
            rows.append({**row, "episode_index": e, "frame_index": f})
        if e in fooled:  # the touch itself looks like a handle standing out
            shown[50:] = st.OUT
        grey = 40 + 80 * np.r_[np.full(LAG, shown[0]), shown[:-LAG]]
        grey += rng.integers(-15, 16, FRAMES)
        if e != NO_VIDEO:
            np.save(folder / f"episode_{e:06d}.npy", grey.astype(np.uint8))
        last = len(presses) - 1
        attempts = {"tries": list(range(last + 1)), "success_of": last, "mark": None}
        if e == NO_TRY:
            attempts, presses = {"tries": [], "success_of": None, "mark": None}, []
        reports.append({"episode": e, "attempts": attempts, "arm_presses": presses})
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    features = {k: {"dtype": "float32", "shape": [len(v[0])]} for k, v in cols.items()}
    features[KEY] = {"dtype": "video", "shape": [480, 640, 3]}
    info = {"fps": FPS, "features": features}
    info["video_path"] = (
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.npy"
    )
    (root / "meta" / "info.json").write_text(json.dumps(info))
    report = tmp_path / "latch_presses_marked.json"
    report.write_text(json.dumps({"dataset": str(root), "episodes": reports}))
    return report, root


class Grey:
    """The stage from the grey level: enough for the made-up pictures."""

    def fit(self, images, stage, rows):
        level = images[rows][:, 0, 0, 0].astype(float)
        self.level = np.array([level[stage[rows] == s].mean() for s in range(3)])
        return self

    def predict(self, images):
        near = np.exp(-np.abs(images[:, 0, 0, 0, None].astype(float) - self.level) / 5.0)
        return near / near.sum(1, keepdims=True)


@pytest.fixture(autouse=True)
def _videos_of_numbers(monkeypatch):
    def read(path, start_s, fps, frames, by):
        assert (start_s, fps, by) == (0.0, FPS, 2)
        shots = np.repeat(np.load(path)[frames][:, None, None, None], 3, axis=3)
        shots[..., 2] = int(path.stem.split("_")[1])  # whose picture it is: only a spy looks
        return np.arange(len(frames)), shots

    monkeypatch.setattr(pic, "read_episode", read)


def _args(report, *more):
    return ta.build_parser().parse_args(
        [str(report), "--folds", "4", "--passes", "1", "--margin-s", "0.2", *more]
    )


def _run(tmp_path, *more, **kwargs):
    report, root = _write(tmp_path, **kwargs)
    return ta.run(_args(report, *more), lambda seed: Ridge(seed), Grey)


# ---- the frames ----


def test_episodes_without_a_press_or_a_video_are_left_out(tmp_path):
    data = ta.load(_args(_write(tmp_path)[0]))
    assert data["left_out"] == {"no try that worked": [NO_TRY], "no video": [NO_VIDEO]}
    assert set(np.unique(data["episode"])) == set(range(EPISODES)) - {NO_TRY, NO_VIDEO}
    n = len(data["episode"])
    assert all(len(data[k]) == n for k in ("touch", "asked", "plan", "stage", "phase", "at"))
    assert all(len(v) == n for v in data["base"].values())
    # the presses' rows are those of the frames kept
    for press in data["opened"]:
        assert data["episode"][press["hardest"]] == press["episode"]
        assert data["frame"][press["hardest"]] == _way(press["episode"])[2][-1] + 7


def test_each_frame_counts_for_its_stage(tmp_path):
    data = ta.load(_args(_write(tmp_path, tail=2)[0]))
    places = ta.places(data)
    for e in (0, 3):
        rows = np.flatnonzero(data["episode"] == e)
        along, _, touches, pull = _way(e)
        got = {k: set(data["frame"][rows][m[rows]].tolist()) for k, m in places.items()}
        last = touches[-1]
        near = {f for f in range(last) if along[f] >= along[touches[0] + 1] - 30.0}
        pressed = {f for t in touches for f in range(t, t + 16)}
        assert got["front"] == near - pressed
        assert got["press"] == pressed  # the pads' last two frames, after the let-go, too
        assert got["rising"] | got["easing"] == got["press"]
        assert got["rising"] == {f for t in touches for f in range(t, t + 8)}
        assert got["pull"] == set(range(pull, pull + 12))
        assert got["free"] == set(range(last + 16, FRAMES)) - got["pull"]
        # nothing counts twice, and nothing is left out
        whole = [got[k] for k in ("way", "front", "press", "free", "pull")]
        assert sum(map(len, whole)) == len(set().union(*whole)) == FRAMES


def test_what_the_operators_asked_is_the_next_command_as_recorded(tmp_path):
    data = ta.load(_args(_write(tmp_path)[0]))
    rows = np.flatnonzero(data["episode"] == 0)
    _, step, _, pull = _way(0)
    f = 45  # in front of the latch
    assert data["asked"][rows[f], 2] == pytest.approx(step[f + 1] + FRONT_MM, abs=1e-4)
    f = pull + 3
    np.testing.assert_allclose(data["asked"][rows[f]], PULL, atol=1e-4)


# ---- who saw what ----


def test_no_episode_is_read_by_a_reader_that_saw_it(tmp_path):
    args = _args(_write(tmp_path)[0])
    data = ta.load(args)
    learned = []

    class Spy(Grey):
        def fit(self, images, stage, rows):
            self.saw = set(images[rows][:, 0, 0, 2].tolist())
            learned.append(self.saw)
            return super().fit(images, stage, rows)

        def predict(self, images):
            assert not self.saw & set(images[:, 0, 0, 2].tolist())
            return super().predict(images)

    readings, later, keep = ta.read_stages(data, args, Spy)
    everyone = set(data["episode"].tolist())
    assert not np.isnan(readings).any()
    assert args.test_from == 9  # 70 % in, of the ten episodes kept
    np.testing.assert_array_equal(~np.isnan(later[:, 0]), data["episode"] >= 9)
    assert keep.saw == everyone
    assert learned[-2] == {e for e in everyone if e < 9}
    assert sorted(len(everyone - saw) for saw in learned[:4]) == [2, 2, 3, 3]


def test_no_episode_is_scored_by_a_push_that_saw_it(tmp_path):
    args = _args(_write(tmp_path)[0])
    data = ta.load(args)
    data["saw_at"], data["saw_out"] = data["at"], data["out"]
    data["base"]["tactile_left"][:, 0] = data["episode"]  # whose frame it is

    class Spy(Ridge):
        def fit(self, inputs, target, aside):
            who = inputs["tactile_left"][:, 0]
            self.saw = set(who.tolist())
            assert not set(who[aside].tolist()) & set(who[~aside].tolist())
            return super().fit(inputs, target, aside)

        def predict(self, inputs):
            assert not self.saw & set(inputs["tactile_left"][:, 0].tolist())
            return super().predict(inputs)

    for name in ta.FITTED:
        added, still, stopped = ta.held_out(name, data, args, Spy, seed=0)
        assert added.shape == still.shape == (len(data["episode"]), 3) and len(stopped) == 4


# ---- what it learns ----


def test_the_picture_tells_when_to_push_and_when_no_longer(tmp_path):
    r = _run(tmp_path)
    rows, pushes = r["rows"], r["pushes"]
    for name in ("nothing", "skins"):  # neither pushes before it touches
        assert rows[name]["front"]["mean_mm"] == pytest.approx(-FRONT_MM, abs=0.5)
    for name in ("picture", "truth", "no_plan"):
        assert abs(rows[name]["front"]["mean_mm"]) < 1.0
        assert rows[name]["press"]["off_mm"] < 1.0 < rows["nothing"]["press"]["off_mm"]
        assert pushes[name]["pull"] == 0.0
        assert rows[name]["pull"]["off_mm"] < 2.0
    assert rows["skins"]["press"]["off_mm"] > 2.0  # it takes the pull and the press for one
    assert rows["skins"]["pull"]["off_mm"] > 5.0
    assert r["readings"]["early"] == [] and r["readings"]["never"] == []
    said = {(d["a"], d["b"], d["at"]): d["answer"] for d in r["compared"]}
    assert said["picture", "nothing", "front"] == "closer"
    assert said["picture", "skins", "pull"] == "closer"


def test_what_the_operators_did_is_told_stage_by_stage(tmp_path):
    r = _run(tmp_path)
    did = r["operators"]
    assert did["front"]["along"][1] == pytest.approx(FRONT_MM + 2.0, abs=1.0)
    assert did["front"]["plan"] == pytest.approx(2.0, abs=1.0)
    assert did["pull"]["along"][1] == pytest.approx(PULL[2], abs=0.1)
    assert did["pull"]["sideways"][0] == pytest.approx(8.0, abs=0.1)
    assert did["free"]["along"][1] == pytest.approx(0.0, abs=0.1)
    assert sum(did[k]["frames"] for k in did) == r["frames"]["all"] - r["frames"]["other"]


def test_what_a_stage_does_not_allow_shows_as_an_error(tmp_path):
    r = _run(tmp_path, front="held back")  # their command stood behind the fingertips there
    assert r["operators"]["front"]["along"][1] < 0.0
    for name in ("picture", "truth"):  # it never holds the arm back, so it pushes 4 mm more
        assert r["rows"][name]["front"]["mean_mm"] == pytest.approx(4.0, abs=0.3)
        assert max(r["still"][name]["along"]) < 1.0


@pytest.mark.parametrize("side_mm", [15.0, 5.0])
def test_sideways_and_back_stay_inside_the_limit(tmp_path, side_mm):
    args = _args(_write(tmp_path)[0], "--side-mm", str(side_mm))
    data = ta.load(args)
    data["saw_at"], data["saw_out"] = data["at"], data["out"]
    added, _, _ = ta.held_out("picture", data, args, Ridge, seed=0)
    rest = np.c_[added[:, :2], np.minimum(added[:, 2], 0.0)]
    size = np.linalg.norm(rest, axis=1)
    assert size.max() <= side_mm + 1e-9
    pull = ta.places(data)["pull"]
    # the operators' pull is 31 mm long: it asks for all it may, in their direction
    assert np.median(size[pull]) == pytest.approx(side_mm, abs=0.2)
    want = side_mm * PULL / np.linalg.norm(PULL)
    np.testing.assert_allclose(np.median(added[pull], axis=0), want, atol=0.3)


def test_a_handle_taken_for_out_too_early_is_named_and_costs_the_press(tmp_path):
    r = _run(tmp_path, fooled=(4, 10))
    assert r["readings"]["early"] == [4, 10]
    assert r["readings"]["missed_first"] == list(MISSED)
    rows = r["rows"]
    assert rows["picture"]["press"]["off_mm"] > 2.0 > rows["truth"]["press"]["off_mm"]
    text = ar.describe(r)
    assert "too early in 2 of 10 episodes (episodes 4, 10), 1 of the 3 that missed first" in text


# ---- standing still in front of the latch ----


def test_standing_still_it_pushes_on_if_the_operators_did_so_at_any_speed(tmp_path):
    still = _run(tmp_path)["still"]["picture"]
    assert still["along"][1] == pytest.approx(FRONT_MM, abs=1.0)
    assert still["share"] > 0.9


def test_standing_still_it_stays_if_their_push_came_with_the_speed(tmp_path):
    r = _run(tmp_path, front="with the speed", missed=())
    still = r["still"]["picture"]
    assert abs(still["along"][1]) < 1.0
    assert still["share"] < 0.1
    assert abs(r["rows"]["picture"]["front"]["mean_mm"]) < 1.0  # though its score looks good


# ---- the whole ----


def test_the_report_and_the_json(tmp_path, monkeypatch, capsys):
    report, root = _write(tmp_path)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    monkeypatch.setattr(ta.rc, "network", lambda args: lambda seed: Ridge(seed))
    monkeypatch.setattr(ta, "reader", lambda args: Grey)
    out = tmp_path / "out" / "addon.json"
    argv = [str(report), "--folds", "4", "--passes", "2", "--json", str(out)]
    assert ta.main(argv) == 0
    text = capsys.readouterr().out
    r = json.loads(out.read_text())
    assert text.startswith(ar.describe(r))
    for said in (*ar.ROWS.values(), *ar.STAGES.values(), "no try that worked: 5", "no video: 8"):
        assert said in text
    assert all(len(line) <= 112 for line in text.splitlines()[1:-1])
    assert len(r["seen"]["0"]) == FRAMES and len(r["seen"]["0"][0]) == 3
    assert all(len(d["by_pass"]) == 2 for d in r["compared"])
    assert sorted(p for p in root.rglob("*") if p.is_file()) == files
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in files] == before


def test_a_taken_output_stops_the_run_at_its_start(tmp_path, monkeypatch):
    report, _ = _write(tmp_path)
    monkeypatch.setattr(ta, "load", lambda args: pytest.fail("it began"))
    (tmp_path / "taken").mkdir()
    with pytest.raises(SystemExit, match="taken exists"):
        ta.main([str(report), "--output", str(tmp_path / "taken")])


def test_the_saved_addon_gives_the_same_commands(tmp_path):
    pytest.importorskip("torchvision")
    report, _ = _write(tmp_path)
    out = tmp_path / "addon"
    args = _args(report, "--epochs", "2", "--output", str(out))

    def reader():
        return pic.StageReader(weights="none", epochs=1, batch=64, device="cpu")

    data = ta.load(args)
    data["saw_at"], data["saw_out"] = data["at"], data["out"]
    pictures = np.random.default_rng(0).integers(0, 256, (30, 32, 32, 3), np.uint8)
    eyes = reader().fit(pictures, np.arange(30) % 3, np.arange(30))
    push = ta.final(data, args, ta.rc.network(args))
    ta.save(out, push, eyes, data, args)
    again, eyes_again, meta = ta.restore(out, device="cpu")
    x = ta.inputs_for("picture", data)
    np.testing.assert_allclose(again.predict(x), push.predict(x), atol=1e-4)
    np.testing.assert_allclose(eyes_again.predict(pictures), eyes.predict(pictures), atol=1e-5)
    assert meta["flags"] == ["touching", "handle out"]
    assert (meta["cap_mm"], meta["side_mm"], meta["shrink"]) == (15.0, 15.0, 2)
    assert meta["episodes"] == EPISODES - 2
