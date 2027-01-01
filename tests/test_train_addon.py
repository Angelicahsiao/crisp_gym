"""crisp_gym/scripts/train_addon.py: the add-on trained on a recording, stage by stage.

Checked on a made-up recording whose answer is known: twelve episodes come in,
press by an amount the skins tell, back off and pull at the door with the same
skins; three press beside the latch first. Two small numpy models stand in for
the networks, and a file of numbers for each video, so all but the last test
run without torch and PyAV. Pinned: which episodes are left out and why; which
frames count as which stage; a press is to go as far as the operators' command
went in it, held to the cap; no episode is read or scored by a model that saw
it; the push stays where it is however far back GR00T's targets stand, and
ends once the handle is out; what it adds sideways and back in the door's pull
stays inside the limit, and what it may not do there counts as an error; a
handle taken for out too early is named, and costs the press, while one seen
out during the press does not; the JSON; nothing written to the dataset; a
taken --output stops the run at its start; the add-on saved learned from every
episode, and says how large the camera's pictures were. With torch: a whole run
saves one that addon_run.py reads.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_live as lv  # noqa: E402
import addon_picture as pic  # noqa: E402
import addon_report as ar  # noqa: E402
import addon_stages as st  # noqa: E402
import train_addon as ta  # noqa: E402
from test_refit_corrector import Ridge, _rot  # noqa: E402

FPS, FRAMES, EPISODES = 15, 170, 12
KEY = "observation.images.oakw_cam"
MISSED = (3, 7, 10)  # these press beside the latch first
NO_TRY, NO_VIDEO = 5, 8
LAG = 2  # frames the pictures run behind
FRONT_MM = 6.0  # the operators' command over the plan in front of the latch
PULL = (8.0, 0.0, -30.0)
RAMP = np.r_[np.linspace(0.2, 1.0, 5), 1.0, 1.0, np.full(7, 0.6)]  # a press; its hardest: the 7th


def _far(e, i=0):
    """How far ahead the command goes in try i of episode e, mm: 4 to 13."""
    return 4.0 + (7 * e + 4 * i) % 10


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


def _episode(e, missed, tail, pulled, held):
    """One episode's columns, and the stage its pictures show."""
    R, frame = _rot(e), np.arange(FRAMES)
    along, step, touches, pull = _way(e, missed)
    lead = np.zeros((FRAMES, 3))
    lead[: touches[-1], 2] = 3.0
    near = np.zeros(FRAMES, bool)
    for t in touches:
        near |= (frame <= t) & (along > -30.0)
    near[touches[0] + 1 : touches[0] + 15] = False
    lead[near, 2] = FRONT_MM
    left, right = np.zeros((FRAMES, 72)), np.zeros((FRAMES, 72))
    for i, t in enumerate(touches):  # the push is let go at t + 13, the pads leave `tail` later
        lead[t + 1 : t + 15, 2], lead[t + 15 : t + 17, 2] = _far(e, i) * RAMP, 0.0
        on = slice(t, t + 14 + tail)
        left[on, 5:9] = 40.0
        right[on, 26] = np.expm1(_far(e, i) / 4.0)  # what this press needs shows in the skins
    lead[pull : pull + 13] = pulled
    left[pull : pull + 12, 5:9] = 40.0 * held  # as in a press
    right[pull : pull + 12, 26] = np.expm1(7.5 / 4.0) * held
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


def _write(tmp_path, fooled=(), missed=MISSED, tail=0, pulled=PULL, soon=(), held=True):
    """The dataset, its "videos" (grey levels, one per frame) and the report on its presses.

    fooled: the arm coming in looks like a handle standing out; soon: it stands
    out as soon as it is pressed; held: the skins feel the door's pull.
    """
    root = tmp_path / "franka_made_up" / "lerobot"
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta").mkdir()
    folder = root / "videos" / "chunk-000" / KEY
    folder.mkdir(parents=True)
    rng, rows, reports = np.random.default_rng(1), [], []
    for e in range(EPISODES):
        cols, shown, presses = _episode(e, missed, tail, pulled, held)
        for f in range(FRAMES):
            row = {k: v[f] for k, v in cols.items()}
            rows.append({**row, "episode_index": e, "frame_index": f})
        if e in fooled:
            shown[44:] = st.OUT
        if e in soon:
            shown[presses[-1]["frames"][0] - LAG :] = st.OUT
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


def _loaded(report, *more):
    """(the settings, the frames, the live rule, each frame's act by the marks)."""
    args = _args(report, *more)
    data = ta.load(args)
    return args, data, ta.rule_of(data, args), ta.true_acts(data)


# ---- the frames ----


def test_episodes_without_a_press_or_a_video_are_left_out(tmp_path):
    data = ta.load(_args(_write(tmp_path)[0]))
    assert data["left_out"] == {"no try that worked": [NO_TRY], "no video": [NO_VIDEO]}
    assert set(np.unique(data["episode"])) == set(range(EPISODES)) - {NO_TRY, NO_VIDEO}
    n = len(data["episode"])
    assert all(len(data[k]) == n for k in ("touch", "asked", "plan", "stage", "phase", "at"))
    assert all(len(data[k]) == n for k in ("rot", "try", "pushed"))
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
        up = set(data["frame"][rows][data["try"][rows] >= 0].tolist())
        assert up == {f for t in touches for f in range(t, t + 8)}  # to the hardest push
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


@pytest.mark.parametrize("cap_mm", [20.0, 8.0])
def test_a_press_is_to_go_as_far_as_the_operators_command_went_in_it(tmp_path, cap_mm):
    args, data, rule, act = _loaded(_write(tmp_path)[0], "--cap-mm", str(cap_mm))
    want = ta.wanted(data, act, rule)
    for e in (0, 1, 3, 7):
        rows = np.flatnonzero(data["episode"] == e)
        _, _, touches, pull = _way(e)
        pressed = np.zeros(FRAMES, bool)
        for i, t in enumerate(touches):  # from the touch to the hardest push, the same all along
            np.testing.assert_allclose(data["pushed"][rows[t : t + 8]], min(_far(e, i), cap_mm))
            np.testing.assert_allclose(want[rows[t : t + 8], 2], min(_far(e, i), cap_mm))
            pressed[t : t + 8] = True
        np.testing.assert_array_equal(act[rows] == lv.PUSH, pressed)
        assert np.isnan(data["pushed"][rows[~pressed]]).all()
        assert set(np.flatnonzero(act[rows] == lv.PULL)) == set(range(pull, pull + 12))
        assert (want[rows[~pressed & (act[rows] != lv.PULL)]] == 0).all()


def test_letting_go_with_the_handle_out_is_learned_with_the_pull(tmp_path):
    _, data, _, act = _loaded(_write(tmp_path, tail=2)[0])
    for e in (0, 3):  # the pads read two frames on after the let-go: the picture says "out" there
        rows = np.flatnonzero(data["episode"] == e)
        _, _, touches, pull = _way(e)
        after = set(range(touches[-1] + 14, touches[-1] + 16))
        assert set(np.flatnonzero(act[rows] == lv.PULL)) == after | set(range(pull, pull + 12))


def test_a_recording_without_the_doors_pull_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="handle out"):
        _run(tmp_path, held=False)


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
    args, data, rule, act = _loaded(_write(tmp_path)[0])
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

    said, stopped = ta.held_out(data, {"picture": act, "truth": act}, rule, args, Spy, seed=0)
    assert len(stopped) == 4 and list(said) == ["picture", "truth"]
    for x in said.values():
        assert x.shape == (len(data["episode"]), 3)
        np.testing.assert_array_equal(x.any(1), act != lv.NOTHING)


# ---- what it learns ----


def test_the_push_goes_as_far_as_the_skins_say_and_ends_with_the_handle_out(tmp_path):
    r = _run(tmp_path)
    rows, pushes, short = r["rows"], r["pushes"], r["short"]
    for name in ("picture", "truth"):
        assert rows[name]["push"]["off_mm"] < 1.0
        assert rows[name]["pull"]["off_mm"] < 2.0
        assert (short[name], pushes[name]) == (0, {"free": 0.0, "pull": 0.0})
    # GR00T alone stands at the fingertips; the plain push goes to the cap in every press
    far = np.array([_far(e, i) for e in (0, 1, 2, 4, 6, 9, 11) for i in (0,)])
    far = np.r_[far, [_far(e, i) for e in MISSED for i in (0, 1)]]
    assert rows["nothing"]["push"]["mean_mm"] == pytest.approx(-far.mean(), abs=0.5)
    assert rows["plain"]["push"]["mean_mm"] == pytest.approx(20.0 - far.mean(), abs=0.1)
    assert (short["nothing"], short["plain"]) == (r["episodes"], 0)
    # in the door's pull the plain push adds nothing, and the skins look as in a press
    assert rows["plain"]["pull"] == rows["nothing"]["pull"]
    assert rows["nothing"]["pull"]["off_mm"] > 10.0
    assert r["readings"]["early"] == [] and r["readings"]["never"] == []
    said = {(d["a"], d["b"], d["at"]): d["answer"] for d in r["compared"]}
    assert said["picture", "plain", "push"] == said["picture", "nothing", "push"] == "closer"
    assert said["picture", "nothing", "pull"] == "closer"


@pytest.mark.parametrize("behind_mm", [5.0, 20.0])
def test_the_push_stays_however_far_back_gr00ts_targets_stand(tmp_path, behind_mm):
    args, data, rule, act = _loaded(_write(tmp_path)[0])
    push = ta.final(data, act, rule, args, Ridge)
    was = lv.leads(act, data["plan"], ta.says(push, data, act), rule)
    data["plan"] = data["plan"] - [0.0, 0.0, behind_mm]
    data["base"]["motion"][:, lv.PLAN_ALONG] -= behind_mm / 1e3
    now = lv.leads(act, data["plan"], ta.says(push, data, act), rule)
    np.testing.assert_allclose(now[act == lv.PUSH], was[act == lv.PUSH])
    assert was[act == lv.PUSH, 2].min() > 3.0
    np.testing.assert_allclose(now[act == lv.NOTHING, 2], was[act == lv.NOTHING, 2] - behind_mm)


def test_what_the_operators_did_is_told_stage_by_stage(tmp_path):
    r = _run(tmp_path)
    did = r["operators"]
    assert did["front"]["along"][1] == pytest.approx(FRONT_MM + 2.0, abs=1.0)
    assert did["front"]["plan"] == pytest.approx(2.0, abs=1.0)
    assert did["pull"]["along"][1] == pytest.approx(PULL[2], abs=0.1)
    assert did["pull"]["sideways"][0] == pytest.approx(8.0, abs=0.1)
    assert did["free"]["along"][1] == pytest.approx(0.0, abs=0.1)
    assert sum(did[k]["frames"] for k in did) == r["frames"]["all"] - r["frames"]["other"]


def test_a_push_in_the_doors_pull_would_count_and_never_comes(tmp_path):
    # their command stood 12 mm ahead there: the add-on never pushes, so it is that far off
    r = _run(tmp_path, pulled=(0.0, 0.0, 12.0))
    assert r["operators"]["pull"]["along"][1] == pytest.approx(12.0, abs=0.1)
    for name in ar.ROWS:
        assert r["rows"][name]["pull"]["mean_mm"] == pytest.approx(-12.0, abs=1.0)
        assert r["pushes"][name]["pull"] == 0.0


@pytest.mark.parametrize("side_mm", [15.0, 5.0])
def test_sideways_and_back_stay_inside_the_limit(tmp_path, side_mm):
    args, data, rule, act = _loaded(_write(tmp_path)[0], "--side-mm", str(side_mm))
    said, _ = ta.held_out(data, {"truth": act}, rule, args, Ridge, seed=0)
    over = lv.leads(act, data["plan"], said["truth"], rule) - data["plan"]
    pull = act == lv.PULL
    size = np.linalg.norm(over[pull], axis=1)
    assert size.max() <= side_mm + 1e-9
    # the operators' pull is 31 mm long: it asks for all it may, in their direction
    assert np.median(size) == pytest.approx(side_mm, abs=0.2)
    want = side_mm * np.array(PULL) / np.linalg.norm(PULL)
    np.testing.assert_allclose(np.median(over[pull], axis=0), want, atol=0.3)


def test_a_handle_taken_for_out_too_early_is_named_and_costs_the_press(tmp_path):
    r = _run(tmp_path, fooled=(4, 10))
    assert r["readings"]["early"] == [4, 10]
    assert r["readings"]["missed_first"] == list(MISSED)
    rows = r["rows"]
    assert rows["picture"]["push"]["off_mm"] > 2.0 > rows["truth"]["push"]["off_mm"]
    assert (r["short"]["picture"], r["short"]["truth"]) == (2, 0)
    text = ar.describe(r)
    assert "too early in 2 of 10 episodes (episodes 4, 10), 1 of the 3 that missed first" in text
    assert "not in 2 (episodes 4, 10)" in text  # its push begins in the other presses


def test_a_handle_seen_out_during_the_press_is_no_error(tmp_path):
    r = _run(tmp_path, soon=(2, 6))
    assert r["readings"]["early"] == []
    assert r["readings"]["late_s"][2] < 0.0
    assert r["rows"]["picture"]["push"]["off_mm"] < 1.0 and r["short"]["picture"] == 0
    whole = _run(tmp_path / "again")["rows"]["picture"]["push"]["frames"]
    assert r["rows"]["picture"]["push"]["frames"] == whole - 2 * 3  # the frames after it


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
    assert "its push begins in 10 of the 10 presses that opened the latch" in text
    assert [p["episode"] for p in r["replay"]["presses"]] == [0, 1, 2, 3, 4, 6, 7, 9, 10, 11]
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


def _output(tmp_path, *more):
    """(the settings, where the add-on goes) for a small run that saves it."""
    report, out = _write(tmp_path)[0], tmp_path / "addon"
    return _args(report, "--output", str(out), "--side-mm", "9", "--folds", "2", *more), out


def test_the_addon_to_keep_learned_from_every_episode(tmp_path, monkeypatch):
    kept = []
    monkeypatch.setattr(ta.on, "save", lambda *given: kept.append(given))
    args, out = _output(tmp_path)
    ta.run(args, lambda seed: Ridge(seed), Grey)
    ((where, push, eyes, data, rule, _),) = kept
    assert where == out and rule == lv.Rule(side_mm=9.0)
    assert data["picture"] == [2, 2]  # twice what the reader saw: what the camera gives
    alike = ta.final(data, ta.true_acts(data), rule, args, Ridge)
    np.testing.assert_allclose(push.w, alike.w)
    np.testing.assert_allclose(np.diff(eyes.level), 80.0, atol=6.0)  # it knows every stage


def test_a_run_saves_an_addon_the_robot_can_read(tmp_path):
    pytest.importorskip("torchvision")
    args, out = _output(tmp_path, "--epochs", "2", "--reader-epochs", "1", "--weights", "none")
    ta.run(args, ta.rc.network(args), ta.reader(args))
    _, eyes, rule, meta = ta.on.restore(out, device="cpu")
    assert rule == lv.Rule(side_mm=9.0)
    assert (meta["shrink"], meta["picture"], meta["episodes"]) == (2, [2, 2], EPISODES - 2)
    assert eyes.predict(np.zeros((1, 1, 1, 3), np.uint8)).shape == (1, 3)
