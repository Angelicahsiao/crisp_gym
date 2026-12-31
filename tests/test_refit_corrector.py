"""crisp_gym/scripts/refit_corrector.py: the tactile corrector refitted on a Franka recording.

Checked on a made-up recording whose answer is known: twelve episodes, each
with a try at the latch (the command leads the fingertips by a level that jumps
about; the skins tell it, or read as much and tell nothing), then a pull at the
door. A small numpy model stands in for the network, so all but the last tests
run without torch. Pinned:
the label is the next frame's command as the robot's own push cap would pass it
(crisp_gym/util/safety.py); the movement since the touch starts at zero, is in
the TCP frame and clears when the pads let go; a try runs from its touch to its
let-go; nothing is added without a touch; no episode is scored by a model that
saw it, and all are stopped on the same frames, at the latch; the simple rules'
numbers; at the latch a command far behind the fingertips counts as no push,
however far; the skins count as a help when they carry the push and not when
they do not; the interval over the episodes, and that every pass has to agree
with it; the report of the real latch_presses.py; the JSON; nothing written to
the dataset; the network keeps the epoch that pushed best on the episodes set
aside, and frames far off the rest do not spoil its push.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import latch_presses as lp  # noqa: E402
import refit_corrector as rc  # noqa: E402
from test_latch_presses import _write as write_franka  # noqa: E402

from crisp_gym.util.safety import limit_push_lead  # noqa: E402

FPS, FRAMES, EPISODES = 15, 90, 12
TOUCH, PRESS, PULL = (30, 50), (33, 40, 47), (65, 75)  # frames: [on, off), start-hardest-end
CAP = 15.0


def _rot(e):
    """The TCP axes as columns; z, where the fingertips point, tilted differently per episode."""
    return Rotation.from_euler(
        "xyz", [0.2 * np.sin(e), np.pi / 2 + 0.1 * np.cos(e), 0.3]
    ).as_matrix()


def _levels(seed):
    """A try's lead, mm: a new level every other frame."""
    return np.repeat(np.random.default_rng(seed).uniform(2.0, 13.0, 10), 2)


def _lead(e):
    """command - measured in the TCP frame, mm, per frame: a press at the latch, a pull after it."""
    lead = np.zeros((FRAMES, 3))
    lead[slice(*TOUCH), 2] = _levels(100 + e)
    lead[slice(*PULL), 2] = -12.0
    lead[slice(*PULL), 0] = 5.0
    return lead


def _along(e):
    """How far the TCP has come along the fingertips, mm: in, still while it presses, back twice."""
    step = np.zeros(FRAMES)
    step[1:31], step[51:61], step[PULL[0] : PULL[1] + 5] = 2.0, -3.0, -1.0
    return np.cumsum(step)


def _episode(e, told):
    """One episode's columns; the right pad's taxel 26 tells the next frame's lead, or another."""
    R, lead = _rot(e), _lead(e)
    pos = np.array([500.0, -100.0 + 5 * e, 400.0]) + _along(e)[:, None] * R[:, 2]
    nxt = np.minimum(np.arange(FRAMES) + 1, FRAMES - 1)
    left, right = np.zeros((FRAMES, 72)), np.zeros((FRAMES, 72))
    for on, off in (TOUCH, PULL):
        left[on:off, 5:9] = 40.0  # enough to count as a touch
    shown = lead[nxt, 2][slice(*TOUCH)] if told else _levels(900 + e)
    right[slice(*TOUCH), 26] = np.expm1(shown / 4.0)
    rot6d = np.tile(R[:2].reshape(-1), (FRAMES, 1))
    return {
        "observation.state.cartesian": np.c_[pos / 1e3, rot6d],
        "extra.target_cartesian": np.c_[(pos + lead @ R.T) / 1e3, rot6d],
        "extra.tactile.left": left,
        "extra.tactile.right": right,
    }


def _write(tmp_path, told=True, episodes=EPISODES):
    """The dataset and the report on it: (the report's path, the dataset's)."""
    root = tmp_path / "franka_made_up" / "lerobot"
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta").mkdir()
    rows, reports = [], []
    for e in range(episodes):
        cols = _episode(e, told)
        for f in range(FRAMES):
            rows.append(
                {**{k: v[f] for k, v in cols.items()}, "episode_index": e, "frame_index": f}
            )
        tries = [] if e == 1 else [0]  # episode 1: a touch, but no try found
        attempts = {"tries": tries, "success_of": 0 if tries else None, "mark": None}
        presses = [{"frames": list(PRESS), "start_s": PRESS[0] / FPS}]
        reports.append({"episode": e, "attempts": attempts, "arm_presses": presses})
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    features = {k: {"dtype": "float32", "shape": [len(v[0])]} for k, v in cols.items()}
    (root / "meta" / "info.json").write_text(json.dumps({"fps": FPS, "features": features}))
    report = tmp_path / "latch_presses_marked.json"
    report.write_text(json.dumps({"dataset": str(root), "episodes": reports}))
    return report, root


class Ridge:
    """A straight line from everything it is given to the push: enough for the made-up skins."""

    stopped = 1

    def __init__(self, seed=0, seen=None):
        self.seen = seen

    @staticmethod
    def _x(inputs):
        flat = np.concatenate([inputs[k] for k in ("motion", "tactile_left", "tactile_right")], 1)
        return np.c_[flat, np.ones(len(flat))]

    def fit(self, inputs, target, aside):
        assert aside.any() and not aside.all()
        x = self._x(inputs)
        self.w = np.linalg.solve(x.T @ x + 1e-6 * np.eye(x.shape[1]), x.T @ target)
        if self.seen is not None:
            self.seen.append((inputs["motion"], aside))
        return self

    def predict(self, inputs):
        return self._x(inputs) @ self.w


def _args(report, *more):
    return rc.build_parser().parse_args([str(report), "--folds", "4", "--passes", "1", *more])


def _data(tmp_path, *more, **kwargs):
    args = _args(_write(tmp_path, **kwargs)[0], *more)
    return rc.load(args), args


# ---- the parts ----


def test_the_label_is_the_next_command_as_the_robots_cap_would_pass_it():
    rng = np.random.default_rng(0)
    n = 40
    pose = Rotation.random(n, random_state=1)
    pos, command = rng.normal(size=(n, 3)) * 0.02, rng.normal(size=(n, 3)) * 0.02
    lead = rc.held(rc.lead(pos, pose.as_matrix(), command), CAP)
    over = 0
    for i in range(n):
        target, asked = limit_push_lead(pos[i], pose[i], command[i], CAP / 1e3)
        np.testing.assert_allclose(pose[i].as_matrix() @ lead[i] / 1e3 + pos[i], target, atol=1e-12)
        over += asked > CAP / 1e3
    assert 0 < over < n  # some were over the cap, some not


def test_the_command_is_read_one_frame_ahead_within_the_episode(tmp_path):
    data, _ = _data(tmp_path)
    e = 3
    rows = np.flatnonzero(data["episode"] == e)
    lead, along = _lead(e), _along(e)
    f = TOUCH[0] + 6  # pressing, the TCP still: the lead of the next frame, not of this one
    assert lead[f + 1, 2] != lead[f, 2] or lead[f + 2, 2] != lead[f + 1, 2]
    np.testing.assert_allclose(data["want"][rows[f]], lead[f + 1], atol=1e-6)
    f = 10  # on the way in: the next command stands 2 mm on, and so does the plan
    assert data["want"][rows[f], 2] == pytest.approx(along[f + 1] - along[f])
    np.testing.assert_allclose(data["plan"][rows[f]], data["want"][rows[f]], atol=1e-6)
    np.testing.assert_allclose(data["want"][rows[-1]], 0.0, atol=1e-6)  # not the next episode's


def test_the_movement_since_the_touch_starts_at_zero_and_clears():
    n = 14
    rot = np.tile(_rot(0), (n, 1, 1))
    along = np.arange(n) * 1.0
    pos = along[:, None] * rot[0][:, 2]
    episode = np.r_[np.zeros(12, int), np.ones(2, int)]
    touch = np.zeros(n, bool)
    touch[[2, 3, 5, 9, 10, 11, 12]] = True  # a gap of one frame, one of three, a new episode
    moved = rc.since_touch(pos, rot, touch, episode, gap=2)
    expected = np.zeros(n)
    expected[[2, 3, 5]] = [0.0, 1.0, 3.0]  # the short gap does not end the touch
    expected[[9, 10, 11]] = [0.0, 1.0, 2.0]  # the long one does
    np.testing.assert_allclose(moved[:, 2], expected, atol=1e-12)  # along the fingertips
    np.testing.assert_allclose(moved[:, :2], 0.0, atol=1e-12)


def test_a_try_runs_from_its_touch_to_its_let_go(tmp_path):
    data, args = _data(tmp_path)
    rows = np.flatnonzero(data["episode"] == 2)
    phase = data["phase"][rows]
    np.testing.assert_array_equal(np.flatnonzero(phase == 1), np.arange(TOUCH[0], PRESS[1] + 1))
    np.testing.assert_array_equal(np.flatnonzero(phase == 2), np.arange(PRESS[1] + 1, TOUCH[1]))
    assert not data["phase"][data["episode"] == 1].any()  # no try there
    assert data["tries"] == EPISODES - 1
    short, _ = _data(tmp_path / "short", "--margin-s", "0.07")  # one frame before and after
    rows = np.flatnonzero(short["episode"] == 2)
    np.testing.assert_array_equal(
        np.flatnonzero(short["phase"][rows]), np.arange(PRESS[0] - 1, PRESS[2] + 2)
    )


def test_a_try_keeps_the_frames_the_skins_missed(tmp_path):
    report, root = _write(tmp_path)
    file = next((root / "data").rglob("*.parquet"))
    df = pd.read_parquet(file)
    for key in ("extra.tactile.left", "extra.tactile.right"):
        df[key] = [np.zeros(72) for _ in range(len(df))]
    df.to_parquet(file)
    data = rc.load(_args(report))
    assert not data["touch"].any()
    assert (data["phase"] > 0).sum() == (EPISODES - 1) * (PRESS[2] - PRESS[0] + 1)


# ---- the add-on and the rules ----


def test_nothing_is_added_without_a_touch(tmp_path):
    data, args = _data(tmp_path)
    leads = rc.held_out(data, lambda seed: Ridge(), args, seed=0)[0]
    free = ~data["touch"]
    for name in ("nothing", "cap", "cap_on", "flag", "skins", "moved", "no_plan"):
        np.testing.assert_allclose(leads[name][free], rc.held(data["plan"], CAP)[free], atol=1e-9)
        if name != "nothing":
            assert np.abs(leads[name] - data["plan"])[data["touch"]].max() > 1.0


def test_no_episode_is_scored_by_a_model_that_saw_it(tmp_path):
    data, args = _data(tmp_path)
    data["base"]["motion"][:, 0] = data["episode"]  # a mark the fake model can report
    seen = []
    rc.held_out(data, lambda seed: Ridge(seen=seen), args, seed=0)
    fold = rc.pen.fold_of(data["episode"], 4, 0)
    assert len(seen) == len(rc.FITTED) * 4
    for k, (motion, _) in enumerate(seen):
        held = set(np.unique(data["episode"][fold == k % 4]).tolist())
        assert held and not held & set(np.unique(motion[:, 0]).tolist())


def test_every_fit_is_stopped_on_the_tries_of_the_same_episodes(tmp_path):
    data, args = _data(tmp_path)
    motion = data["base"]["motion"]
    motion[:, 0], motion[:, 1], motion[:, 2] = data["episode"], data["touch"], data["phase"] > 0
    seen = []
    rc.held_out(data, lambda seed: Ridge(seen=seen), args, seed=0)
    for k, (rows, aside) in enumerate(seen):
        assert (rows[aside, 1:3] == 1).all()  # judged at the latch, touching
        assert not set(rows[aside, 0]) & set(rows[~aside, 0])  # on episodes not learnt from
        first, its = seen[k % 4]
        np.testing.assert_array_equal(rows[aside, :3], first[its, :3])
        assert ((rows[~aside, 1] == 1) & (rows[~aside, 2] == 0)).any()  # learns the pull too
        free = (rows[~aside, 1] == 0).any()
        assert free == (rc.FITTED[k // 4] == "blind")  # only it learns without a touch


def test_the_rules_push_at_the_cap(tmp_path):
    data, args = _data(tmp_path)
    leads = rc.held_out(data, lambda seed: Ridge(), args, seed=0)[0]
    try_ = data["phase"] > 0
    np.testing.assert_allclose(leads["cap"][data["touch"], 2], CAP)
    retreat = data["ahead"] < -rc.BACK_MM
    assert (retreat & try_).any() and (~retreat & try_).any()  # the last frames see the way back
    np.testing.assert_allclose(leads["cap_on"][try_ & ~retreat, 2], CAP)
    np.testing.assert_allclose(leads["cap_on"][retreat], data["plan"][retreat], atol=1e-9)


def _table(want, phase, touch):
    return {"want": want, "phase": np.array(phase), "touch": np.array(touch, bool), "cap_mm": CAP}


def test_the_scores_of_a_known_error():
    want = np.tile([1.0, 2.0, 10.0], (6, 1))
    got = want + np.array([[0, 0, 3], [0, 0, 3], [0, 0, -1], [3, 4, 0], [0, 0, 9], [0, 0, 9.0]])
    data = _table(want, [1, 1, 2, 2, 0, 0], [1, 1, 1, 0, 1, 0])
    t = rc.tally(got, data, np.array([0, 0, 0, 1, 1, 1]), 2)
    s = rc.score(t)
    assert s["tries"]["frames"] == 4
    assert s["tries"]["off_mm"] == pytest.approx(np.sqrt((9 + 9 + 1 + 0) / 4))
    assert s["tries"]["sideways_mm"] == pytest.approx(np.sqrt(25 / 4))
    assert s["rising"]["mean_mm"] == pytest.approx(3.0)
    assert s["easing"]["mean_mm"] == pytest.approx(-0.5)
    assert s["other"]["frames"] == 1 and s["other"]["off_mm"] == pytest.approx(9.0)
    np.testing.assert_allclose(t["tries"][:, 0], [3, 1])  # frames per episode


def test_at_the_latch_how_fast_the_command_leaves_does_not_count():
    want = np.array([[0, 0, -60.0], [0, 0, -60.0], [0, 0, -60.0]])
    got = np.array([[0, 0, -20.0], [0, 0, 5.0], [0, 0, -20.0]])
    s = rc.score(rc.tally(got, _table(want, [2, 2, 0], [1, 1, 1]), np.zeros(3, int), 1))
    # both far behind the fingertips: no push, no error; still 5 mm ahead: 20 mm from no push
    assert s["easing"]["off_mm"] == pytest.approx(np.sqrt((0 + 20.0**2) / 2))
    assert s["other"]["off_mm"] == pytest.approx(40.0)  # the door's pull: every mm counts


def test_the_interval_over_the_episodes():
    rng = np.random.default_rng(0)
    n = np.full(60, 20.0)

    def scored(rms):
        squares = n * (rms + rng.normal(0.0, 0.2, 60)) ** 2
        return np.c_[n, np.zeros(60), squares, np.zeros(60)]

    near, far = (np.array([scored(rms), scored(rms)]) for rms in (3.0, 4.0))  # two passes
    d = rc.closer(near, far, draws=500)
    assert d["mm"] == pytest.approx(1.0, abs=0.1)
    assert 0.85 < d["low"] < d["mm"] < d["high"] < 1.15
    same = rc.closer(near, near, draws=500)
    assert (same["mm"], same["low"], same["high"]) == (0.0, 0.0, 0.0)
    assert [rc.answer(x) for x in (d, same, rc.closer(far, near, draws=500))] == [
        "closer",
        "no clear difference",
        "farther off",
    ]
    assert np.allclose(d["by_pass"], 1.0, atol=0.15) and len(d["by_pass"]) == 2
    mixed = rc.closer(near, np.array([far[0], near[1] * [1, 1, 0.98, 1]]), draws=500)
    assert mixed["low"] > 0 > mixed["by_pass"][1]  # clear over the episodes, not in every pass
    assert rc.answer(mixed) == "no clear difference"


# ---- the whole check ----


def test_skins_that_carry_the_push_count_as_a_help(tmp_path):
    report, _ = _write(tmp_path)
    r = rc.run(_args(report, "--passes", "2"), lambda seed: Ridge())
    rows = r["rows"]
    assert rows["skins"]["tries"]["off_mm"] < 0.5  # the made-up taxel says it all
    assert rows["flag"]["tries"]["off_mm"] > 2.0  # touching or not does not
    assert rows["nothing"]["tries"]["off_mm"] > 6.0
    assert rows["cap"]["other"]["off_mm"] > 20.0  # the rule pushes while the operator pulls
    assert rows["cap_on"]["other"]["off_mm"] < 14.0  # unless it minds the way back
    by = {(c["a"], c["b"], c["at"]): c for c in r["compared"]}
    assert by["skins", "blind", "tries"]["answer"] == "closer"
    assert by["skins", "flag", "tries"]["answer"] == "closer"
    assert by["skins", "cap", "tries"]["answer"] == "closer"
    assert by["skins", "cap", "other"]["answer"] == "closer"
    assert len(by["skins", "cap", "tries"]["by_pass"]) == 2
    assert {name: len(kept) for name, kept in r["epochs_kept"].items()} == {
        name: 2 * 4 for name in rc.FITTED
    }
    assert r["frames"]["tries"] == (EPISODES - 1) * (TOUCH[1] - TOUCH[0])
    text = rc.describe(r)
    assert "11 tries" in text and '"the skins" against "no skins"' in text


def test_skins_that_carry_nothing_do_not(tmp_path):
    report, _ = _write(tmp_path, told=False)
    r = rc.run(_args(report), lambda seed: Ridge())
    by = {(c["a"], c["b"], c["at"]): c for c in r["compared"]}
    c = by["skins", "flag", "tries"]
    assert abs(c["mm"]) < 0.5 and c["answer"] != "closer"
    assert r["rows"]["skins"]["tries"]["off_mm"] > 2.0


def test_the_cap_moves_the_label(tmp_path):
    report, _ = _write(tmp_path)
    args = _args(report, "--cap-mm", "5")
    data = rc.load(args)
    assert data["want"][:, 2].max() == pytest.approx(5.0)
    r = rc.run(args, lambda seed: Ridge())
    assert 0.5 < r["at_cap"] < 1.0  # most of the made-up levels are over 5 mm


def test_the_report_of_the_real_latch_script(tmp_path):
    root = tmp_path / "franka" / "lerobot"
    write_franka(root)
    report = tmp_path / "presses.json"
    lp.main([str(root), "--json", str(report)])
    tries = sum(len(e["attempts"]["tries"]) for e in json.loads(report.read_text())["episodes"])
    args = rc.build_parser().parse_args([str(report), "--folds", "3", "--passes", "1"])
    data = rc.load(args)
    assert data["tries"] == tries == 3
    pressed = [data["touch"][(data["phase"] > 0) & (data["episode"] == e)].mean() for e in range(3)]
    assert pressed[0] > 0.9 and pressed[2] > 0.9
    assert pressed[1] < 0.1  # touched in its first second, which has to be untouched


def test_the_command_line_writes_the_numbers_and_leaves_the_dataset_alone(
    tmp_path, capsys, monkeypatch
):
    report, root = _write(tmp_path)

    def digest():
        files = sorted(p for p in root.rglob("*") if p.is_file())
        return [(str(p), hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]

    before = digest()
    monkeypatch.setattr(rc, "network", lambda args: lambda seed: Ridge())
    out = tmp_path / "out" / "refit.json"
    assert rc.main([str(report), "--folds", "4", "--passes", "1", "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    for word in ("tries", "other touches", "rising", "easing", "sideways", str(out)):
        assert word in printed
    r = json.loads(out.read_text())
    assert set(r["rows"]) == set(rc.ROWS) and r["settings"]["cap_mm"] == CAP
    assert digest() == before


def test_a_report_of_another_dataset_is_refused(tmp_path):
    report, _ = _write(tmp_path)
    d = json.loads(report.read_text())
    d["episodes"].append({**d["episodes"][0], "episode": 77})
    report.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="77"):
        rc.load(_args(report))


def test_a_recording_without_the_command_is_refused(tmp_path):
    report, root = _write(tmp_path)
    file = next((root / "data").rglob("*.parquet"))
    df = pd.read_parquet(file)
    df["extra.target_cartesian"] = [np.zeros(9) for _ in range(len(df))]
    df.to_parquet(file)
    with pytest.raises(SystemExit, match="command"):
        rc.load(_args(report))


# ---- the network (torch) ----


def _noisy(pads=216):
    """(inputs, the push they tell, the push with much noise, one row in five set aside)."""
    rng = np.random.default_rng(0)
    n = 600
    inputs = {
        "motion": rng.normal(size=(n, 18)),
        "tactile_left": rng.uniform(size=(n, pads)),
        "tactile_right": rng.uniform(size=(n, pads)),
    }
    signal = inputs["motion"][:, :3] * 4.0
    return inputs, signal, signal + rng.normal(size=(n, 3)) * 6.0, np.arange(n) % 5 == 0


def test_the_network_keeps_its_best_epoch_on_the_episodes_set_aside(tmp_path):
    torch = pytest.importorskip("torch")
    inputs, signal, target, aside = _noisy()
    make = rc.network(_args(tmp_path / "unused.json", "--epochs", "120"))
    model = make(0).fit(inputs, target, aside)
    assert 1 <= model.stopped < 120

    def off(m):
        return float(((m.predict(inputs) - signal)[aside, 2] ** 2).mean())

    last = rc.cc.TactileEncoder(grid_shape=(6, 12), epochs=120, seed=0, skin_frames=3)
    last.fit({k: v[~aside] for k, v in inputs.items()}, target[~aside])
    assert off(model) < 0.8 * off(last)  # the last epoch had learnt the noise
    torch.manual_seed(5)  # the fit does not depend on what ran before it
    np.testing.assert_allclose(
        make(0).fit(inputs, target, aside).predict(inputs), model.predict(inputs)
    )


def test_the_best_epoch_is_judged_on_the_push_alone(tmp_path):
    pytest.importorskip("torch")
    inputs, _, target, aside = _noisy()
    make = rc.network(_args(tmp_path / "unused.json", "--epochs", "60"))
    model = make(0).fit(inputs, target, aside)
    other = target.copy()
    other[aside, :2] = np.random.default_rng(1).normal(size=(aside.sum(), 2)) * 40.0
    np.testing.assert_allclose(  # what the episodes set aside did sideways says nothing
        make(0).fit(inputs, other, aside).predict(inputs), model.predict(inputs)
    )


def test_blank_pads_need_no_convolution(tmp_path):
    pytest.importorskip("torch")
    inputs, signal, target, aside = _noisy(pads=1)
    model = rc.network(_args(tmp_path / "unused.json", "--epochs", "40"))(0)
    model.fit(inputs, target, aside)
    assert model.grid_shape is None
    assert ((model.predict(inputs) - signal)[aside] ** 2).mean() < 0.5 * (signal[aside] ** 2).mean()


def test_frames_far_off_the_rest_do_not_spoil_the_push(tmp_path):
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    inputs, signal, _, aside = _noisy(pads=1)
    pull = np.arange(len(aside)) % 3 == 1  # the door: tens of mm behind, no two alike
    inputs["motion"][:, 17] = pull
    target = signal.copy()
    target[pull] = rng.normal(-80.0, 40.0, size=(pull.sum(), 3))
    aside &= ~pull
    model = rc.network(_args(tmp_path / "unused.json", "--epochs", "60"))(0)
    model.fit(inputs, target, aside)
    squared = rc.cc.TactileEncoder(grid_shape=None, epochs=60, seed=0, skin_frames=3)
    squared.fit({k: v[~aside] for k, v in inputs.items()}, target[~aside])

    def off(m):
        return float(np.sqrt(((m.predict(inputs) - signal)[aside, 2] ** 2).mean()))

    assert off(model) < 0.6 * off(squared)
