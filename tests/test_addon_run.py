"""crisp_gym/scripts/addon_run.py: the add-on one frame at a time, as the robot runs it.

Checked on the made-up recordings of test_train_addon.py: given one frame after
the other it has to do on every frame what addon_replay.acts says it would, and
its push network has to read what it learned from and say what
train_addon.says says. Pinned too: a touch is press_encoder.touched's from the
end of the first second on, and none is known before; the frames before an
episode's first count as its first, as in training; a new episode starts with a
new zero, no past and the handle in; the command stands where the rule puts it,
seen from the fingertips, in the robot's base frame; GR00T's own target, held to
the cap, for when the add-on only watches; another camera or other skins are
refused. With torch: the saved add-on, read back, does the same, and one saved
before this loader is refused.
"""

import json
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_live as lv  # noqa: E402
import addon_picture as pic  # noqa: E402
import addon_replay as rp  # noqa: E402
import addon_run as on  # noqa: E402
import addon_stages as st  # noqa: E402
import latch_presses as lp  # noqa: E402
import press_encoder as pen  # noqa: E402
import tactile_corrector as tc  # noqa: E402
import train_addon as ta  # noqa: E402
from test_refit_corrector import Ridge  # noqa: E402
from test_train_addon import _args, _write  # noqa: E402

RULE = lv.Rule()
META = {"shrink": 2, "picture": [4, 6], "zero_s": 1.0, "min_counts": 100.0, "noise_k": 5.0}
TILT = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # the fingertips along +x
PLACE = np.array([0.5, -0.1, 0.4])
WAY, AT, OUT = (0.9, 0.1, 0.0), (0.1, 0.9, 0.0), (0.0, 0.05, 0.95)


def _picture(row):
    """A picture that says which row of the readings it is."""
    shot = np.zeros((4, 6, 3), np.uint8)
    shot[..., 0], shot[..., 1] = row // 256, row % 256
    return shot


class Eyes:
    """Finds the row in the picture and gives its reading; sees it shrunk, as in training."""

    def __init__(self, readings):
        self.readings = np.asarray(readings, dtype=float)

    def predict(self, images):
        assert images.shape == (1, 2, 3, 3) and images.dtype == np.uint8
        return self.readings[[256 * int(images[0, 0, 0, 0]) + int(images[0, 0, 0, 1])]]


class Says:
    """A push network that always says the same, and keeps what it read."""

    def __init__(self, *mm):
        self.mm, self.read = np.array(mm, dtype=float), []

    def predict(self, inputs):
        self.read.append(inputs)
        return self.mm[None]


def _drive(run, readings_row, pads, pos, rot, last=None):
    """One episode frame by frame, GR00T's targets the arm's true future; the commands go out."""
    run.reset()
    n, told = len(pos), []
    last = pos[0] if last is None else last
    for i in range(n):
        plan = pos[np.minimum(i + 1 + np.array(tc.PLAN), n - 1)]
        shot = _picture(readings_row[i])
        told.append(run.step(shot, [pad[i] for pad in pads], pos[i], rot[i], plan, last))
        last = told[-1]["command"]
    return told


# ---- as in training ----


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    """(the frames as training loads them, the skins' raw readings, the rule, a push network)."""
    report, root = _write(tmp_path_factory.mktemp("made_up"), tail=2)
    args = _args(report)
    data = ta.load(args)
    rule, truth = ta.rule_of(data, args), ta.true_acts(data)
    cols = lp.read_frames(root, None)[1]
    keep = np.isin(cols["episode"], np.unique(data["episode"]))
    pads = [cols[ta.it.SKINS[side]][keep] for side in lp.SIDES]
    return args, data, pads, rule, ta.final(data, truth, rule, args, Ridge)


def _readings(data):
    """What a good reader says of every frame; where no stage is claimed: at the latch."""
    shown = np.eye(3)[np.where(data["stage"] == st.UNKNOWN, st.AT, data["stage"])]
    shown += np.random.default_rng(2).uniform(0.0, 0.1, shown.shape)
    return shown / shown.sum(1, keepdims=True)


@pytest.mark.parametrize("still", [{}, {"still_s": 0.2, "still_mm": 8.0}])
def test_frame_by_frame_it_does_what_the_replay_and_the_training_say(recordings, still):
    args, data, pads, rule, push = recordings
    rule = replace(rule, **still)  # the second one also starts the slow forward move
    readings = _readings(data)
    act = rp.acts(readings, data, rule)
    said = ta.says(push, data, act)
    assert set(act) >= {lv.NOTHING, lv.PUSH, lv.WAIT, lv.PULL} | ({lv.FORWARD} if still else set())
    meta = {**META, **{k: getattr(args, k) for k in ("shrink", "zero_s", "min_counts", "noise_k")}}
    run = on.Run(push, Eyes(readings), rule, meta)
    for e in np.unique(data["episode"])[:6]:
        rows = np.flatnonzero(data["episode"] == e)
        mine = [pad[rows] for pad in pads]
        told = _drive(run, rows, mine, data["pos_mm"][rows] / 1e3, data["rot"][rows])
        assert [t["act"] for t in told] == act[rows].tolist()
        np.testing.assert_allclose([t["said"] for t in told], said[rows], atol=1e-6)
        assert [t["touch"] for t in told[14:]] == data["touch"][rows[14:]].tolist()
        assert [t["touch"] for t in told[:14]] == [None] * 14
        np.testing.assert_allclose([t["plan"] for t in told], data["plan"][rows], atol=1e-6)


def test_a_touch_is_the_one_training_counts():
    rng = np.random.default_rng(3)
    pads = [rng.normal(12.0, 3.0, (80, 72)) for _ in range(2)]
    pads[0][0] -= 2.0  # one odd frame at the start does not move the zero
    pads[0][30:50, 5:9] += 120.0
    pads[1][40:60, 7] += 150.0  # too little alone: 5 times the noise is more
    pads[0][10, 3], pads[1][45, 9] = np.nan, np.nan  # a reading that is none counts as 0
    settings = Namespace(zero_s=1.0, min_counts=100.0, noise_k=5.0)
    want = pen.touched(*pads, 15, settings)
    assert want[15:].any() and not want[15:].all()
    touch = on.Touch(15.0, vars(settings))
    for _ in range(2):  # the second time after a reset
        got = [touch.step(*rows) for rows in zip(*pads, strict=True)]
        assert got[:14] == [None] * 14 and got[14:] == want[14:].tolist()
        touch.reset()


def test_the_past_of_an_episodes_first_frames_is_its_first_frame():
    rng = np.random.default_rng(5)
    n = 6
    pos = PLACE + np.cumsum(rng.normal(0, 1e-3, (n, 3)), axis=0)
    rot = np.tile(TILT, (n, 1, 1))
    pads = [rng.uniform(-3.0, 30.0, (n, 72)) for _ in range(2)]
    for pad in pads:
        pad[0], pad[2, 4] = 0.0, np.nan  # the zero is the first frame's: 0
    logs = [np.log1p(np.clip(np.nan_to_num(pad), 0, None)) for pad in pads]
    nxt = np.minimum(np.arange(n) + 1, n - 1)
    want = tc.build_inputs(pos, rot, np.zeros(n, int), *logs, pos[nxt])
    want["motion"] = lv.reads(want["motion"], np.zeros(n, bool))
    push = Says(0.0, 0.0, 9.0)
    run = on.Run(push, Eyes([AT]), RULE, {**META, "zero_s": 0.0})
    for _ in range(2):  # a second episode knows nothing of the first
        push.read.clear()
        told = _drive(run, [0] * n, pads, pos, rot)
        assert [t["act"] for t in told] == [lv.NOTHING] + [lv.PUSH] * (n - 1)
        for key, rows in want.items():
            np.testing.assert_allclose(np.concatenate([x[key] for x in push.read]), rows[1:])


# ---- what it commands ----


def _stand(run, steps, touching, plan_mm, row=0, last=None):
    """The fingertips stand at PLACE: the leads commanded, mm, seen from them, and what it told."""
    target = PLACE + TILT @ np.array(plan_mm) / 1e3
    last, told = target if last is None else last, []
    skins = [np.full(72, 20.0 if touching else 1.0), np.ones(72)]
    for _ in range(steps):
        plan = np.tile(target, (len(tc.PLAN), 1))
        told.append(run.step(_picture(row), skins, PLACE, TILT, plan, last))
        last = told[-1]["command"]
    return np.array([1e3 * TILT.T @ (t["command"] - PLACE) for t in told]), told


def test_the_push_grows_over_the_fingertips_and_stands_beside_gr00ts_target():
    run = on.Run(Says(1.0, -2.0, 12.0), Eyes([WAY, AT, OUT]), RULE, META)
    leads, told = _stand(run, 15, False, (3.0, 0.0, -5.0))
    np.testing.assert_allclose(leads, np.tile([3.0, 0.0, -5.0], (15, 1)), atol=1e-9)
    assert {t["act"] for t in told} == {lv.NOTHING} and not any(t["said"].any() for t in told)
    leads, told = _stand(run, 20, True, (3.0, 0.0, -5.0), row=1, last=told[-1]["command"])
    assert {t["act"] for t in told} == {lv.PUSH}
    np.testing.assert_allclose(leads[:, :2], np.tile([4.0, -2.0], (20, 1)), atol=1e-9)
    np.testing.assert_allclose(leads[:, 2], np.minimum(-5.0 + 2.0 * np.arange(1, 21), 12.0))
    np.testing.assert_allclose([t["lead"] for t in told], leads, atol=1e-9)
    # the picture shows the handle out: sideways over GR00T's target, and never forward
    leads, told = _stand(run, 8, True, (3.0, 0.0, -5.0), row=2, last=told[-1]["command"])
    assert [t["act"] for t in told] == [lv.PUSH] * 4 + [lv.PULL] * 4
    assert [t["out"] for t in told] == [False] * 4 + [True] * 4
    np.testing.assert_allclose(leads[4:], np.tile([4.0, -2.0, -5.0], (4, 1)), atol=1e-9)


def test_before_the_skins_zero_is_known_nothing_is_added():
    run = on.Run(Says(0.0, 0.0, 12.0), Eyes([AT]), RULE, META)
    leads, told = _stand(run, 14, True, (0.0, 0.0, -5.0))
    assert {t["act"] for t in told} == {lv.NOTHING} and {t["touch"] for t in told} == {None}
    np.testing.assert_allclose(leads[:, 2], -5.0)


def test_a_new_episode_starts_with_the_handle_in_and_a_new_zero():
    run = on.Run(Says(0.0, 0.0, 12.0), Eyes([WAY, AT, OUT]), RULE, META)
    _stand(run, 15, False, (0.0, 0.0, -5.0))
    _, told = _stand(run, 8, True, (0.0, 0.0, -5.0), row=2)
    assert told[-1]["act"] == lv.PULL
    run.reset()
    _, told = _stand(run, 15, True, (0.0, 0.0, -5.0))  # what presses on them now is their zero
    assert not told[-1]["touch"] and not told[-1]["out"]
    _, told = _stand(run, 1, False, (0.0, 0.0, -5.0), row=1)
    assert (told[0]["act"], told[0]["touch"]) == (lv.NOTHING, False)


def test_a_push_that_reached_nothing_is_told():
    run = on.Run(Says(0.0, 0.0, 12.0), Eyes([WAY, AT]), RULE, META)
    _stand(run, 15, False, (0.0, 0.0, -5.0))
    leads, told = _stand(run, 32, True, (0.0, 0.0, -5.0), row=1)
    assert [t["rests"] for t in told] == [False] * 30 + [True] * 2
    np.testing.assert_allclose(leads[-3:, 2], [12.0, -5.0, -5.0], atol=1e-9)


@pytest.mark.parametrize(("plan_z", "held_z"), [(-30.0, -30.0), (12.0, 12.0), (35.0, 20.0)])
def test_gr00ts_own_target_is_held_to_the_cap(plan_z, held_z):
    run = on.Run(Says(0.0, 0.0, 12.0), Eyes([WAY]), RULE, META)
    target = PLACE + TILT @ np.array([4.0, -7.0, plan_z]) / 1e3
    got = 1e3 * TILT.T @ (run.alone(PLACE, TILT, target) - PLACE)
    np.testing.assert_allclose(got, [4.0, -7.0, held_z], atol=1e-9)


def test_another_camera_or_other_skins_are_refused():
    run = on.Run(Says(0.0, 0.0, 12.0), Eyes([WAY]), RULE, META)
    pads = [np.zeros(72), np.zeros(72)]
    run.check(_picture(0), pads)
    with pytest.raises(ValueError, match=r"800 x 1280.*4 x 6"):
        run.check(np.zeros((800, 1280, 3), np.uint8), pads)
    with pytest.raises(ValueError, match="70 taxels"):
        run.check(_picture(0), [np.zeros(72), np.zeros(70)])


# ---- on disk ----


def _saved(tmp_path, recordings):
    """(where it is, the two networks, the rule, pictures): a small add-on, learned and saved."""
    args, data, _, rule, _ = recordings
    truth = ta.true_acts(data)
    args = Namespace(**{**vars(args), "epochs": 2, "side_mm": 9.0})
    rule = ta.rule_of(data, args)
    pictures = np.random.default_rng(0).integers(0, 256, (30, 32, 32, 3), np.uint8)
    eyes = pic.StageReader(weights="none", epochs=1, batch=64, device="cpu")
    eyes.fit(pictures, np.arange(30) % 3, np.arange(30))
    push = ta.final(data, truth, rule, args, ta.rc.network(args))
    out = tmp_path / "addon"
    on.save(out, push, eyes, {**data, "picture": [64, 64]}, rule, args)
    return out, push, eyes, rule, pictures


def test_the_saved_addon_does_the_same(tmp_path, recordings):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    out, push, eyes, rule, pictures = _saved(tmp_path, recordings)
    _, data, pads, _, _ = recordings
    before = torch.get_num_threads()
    run = on.Run(*on.restore(out, device="cpu"))
    assert run.rule == rule and (rule.cap_mm, rule.side_mm, rule.fps) == (20.0, 9.0, 15.0)
    assert (run.meta["shrink"], run.meta["picture"]) == (2, [64, 64])
    np.testing.assert_allclose(run.eyes.predict(pictures), eyes.predict(pictures), atol=1e-5)
    truth = ta.true_acts(data)
    want = ta.says(push, data, truth)
    np.testing.assert_allclose(ta.says(run.push, data, truth), want, atol=1e-4)
    # and it runs: a whole step, both networks asked
    run.check(np.zeros((64, 64, 3), np.uint8), [pads[0][0], pads[1][0]])
    # on as many CPU threads as it may take; not told, torch keeps its own
    assert torch.get_num_threads() == before
    try:
        on.restore(out, device="cpu", threads=before + 1)
        assert torch.get_num_threads() == before + 1
    finally:
        torch.set_num_threads(before)


def test_an_addon_from_before_this_loader_is_refused(tmp_path, recordings):
    pytest.importorskip("torchvision")
    out = _saved(tmp_path, recordings)[0]
    settings = json.loads((out / "corrector.json").read_text())
    for gone in ("picture", "rule"):  # sheet 37's knew no picture size, sheet 36's no rule
        del settings[gone]
        (out / "corrector.json").write_text(json.dumps(settings))
        with pytest.raises(ValueError, match="sheet 38"):
            on.restore(out, device="cpu")
    with pytest.raises(ValueError, match="no add-on"):
        on.restore(tmp_path / "elsewhere", device="cpu")
