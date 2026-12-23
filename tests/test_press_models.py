"""crisp_gym/util/press_models.py: small press / no-press models on the two skins.

Checked on frames drawn here on the 6 x 12 grid: a press lights the front two
rows, a touch without a press lights two back rows with the same counts, and
each frame's pads read up to 3 times higher or lower. Pinned: the inputs
(log1p of the counts, negatives as 0, left then right, one frame or many);
the sum alone cannot tell press from touch here, while the logistic, dense
and grid models can on frames they never saw, also with presses 5 % of the
frames (both classes weigh alike); the training gain scales each pad of a
frame by one factor; the dense and grid networks' gradients match finite
differences; the grid's filters see the 3 x 3 neighbours on the 6 x 12 grid
and never wrap round a row's end; a saved model loads and answers the same.
numpy only.
"""

import json

import numpy as np
import pytest

from crisp_gym.util import press_models as pm


def _frames(n, press_share=0.3, seed=0):
    """Both pads per frame and its kind: a press (0) lights rows 0-1, a touch (1) rows 3-4
    with the same counts, nothing (2) only one taxel's 38 counts."""
    rng = np.random.default_rng(seed)
    rest = (1.0 - press_share) / 2
    kind = rng.choice(3, size=n, p=[press_share, rest, rest])  # 0 press, 1 touch, 2 nothing
    pads = np.zeros((2, n, 6, 12))
    for i, k in enumerate(kind):
        if k == 2:
            continue
        row, col = (0 if k == 0 else 3), rng.integers(1, 8)
        for side in range(2):
            gain = 10 ** rng.uniform(-0.5, 0.5)  # each pad reads higher or lower
            pads[side, i, row : row + 2, col : col + 4] = rng.uniform(200, 2000, (2, 4)) * gain
    pads[0, :, 4, 2] += 38.0  # a taxel that reads a little all the time
    left, right = pads.reshape(2, n, 72)
    return left, right, kind


def _balanced(p, y):
    called = p > 0.5
    return 0.5 * (called[y].mean() + (~called[~y]).mean())


def test_the_inputs_are_log_counts_left_then_right():
    left, right = np.zeros(72), np.zeros(72)
    left[3], right[0], right[1] = np.e - 1, -40.0, 1.0
    x = pm.features(left, right)  # one frame, as the robot reads it
    assert x.shape == (1, 144)
    assert x[0, 3] == pytest.approx(1.0) and x[0, 72] == 0.0  # negatives read as 0
    assert x[0, 73] == pytest.approx(np.log(2.0))
    assert pm.features(np.zeros((5, 72)), np.zeros((5, 72))).shape == (5, 144)


@pytest.mark.parametrize("name", pm.MODELS)
def test_where_the_pads_press_tells_a_press_from_a_touch_on_new_frames(name):
    left, right, kind = _frames(2400)
    model = pm.make(name, epochs=12, seed=0).fit(pm.features(left, right), kind == 0)
    left, right, kind = _frames(1000, seed=1)
    p = model.prob(pm.features(left, right))
    touch_alarms = (p[kind == 1] > 0.5).mean()
    if name == "sum":  # the same counts in front and behind: a touch reads as a press
        assert touch_alarms > 0.5 and _balanced(p, kind == 0) < 0.8
    else:
        assert touch_alarms < 0.05 and _balanced(p, kind == 0) > 0.95


@pytest.mark.parametrize("name", ["logistic", "dense", "grid"])
def test_presses_that_are_5_percent_of_the_frames_are_still_found(name):
    left, right, kind = _frames(4000, press_share=0.05)
    model = pm.make(name, epochs=12, seed=0).fit(pm.features(left, right), kind == 0)
    left, right, kind = _frames(2000, press_share=0.05, seed=1)
    called = model.prob(pm.features(left, right)) > 0.5
    assert called[kind == 0].mean() > 0.9 and (~called[kind != 0]).mean() > 0.9


def test_both_classes_weigh_alike():
    w = pm.class_weights(np.array([True, False, False, False]))
    assert w.tolist() == pytest.approx([2.0, 2 / 3, 2 / 3, 2 / 3])  # mean 1, half each


def test_the_training_gain_scales_each_pad_of_a_frame_by_one_factor():
    left, right, _ = _frames(200)
    x = pm.features(left, right)
    xa = pm.augment(x, np.random.default_rng(0))
    before, after = np.expm1(x).reshape(200, 2, 72), np.expm1(xa).reshape(200, 2, 72)
    assert np.array_equal(before == 0, after == 0)  # nothing lights up or goes dark
    lit, seen = before > 0, (before > 0).any(axis=2)
    ratio = np.divide(after, before, out=np.ones_like(before), where=lit)
    gain = ratio.max(axis=2, initial=0.0, where=lit)
    assert np.allclose(ratio, np.where(lit, gain[:, :, None], 1.0))  # one factor per pad
    assert (gain[seen] >= 1 / pm.GAIN - 1e-9).all() and (gain[seen] <= pm.GAIN + 1e-9).all()
    assert gain[seen].std() > 0.3
    both = seen.all(axis=1)  # the two pads of a frame get their own factors
    assert (np.abs(np.log(gain[both, 0] / gain[both, 1])) > 0.01).mean() > 0.9


@pytest.mark.parametrize("name", ["dense", "grid"])
def test_the_networks_gradients_match_finite_differences(name):
    rng = np.random.default_rng(3)
    model = pm.make(name, seed=0)
    x = np.log1p(rng.uniform(0, 300, (6, 144)) * (rng.uniform(size=(6, 144)) < 0.3))
    y, w = rng.uniform(size=6) < 0.5, rng.uniform(0.5, 2.0, 6)
    # every weight off zero: with zero biases an all-zero patch sits on the ReLU's kink
    model.params = {k: rng.normal(0, 0.5, v.shape) for k, v in model.init_params(144, rng).items()}
    grads = model.grads(x, y, w)
    for key, value in model.params.items():
        for idx in list(np.ndindex(value.shape))[:: max(1, value.size // 12)]:
            keep = value[idx]
            value[idx] = keep + 1e-6
            up = model.loss(x, y, w)
            value[idx] = keep - 1e-6
            down = model.loss(x, y, w)
            value[idx] = keep
            assert grads[key][idx] == pytest.approx((up - down) / 2e-6, rel=1e-4, abs=1e-8)


def test_the_grid_filters_see_the_3_by_3_neighbours_and_never_wrap_a_row():
    model = pm.make("grid")
    seen = {}
    for taxel in (13, 0, 11, 12):  # row 1 column 1; the corners of row 0; row 1's start
        x = np.zeros((1, 144))
        x[0, taxel] = 1.0  # left pad
        patches = model.patches(x)  # (frames, pads, outputs, 9)
        seen[taxel] = sorted(np.flatnonzero(patches[0, 0].sum(axis=1)).tolist())
        assert patches[0, 1].sum() == 0  # the right pad sees nothing of it
    assert seen[13] == [0, 1, 2, 12, 13, 14, 24, 25, 26]
    assert seen[0] == [0, 1, 12, 13]
    assert seen[11] == [10, 11, 22, 23]  # not taxel 12, the next row's start
    assert seen[12] == [0, 1, 12, 13, 24, 25]  # not taxel 11, the row above's end


@pytest.mark.parametrize("name", pm.MODELS)
def test_a_saved_model_loads_and_answers_the_same(name, tmp_path):
    left, right, kind = _frames(600)
    x, y = pm.features(left, right), kind == 0
    model = pm.make(name, epochs=2, seed=0).fit(x, y)
    path = tmp_path / "press_encoder.json"
    pm.save(model, path, extra={"scores": {"balanced": 0.9}})
    saved = json.loads(path.read_text())
    assert saved["model"] == name and saved["layout"] == [6, 12]
    assert saved["weights_count"] == pm.weights_count(model) and saved["scores"]["balanced"] == 0.9
    again = pm.load(path)
    assert np.allclose(again.prob(x), model.prob(x))
    assert pm.weights_count(pm.make("logistic").fit(x, y)) == 145
    assert pm.weights_count(pm.make("dense").fit(x, y)) == 144 * 16 + 16 + 16 + 1
    assert pm.weights_count(pm.make("grid", epochs=1).fit(x, y)) == 9 * 8 + 8 + 2 * 3 * 6 * 8 + 1
