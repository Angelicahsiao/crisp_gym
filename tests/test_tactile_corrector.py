"""crisp_gym/scripts/tactile_corrector.py: a tactile model that adds the push to a UMI-style policy.

The corrector runs beside a policy trained on measured poses and predicts the
force its command should add. Checked here: its inputs at a frame never read
a later frame, except the policy's plan (in training the dataset's label);
the target is the next frame's command over the label; the run-time history
gives the same inputs as the training builder, frame by frame; a saved
corrector loads back the same; and, on simulated demonstrations (MuJoCo), it
predicts the push better than holding the push already there. Optionally it
also reads the button position the policy reads (this frame's only), and is
fitted on copies whose plan and button are shifted in height together, with
the target lowered by the push the shifted plan already makes; fitted so, it
takes that push off. A ceiling holds its push to a size. The model needs torch
and those tests are skipped without it.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import command_correction as cc  # noqa: E402
import tactile_corrector as tc  # noqa: E402

# the simulated TCP's orientation: x and y swapped, z down
TCP_ROT = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
TAXELS = 72


def _episodes(lengths=(9, 7), seed=0):
    """Random frames of a few episodes: positions, skins, labels, commands."""
    rng = np.random.default_rng(seed)
    n = sum(lengths)
    episode = np.concatenate([np.full(k, i) for i, k in enumerate(lengths)])
    return {
        "pos": rng.normal(size=(n, 3)),
        "rot": np.broadcast_to(TCP_ROT, (n, 3, 3)).copy(),
        "episode": episode,
        "left": rng.uniform(size=(n, TAXELS)),
        "right": rng.uniform(size=(n, TAXELS)),
        "label": rng.normal(size=(n, 3)),
        "command": rng.normal(size=(n, 3)),
    }


def _inputs(f):
    return tc.build_inputs(f["pos"], f["rot"], f["episode"], f["left"], f["right"], f["label"])


def test_the_inputs_at_a_frame_read_no_later_frame_but_the_plan():
    f = _episodes()
    before = _inputs(f)
    t = 3  # inside the first episode, which runs to frame 8
    later = dict(f)
    for key in ("pos", "left", "right"):
        later[key] = f[key].copy()
        later[key][t + 1 :] += 5.0
    after = _inputs(later)
    for key in before:
        np.testing.assert_array_equal(after[key][: t + 1], before[key][: t + 1])
    # the plan reaches len(PLAN) labels ahead, and no further
    far = dict(f, label=f["label"].copy())
    far["label"][t + len(tc.PLAN) :] += 5.0
    np.testing.assert_array_equal(_inputs(far)["motion"][t], before["motion"][t])
    near = dict(f, label=f["label"].copy())
    near["label"][t + max(tc.PLAN)] += 5.0
    assert not np.array_equal(_inputs(near)["motion"][t], before["motion"][t])


def test_the_inputs_stay_inside_each_episode_and_are_in_the_tcp_frame():
    f = _episodes()
    inputs = _inputs(f)
    first = 9  # the first frame of the second episode
    past = len(tc.PAST)
    # at an episode's first frame the past is that frame itself: no motion
    np.testing.assert_allclose(inputs["motion"][first, : 3 * past], 0.0)
    skins = inputs["tactile_left"][first].reshape(tc.SKIN_FRAMES, TAXELS)
    np.testing.assert_array_equal(skins, np.broadcast_to(f["left"][first], skins.shape))
    # at an episode's last frame the plan repeats its last label
    last = 8
    plan = inputs["motion"][last, 3 * past :].reshape(len(tc.PLAN), 3)
    expected = TCP_ROT.T @ (f["label"][last] - f["pos"][last])
    np.testing.assert_allclose(plan, np.broadcast_to(expected, plan.shape))
    # skins oldest first: the newest block is this frame's
    t = 5
    skins = inputs["tactile_right"][t].reshape(tc.SKIN_FRAMES, TAXELS)
    np.testing.assert_array_equal(skins[-1], f["right"][t])
    np.testing.assert_array_equal(skins[0], f["right"][t - tc.SKIN_FRAMES + 1])


def test_the_target_is_the_next_frames_command_over_the_label():
    f = _episodes()
    k = 400.0
    target = tc.target_force(f["rot"], f["episode"], f["command"], f["label"], k)
    t = 2
    np.testing.assert_allclose(target[t], k * TCP_ROT.T @ (f["command"][t + 1] - f["label"][t]))
    last = 8  # no next frame in the episode: its own command
    np.testing.assert_allclose(
        target[last], k * TCP_ROT.T @ (f["command"][last] - f["label"][last])
    )


class _Echo:
    """A stand-in model that remembers the inputs it was given."""

    def __init__(self):
        self.seen = []

    def predict(self, inputs):
        self.seen.append(inputs)
        return np.zeros((1, 3))


def test_at_run_time_the_corrector_sees_what_the_training_builder_gives():
    f = _episodes(lengths=(9,))
    batch = _inputs(f)
    model = _Echo()
    corrector = tc.Corrector(model, {"stiffness": 400.0})
    corrector.reset()
    n = len(f["pos"])
    for t in range(n):
        plan = np.stack([f["label"][min(t + h, n - 1)] for h in tc.PLAN])
        corrector.force(f["pos"][t], TCP_ROT, f["left"][t], f["right"][t], plan)
    for t, seen in enumerate(model.seen):
        for key in batch:
            np.testing.assert_allclose(seen[key][0], batch[key][t], err_msg=f"{key} at {t}")
    # a reset starts a new episode: no past from the last one
    corrector.reset()
    plan = np.stack([f["label"][min(h, n - 1)] for h in tc.PLAN])
    corrector.force(f["pos"][0], TCP_ROT, f["left"][0], f["right"][0], plan)
    for key in batch:
        np.testing.assert_allclose(model.seen[-1][key][0], batch[key][0])


class _Constant:
    def __init__(self, force):
        self.force = np.asarray(force, dtype=np.float64)

    def predict(self, inputs):
        return np.tile(self.force, (len(inputs["motion"]), 1))


def test_the_offset_is_the_force_over_the_stiffness_in_the_base_frame():
    corrector = tc.Corrector(_Constant([0.0, 0.0, 8.0]), {"stiffness": 400.0})
    corrector.reset()
    skins = np.zeros(TAXELS)
    plan = np.zeros((len(tc.PLAN), 3))
    offset = corrector.offset(np.zeros(3), TCP_ROT, skins, skins, plan, stiffness=400.0)
    # 8 N along the TCP's z, which points down: 20 mm below
    np.testing.assert_allclose(offset, [0.0, 0.0, -0.02])
    # the same force asks a stiffer controller for less
    offset = corrector.offset(np.zeros(3), TCP_ROT, skins, skins, plan, stiffness=800.0)
    np.testing.assert_allclose(offset, [0.0, 0.0, -0.01])


def test_a_saved_corrector_loads_back_the_same(tmp_path):
    pytest.importorskip("torch")
    f = _episodes(lengths=(40, 30))
    inputs = _inputs(f)
    target = tc.target_force(f["rot"], f["episode"], f["command"], f["label"], 400.0)
    model = tc.make_model(epochs=2, seed=0).fit(inputs, target)
    out = tmp_path / "corrector"
    tc.save(model, out, {"stiffness": 400.0, "dataset": "x"})
    meta = json.loads((out / "corrector.json").read_text())
    assert meta["stiffness"] == 400.0 and meta["plan"] == list(tc.PLAN)
    loaded = tc.Corrector.load(out)
    np.testing.assert_allclose(loaded.model.predict(inputs), model.predict(inputs), atol=1e-6)
    with pytest.raises(FileExistsError):
        tc.save(model, out, {"stiffness": 400.0})


_SIMULATED: dict = {}


def _simulated(n_episodes, seed, stiffness=400.0):
    pytest.importorskip("mujoco")
    key = (n_episodes, seed, stiffness)
    if key not in _SIMULATED:
        _SIMULATED[key] = _run_simulated(n_episodes, seed, stiffness)
    return _SIMULATED[key]


def _run_simulated(n_episodes, seed, stiffness):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from crisp_gym.sim import button_task as bt
    from crisp_gym.util.rot6d import rot6d_to_mat

    cfg = bt.ButtonTaskConfig(stiffness=stiffness)
    keys = ("pos", "rot", "command", "label", "left", "right", "button", "episode")
    parts = {k: [] for k in keys}
    for i in range(n_episodes):
        c = bt.run_episode(cfg, bt.sample_params(np.random.default_rng([seed, i]))).columns
        cart = c["observation.state.cartesian"].astype(np.float64)
        parts["pos"].append(cart[:, :3])
        parts["rot"].append(rot6d_to_mat(cart[:, 3:9]))
        parts["command"].append(c["extra.target_cartesian"][:, :3].astype(np.float64))
        parts["label"].append(c["action"][:, :3].astype(np.float64))
        parts["left"].append(c["extra.tactile.left"].astype(np.float64))
        parts["right"].append(c["extra.tactile.right"].astype(np.float64))
        parts["button"].append(c[tc.BUTTON_KEY].astype(np.float64))
        parts["episode"].append(np.full(len(cart), i))
    return {k: np.concatenate(v) for k, v in parts.items()}


def test_on_simulated_demonstrations_it_asks_for_more_than_the_push_already_there():
    # ROADMAP F8's trap: holding the push already there never raises it. The
    # corrector's target is the NEXT frame's push: while pressing it leads the
    # push of this frame (0.56 N on these held-out presses), while releasing it
    # falls below it. Measured on 16 + 6 episodes, seeds 0-2 of the model: it
    # leads by 0.25-0.46 N on presses and falls by 1.4-1.8 N (true 1.9) on
    # releases; in RMSE it ties holding the push read without error (0.95-1.31
    # N against 0.99 N), which this test does not ask it to beat.
    pytest.importorskip("torch")
    train, held = _simulated(16, seed=0), _simulated(6, seed=1)
    k = 400.0
    model = tc.make_model(seed=0).fit(
        _inputs(train),
        tc.target_force(train["rot"], train["episode"], train["command"], train["label"], k),
    )
    target = tc.target_force(held["rot"], held["episode"], held["command"], held["label"], k)
    hold = tc.hold_force(held["pos"], held["rot"], held["command"], k)
    pred = model.predict(_inputs(held))
    contact = cc.contact_frames(held["left"], held["right"])
    s = cc.score(pred, target, contact, k)["contact"]
    none = cc.score(np.zeros_like(target), target, contact, k)["contact"]
    assert s["rmse_n"] < 0.3 * none["rmse_n"], (s, none)
    # along the TCP's z, the push: how far each asks beyond the push already there
    lead, asked = target[:, 2] - hold[:, 2], pred[:, 2] - hold[:, 2]
    pressing, releasing = contact & (lead > 0.1), contact & (lead < -0.1)
    assert pressing.sum() > 50 and releasing.sum() > 20
    assert asked[pressing].mean() > 0.3 * lead[pressing].mean(), asked[pressing].mean()
    assert asked[releasing].mean() < 0.5 * lead[releasing].mean(), asked[releasing].mean()


# ---- the button position, plans shifted in height, a ceiling ----


def _with_button(f, seed=1):
    return dict(f, button=np.random.default_rng(seed).normal(size=(len(f["pos"]), 3)))


def _button_inputs(f, label=None, button=None):
    return tc.build_inputs(
        f["pos"], f["rot"], f["episode"], f["left"], f["right"],
        f["label"] if label is None else label, f["button"] if button is None else button,
    )  # fmt: skip


def test_the_button_enters_as_this_frames_reading_and_no_other():
    f = _with_button(_episodes())
    plain, inputs = _inputs(f), _button_inputs(f)
    # the motion of before, then the button as the policy reads it at t (TCP frame)
    np.testing.assert_array_equal(inputs["motion"][:, :-3], plain["motion"])
    np.testing.assert_array_equal(inputs["motion"][:, -3:], f["button"])
    for key in ("tactile_left", "tactile_right"):
        np.testing.assert_array_equal(inputs[key], plain[key])


def test_a_height_shift_moves_the_plan_and_the_button_together_and_lowers_the_target():
    f = _with_button(_episodes())
    k = 400.0
    rng = np.random.default_rng(0)
    label, button = tc.shift_height(f["rot"], f["episode"], f["label"], f["button"], (-10, 5), rng)
    d = label - f["label"]
    # one shift per episode, along the world's z only, inside the range (mm)
    assert np.all(d[:, :2] == 0.0)
    for e in np.unique(f["episode"]):
        dz = d[f["episode"] == e, 2]
        assert np.ptp(dz) < 1e-12 and -0.010 <= dz[0] <= 0.005
    assert len(np.unique(np.round(d[:, 2], 9))) == 2  # two episodes, two draws
    in_tcp = d @ TCP_ROT  # R^T d, row by row
    np.testing.assert_allclose(button - f["button"], in_tcp)
    # the target drops by the push the shifted plan already makes
    before = tc.target_force(f["rot"], f["episode"], f["command"], f["label"], k)
    after = tc.target_force(f["rot"], f["episode"], f["command"], label, k)
    np.testing.assert_allclose(after - before, -k * in_tcp, atol=1e-9)
    # without a button only the plan moves
    label2, none = tc.shift_height(f["rot"], f["episode"], f["label"], None, (-10, 5), rng)
    assert none is None and not np.array_equal(label2, f["label"])


def test_the_training_set_holds_the_data_and_its_shifted_copies():
    f = _with_button(_episodes())
    k = 400.0
    n, motion = len(f["pos"]), 3 * (len(tc.PAST) + len(tc.PLAN))
    inputs, target = tc.training_set(f, k, button=True, shift_mm=(-10, 5), copies=3, seed=0)
    assert len(target) == 4 * n and inputs["motion"].shape == (4 * n, motion + 3)
    # the first copy is the data as recorded
    np.testing.assert_array_equal(inputs["motion"][:n], _button_inputs(f)["motion"])
    np.testing.assert_array_equal(
        target[:n], tc.target_force(f["rot"], f["episode"], f["command"], f["label"], k)
    )
    # every copy keeps the skins and the past; the plan, the button and the target move
    past = 3 * len(tc.PAST)
    for c in range(1, 4):
        rows = slice(c * n, (c + 1) * n)
        np.testing.assert_array_equal(inputs["tactile_left"][rows], inputs["tactile_left"][:n])
        np.testing.assert_array_equal(inputs["motion"][rows, :past], inputs["motion"][:n, :past])
        assert not np.allclose(target[rows], target[:n])
    # the same seed draws the same copies
    again, _ = tc.training_set(f, k, button=True, shift_mm=(-10, 5), copies=3, seed=0)
    np.testing.assert_array_equal(again["motion"], inputs["motion"])
    plain_inputs, plain_target = tc.training_set(f, k, button=False)
    assert plain_inputs["motion"].shape == (n, motion) and len(plain_target) == n
    with pytest.raises(ValueError, match="shift"):
        tc.training_set(f, k, button=False, shift_mm=(5, -10), copies=1)
    with pytest.raises(ValueError, match="button"):
        tc.training_set({key: v for key, v in f.items() if key != "button"}, k, button=True)


def test_at_run_time_a_corrector_that_reads_the_button_gets_this_frames_reading():
    f = _with_button(_episodes(lengths=(9,)))
    batch = _button_inputs(f)
    model = _Echo()
    corrector = tc.Corrector(model, {"stiffness": 400.0, "button": True})
    n = len(f["pos"])
    for t in range(n):
        plan = np.stack([f["label"][min(t + h, n - 1)] for h in tc.PLAN])
        corrector.force(f["pos"][t], TCP_ROT, f["left"][t], f["right"][t], plan, f["button"][t])
    for t, seen in enumerate(model.seen):
        for key in batch:
            np.testing.assert_allclose(seen[key][0], batch[key][t], err_msg=f"{key} at {t}")
    with pytest.raises(ValueError, match="button"):
        corrector.force(f["pos"][0], TCP_ROT, f["left"][0], f["right"][0], plan)
    # a corrector fitted without it ignores it
    plain = tc.Corrector(_Echo(), {"stiffness": 400.0})
    plain.force(f["pos"][0], TCP_ROT, f["left"][0], f["right"][0], plan, f["button"][0])
    assert plain.model.seen[0]["motion"].shape[1] == batch["motion"].shape[1] - 3


def test_a_ceiling_holds_the_push_to_its_size_and_keeps_its_direction():
    skins, plan, pos = np.zeros(TAXELS), np.zeros((len(tc.PLAN), 3)), np.zeros(3)
    capped = tc.Corrector(_Constant([0.0, 30.0, 40.0]), {"stiffness": 400.0}, max_push_n=10.0)
    np.testing.assert_allclose(capped.force(pos, TCP_ROT, skins, skins, plan), [0.0, 6.0, 8.0])
    np.testing.assert_allclose(
        capped.offset(pos, TCP_ROT, skins, skins, plan, 400.0), TCP_ROT @ [0.0, 6.0, 8.0] / 400.0
    )
    under = tc.Corrector(_Constant([0.0, 3.0, 4.0]), {"stiffness": 400.0}, max_push_n=10.0)
    np.testing.assert_allclose(under.force(pos, TCP_ROT, skins, skins, plan), [0.0, 3.0, 4.0])
    assert tc.Corrector(_Constant([0.0, 0.0, 1.0]), {"stiffness": 400.0}).max_push_n is None
    with pytest.raises(ValueError, match="ceiling"):
        tc.Corrector(_Constant([0.0, 0.0, 1.0]), {"stiffness": 400.0}, max_push_n=0.0)


def test_a_saved_corrector_with_the_button_and_shifts_loads_back_the_same(tmp_path):
    pytest.importorskip("torch")
    f = _with_button(_episodes(lengths=(40, 30)))
    inputs, target = tc.training_set(f, 400.0, button=True, shift_mm=(-10, 5), copies=1, seed=0)
    model = tc.make_model(epochs=2, seed=0).fit(inputs, target)
    out = tmp_path / "corrector"
    tc.save(model, out, {"stiffness": 400.0, "button": True, "largest_push_n": 12.5})
    meta = json.loads((out / "corrector.json").read_text())
    assert meta["button"] is True and meta["largest_push_n"] == 12.5
    loaded = tc.Corrector.load(out, max_push_n=7.0)
    assert loaded.reads_button and loaded.max_push_n == 7.0
    np.testing.assert_allclose(loaded.model.predict(inputs), model.predict(inputs), atol=1e-6)
    assert tc.Corrector.load(out).max_push_n is None  # no ceiling unless asked


def test_fitted_on_shifted_plans_it_takes_off_the_push_the_plan_already_makes():
    # RUN_SHEETS sheet 20: under a plan already inside the surface, the corrector
    # fitted on recorded plans only added its push on top. On held-out contact
    # frames whose plan (and button) sits 5 mm deeper, the right answer is to ask
    # K x 5 mm = 2 N less. Measured on 16 + 6 episodes, seeds 0-2 of the model:
    # fitted with height shifts it asks 2.01-2.06 N less; fitted on the recorded
    # plans only it asks 3.1-3.5 N MORE.
    pytest.importorskip("torch")
    train, held = _simulated(16, seed=0), _simulated(6, seed=1)
    k = 400.0
    contact = cc.contact_frames(held["left"], held["right"])
    d = np.array([0.0, 0.0, -0.005])  # the plan and the button 5 mm lower, world frame
    deeper = _button_inputs(held, label=held["label"] + d, button=held["button"] + d @ TCP_ROT)
    drops = {}
    for name, shift in (("shifted", (-10, 5)), ("recorded only", None)):
        model = tc.make_model(seed=0).fit(
            *tc.training_set(train, k, button=True, shift_mm=shift, copies=4, seed=0)
        )
        pushes = model.predict(_button_inputs(held)) - model.predict(deeper)
        drops[name] = pushes[contact, 2].mean()
    assert abs(drops["shifted"] - k * 0.005) < 0.5, drops
    assert drops["recorded only"] < 0.0, drops


# ---- force-excess copies: felt forces past the training range, the push kept ----


def test_force_excess_copies_put_the_skins_past_the_training_range_and_keep_the_target():
    f = _with_button(_episodes())
    k = 400.0
    n = len(f["pos"])
    total = tc.skin_total(f["left"], f["right"])
    np.testing.assert_allclose(total, f["left"].sum(axis=1) + f["right"].sum(axis=1))
    largest = total.max()
    rows = np.flatnonzero(total >= tc.EXCESS_MIN_SHARE * largest)
    assert len(rows) > 0
    inputs, target = tc.training_set(f, k, button=True, excess=(1.5, 3.0), excess_copies=2, seed=0)
    recorded = _button_inputs(f)
    assert len(target) == n + 2 * len(rows)
    # the data as recorded comes first, unchanged
    for key in recorded:
        np.testing.assert_array_equal(inputs[key][:n], recorded[key])
    np.testing.assert_array_equal(
        target[:n], tc.target_force(f["rot"], f["episode"], f["command"], f["label"], k)
    )
    for c in range(2):
        copy = slice(n + c * len(rows), n + (c + 1) * len(rows))
        # the motion, the plan, the button and the target stay those of the frame
        np.testing.assert_array_equal(inputs["motion"][copy], recorded["motion"][rows])
        np.testing.assert_array_equal(target[copy], target[:n][rows])
        # the skins at t now total 1.5-3 times the largest total of the data
        now = sum(
            inputs[key][copy].reshape(len(rows), tc.SKIN_FRAMES, -1)[:, -1].sum(axis=1)
            for key in ("tactile_left", "tactile_right")
        )
        assert np.all(now >= 1.5 * largest - 1e-9) and np.all(now <= 3.0 * largest + 1e-9)
        # one gain per row: both skins, all three frames
        gain = inputs["tactile_left"][copy] / recorded["tactile_left"][rows]
        np.testing.assert_allclose(gain, np.broadcast_to(gain[:, :1], gain.shape))
        np.testing.assert_allclose(
            inputs["tactile_right"][copy] / recorded["tactile_right"][rows], gain
        )
    # the same seed draws the same copies
    again, _ = tc.training_set(f, k, button=True, excess=(1.5, 3.0), excess_copies=2, seed=0)
    np.testing.assert_array_equal(again["tactile_left"], inputs["tactile_left"])
    # with height shifts, every version (recorded and shifted) gets its copies
    _, both = tc.training_set(
        f, k, button=True, shift_mm=(-10, 5), copies=1, excess=(1.5, 3.0), excess_copies=1, seed=0
    )
    assert len(both) == 2 * n + 2 * len(rows)
    # the copies must start past the training range, low end first
    with pytest.raises(ValueError, match="excess"):
        tc.training_set(f, k, excess=(0.8, 2.0))
    with pytest.raises(ValueError, match="excess"):
        tc.training_set(f, k, excess=(3.0, 2.0))


def test_fitted_on_force_excess_copies_it_backs_off_past_the_training_range():
    # The stress tests (2026-12-15): fitted on the recorded data only, the
    # corrector pushes what its skins feel, past the training range too, and with
    # an outside push it ran away (up to 900 N). On held-out presses felt at twice
    # the training's largest total (29.7 N; the demonstrations pushed 7.9 N there),
    # measured over seeds 0-2 of the model: fitted with force-excess copies it asks
    # 7.6-7.9 N (at eight times, 5.5-6.9 N); fitted without, 24.7-26.2 N (at eight
    # times, 93-99 N). The copies cost some accuracy on the presses as recorded:
    # contact RMSE 1.29-1.58 N against 1.05-1.19 N (1.39 times on seed 0).
    pytest.importorskip("torch")
    train, held = _simulated(16, seed=0), _simulated(6, seed=1)
    k = 400.0
    largest = tc.skin_total(train["left"], train["right"]).max()
    total = tc.skin_total(held["left"], held["right"])
    contact = cc.contact_frames(held["left"], held["right"])
    rows = contact & (total >= tc.EXCESS_MIN_SHARE * largest)
    recorded = _button_inputs(held)
    gain = 2.0 * largest / total[rows]
    over = {key: value[rows] for key, value in recorded.items()}
    for key in ("tactile_left", "tactile_right"):
        over[key] = over[key] * gain[:, None]
    target = tc.target_force(held["rot"], held["episode"], held["command"], held["label"], k)
    asked, rmse = {}, {}
    for name, excess in (("excess", (1.1, 4.0)), ("recorded only", None)):
        model = tc.make_model(seed=0).fit(
            *tc.training_set(train, k, button=True, excess=excess, seed=0)
        )
        asked[name] = model.predict(over)[:, 2].mean()
        rmse[name] = cc.score(model.predict(recorded), target, contact, k)["contact"]["rmse_n"]
    felt = 2.0 * largest
    assert asked["excess"] < 0.35 * felt, (asked, felt)
    assert asked["recorded only"] > 0.75 * felt, (asked, felt)
    assert rmse["excess"] < 1.6 * rmse["recorded only"], rmse


def test_the_command_line_takes_the_force_excess_range_and_its_copies():
    base = ["--dataset", "d", "--stiffness", "400", "--output", "o"]
    args = tc.build_parser().parse_args(
        [*base, "--force-excess", "1.1", "4", "--excess-copies", "2"]
    )
    assert args.force_excess == [1.1, 4.0] and args.excess_copies == 2
    plain = tc.build_parser().parse_args(base)
    assert plain.force_excess is None and plain.excess_copies == tc.EXCESS_COPIES


# ---- felt totals: a corrector that reads how hard both skins press ----


def test_the_felt_totals_end_the_motion_block_one_per_skin_frame_over_the_largest():
    f = _episodes(lengths=(9,))
    inputs = _inputs(f)
    width = inputs["motion"].shape[1]
    out = tc.with_felt_totals(inputs, 4.0)
    assert out["motion"].shape == (len(f["pos"]), width + tc.SKIN_FRAMES)
    np.testing.assert_array_equal(out["motion"][:, :width], inputs["motion"])
    for key in ("tactile_left", "tactile_right"):
        np.testing.assert_array_equal(out[key], inputs[key])
    # both skins summed, frame by frame, oldest first: t-2, t-1, t
    n = len(f["pos"])
    frames = (
        inputs["tactile_left"].reshape(n, tc.SKIN_FRAMES, -1)
        + inputs["tactile_right"].reshape(n, tc.SKIN_FRAMES, -1)
    ).sum(axis=2)
    np.testing.assert_allclose(out["motion"][:, width:], frames / 4.0)
    t = 5  # the last of the three is this frame's own total
    np.testing.assert_allclose(
        out["motion"][t, -1], (f["left"][t].sum() + f["right"][t].sum()) / 4.0
    )
    assert inputs["motion"].shape[1] == width  # the inputs given are left as they were
    with pytest.raises(ValueError, match="largest"):
        tc.with_felt_totals(inputs, 0.0)


def test_at_run_time_a_corrector_fitted_with_felt_totals_gets_them():
    f = _with_button(_episodes(lengths=(9,)))
    batch = tc.with_felt_totals(_button_inputs(f), 6.5)
    model = _Echo()
    meta = {"stiffness": 400.0, "button": True, "felt_totals": {"largest_skin_total": 6.5}}
    corrector = tc.Corrector(model, meta)
    n = len(f["pos"])
    for t in range(n):
        plan = np.stack([f["label"][min(t + h, n - 1)] for h in tc.PLAN])
        corrector.force(f["pos"][t], TCP_ROT, f["left"][t], f["right"][t], plan, f["button"][t])
    for t, seen in enumerate(model.seen):
        for key in batch:
            np.testing.assert_allclose(seen[key][0], batch[key][t], err_msg=f"{key} at {t}")
    # one fitted without them reads none
    plain = tc.Corrector(_Echo(), {"stiffness": 400.0, "button": True})
    plain.force(f["pos"][0], TCP_ROT, f["left"][0], f["right"][0], plan, f["button"][0])
    assert plain.model.seen[0]["motion"].shape[1] == batch["motion"].shape[1] - tc.SKIN_FRAMES
    with pytest.raises(ValueError, match="largest"):
        tc.Corrector(_Echo(), {"stiffness": 400.0, "felt_totals": {"largest_skin_total": -1.0}})


def test_a_saved_corrector_with_felt_totals_loads_back_the_same(tmp_path):
    pytest.importorskip("torch")
    f = _episodes(lengths=(40, 30))
    inputs = tc.with_felt_totals(_inputs(f), 50.0)
    target = tc.target_force(f["rot"], f["episode"], f["command"], f["label"], 400.0)
    model = tc.make_model(epochs=2, seed=0).fit(inputs, target)
    out = tmp_path / "corrector"
    tc.save(model, out, {"stiffness": 400.0, "felt_totals": {"largest_skin_total": 50.0}})
    loaded = tc.Corrector.load(out)
    assert loaded.felt_largest == 50.0
    np.testing.assert_allclose(loaded.model.predict(inputs), model.predict(inputs), atol=1e-6)
    # and frame by frame it feeds the loaded model what the fit saw
    n = 40
    for t in range(n):
        plan = np.stack([f["label"][min(t + h, n - 1)] for h in tc.PLAN])
        got = loaded.force(f["pos"][t], TCP_ROT, f["left"][t], f["right"][t], plan)
        np.testing.assert_allclose(
            got, model.predict({k: v[t : t + 1] for k, v in inputs.items()})[0], atol=1e-5
        )
