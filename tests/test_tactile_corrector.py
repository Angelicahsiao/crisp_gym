"""crisp_gym/scripts/tactile_corrector.py: a tactile model that adds the push to a UMI-style policy.

The corrector runs beside a policy trained on measured poses and predicts the
force its command should add. Checked here: its inputs at a frame never read
a later frame, except the policy's plan (in training the dataset's label);
the target is the next frame's command over the label; the run-time history
gives the same inputs as the training builder, frame by frame; a saved
corrector loads back the same; and, on simulated demonstrations (MuJoCo), it
predicts the push better than holding the push already there. The model needs
torch and those tests are skipped without it.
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


def _simulated(n_episodes, seed, stiffness=400.0):
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from crisp_gym.sim import button_task as bt
    from crisp_gym.util.rot6d import rot6d_to_mat

    cfg = bt.ButtonTaskConfig(stiffness=stiffness)
    parts = {k: [] for k in ("pos", "rot", "command", "label", "left", "right", "episode")}
    for i in range(n_episodes):
        c = bt.run_episode(cfg, bt.sample_params(np.random.default_rng([seed, i]))).columns
        cart = c["observation.state.cartesian"].astype(np.float64)
        parts["pos"].append(cart[:, :3])
        parts["rot"].append(rot6d_to_mat(cart[:, 3:9]))
        parts["command"].append(c["extra.target_cartesian"][:, :3].astype(np.float64))
        parts["label"].append(c["action"][:, :3].astype(np.float64))
        parts["left"].append(c["extra.tactile.left"].astype(np.float64))
        parts["right"].append(c["extra.tactile.right"].astype(np.float64))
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
