"""crisp_gym/scripts/command_correction.py: predicting the command from motion and tactile.

The correction model of ROADMAP F8 learns the contact force
K × (command − measured) from what a handheld device also records: the
measured pose around each frame and the two skins. Checked here: the features
stay inside their episode and are in the TCP frame; relabelling inverts the
target; the linear model recovers a known law; cross-fitting never labels an
episode with a model that saw it; and, on simulated demonstrations (MuJoCo),
tactile + motion predict the contact force while motion alone cannot. The
small tactile encoder needs torch and is skipped without it.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import command_correction as cc  # noqa: E402

# the simulated TCP's orientation: x and y swapped, z down
TCP_ROT = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def _rot(n):
    return np.broadcast_to(TCP_ROT, (n, 3, 3)).copy()


def test_the_motion_window_stays_inside_each_episode():
    # two episodes of 3 frames; positions count frames along base x
    pos = np.zeros((6, 3))
    pos[:, 0] = [0, 1, 2, 10, 11, 12]
    episode = np.array([0, 0, 0, 1, 1, 1])
    feats = cc.motion_window(pos, _rot(6), episode, window=(-1, 1))
    # base x is TCP y; the first frame of episode 1 sees itself as frame -1, not episode 0
    assert feats.shape == (6, 6)
    np.testing.assert_allclose(feats[3], [0, 0, 0, 0, 1, 0])
    # the last frame of episode 0 sees itself as frame +1, not episode 1
    np.testing.assert_allclose(feats[2], [0, -1, 0, 0, 0, 0])


def test_the_target_is_the_controllers_force_in_the_tcp_frame():
    pos = np.array([[0.1, 0.2, 0.3]])
    command = pos + np.array([[0.0, 0.0, -0.01]])  # 10 mm below, along base -z
    force = cc.contact_force(pos, _rot(1), command, stiffness=400.0)
    # base -z is TCP +z: 400 N/m x 10 mm = 4 N pushing along the TCP's z
    np.testing.assert_allclose(force, [[0.0, 0.0, 4.0]], atol=1e-12)


def test_relabelling_inverts_the_target():
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(20, 3))
    command = pos + rng.normal(scale=0.01, size=(20, 3))
    rot = _rot(20)
    force = cc.contact_force(pos, rot, command, 300.0)
    np.testing.assert_allclose(cc.relabel_positions(pos, rot, force, 300.0), command, atol=1e-12)


def test_contact_frames_are_where_the_skins_feel_force():
    left = np.zeros((3, 72))
    right = np.zeros((3, 72))
    left[1, :2] = 0.4  # 0.8 N in all
    right[2, 0] = 0.1
    assert cc.contact_frames(left, right).tolist() == [False, True, False]


def test_the_linear_model_recovers_a_known_law():
    rng = np.random.default_rng(1)
    n = 400
    inputs = {"tactile_sum": rng.uniform(0, 10, (n, 2)), "motion": rng.normal(size=(n, 18))}
    true = np.c_[inputs["tactile_sum"], inputs["motion"]] @ rng.normal(size=(20, 3)) + 0.5
    model = cc.LinearModel().fit(inputs, true)
    pred = model.predict(inputs)
    assert np.abs(pred - true).max() < 1e-3


def test_cross_fitting_never_labels_an_episode_with_a_model_that_saw_it():
    episode = np.repeat([3, 7, 8, 12, 20], 4)
    seen = []

    class Recorder:
        def fit(self, inputs, target):
            self.episodes = set(inputs["episode"].tolist())
            seen.append(self.episodes)
            return self

        def predict(self, inputs):
            # every predicted row reports whether the model saw its episode
            return np.array([[float(e in self.episodes)] * 3 for e in inputs["episode"]])

    inputs = {"episode": episode.astype(float)}
    pred, fold = cc.cross_fit(Recorder, inputs, np.zeros((len(episode), 3)), episode, folds=2)
    assert len(seen) == 2 and not (seen[0] & seen[1])
    assert (pred == 0).all()  # no frame was predicted by a model that trained on it
    assert sorted(set(fold.tolist())) == [0, 1]
    for e in np.unique(episode):  # an episode stays in one fold
        assert len(set(fold[episode == e].tolist())) == 1


def test_scores_are_given_for_contact_and_free_frames_separately():
    target = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, 8.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    pred = target + np.array([[0.0, 0.0, 0.4], [0.0, 0.0, -0.4], [0.0, 0.0, 0.0], [0, 0, 0]])
    contact = np.array([True, True, False, False])
    s = cc.score(pred, target, contact, stiffness=400.0)
    assert s["contact"]["frames"] == 2 and s["free"]["frames"] == 2
    assert s["contact"]["rmse_n"] == pytest.approx(0.4)
    assert s["contact"]["rmse_mm"] == pytest.approx(1.0)  # 0.4 N at 400 N/m
    assert s["free"]["rmse_n"] == pytest.approx(0.0)
    assert s["free"]["r2"] == pytest.approx(1.0)


def _simulated_frames(n_episodes, stiffness=400.0, seed=0):
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from crisp_gym.sim import button_task as bt
    from crisp_gym.util.rot6d import rot6d_to_mat

    cfg = bt.ButtonTaskConfig(stiffness=stiffness)
    parts = {k: [] for k in ("pos", "rot", "cmd", "left", "right", "episode", "force")}
    for i in range(n_episodes):
        c = bt.run_episode(cfg, bt.sample_params(np.random.default_rng([seed, i]))).columns
        cart = c["observation.state.cartesian"].astype(np.float64)
        parts["pos"].append(cart[:, :3])
        parts["rot"].append(rot6d_to_mat(cart[:, 3:9]))
        parts["cmd"].append(c["extra.target_cartesian"][:, :3].astype(np.float64))
        parts["left"].append(c["extra.tactile.left"].astype(np.float64))
        parts["right"].append(c["extra.tactile.right"].astype(np.float64))
        parts["episode"].append(np.full(len(cart), i))
        parts["force"].append(c["extra.contact_force"].astype(np.float64))
    return {k: np.concatenate(v) for k, v in parts.items()}


def test_on_simulated_demonstrations_tactile_and_motion_predict_the_push():
    f = _simulated_frames(16)
    target = cc.contact_force(f["pos"], f["rot"], f["cmd"], 400.0)
    inputs = cc.build_inputs(f["pos"], f["rot"], f["episode"], f["left"], f["right"])
    contact = cc.contact_frames(f["left"], f["right"])
    pred, _ = cc.cross_fit(cc.LinearModel, inputs, target, f["episode"])
    s = cc.score(pred, target, contact, 400.0)
    assert s["contact"]["r2"] > 0.9, s
    assert s["contact"]["rmse_mm"] < 3.0, s
    assert s["free"]["r2"] > 0.9, s  # the lag, from the future frames of the window
    # without the skins the push is invisible: motion alone cannot predict it
    motion_only = {"motion": inputs["motion"], "tactile_sum": np.zeros_like(inputs["tactile_sum"])}
    pred_m, _ = cc.cross_fit(cc.LinearModel, motion_only, target, f["episode"])
    assert cc.score(pred_m, target, contact, 400.0)["contact"]["r2"] < 0.3


def test_the_tactile_encoder_learns_from_the_grids():
    pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    n = 1500
    left = rng.uniform(0, 1, (n, 72)) * (rng.uniform(size=(n, 1)) > 0.5)
    right = rng.uniform(0, 1, (n, 72)) * (rng.uniform(size=(n, 1)) > 0.5)
    motion = rng.normal(size=(n, 18))
    # the force depends on WHERE the skin is pressed (the first rows weigh more)
    weight = np.linspace(2.0, 0.0, 72)
    target = np.c_[left @ weight, right @ weight, motion[:, :3].sum(1)]
    inputs = {"tactile_left": left, "tactile_right": right, "motion": motion}
    model = cc.TactileEncoder(grid_shape=(12, 6), epochs=60, seed=0).fit(inputs, target)
    pred = model.predict(inputs)
    r2 = 1 - ((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum()
    assert r2 > 0.9, r2
    # deterministic for a seed
    again = cc.TactileEncoder(grid_shape=(12, 6), epochs=60, seed=0).fit(inputs, target)
    np.testing.assert_allclose(again.predict(inputs), pred, rtol=1e-4, atol=1e-4)


def test_a_model_fitted_on_robot_data_predicts_the_push_of_hand_held_data():
    # ROADMAP F8: robot demonstrations (400 N/m controller, command known) teach the
    # model; demonstrations held by a stiffer "hand" (2000 N/m, new episodes) are
    # labelled. Their own command is the hand's, wrong for the robot, so the check
    # is against the simulator's true contact force: what the robot must push.
    robot = _simulated_frames(16, 400.0)
    hand = _simulated_frames(8, 2000.0, seed=4)
    target = cc.contact_force(robot["pos"], robot["rot"], robot["cmd"], 400.0)
    inputs = cc.build_inputs(
        robot["pos"], robot["rot"], robot["episode"], robot["left"], robot["right"]
    )
    model = cc.LinearModel().fit(inputs, target)
    hand_inputs = cc.build_inputs(
        hand["pos"], hand["rot"], hand["episode"], hand["left"], hand["right"]
    )
    truth = cc.to_tcp(hand["rot"], -hand["force"])  # the push that balances the contact
    contact = cc.contact_frames(hand["left"], hand["right"])
    s = cc.score(model.predict(hand_inputs), truth, contact, 400.0)["contact"]
    assert s["r2"] > 0.85, s


def test_without_a_grid_layout_the_encoder_reads_the_raw_taxels():
    # the real skins' row/column layout is not known: grid_shape=None needs none
    pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    n = 1500
    left = rng.uniform(0, 1, (n, 72)) * (rng.uniform(size=(n, 1)) > 0.5)
    right = rng.uniform(0, 1, (n, 72)) * (rng.uniform(size=(n, 1)) > 0.5)
    motion = rng.normal(size=(n, 18))
    weight = np.linspace(2.0, 0.0, 72)[rng.permutation(72)]  # no spatial order at all
    target = np.c_[left @ weight, right @ weight, motion[:, :3].sum(1)]
    inputs = {"tactile_left": left, "tactile_right": right, "motion": motion}
    pred = cc.TactileEncoder(grid_shape=None, epochs=60, seed=0).fit(inputs, target).predict(inputs)
    r2 = 1 - ((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum()
    assert r2 > 0.9, r2


def test_the_encoder_reads_several_frames_of_each_skin():
    # skin_frames=2: each skin is two grids, oldest first, and the force depends
    # on how the reading CHANGED between them, which one frame cannot show
    pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    n = 2000
    old, new = (rng.uniform(0, 1, (n, 72)) for _ in range(2))
    right = rng.uniform(0, 1, (n, 144))
    motion = rng.normal(size=(n, 6))
    target = np.c_[new.sum(1) - old.sum(1), np.zeros(n), motion[:, 0]]
    inputs = {"tactile_left": np.c_[old, new], "tactile_right": right, "motion": motion}
    model = cc.TactileEncoder(grid_shape=(12, 6), skin_frames=2, epochs=60, seed=0)
    pred = model.fit(inputs, target).predict(inputs)
    r2 = 1 - ((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum()
    assert r2 > 0.9, r2
