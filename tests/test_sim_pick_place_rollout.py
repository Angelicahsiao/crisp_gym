"""Closed-loop rollouts on the FR3 pick-and-place task (crisp_gym/sim/pick_place_rollout.py).

The rollout plays the robot around the deploy code: the observation it builds
must be, frame for frame, what the dataset holds; the model's gripper, in the
dataset's units, must reach the hand as the opening it means; and a model that
reproduces the COMMAND label of a demonstration (the replay worker) must pick
and place the box as the demonstrator did, through the deploy composition and
step limit. The scoring agrees with the demonstrator's own outcome.

Needs `mujoco` and MuJoCo Menagerie (skipped without them). The deploy helpers
it imports need numpy and scipy only; no torch, lerobot or ROS. The video test
also needs PyAV and EGL.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from crisp_gym.policy.relative_lerobot_policy import build_obs_frame  # noqa: E402
from crisp_gym.sim import button_rollout as br  # noqa: E402
from crisp_gym.sim import fr3_arm  # noqa: E402
from crisp_gym.sim import fr3_pick_place as pp  # noqa: E402
from crisp_gym.sim import pick_place_dataset as ppd  # noqa: E402
from crisp_gym.sim import pick_place_rollout as ppr  # noqa: E402


def _has_menagerie():
    try:
        fr3_arm.menagerie_root()
    except FileNotFoundError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_menagerie(), reason="MuJoCo Menagerie (franka_fr3, franka_emika_panda) not found"
)
CFG = pp.PickPlaceConfig(stiffness=400.0)


def _setups(n, seed=ppr.SETUP_SEED):
    return [pp.sample_params(ppd.episode_rng(seed, i)) for i in range(n)]


def _client(label, setups):
    worker = ppr.ReplayWorker(CFG, label, setups)
    return br.PolicyClient(ppr.replay_path(label), worker=worker)


def test_the_rollout_observes_what_the_dataset_holds():
    params = _setups(1)[0]
    sim = pp.PickPlaceSim(CFG, params)
    frame = build_obs_frame(ppr.observation(sim), ppr.REFERENCE_WIDTH, ppr.DEVICE_MAX_WIDTH)
    columns = ppd.to_columns(pp.run_episode(CFG, params))
    np.testing.assert_allclose(
        frame["observation.state"], columns["observation.state"][0], atol=1e-6
    )
    for key in ("cartesian", "gripper", *ppd.STATE_EXTRAS):
        key = f"observation.state.{key}"
        np.testing.assert_allclose(frame[key], columns[key][0], atol=1e-6, err_msg=key)


def test_the_models_gripper_reaches_the_hand_as_the_opening_it_means():
    class Hold:
        """A model that holds the TCP where it is and asks for half the reference width."""

        def __call__(self, conn, *_):
            conn.send({"n_obs_steps": 1, "n_action_steps": 5})
            identity = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.5])
            while (msg := conn.recv()) is not None:
                if msg[0] == "infer":
                    conn.send(np.tile(identity, (5, 1)))

    client = br.PolicyClient(ppr.replay_path("hold"), worker=Hold())
    try:
        record = ppr.rollout(CFG, _setups(1)[0], client, time_limit_s=2.0, max_step_m=0.03)
    finally:
        client.close()
    assert record["width"][-1] == pytest.approx(0.5 * ppr.REFERENCE_WIDTH, abs=5e-4)
    np.testing.assert_allclose(record["tcp"][-1], record["tcp"][0], atol=5e-4)


def test_scoring_the_demonstrator_agrees_with_its_own_outcome():
    for params in _setups(3):
        episode = pp.run_episode(CFG, params)
        s = ppr.score(ppr.demonstrator_record(CFG, params), params)
        assert s.success == episode.success, s.notes
        assert s.grasped and s.lifted
        assert s.place_error_m == pytest.approx(episode.place_error_m, abs=1e-3)
        assert s.grip_n == pytest.approx(CFG.grip_force, rel=0.05)
        assert s.slip_m < 1e-3
        assert (
            s.time_to_place_s is not None and s.time_to_place_s < len(episode.phases) / pp.RATE_HZ
        )
        assert s.placed_once and not s.disturbed


def _placed_then_grasped_again(regrasp_until_end):
    """A made-up record: lift, set down on the target, let go, grasp again (and let go)."""
    params = _setups(1)[0]
    hz = params.box_half[2]
    start = [*params.box_xy, hz]
    lifted = [*params.box_xy, hz + pp.LIFT]
    placed = [*params.target_xy, hz]
    held, free = [5.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
    rows = [(start, free)] * 10 + [(lifted, held)] * 10 + [(placed, held)] * 10
    rows += [(placed, free)] * 10 + [(placed, held)] * 10  # placed at frame 30, then grasped
    rows += [] if regrasp_until_end else [(placed, free)] * 10  # let go again at frame 50
    box = np.array([r[0] for r in rows])
    record = {
        "box": box,
        "tcp": box + [0.0, 0.0, 0.025],
        "box_up": np.tile([0.0, 0.0, 1.0], (len(rows), 1)),
        "touch": np.array([r[1] for r in rows]),
    }
    return record, params


def test_scoring_tells_the_first_placement_from_the_state_at_the_end():
    record, params = _placed_then_grasped_again(regrasp_until_end=False)
    s = ppr.score(record, params)
    assert s.success and s.placed_once and s.disturbed
    assert s.first_placed_s == pytest.approx(30 / pp.RATE_HZ)
    assert s.time_to_place_s == pytest.approx(50 / pp.RATE_HZ)

    record, params = _placed_then_grasped_again(regrasp_until_end=True)
    s = ppr.score(record, params)
    assert not s.success and s.notes == ["still held"]
    assert s.placed_once and s.disturbed
    assert s.first_placed_s == pytest.approx(30 / pp.RATE_HZ)
    assert s.time_to_place_s is None


def test_a_box_knocked_onto_its_side_is_tilted_not_off_the_table():
    params = _setups(1)[0]
    hx, _, hz = params.box_half
    n = 10
    standing = np.tile([*params.box_xy, hz], (n, 1))
    lying = np.tile([*params.box_xy, hx], (n, 1))  # on its side: the centre is lower
    record = {
        "box": np.concatenate([standing, lying]),
        "tcp": np.concatenate([standing, lying]) + [0.0, 0.0, 0.1],
        "box_up": np.concatenate(
            [np.tile([0.0, 0.0, 1.0], (n, 1)), np.tile([1.0, 0.0, 0.0], (n, 1))]
        ),
        "touch": np.zeros((2 * n, 4)),
    }
    s = ppr.score(record, params)
    assert not s.off_table and "tilted" in s.notes and "off the table" not in s.notes

    fallen = np.tile([pp.TABLE_HALF + 0.05, params.box_xy[1], -0.3], (n, 1))  # over the edge
    record["box"] = np.concatenate([standing, fallen])
    s = ppr.score(record, params)
    assert s.off_table and "off the table" in s.notes


def test_the_table_counts_the_first_placements_and_the_boxes_touched_again():
    scores = [ppr.score(*_placed_then_grasped_again(r)) for r in (False, True)]
    demo = ppr.score(ppr.demonstrator_record(CFG, _setups(1)[0]), _setups(1)[0])
    assert demo.placed_once and not demo.disturbed
    assert demo.first_placed_s == demo.time_to_place_s
    row = ppr.summary_row("made-up", scores).split()
    header = ppr.TABLE_HEADER.splitlines()[0].split()
    assert header[:6] == ["runs", "grasp", "lift", "placed", "placed", "error"]
    assert row[1:6] == ["2", "100%", "100%", "100%", "50%"]  # runs, grasp, lift, once, at end
    assert "touched" in ppr.TABLE_HEADER and row[-2] == "100%"  # touched again, off table
    assert row[-1] == "0"


def test_replaying_the_command_label_through_the_deploy_path_places_the_box():
    setups = _setups(2)
    client = _client("command", setups)
    try:
        for params in setups:
            record = ppr.rollout(CFG, params, client, time_limit_s=25.0, max_step_m=0.03)
            s = ppr.score(record, params)
            assert s.success, s.notes
            assert s.place_error_m < 0.005
            assert s.grip_n == pytest.approx(CFG.grip_force, rel=0.05)
    finally:
        client.close()


def test_evaluate_scores_every_source_on_the_same_setups(capsys):
    args = ppr.build_parser().parse_args(
        ["--replay", "command", "--rollouts", "2", "--time-limit", "25", "--stiffness", "400"]
    )
    report = ppr.evaluate(args)
    assert set(report["results"]) == {"scripted demonstrator", "replay: command label"}
    assert all(len(v) == 2 for v in report["results"].values())
    assert all(r["success"] for r in report["results"]["replay: command label"])
    out = capsys.readouterr().out
    assert "2 setups (seed 2), FR3, 400 N/m" in out and "replay: command label" in out
    json.dumps(report)  # the --out file


def _egl_works():
    code = "from mujoco.egl import GLContext; c = GLContext(64, 64); c.make_current(); c.free()"
    try:
        done = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "MUJOCO_GL": "egl"},
            capture_output=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0


def test_the_video_shows_the_demonstrator_then_each_source(tmp_path):
    av = pytest.importorskip("av")
    if not _egl_works():
        pytest.skip("no EGL here: no GPU to draw on without a screen")
    out = tmp_path / "rollouts.webm"
    done = subprocess.run(
        [sys.executable, ppr.__file__, "--replay", "command", "--rollouts", "1",
         "--time-limit", "4", "--stiffness", "400", "--video", str(out), "--video-size", "320x180"],
        env={**os.environ, "MUJOCO_GL": "egl"}, capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    assert f"wrote {out}" in done.stdout
    with av.open(str(out)) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert frames[0].shape == (180, 320, 3)
    demo_s = len(pp.run_episode(CFG, _setups(1)[0]).phases) / pp.RATE_HZ
    # the demonstrator's whole episode, then the replay's 4 s, each held at the end
    assert len(frames) / pp.VIDEO_FPS == pytest.approx(demo_s + 4.0 + 2 * pp.HOLD_S, abs=0.4)
