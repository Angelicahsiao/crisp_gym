"""The rollout harness of the press-button simulation (crisp_gym/sim/button_rollout.py).

The scoring is checked on the scripted demonstrator, which must click and
slide on every setup. The closed loop is checked with FAKE policy workers that
speak the deploy worker's pipe protocol (meta first, then reset / infer): one
that pushes past the button must click it, and one that commands the button's
top, as a measured-pose label would, must not. The same on the FR3 and the
Franka Hand (`--robot fr3`, crisp_gym/sim/fr3_button_task.py). A tactile
corrector on top (`--corrector`) must add its push to the command, get the
skins, the pose and the chunk's next rows, and change nothing when it adds
nothing; replaying the command label must click and the measured label not
(`--replay`). A button offset (`--button-offset-mm`) must move only the button
position the model reads: a policy aiming at it presses beside the cap, while
the simulation and the scripted reference keep the true button. A touch counts
only on the cap. A corrector gets the button position the models read, the
offset included, and `--push-ceiling-n` holds its push to a size. The real
worker with a real checkpoint needs lerobot and torch;
RUN_SHEETS.md sheets 6, 19 and 20 run it.

Needs `mujoco` and scipy (tests/requirements.txt); skipped without mujoco. The
FR3 cases also need MuJoCo Menagerie, and are skipped without it.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from crisp_gym.sim import button_rollout as br  # noqa: E402
from crisp_gym.sim import button_task as bt  # noqa: E402
from crisp_gym.sim import fr3_button_task as fr  # noqa: E402

IDENTITY_ROT6D = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _has_menagerie():
    try:
        fr.menagerie_root()
    except FileNotFoundError:
        return False
    return True


needs_menagerie = pytest.mark.skipif(
    not _has_menagerie(), reason="MuJoCo Menagerie (franka_fr3, franka_emika_panda) not found"
)
ROBOTS = ["spring", pytest.param("fr3", marks=needs_menagerie)]


def _setup(i, seed=br.SETUP_SEED):
    return bt.sample_params(np.random.default_rng([seed, i]))


def _fake_worker(push_m, seen=None, fail=None):
    """A policy that goes above the button, then commands `push_m` past its top."""

    def worker(conn, path, overrides, state_input="auto"):
        if fail == "start":
            conn.send(("error", "cannot load"))
            return
        conn.send({"n_obs_steps": 2, "n_action_steps": 12, "state_input": state_input})
        while True:
            msg = conn.recv()
            if msg is None:
                return
            kind, window = msg
            if seen is not None:
                seen.append((kind, window))
            if kind != "infer":
                continue
            if fail == "infer":
                conn.send(("error", "boom"))
                continue
            button = np.asarray(window[-1]["observation.state.button_in_tcp"], dtype=np.float64)
            target = button.copy()  # in the TCP frame, whose z points down
            if np.linalg.norm(button[:2]) > 0.002:
                target[2] -= 0.01  # first above the cap
            else:
                target[2] += push_m
            row = np.concatenate([target, IDENTITY_ROT6D, [0.0]])
            conn.send(np.tile(row, (16, 1)))

    return worker


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("stiffness", (200.0, 400.0, 800.0))
def test_the_scripted_demonstrator_clicks_and_slides_on_every_setup(stiffness, robot):
    cfg = bt.ButtonTaskConfig(stiffness=stiffness)
    for i in range(4):
        params = _setup(i)
        s = br.score(br.demonstrator_record(cfg, params, br.SIMS[robot]), params)
        assert s.clicked and s.slid and not s.artefact, (i, s)
        # it holds after the click: just enough force, no slamming
        assert s.after_click_ratio == pytest.approx(1.0, abs=0.15)
        assert s.slide_m >= br.SLIDE_MIN_M


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_policy_that_pushes_past_the_button_clicks_it(robot):
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.06))
    try:
        params = _setup(0)
        s = br.score(br.rollout(cfg, params, client, 6.0, 0.03, br.SIMS[robot]), params)
    finally:
        client.close()
    assert s.clicked and not s.artefact, s
    # 60 mm past the cap at 400 N/m pushes far harder than this button needs
    assert s.after_click_ratio > 1.5


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_policy_that_commands_the_buttons_top_never_clicks(robot):
    # what replaying measured poses does: the spring gets no gap, so no push
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.0))
    try:
        params = _setup(0)
        s = br.score(br.rollout(cfg, params, client, 6.0, 0.03, br.SIMS[robot]), params)
    finally:
        client.close()
    assert not s.clicked and not s.slid, s
    assert s.peak_force_n < 0.5 * params.activation_force


def test_the_worker_gets_the_deploy_frames_and_one_reset_per_rollout():
    seen = []
    cfg = bt.ButtonTaskConfig()
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.0, seen=seen))
    try:
        for i in range(2):
            br.rollout(cfg, _setup(i), client, 2.0, 0.03)
    finally:
        client.close()
    kinds = [k for k, _ in seen]
    assert kinds.count("reset") == 2 and kinds[0] == "reset"
    # 30 frames, a new chunk every 12: frames 0, 12 and 24 of each rollout
    assert kinds.count("infer") == 6
    first = next(w for k, w in seen if k == "infer")
    assert len(first) == 1  # the window grows to n_obs_steps from the reset on
    windows = [w for k, w in seen if k == "infer"]
    assert all(len(w) == 2 for w in windows[1:3])
    frame = windows[1][-1]
    assert frame["task"] == bt.TASK
    assert frame["observation.state"].shape == (13,)
    np.testing.assert_allclose(
        frame["observation.state"],
        np.concatenate(
            [
                frame["observation.state.cartesian"],
                frame["observation.state.gripper"],
                frame["observation.state.button_in_tcp"],
            ]
        ),
    )
    np.testing.assert_allclose(frame["observation.state.cartesian"][3:], bt.TCP_ROT6D)


def test_worker_errors_are_raised_not_swallowed():
    with pytest.raises(RuntimeError, match="did not start"):
        br.PolicyClient("unused", worker=_fake_worker(0.0, fail="start"))
    client = br.PolicyClient("unused", worker=_fake_worker(0.0, fail="infer"))
    try:
        with pytest.raises(RuntimeError, match="inference failed: boom"):
            br.rollout(bt.ButtonTaskConfig(), _setup(0), client, 1.0, 0.03)
    finally:
        client.close()


def test_score_marks_artefacts_and_a_missing_click():
    params = _setup(0)
    n = 10
    record = {"tcp": np.zeros((n, 3)), "force": np.zeros((n, 3)), "depth": np.zeros(n)}
    s = br.score(record, params)
    assert not s.clicked and not s.slid and s.time_to_click_s is None and not s.artefact
    record["tcp"][5, 2] = -0.003  # sunk 3 mm into the panel
    assert br.score(record, params).artefact


def test_the_stiffness_and_label_come_from_the_checkpoint(tmp_path):
    root = tmp_path / "datasets" / "sim_button_k800" / "lerobot"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "sim_config.json").write_text(json.dumps({"stiffness": 800.0}))
    ckpt = (
        tmp_path / "runs" / "sim_dit_k800_command" / "checkpoints" / "012570" / "pretrained_model"
    )
    ckpt.mkdir(parents=True)
    (ckpt / "train_config.json").write_text(json.dumps({"dataset": {"root": str(root)}}))
    assert br.stiffness_of(ckpt) == 800.0
    assert br.label_of(ckpt) == "sim_dit_k800_command@012570"
    assert br.stiffness_of(tmp_path) is None


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_command_line_scores_on_the_robot_it_names(robot):
    args = br.build_parser().parse_args(
        ["--checkpoint", "/x/run_a/checkpoints/10/pretrained_model", "--stiffness", "400",
         "--rollouts", "2", "--time-limit", "6", "--robot", robot]
    )  # fmt: skip
    lines = []
    report = br.evaluate(args, log=lines.append, worker=_fake_worker(push_m=0.06))
    assert report["robot"] == robot
    assert any(("FR3, 400 N/m" if robot == "fr3" else ", 400 N/m") in line for line in lines)
    # the reference row is the demonstrator on that robot, the checkpoint row too
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    for i, row in enumerate(report["results"]["scripted demonstrator"]):
        expected = br.score(br.demonstrator_record(cfg, _setup(i), br.SIMS[robot]), _setup(i))
        assert row["time_to_click_s"] == expected.time_to_click_s
        assert row["slide_m"] == pytest.approx(expected.slide_m)
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.06))
    try:
        expected = br.rollout(cfg, _setup(1), client, 6.0, 0.03, br.SIMS[robot])
    finally:
        client.close()
    row = report["results"]["run_a@10"][1]
    assert row["peak_force_n"] == pytest.approx(br.score(expected, _setup(1)).peak_force_n)


def test_the_spring_is_the_default_robot_and_others_are_refused():
    argv = ["--checkpoint", "/x/pretrained_model"]
    assert br.build_parser().parse_args(argv).robot == "spring"
    with pytest.raises(SystemExit):
        br.build_parser().parse_args([*argv, "--robot", "ur5"])


# ---- the tactile corrector on top of a policy, and the label replays ----

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))
import tactile_corrector as tc  # noqa: E402


class _ContactPush:
    """A stand-in corrector model: `force_n` along the TCP's z once the skins feel contact."""

    def __init__(self, force_n):
        self.force_n = force_n

    def predict(self, inputs):
        taxels = inputs["tactile_left"].shape[1] // tc.SKIN_FRAMES
        now = inputs["tactile_left"][:, -taxels:].sum(1) + inputs["tactile_right"][:, -taxels:].sum(
            1
        )
        return np.c_[np.zeros((len(now), 2)), self.force_n * (now > 0.5)]


def _pushing_corrector(force_n):
    return tc.Corrector(_ContactPush(force_n), {"stiffness": 400.0})


def test_a_corrector_adds_the_push_a_measured_label_policy_lacks():
    # the policy commands the cap's top, as a measured-pose label does: no click
    # alone; a corrector that asks for twice the button's force along the TCP's
    # z (down) makes it click
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(0)
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.0))
    try:
        plain = br.rollout(cfg, params, client, 6.0, 0.03)
        zero = br.rollout(cfg, params, client, 6.0, 0.03, corrector=_pushing_corrector(0.0))
        pushed = br.rollout(
            cfg, params, client, 6.0, 0.03,
            corrector=_pushing_corrector(2 * params.activation_force),
        )  # fmt: skip
    finally:
        client.close()
    for key in plain:
        np.testing.assert_array_equal(zero[key], plain[key])
    assert not br.score(plain, params).clicked
    s = br.score(pushed, params)
    assert s.clicked and not s.artefact, s


class _Recorder:
    """A corrector that adds nothing and keeps what it was given."""

    plan_frames = tc.PLAN

    def __init__(self):
        self.calls, self.resets, self.buttons = [], 0, []

    def reset(self):
        self.resets += 1

    def offset(self, pos, rot, left, right, plan, stiffness, button=None):
        self.calls.append((pos.copy(), left.copy(), right.copy(), plan.copy(), stiffness))
        self.buttons.append(None if button is None else np.array(button))
        return np.zeros(3)


def _stepping_worker(rows=12):
    """A policy whose chunk row i is 1 mm per row past the pose at observation time."""

    def worker(conn, path, overrides, state_input="auto"):
        conn.send({"n_obs_steps": 2, "n_action_steps": 12, "state_input": state_input})
        while (msg := conn.recv()) is not None:
            if msg[0] == "infer":
                steps = np.arange(rows)[:, None] * np.array([0.0, 0.0, 0.001])
                conn.send(np.c_[steps, np.tile([*IDENTITY_ROT6D, 0.0], (rows, 1))])

    return worker


def test_the_corrector_gets_the_skins_the_pose_and_the_policys_plan():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    recorder = _Recorder()
    client = br.PolicyClient("unused", worker=_stepping_worker(rows=12))
    try:
        record = br.rollout(cfg, _setup(0), client, 1.0, None, corrector=recorder)
    finally:
        client.close()
    assert recorder.resets == 1 and len(recorder.calls) == 15
    for frame, (pos, left, right, plan, stiffness) in enumerate(recorder.calls):
        assert stiffness == 400.0
        np.testing.assert_allclose(pos, record["tcp"][frame])
        assert left.shape == right.shape == (cfg.nx * cfg.ny,)
        assert plan.shape == (len(tc.PLAN), 3)
        # row index+h of the chunk, composed against the pose at observation
        # time (z of the TCP points down); the chunk's last row repeats
        index = frame % 12
        rows = [min(index + h, 11) for h in tc.PLAN]
        np.testing.assert_allclose(plan[:, 2] - plan[0, 2], -0.001 * (np.array(rows) - index))
    # the fingertips start in the air: the skins feel nothing
    assert recorder.calls[0][1].sum() == 0.0 and recorder.calls[0][2].sum() == 0.0


def test_replaying_the_command_label_clicks_and_the_measured_label_does_not():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    setups = [_setup(i) for i in range(2)]
    for label, clicks in (("measured", False), ("command", True)):
        client = br.PolicyClient("unused", worker=br.ReplayWorker(cfg, label, setups))
        try:
            for params in setups:
                s = br.score(br.rollout(cfg, params, client, 20.0, 0.03), params)
                assert s.clicked is clicks, (label, s)
        finally:
            client.close()
    with pytest.raises(ValueError, match="label"):
        br.ReplayWorker(cfg, "relabelled", setups)


def test_the_command_line_runs_replays_with_a_corrector():
    args = br.build_parser().parse_args(
        ["--replay", "measured", "--corrector", "/x/corrector", "--rollouts", "2",
         "--time-limit", "12", "--no-reference"]
    )  # fmt: skip
    assert args.checkpoint is None and args.stiffness is None
    lines = []
    report = br.evaluate(args, log=lines.append, corrector=_pushing_corrector(30.0))
    assert report["stiffness"] == 400.0  # replays alone: the datasets' stiffness
    assert report["corrector"] == "/x/corrector"
    rows = report["results"]["replay: measured label + corrector"]
    assert all(row["clicked"] for row in rows)
    assert any("replay: measured label + corrector" in line for line in lines)


def test_the_command_line_needs_a_checkpoint_or_a_replay(capsys):
    with pytest.raises(SystemExit):
        br.main(["--rollouts", "1"])
    assert "--checkpoint or --replay" in capsys.readouterr().err


# ---- a misplaced button: the model reads a wrong position (--button-offset-mm) ----


def test_a_button_offset_moves_only_the_button_the_model_reads():
    cfg = bt.ButtonTaskConfig()
    sim = bt._Sim(cfg, _setup(0))
    cap = sim.cap_top().copy()
    plain = br.observation(sim, cfg)
    moved = br.observation(sim, cfg, np.array([0.004, -0.006, 0.002]))
    # the TCP frame: x = world y, y = world x (the jaw axis), z = world -z
    np.testing.assert_allclose(
        moved["observation.state.button_in_tcp"] - plain["observation.state.button_in_tcp"],
        [-0.006, 0.004, -0.002],
        atol=1e-12,
    )
    for key in ("observation.state.cartesian", "observation.state.gripper"):
        np.testing.assert_array_equal(moved[key], plain[key])
    assert moved["task"] == plain["task"]
    np.testing.assert_array_equal(sim.cap_top(), cap)


def test_a_zero_button_offset_changes_nothing():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(0)
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.06))
    try:
        plain = br.rollout(cfg, params, client, 4.0, 0.03)
        zero = br.rollout(cfg, params, client, 4.0, 0.03, button_offset=np.zeros(3))
    finally:
        client.close()
    for key in plain:
        np.testing.assert_array_equal(zero[key], plain[key])


def test_a_policy_aiming_at_a_misplaced_button_presses_beside_it():
    # 20 mm along the jaw axis: the fingertips (1-13 mm either side of the TCP)
    # come down beside the cap (radius 6 mm), on the panel. The same policy
    # clicks the button where it really is.
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(0)
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.06))
    try:
        true = br.score(br.rollout(cfg, params, client, 6.0, 0.03), params)
        off = br.rollout(cfg, params, client, 6.0, 0.03, button_offset=np.array([0.02, 0.0, 0.0]))
    finally:
        client.close()
    assert true.touched and true.clicked, true
    s = br.score(off, params)
    assert not s.touched and not s.clicked, s
    assert s.peak_force_n > params.activation_force  # it pushed, on the panel
    assert abs(off["tcp"][-1, 0] - (params.button_xy[0] + 0.02)) < 0.003


def test_score_counts_a_touch_only_on_the_cap():
    params = _setup(0)
    n = 10
    record = {"tcp": np.zeros((n, 3)), "force": np.zeros((n, 3)), "depth": np.zeros(n)}
    record["tcp"][:, 2] = 0.003  # the fingertip faces at the cap's top
    assert not br.score(record, params).touched  # no push: in the air
    record["force"][4, 2] = 1.0
    s = br.score(record, params)
    assert s.touched and not s.clicked, s
    record["tcp"][:, 2] = 0.0  # the same push on the panel's top
    assert not br.score(record, params).touched


def test_the_table_has_a_touched_column():
    params = _setup(0)
    n = 10
    air = {"tcp": np.zeros((n, 3)), "force": np.zeros((n, 3)), "depth": np.zeros(n)}
    cap = {key: value.copy() for key, value in air.items()}
    cap["tcp"][:, 2], cap["force"][:, 2] = 0.003, 1.0
    row = br.summary_row("made-up", [br.score(air, params), br.score(cap, params)]).split()
    assert "touched" in br.TABLE_HEADER.splitlines()[0]
    assert row[1:4] == ["2", "50%", "0%"]  # runs, touched, click


def test_the_command_line_offsets_the_button_for_the_models_only():
    args = br.build_parser().parse_args(
        ["--checkpoint", "/x/run_a/checkpoints/10/pretrained_model", "--stiffness", "400",
         "--rollouts", "2", "--time-limit", "6", "--button-offset-mm", "20", "0", "0"]
    )  # fmt: skip
    lines = []
    report = br.evaluate(args, log=lines.append, worker=_fake_worker(push_m=0.06))
    assert report["button_offset_mm"] == [20.0, 0.0, 0.0]
    assert any("button the models read" in line and "+20, +0, +0 mm" in line for line in lines)
    # the scripted reference presses the true button; the model presses beside it
    reference = report["results"]["scripted demonstrator"]
    assert all(row["touched"] and row["clicked"] for row in reference)
    assert not any(row["touched"] for row in report["results"]["run_a@10"])
    default = br.build_parser().parse_args(["--replay", "measured"])
    assert default.button_offset_mm == [0.0, 0.0, 0.0]


def test_replays_are_told_the_button_offset_does_not_reach_them():
    args = br.build_parser().parse_args(
        ["--replay", "command", "--rollouts", "1", "--time-limit", "1", "--no-reference",
         "--button-offset-mm", "0", "0", "5"]
    )  # fmt: skip
    lines = []
    br.evaluate(args, log=lines.append)
    assert any("replays read no observation" in line for line in lines)


def test_the_corrector_gets_the_button_the_models_read_offset_included():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    seen = []
    for offset in (None, np.array([0.0, 0.0, -0.005])):
        recorder = _Recorder()
        client = br.PolicyClient("unused", worker=_stepping_worker(rows=12))
        try:
            br.rollout(cfg, _setup(0), client, 1.0, None, corrector=recorder, button_offset=offset)
        finally:
            client.close()
        seen.append(np.array(recorder.buttons))
    # the stepping policy ignores the button: the same motion, so the readings
    # differ by the offset alone, in the TCP frame (z down)
    assert seen[0].shape == (15, 3)
    np.testing.assert_allclose(seen[1] - seen[0], np.tile([0.0, 0.0, 0.005], (15, 1)), atol=1e-12)
    sim = bt._Sim(cfg, _setup(0))
    np.testing.assert_allclose(
        seen[0][0], br.observation(sim, cfg)["observation.state.button_in_tcp"]
    )


def test_a_push_ceiling_holds_the_corrector_back():
    argv = ["--replay", "measured", "--corrector", "/x/corrector", "--rollouts", "2",
            "--time-limit", "12", "--no-reference"]  # fmt: skip
    assert br.build_parser().parse_args(argv).push_ceiling_n is None
    args = br.build_parser().parse_args([*argv, "--push-ceiling-n", "2"])
    lines = []
    report = br.evaluate(args, log=lines.append, corrector=_pushing_corrector(30.0))
    # it asks for 30 N; held to 2 N the buttons (5-15 N) do not click
    assert report["push_ceiling_n"] == 2.0
    assert not any(
        row["clicked"] for row in report["results"]["replay: measured label + corrector"]
    )
    assert any("push ceiling 2 N" in line for line in lines)
