"""Simulated pick-and-place datasets look like robot recordings, UMI-style.

crisp_gym/sim/pick_place_dataset.py writes the FR3 pick-and-place
demonstrations with the Franka recording's columns
(config/recording/umi_robot_full_record.yaml): the action is the pose and the
hand's opening MEASURED one frame later, which is all a handheld UMI can
record, and the commanded pose and opening sit beside it in
extra.target_cartesian and extra.gripper_target, from which
swap_action_offline.py makes the command copy. These tests pin the schema
against the robot contract, that every column says what it claims (the action
is the next measured frame; the measured opening stops at the box while the
command goes on to closed; the box and the target are where the TCP frame puts
them), and, with the real lerobot, the round trip and the command copy.

Needs `mujoco` and MuJoCo Menagerie (skipped without them); the round trip and
the command copy also lerobot, pandas and pyarrow (marked `lerobot`). No ROS.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from crisp_gym.record.record_config import RecordConfig  # noqa: E402
from crisp_gym.sim import fr3_arm  # noqa: E402
from crisp_gym.sim import fr3_pick_place as pp  # noqa: E402
from crisp_gym.sim import pick_place_dataset as ppd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FRANKA_CONTRACT = REPO / "crisp_gym" / "config" / "recording" / "umi_robot_full_record.yaml"
EXTRAS = ("box_in_tcp", "box_size", "target_in_tcp")


def _has_menagerie():
    try:
        fr3_arm.menagerie_root()
    except FileNotFoundError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_menagerie(), reason="MuJoCo Menagerie (franka_fr3, franka_emika_panda) not found"
)


@pytest.fixture(scope="module")
def demo():
    """Setup 0 of seed 0 at 400 N/m: the episode and its columns."""
    cfg = pp.PickPlaceConfig(stiffness=400.0)
    episode = pp.run_episode(cfg, pp.sample_params(ppd.episode_rng(0, 0)))
    return episode, ppd.to_columns(episode)


def test_the_schema_has_the_robot_names_for_pose_gripper_commands_and_action():
    sim = ppd.dataset_features(pp.PickPlaceConfig())
    real = RecordConfig.from_yaml(FRANKA_CONTRACT).to_features(joint_count=7, use_video=False)
    for key in (
        "observation.state.cartesian",
        "observation.state.gripper",
        "action",
        "extra.target_cartesian",
        "extra.gripper_target",
    ):
        assert sim[key] == real[key], key
    # the robot's 10-D state, then the box and the target after the gripper (D-10)
    assert sim["observation.state"]["names"] == real["observation.state"]["names"] + [
        f"{name}_{i}" for name in EXTRAS for i in range(3)
    ]
    assert sim["observation.environment_state"]["shape"] == (9,)


def test_the_contract_has_the_franka_action_and_gripper_scale_but_is_never_mixed():
    sim = ppd.record_contract(pp.PickPlaceConfig()).to_metadata()
    real = RecordConfig.from_yaml(FRANKA_CONTRACT).to_metadata()
    for field in RecordConfig.CONTRACT_FIELDS:  # rate and the action's meaning
        assert sim[field] == real[field], field
    # read by lerobot_relative_pose.read_action_source as kind "measured"
    assert sim["action"]["definition"] == "next_tcp_pose"
    assert sim["robot_type"] == ppd.ROBOT_TYPE
    by_key = {o["key"]: o for o in sim["observations"]}
    for key in ("observation.state.gripper", "extra.gripper_target"):
        assert by_key[key]["reference_width"] == 0.09, key
        assert by_key[key]["device_max_width"] == ppd.DEVICE_MAX_WIDTH, key
    # the box and the target instead of a camera: refused by the mixing check
    assert not RecordConfig.contracts_compatible(sim, real)


def test_every_column_of_an_episode_has_a_feature_of_its_shape(demo):
    _, columns = demo
    features = ppd.dataset_features(pp.PickPlaceConfig())
    assert set(columns) == set(features)
    for key, column in columns.items():
        assert column.dtype == np.float32, key
        assert column.shape[1:] == tuple(features[key]["shape"]), key
        assert len(features[key]["names"]) == column.shape[1], key


def test_the_action_is_the_next_measured_pose_and_opening(demo):
    episode, c = demo
    n = len(episode.phases) - 1  # the last frame only gives the action before it
    assert len(c["action"]) == n
    np.testing.assert_array_equal(c["action"][:-1, :9], c["observation.state.cartesian"][1:])
    np.testing.assert_array_equal(c["action"][:-1, 9], c["observation.state.gripper"][1:, 0])
    r = episode.record
    np.testing.assert_allclose(c["observation.state.cartesian"][:, :3], r["tcp"][:n], atol=1e-6)
    # the measured orientation, rot6d rows, close to the fixed command
    np.testing.assert_allclose(
        c["observation.state.cartesian"][:, 3:], r["tcp_rot6d"][:n], atol=1e-6
    )
    np.testing.assert_allclose(
        c["observation.state.cartesian"][:, 3:], np.broadcast_to(pp.bt.TCP_ROT6D, (n, 6)), atol=0.02
    )
    np.testing.assert_allclose(c["extra.target_cartesian"][:, :3], r["command"][:n], atol=1e-6)
    np.testing.assert_allclose(
        c["extra.target_cartesian"][:, 3:], np.broadcast_to(pp.bt.TCP_ROT6D, (n, 6)), atol=1e-7
    )
    np.testing.assert_allclose(
        c["observation.state"],
        np.concatenate([c[f"observation.state.{k}"] for k in ("cartesian", "gripper", *EXTRAS)], 1),
    )


def test_the_measured_opening_stops_at_the_box_while_the_command_closes(demo):
    episode, c = demo
    phases = np.array(episode.phases[:-1])
    measured, command = c["observation.state.gripper"][:, 0], c["extra.gripper_target"][:, 0]
    np.testing.assert_allclose(measured, episode.record["width"][:-1, 0] / 0.09, rtol=1e-6)
    assert command[0] == pytest.approx(pp.OPEN_WIDTH / 0.09, rel=1e-6)
    held = np.isin(phases, ("squeeze", "lift", "hold_up", "carry"))
    box = 2 * episode.params.box_half[0]
    # the hand stands at the box's width plus both inner skins (a little less: squeezed) ...
    assert np.all(np.abs(0.09 * measured[held] - (box + 2 * pp.INNER_SKIN_T)) < 0.002)
    # ... while the command asks for closed: the gap a measured label cannot show
    assert np.all(command[held] == 0.0)


def test_the_box_and_the_target_are_where_the_tcp_frame_puts_them(demo):
    episode, c = demo
    p, r = episode.params, episode.record
    n = len(c["action"])
    size = c["observation.state.box_size"]
    np.testing.assert_allclose(size, np.broadcast_to(2 * np.asarray(p.box_half), (n, 3)), rtol=1e-6)
    rot = pp.bt.TCP_ROT  # z down, y the jaw axis
    first_box = rot.T @ (r["box"][0] - r["tcp"][0])
    np.testing.assert_allclose(c["observation.state.box_in_tcp"][0], first_box, atol=5e-4)
    # held: the box's centre between the fingers, half its height minus the grasp depth below
    held = np.flatnonzero(np.array(episode.phases[:-1]) == "hold_up")
    box_in_tcp = c["observation.state.box_in_tcp"][held]
    assert np.all(np.abs(box_in_tcp[:, :2]) < 0.004)
    np.testing.assert_allclose(box_in_tcp[:, 2], p.box_half[2] - pp.GRASP_DEPTH, atol=0.002)
    # at the end the box stands on the target: the target's centre half its height under the box's
    last = c["observation.state.target_in_tcp"][-1] - c["observation.state.box_in_tcp"][-1]
    np.testing.assert_allclose(last, [0.0, 0.0, p.box_half[2]], atol=0.002)
    np.testing.assert_allclose(c["observation.environment_state"], c["observation.state"][:, 10:])


def test_the_inner_skins_are_the_robot_skins_and_the_tips_and_forces_are_extras(demo):
    episode, c = demo
    r = episode.record
    for key, name in (
        ("extra.tactile.left", "inner_left"),
        ("extra.tactile.right", "inner_right"),
        ("extra.tactile.tip_left", "tip_left"),
        ("extra.tactile.tip_right", "tip_right"),
    ):
        np.testing.assert_allclose(c[key], r[f"skin.{name}"][:-1], rtol=1e-5, atol=1e-6)
    forces = np.concatenate([r[f"force.{name}"][:-1] for name in pp.SKINS], axis=1)
    np.testing.assert_allclose(c["extra.contact_force"], forces, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(c["extra.box_pose"][:, :3], r["box"][:-1], atol=1e-6)
    np.testing.assert_allclose(c["extra.box_pose"][:, 3:], r["box_rot6d"][:-1], atol=1e-6)


def test_preview_prints_a_placement():
    assert ppd.main(["--preview", "--stiffness", "400"]) == 0


@pytest.mark.lerobot
def test_written_dataset_reads_back_and_its_command_copy_swaps_pose_and_gripper(tmp_path):
    pytest.importorskip("pandas")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "sim_pick_place_k400" / "lerobot"
    cfg = pp.PickPlaceConfig(stiffness=400.0)
    result = ppd.write_dataset(root, "sim_pick_place_k400", cfg, 2, seed=7, log=lambda _: None)
    assert result["episodes"] == 2

    dataset = LeRobotDataset("sim_pick_place_k400", root=root)
    assert dataset.num_episodes == 2 and dataset.fps == 15
    assert dataset.meta.robot_type == ppd.ROBOT_TYPE
    record = json.loads((root / "meta" / "record_config.json").read_text())
    assert record["action"]["definition"] == "next_tcp_pose"
    made = json.loads((root / "meta" / "sim_config.json").read_text())
    assert made["stiffness"] == 400.0 and len(made["episodes"]) == 2
    assert made["task"] == ppd.TASK

    # the first episode on disk is the one (seed, its index) simulates
    first = made["episodes"][0]["index"]
    episode = pp.run_episode(cfg, pp.sample_params(ppd.episode_rng(7, first)))
    columns = ppd.to_columns(episode)
    frame = dataset[40]
    for key in ("observation.state", "action", "extra.gripper_target", "extra.tactile.left"):
        np.testing.assert_allclose(frame[key].numpy(), columns[key][40], rtol=1e-6, err_msg=key)
    assert frame["task"] == ppd.TASK

    # the command copy: arm AND gripper from the commanded columns
    copy = tmp_path / "sim_pick_place_k400_cmd" / "lerobot"
    swap = REPO / "crisp_gym" / "scripts" / "swap_action_offline.py"
    subprocess.run(
        [sys.executable, str(swap), "--input", str(root), "--output", str(copy),
         "--gripper-source", "extra.gripper_target"],
        check=True, capture_output=True,
    )  # fmt: skip
    commanded = LeRobotDataset("sim_pick_place_k400_cmd", root=copy)[40]
    np.testing.assert_allclose(
        commanded["action"][:9].numpy(), columns["extra.target_cartesian"][40]
    )
    np.testing.assert_allclose(
        commanded["action"][9].numpy(), columns["extra.gripper_target"][40, 0]
    )
    marker = json.loads((copy / "meta" / "action_repr.json").read_text())["action"]
    assert marker["source"] == "extra.target_cartesian"
    assert marker["gripper_source"] == "extra.gripper_target"

    with pytest.raises(FileExistsError):
        ppd.write_dataset(root, "again", cfg, 1, seed=7)
