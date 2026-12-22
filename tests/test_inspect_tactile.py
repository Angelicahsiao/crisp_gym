"""crisp_gym/scripts/inspect_tactile.py: what the skins and the motion of a dataset look like.

A read-only report, to compare robot (teleoperated) and handheld recordings
before fitting the correction model of ROADMAP F8 on real data. Checked on a
small dataset written here with known contacts: the contact share and the
readings ON contact frames, dead taxels, contact onsets and their duration,
skins reading while the gripper is closed, the approach direction in the TCP
frame, and, where a command exists, how the command gap grows with the reading.
numpy + pandas only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import inspect_tactile as it  # noqa: E402

TCP_ROT6D = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]  # TCP z = base -z
FRAMES, EPISODES, FPS = 40, 3, 15


def _write(root, command=True):
    """Each episode moves down (TCP +z) at 1 mm/frame and presses with the left skin in 20-25.

    The press reads 100 + 50 k on frame k, and the command leads the pose by that
    reading / 1000 m along TCP z. In episode 1 the right skin reads on frames 35-39
    while the gripper is closed: self-contact. Taxels 60-71 of both skins never read.
    """
    rows = []
    for e in range(EPISODES):
        for f in range(FRAMES):
            pos = np.array([0.0, 0.0, 0.5 - 0.001 * f])
            left, right = np.zeros(72), np.zeros(72)
            if 20 <= f <= 25:
                left[:10] = (100 + 50 * (f - 20)) / 10
            closed = e == 1 and f >= 35
            if closed:
                right[:5] = 4.0  # 20 in all: weaker than any press
            lead = left.sum() / 1000.0
            cmd = pos + np.array([0.0, 0.0, -lead]) if command else np.zeros(3)
            cmd_rot = TCP_ROT6D if command else [0.0] * 6
            rows.append(
                {
                    "observation.state.cartesian": np.r_[pos, TCP_ROT6D].astype(np.float32),
                    "observation.state.gripper": np.float32(0.0 if closed else 0.6),
                    "extra.target_cartesian": np.r_[cmd, cmd_rot].astype(np.float32),
                    "extra.tactile.left": left.astype(np.float32),
                    "extra.tactile.right": right.astype(np.float32),
                    "episode_index": e,
                    "frame_index": f,
                    "index": len(rows),
                }
            )
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)
    (root / "meta").mkdir()
    features = {k: {"dtype": "float32", "shape": [1]} for k in rows[0]}
    info = {"fps": FPS, "total_episodes": EPISODES, "total_frames": len(rows), "features": features}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    return root


@pytest.fixture
def robot(tmp_path):
    return it.inspect(_write(tmp_path / "robot"))


def test_contact_is_described_on_contact_frames_only(robot):
    left = robot["skins"]["left"]
    assert left["contact_share"] == pytest.approx(6 / FRAMES)
    # readings 100, 150, ..., 350 on its contact frames
    assert left["sum_on_contact"]["median"] == pytest.approx(225.0)
    assert left["sum_on_contact"]["max"] == pytest.approx(350.0)
    assert left["taxels_on_contact"]["median"] == 10
    assert left["dead_taxels"] == 62  # 10 used of 72
    assert robot["skins"]["right"]["dead_taxels"] == 67


def test_contacts_are_counted_and_timed(robot):
    c = robot["contacts"]
    # per episode: the left press, and in episode 1 also the right-skin reading
    assert c["onsets"] == 4
    assert c["duration_s"]["median"] == pytest.approx(6 / FPS)


def test_readings_with_the_gripper_closed_are_flagged(robot):
    right = robot["skins"]["right"]
    assert right["share_of_contact_with_gripper_closed"] == pytest.approx(1.0)
    assert robot["skins"]["left"]["share_of_contact_with_gripper_closed"] == 0.0


def test_the_approach_is_given_in_the_tcp_frame(robot):
    approach = robot["motion"]["approach_tcp"]
    # moving down along base -z is moving along TCP +z
    np.testing.assert_allclose(approach["direction"], [0.0, 0.0, 1.0], atol=1e-6)
    assert approach["consistency"] == pytest.approx(1.0)
    assert robot["motion"]["speed_mm_s"]["median"] == pytest.approx(15.0, rel=1e-3)


def test_the_command_gap_grows_with_the_reading(robot):
    cmd = robot["command"]
    assert cmd["present"]
    assert cmd["gap_mm_contact"]["median"] > cmd["gap_mm_free"]["median"]
    np.testing.assert_allclose(cmd["gap_direction_tcp_contact"]["direction"], [0, 0, 1], atol=1e-6)
    assert cmd["spearman_reading_vs_gap"] == pytest.approx(1.0)


def test_a_handheld_dataset_has_no_command(tmp_path):
    report = it.inspect(_write(tmp_path / "umi", command=False))
    assert report["command"] == {"present": False}
    assert report["skins"]["left"]["contact_share"] == pytest.approx(6 / FRAMES)


def test_the_report_prints_and_saves(tmp_path, capsys):
    _write(tmp_path / "robot")
    out = tmp_path / "report.json"
    assert it.main([str(tmp_path / "robot"), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "robot" in text and "contact" in text
    saved = json.loads(out.read_text())
    assert saved[0]["frames"] == EPISODES * FRAMES


# ── the skins against the force the arm feels (FR3 joint torques) ────────────

HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])


def _write_franka(root):
    """A Franka-like dataset whose joint torques come from a known press force.

    The left skin reads 100 + 50 k + 5 e on frames 20-25 (e the episode: no two
    presses read alike) and the fingertips push forward (TCP +z) with reading / 10 N.
    The torque column holds the torque the ROBOT exerts for that push, J^T times
    it, as the FR3's does (franka_electricbox, 2026-12-22: the arm pushed where
    its command led). Joint 1 rests at -1.3 Nm throughout (the owner's FR3 bias). In
    episode 1 the right skin reads on frames 35-39 with the gripper closed and
    no force at all: self-contact.
    """
    import audit_command_residual as audit

    rows = []
    for e in range(EPISODES):
        for f in range(FRAMES):
            q = HOME_Q + 0.05 * np.sin(0.1 * f + np.arange(7) + e)
            _, flange = audit.fr3_joint_frames(q[None])
            tcp = flange[0].copy()
            tcp[:3, 3] += tcp[:3, 2] * 0.1034  # the hand's TCP, rigid on the flange
            left, right = np.zeros(72), np.zeros(72)
            push = 0.0
            if 20 <= f <= 25:
                left[:10] = (100 + 50 * (f - 20) + 5 * e) / 10
                push = left.sum() / 10.0
            closed = e == 1 and f >= 35
            if closed:
                right[:5] = 4.0
            w_base = np.r_[tcp[:3, :3] @ np.array([0.0, 0.0, push]), np.zeros(3)]  # by the robot
            J = audit.fr3_jacobian_at(q[None], tcp[None, :3, 3])[0]
            tau = J.T @ w_base + np.array([-1.3, 0, 0, 0, 0, 0, 0])
            rows.append(
                {
                    "observation.state.cartesian": np.r_[tcp[:3, 3], tcp[:2, :3].reshape(-1)],
                    "observation.state.gripper": np.float32(0.0 if closed else 0.6),
                    "extra.joints": q.astype(np.float32),
                    "extra.ext_torque": tau.astype(np.float32),
                    "extra.tactile.left": left.astype(np.float32),
                    "extra.tactile.right": right.astype(np.float32),
                    "episode_index": e,
                    "frame_index": f,
                    "index": len(rows),
                }
            )
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)
    (root / "meta").mkdir()
    features = {k: {"dtype": "float32", "shape": [1]} for k in rows[0]}
    (root / "meta" / "info.json").write_text(json.dumps({"fps": FPS, "features": features}))
    return root


@pytest.fixture
def franka(tmp_path):
    return it.inspect(_write_franka(tmp_path / "franka"))["force"]


def test_the_arm_and_the_skin_agree_on_the_presses(franka):
    assert franka["present"]
    assert franka["tool_offset_std_mm"] < 0.01  # the TCP is rigid on the FR3 flange
    a = franka["agreement"]
    assert a["both"] == pytest.approx(6 / FRAMES)  # the presses
    assert a["arm_only"] == 0.0
    assert a["skin_only"] == pytest.approx(5 / (EPISODES * FRAMES))  # the self-contact


def test_a_skin_reading_the_arm_does_not_feel_is_flagged_with_the_gripper_state(franka):
    assert franka["skin_only_with_gripper_closed"] == pytest.approx(1.0)


def test_the_resting_bias_does_not_become_a_force(franka):
    # -1.3 Nm on joint 1 would be several newtons at the TCP; the resting level is removed
    assert franka["force_n_free"]["max"] < 1e-6
    assert franka["force_n_contact"]["median"] == pytest.approx(23.0, rel=1e-4)


def test_the_reading_tracks_the_force_on_frames_both_feel(franka):
    assert franka["spearman_reading_vs_force"] == pytest.approx(1.0)
    assert franka["spearman_reading_vs_push_z"] == pytest.approx(1.0)
    assert franka["spearman_by_gripper"]["open"] == pytest.approx(1.0)
    assert franka["spearman_by_gripper"]["closed"] is None  # no press with the gripper closed


def test_without_joint_torques_there_is_no_force_section(robot):
    assert robot["force"] == {"present": False, "why": "no extra.joints / extra.ext_torque"}
