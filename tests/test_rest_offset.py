"""crisp_gym/scripts/rest_offset.py: where the arm sits against its command when both are still.

In the simulation (Notion, back-off results log, 2026-12-17) a steady 2 N
error between the push the arm is told and the push it makes broke the button
press, so RUN_SHEETS sheet 23 Part C measures that error on the real Franka
data: command minus measured in the robot base frame, on frames where the TCP
and the command have both been still for a while, out of contact. Checked on a
small dataset written here whose offset at rest is known: the motion (lag) and
the contacts (joint torques, skins) are left out, the frames right after a
stop wait until the arm has settled, and the rests before the command first
moves are reported apart.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import rest_offset as ro  # noqa: E402

FPS = 15
TCP_ROT6D = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]  # TCP z = base -z
# each episode's offset at rest, command minus measured, base frame, m
OFFSETS = ([-0.007, 0.0, 0.003], [-0.006, 0.0, 0.003], [-0.008, 0.0, 0.003])
REST_TORQUE = np.array([-1.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # the owner's FR3 bias on joint 1
HOME = np.array([0.4, 0.0, 0.3])


def _frame(f, off, start_at_pose):
    """(position, command position, torque, left skin) of frame f of 75.

    0-11 still at home; 12-26 moving along base +x at 45 mm/s, the command 10 mm
    ahead (lag); 27-46 still, the command `off` from the pose; 47-60 still and
    pressing (joint 2 feels 5 Nm, the command 20 mm into the surface); 61-74
    still and holding (the left skin reads, the command 15 mm aside).
    """
    tau, left = REST_TORQUE.copy(), np.zeros(72)
    if f < 12:
        return HOME, HOME + (0.0 if start_at_pose else off), tau, left
    if f < 27:
        pos = HOME + [0.003 * (f - 11), 0.0, 0.0]
        return pos, pos + off + [0.010, 0.0, 0.0], tau, left
    pos = HOME + [0.045, 0.0, 0.0]
    if f < 47:
        return pos, pos + off, tau, left
    if f < 61:
        tau[1] += 5.0
        return pos, pos + [0.0, 0.0, -0.020], tau, left
    left[:3] = 50.0
    return pos, pos + [0.0, 0.015, 0.0], tau, left


def _write(root, start_at_pose=False, torques=True, skins=True, command="recorded"):
    rows = []
    for e, off in enumerate(OFFSETS):
        for f in range(75):
            pos, cmd, tau, left = _frame(f, np.asarray(off), start_at_pose)
            row = {
                "observation.state.cartesian": np.r_[pos, TCP_ROT6D].astype(np.float32),
                "episode_index": e,
                "frame_index": f,
                "index": len(rows),
            }
            if command != "missing":
                target = np.r_[cmd, TCP_ROT6D] * (0.0 if command == "zero" else 1.0)
                row["extra.target_cartesian"] = target.astype(np.float32)
            if torques:
                row["extra.ext_torque"] = tau.astype(np.float32)
            if skins:
                row["extra.tactile.left"] = left.astype(np.float32)
                row["extra.tactile.right"] = np.zeros(72, dtype=np.float32)
            rows.append(row)
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)
    (root / "meta").mkdir()
    features = {k: {"dtype": "float32", "shape": [1]} for k in rows[0]}
    (root / "meta" / "info.json").write_text(json.dumps({"fps": FPS, "features": features}))
    return root


def _medians(summary):
    return [summary["offset_mm"][ax]["median"] for ax in ("x", "y", "z")]


def test_the_offset_at_rest_is_found_and_motion_and_contacts_are_left_out(tmp_path):
    r = ro.rest_offset(_write(tmp_path / "ds"))
    rest = r["at_rest"]
    # 12 frames a episode: 27-46 still, minus the 8 frames (0.5 s) of settling
    assert rest["frames"] == 36 and rest["episodes"] == 3
    assert np.allclose(_medians(rest), [-7.0, 0.0, 3.0], atol=1e-3)
    assert r["contact_from"] == ["joint torques", "skins"]


def test_newtons_are_the_millimetres_at_the_stiffness(tmp_path):
    r = ro.rest_offset(_write(tmp_path / "ds"), stiffness=200.0)
    force = r["at_rest"]["force_n_at_stiffness"]
    assert np.isclose(force["x"], -7.0 * 0.2, atol=1e-3)
    assert np.isclose(force["z"], 3.0 * 0.2, atol=1e-3)
    assert np.isclose(r["at_rest"]["offset_mm"]["norm"]["median"], np.hypot(7.0, 3.0), atol=1e-3)


def test_a_constant_offset_has_the_same_sign_in_every_episode(tmp_path):
    episodes = ro.rest_offset(_write(tmp_path / "ds"))["at_rest"]["episode_medians_mm"]
    assert np.isclose(episodes["x"]["median"], -7.0, atol=1e-3)
    assert episodes["x"]["positive_share"] == 0.0
    assert episodes["z"]["positive_share"] == 1.0


@pytest.mark.parametrize(
    "settle, rest, start",
    [(0.5, 12, 4), (0.2, 17, 9), (1.0, 5, 0)],  # frames a episode
)
def test_the_frames_right_after_a_stop_wait_for_the_arm_to_settle(tmp_path, settle, rest, start):
    r = ro.rest_offset(_write(tmp_path / "ds"), settle_s=settle)
    assert r["at_rest"]["frames"] == 3 * rest
    assert r["at_start"]["frames"] == 3 * start
    assert r["settle_frames"] == int(np.ceil(settle * FPS - 1e-6))


def test_rests_before_the_command_first_moves_are_kept_apart(tmp_path):
    # a teleop that holds the command at the measured pose until it starts
    r = ro.rest_offset(_write(tmp_path / "ds", start_at_pose=True))
    assert np.allclose(_medians(r["at_start"]), 0.0, atol=1e-3)
    assert np.allclose(_medians(r["at_rest"]), [-7.0, 0.0, 3.0], atol=1e-3)


@pytest.mark.parametrize(
    "torques, skins, sources, extra",
    [
        (False, True, ["skins"], 6),  # the press counts as a rest
        (True, False, ["joint torques"], 6),  # the hold counts
        (False, False, [], 12),  # both count
    ],
)
def test_each_contact_source_leaves_its_frames_out(tmp_path, torques, skins, sources, extra):
    r = ro.rest_offset(_write(tmp_path / "ds", torques=torques, skins=skins))
    assert r["contact_from"] == sources
    assert r["at_rest"]["frames"] == 3 * (12 + extra)


def test_a_dataset_without_a_command_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no 'extra.target_cartesian'"):
        ro.rest_offset(_write(tmp_path / "missing", command="missing"))
    with pytest.raises(ValueError, match="placeholder"):
        ro.rest_offset(_write(tmp_path / "zero", command="zero"))


def _digest(root):
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def test_the_command_line_prints_mm_and_newtons_and_reads_only(tmp_path, capsys):
    root = _write(tmp_path / "ds")
    before = _digest(root)
    out = tmp_path / "rest.json"
    assert ro.main([str(root), "--stiffness", "200", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "N at 200 N/m" in text and "after the command first moved" in text
    report = json.loads(out.read_text())
    assert np.isclose(report["at_rest"]["offset_mm"]["x"]["median"], -7.0, atol=1e-3)
    assert _digest(root) == before


def test_the_command_line_says_why_it_refuses(tmp_path, capsys):
    assert ro.main([str(_write(tmp_path / "hh", command="zero"))]) == 2
    assert "placeholder" in capsys.readouterr().err
