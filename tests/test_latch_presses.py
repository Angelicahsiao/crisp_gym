"""crisp_gym/scripts/latch_presses.py: the latch press in every episode, from the raw skins.

Checked on a small Franka-like dataset written here in the owner's layout
(`franka_electricbox`, 2026-12-22): `tactile_raw/episode_<N>_frames.csv` with
the frames' monotonic times, `_left/_right.csv` with `receive_monotonic_ns`
and `taxel_00 .. taxel_71`, and joint torques made from a known push at the
TCP (the torque the robot exerts, J^T times the push, as the FR3's column holds:
franka_electricbox, 2026-12-22); the command leads by push / K, and by 20 mm of
teleop lag in free motion. Each episode presses with the gripper closed: Both rises to a peak, falls
40 % within 20 ms (the click), holds, and is released; episode 1 first touches
something with the gripper open. Pinned: the join of the frames' skins to the
raw rows, the zero and the taxels never lit or reading untouched, the press
picked, its click, snap, pads, lit taxels and centroids, the push and the
command lead at the click, the latch position per block of episodes, the
skins against the push, and the travel along the fingertips.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import audit_command_residual as audit  # noqa: E402
import latch_presses as lp  # noqa: E402

FPS, FRAMES = 15, 60
MS = 1_000_000
MONO0 = 4_325_796_732_235_277  # a real data_fn_start_monotonic_ns
STARTS = [MONO0, MONO0 + 60_000 * MS, MONO0 + 7_200_000 * MS]  # episode 2: 2 h later
HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
K = 400.0  # N/m: the command leads by push / K along TCP z
RIGHT, LEFT = (20, 21, 29, 30), (22, 23)  # rows 2-3 x columns 2-3; row 2, columns 4-5
EARLY = 40  # episode 1's touch with the gripper open, right pad
UNTOUCHED = 50  # the left pad's taxel 50 reads 38 all the time
DROPPED = 30  # episode 2's frames CSV lacks this frame
CORRUPT = 5  # episode 0's frame 5: its left skin is no raw row


def _both(t, e):
    """Both (counts) t s into episode e."""
    peak = 2000.0 + 100.0 * e
    if e == 1 and 0.8 <= t < 1.0:
        return 1000.0
    if 1.5 <= t < 2.08:
        return peak * (t - 1.5) / 0.58
    if 2.08 <= t < 2.10:
        return peak * (1.0 - 0.4 * (t - 2.08) / 0.02)
    if 2.10 <= t < 2.7:
        return 0.6 * peak
    if 2.7 <= t < 2.8:
        return 0.6 * peak * (2.8 - t) / 0.1
    return 0.0


def _pads(t, e):
    left, right = np.zeros(72), np.zeros(72)
    left[UNTOUCHED] = 38.0
    b = _both(t, e)
    if e == 1 and 0.8 <= t < 1.0:
        right[EARLY] = b
    else:
        right[list(RIGHT)] = np.round(0.75 * b / len(RIGHT))
        left[list(LEFT)] = np.round(0.25 * b / len(LEFT))
    return left, right


def _q(e):
    return HOME_Q + (np.r_[0.1, np.zeros(6)] if e == 2 else 0.0)


def _write_raw(raw, e, start, end):
    frames = pd.DataFrame(
        {
            "frame_index": np.arange(FRAMES),
            "data_fn_start_monotonic_ns": start,
            "data_fn_end_monotonic_ns": end,
        }
    )
    if e == 2:  # a frame the recorder did not time: the dataset keeps it, the join drops it
        frames = frames[frames["frame_index"] != DROPPED]
    frames.to_csv(raw / f"episode_{e:06d}_frames.csv", index=False)
    stamps = np.arange(STARTS[e] - 70 * MS, end[-1] + 50 * MS, 5 * MS, dtype=np.int64)
    pads = [_pads((s - STARTS[e]) / 1e9, e) for s in stamps]
    for k, side in enumerate(("left", "right")):
        df = pd.DataFrame(
            {
                "episode_index": e,
                "receive_monotonic_ns": stamps,
                "receive_wall_time_ns": stamps + 10**18,
                "elapsed_ns": stamps - stamps[0],
                "source_stamp_ns": stamps + 5 * 10**17,
                "frame_id": side,
            }
        )
        values = np.array([p[k] for p in pads], dtype=np.int64)
        for j in range(72):
            df[f"taxel_{j:02d}"] = values[:, j]
        df.to_csv(raw / f"episode_{e:06d}_{side}.csv", index=False)
    return stamps, pads


def _write(root, torque_sign=1.0):
    raw = root / "tactile_raw"
    raw.mkdir(parents=True)
    rows = []
    for e in range(3):
        start = STARTS[e] + np.round(np.arange(FRAMES) * 1e9 / FPS).astype(np.int64)
        end = start + 2 * MS
        stamps, pads = _write_raw(raw, e, start, end)
        q = _q(e)
        _, flange = audit.fr3_joint_frames(q[None])
        tcp = flange[0].copy()
        tcp[:3, 3] += tcp[:3, 2] * 0.1034
        J = audit.fr3_jacobian_at(q[None], tcp[None, :3, 3])[0]
        for f in range(FRAMES):
            t = (start[f] - STARTS[e]) / 1e9
            push = _both(t, e) / 100.0
            by_robot = np.array([0.0, 0.0, torque_sign * push])  # -1: the other convention
            w_base = np.r_[tcp[:3, :3] @ by_robot, np.zeros(3)]
            tau = J.T @ w_base + np.array([-1.3, 0, 0, 0, 0, 0, 0])
            held = pads[np.searchsorted(stamps, end[f], side="right") - 1]
            if e == 0 and f == CORRUPT:
                held = (held[0].copy(), held[1])
                held[0][0] = 7.0
            lag = 0.02 if 0.3 <= t < 0.7 else 0.0  # teleop lag in free motion: no push
            cmd = tcp[:3, 3] + tcp[:3, 2] * (push / K + lag)
            rot6d = tcp[:2, :3].reshape(-1)
            closed = not (e == 1 and t < 1.2)
            rows.append(
                {
                    "observation.state.cartesian": np.r_[tcp[:3, 3], rot6d],
                    "extra.target_cartesian": np.r_[cmd, rot6d],
                    "observation.state.gripper": np.float32(0.0 if closed else 0.6),
                    "extra.joints": q.astype(np.float32),
                    "extra.ext_torque": tau.astype(np.float32),
                    "extra.tactile.left": held[0].astype(np.float32),
                    "extra.tactile.right": held[1].astype(np.float32),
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


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = _write(tmp_path_factory.mktemp("franka"))
    out = root / "report.json"
    assert lp.main([str(root), "--zero-s", "0.5", "--json", str(out), "--show", "1"]) == 0
    return json.loads(out.read_text())


def test_each_frames_skins_are_the_last_raw_row_received_before_it_was_gathered(run):
    n = 3 * FRAMES - 1
    for side, matched in (("left", n - 1), ("right", n)):
        j = run["join"][side]
        assert j["frames"] == n
        assert j["matched"] == pytest.approx(matched / n)
        assert j["latest"] == 1.0  # of the matched frames
        assert 0.0 <= j["age_ms"]["max"] <= 5.0


def test_the_untouched_pads_give_the_zero_and_the_taxels_never_lit(run):
    left, right = run["skins"]["left"], run["skins"]["right"]
    assert left["reads_untouched"] == [UNTOUCHED]  # its zero is 38, not 0
    assert right["reads_untouched"] == []
    assert left["never_lit"] == [j for j in range(72) if j not in LEFT]
    assert right["never_lit"] == [j for j in range(72) if j not in (*RIGHT, EARLY)]
    assert left["rate"]["mean_rate_hz"] == pytest.approx(200.0, rel=1e-3)


def test_the_latch_press_is_found_and_timed_in_every_episode(run):
    eps = run["episodes"]
    assert [e["episode"] for e in eps] == [0, 1, 2]
    assert [e["press_of"] for e in eps] == [0, 1, 0]  # episode 1: its second contact
    assert [e["frames_without_time"] for e in eps] == [0, 0, 1]
    for e in eps:
        p = e["press"]
        assert p["touch_s"] == pytest.approx(1.53, abs=0.01)
        assert p["click_s"] == pytest.approx(2.08, abs=1e-6)
        assert p["release_s"] == pytest.approx(2.79, abs=0.01)
        assert p["snap_pct"] == pytest.approx(40.0, abs=0.5)
        assert p["both_at_click"] == pytest.approx(2000.0 + 100.0 * e["episode"], abs=4)


def test_the_pads_at_the_click(run):
    p = run["episodes"][0]["press"]
    assert p["left"]["sum_at_click"] == 500.0 and p["right"]["sum_at_click"] == 1500.0
    assert p["left"]["lit_at_click"] == 2 and p["right"]["lit_at_click"] == 4
    assert p["left"]["centroid"] == pytest.approx([2.0, 4.5])
    assert p["right"]["centroid"] == pytest.approx([2.5, 2.5])
    assert np.flatnonzero(p["right"]["grid_at_click"]).tolist() == list(RIGHT)


def test_the_push_and_the_command_lead_at_the_click_come_from_the_nearest_frame(run):
    t = 31 / FPS  # the frame nearest the click at 2.08 s
    for e in run["episodes"]:
        p, push = e["press"], _both(round(t * 1e9) / 1e9, e["episode"]) / 100.0
        assert p["push_tcp_at_click"] == pytest.approx([0.0, 0.0, push], abs=1e-3)
        assert p["gap_tcp_mm_at_click"] == pytest.approx([0.0, 0.0, push / K * 1e3], abs=1e-3)
        assert p["largest_gap_tcp_z_mm"] >= p["gap_tcp_mm_at_click"][2]
        assert p["travel_mm"] == pytest.approx(0.0, abs=1e-6)  # the arm stands still


def test_the_latch_position_is_given_per_block_of_episodes(run):
    blocks = run["latch_position"]["blocks"]
    assert [b["episodes"] for b in blocks] == [[0, 1], [2]]
    assert blocks[0]["std_mm"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    _, flange = audit.fr3_joint_frames(_q(2)[None])
    tcp = flange[0][:3, 3] + flange[0][:3, 2] * 0.1034
    assert blocks[1]["mean_mm"] == pytest.approx((tcp * 1e3).tolist(), abs=1e-3)


def test_the_skins_follow_the_push_on_the_press_frames(run):
    s = run["skins_vs_push"]
    assert s["frames"] > 10
    assert s["spearman"] == pytest.approx(1.0, abs=0.01)
    assert s["counts_per_newton"]["median"] == pytest.approx(100.0, rel=0.02)


def test_the_report_prints_the_summary_and_the_episodes_shown(tmp_path, capsys):
    root = _write(tmp_path / "franka")
    assert lp.main([str(root), "--zero-s", "0.5", "--show", "1", "--per-episode"]) == 0
    text = capsys.readouterr().out
    assert "latch press found in 3 of 3 episodes" in text
    assert "episode 1" in text and "8 rows of 9" in text
    assert text.count("\n  ep ") == 1  # the per-episode table's header
    # the trace: one plain number per 1/15 s from touch - 0.5 s to release + 0.5 s
    trace = text.split("episode 1, block 1")[1].split("\n  right: ")[1].split("\n")[0]
    assert len(trace.split(",")) == 34 and all(v.isdigit() for v in trace.split(","))


def test_the_travel_is_along_the_fingertips_from_touch_to_click():
    # TCP z along base +x; the TCP moves along it at 10 mm/s; the command leads by 5 mm
    n = 60
    t = (np.arange(n) * 1e9 / FPS).astype(np.int64)
    pos = np.c_[0.010 * t / 1e9, np.zeros(n), np.zeros(n)]
    rot6d = np.tile([0.0, 0.0, 1.0, 0.0, 1.0, 0.0], (n, 1))
    fr = {
        "t": t,
        "pose": np.c_[pos, rot6d],
        "cmd": np.c_[pos + [0.005, 0.0, 0.0], rot6d],
        "push": np.tile([0.0, 0.0, 7.0], (n, 1)),
        "good": np.ones(n, dtype=bool),
    }
    got = lp.arm_at(fr, int(1.0e9), int(1.6e9), int(2.0e9))
    assert got["travel_mm"] == pytest.approx(6.0, abs=1e-6)
    assert got["tcp_mm_at_touch"] == pytest.approx([10.0, 0.0, 0.0], abs=1e-6)
    assert got["gap_tcp_mm_at_click"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-6)
    assert got["gap_base_mm_at_click"] == pytest.approx([5.0, 0.0, 0.0], abs=1e-6)
    assert got["push_tcp_at_click"] == pytest.approx([0.0, 0.0, 7.0])
    assert got["tcp_z_base_at_touch"] == pytest.approx([1.0, 0.0, 0.0])


def test_the_direction_the_fingertips_press_is_pooled_over_the_presses(run):
    d = run["presses"]["direction"]
    _, flange = audit.fr3_joint_frames(HOME_Q[None])
    assert d["n"] == 3 and d["consistency"] > 0.99
    assert np.dot(d["direction"], flange[0][:3, 2]) > 0.99  # the TCP z: the flange's


def test_the_push_rises_with_the_command_lead_where_the_arm_feels_contact(run):
    c = run["push_vs_lead"]
    assert c["frames"] > 10
    assert c["spearman"] == pytest.approx(1.0, abs=0.01)
    assert c["n_per_m"] == pytest.approx(K, rel=0.01)  # the fake's stiffness


def test_a_torque_column_of_the_other_sign_is_flagged(tmp_path, capsys):
    root = _write(tmp_path / "franka", torque_sign=-1.0)
    assert lp.main([str(root), "--zero-s", "0.5"]) == 0
    text = capsys.readouterr().out
    assert "Spearman -1.00" in text and "NEGATIVE" in text
