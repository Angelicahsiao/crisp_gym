"""crisp_gym/scripts/latch_presses.py: the latch press in every episode, from the raw skins.

Checked on a small Franka-like dataset written here in the owner's layout
(`franka_electricbox`, 2026-12-22): `tactile_raw/episode_<N>_frames.csv` with
the frames' monotonic times, `_left/_right.csv` with `receive_monotonic_ns`
and `taxel_00 .. taxel_71`, and joint torques made from a known push at the
TCP (the torque the robot exerts, J^T times the push, as the FR3's column holds:
franka_electricbox, 2026-12-22); the command leads by push / K, and by 20 mm of
teleop lag in free motion. Each episode presses with the gripper closed: Both rises to a peak, falls
40 % within 20 ms (the click), holds, and is released; episode 1 first touches
something with the gripper open. A second set of four episodes: in episode 0
the arm first pushes ~90 mm from the latch, in episode 1 the skins miss the
latch press. A third set: in episode 0 the arm first tries the latch and
fails (no snap), then presses it, then pulls the door open. Pinned: the join of the frames' skins to the raw rows, the zero
and the taxels never lit or reading untouched, the press picked from the arm
(the skins' first closed contact without torques), its click, snap, pads, lit
taxels and centroids, the push and the command lead at the click and their
sign, the latch position per block of episodes, the skins against the push,
the travel along the fingertips, every try at the latch with its frames, the
door's pull, the rules' picks, and the owner's marks overriding them.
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
# rows 2-3 x columns 2-3; row 2, columns 4-5, on 6 rows of 12 (sheet 27 step 7)
RIGHT, LEFT = (26, 27, 38, 39), (28, 29)
EARLY = 40  # episode 1's touch with the gripper open, right pad
UNTOUCHED = 50  # the left pad's taxel 50 reads 38 all the time
DROPPED = 30  # episode 2's frames CSV lacks this frame
CORRUPT = 5  # episode 0's frame 5: its left skin is no raw row
FAR = (0.8, 1.1, 0.3)  # a push with the gripper closed, s, and joint 1 turned 0.3 rad: ~90 mm away
RETRY = (0.7, 1.1)  # a first try at the latch that fails: a smooth push up to 6 N, no snap
PULL = (3.1, 3.5)  # then the door's pull: 8 N back along the fingertips


def _press(t, e):
    """The latch press t s into episode e: the skins' Both, counts; the push is this / 100 N."""
    peak = 2000.0 + 100.0 * e
    if 1.5 <= t < 2.08:
        return peak * (t - 1.5) / 0.58
    if 2.08 <= t < 2.10:
        return peak * (1.0 - 0.4 * (t - 2.08) / 0.02)
    if 2.10 <= t < 2.7:
        return 0.6 * peak
    if 2.7 <= t < 2.8:
        return 0.6 * peak * (2.8 - t) / 0.1
    return 0.0


def _early(t, e, far=()):
    """Episode 1 touches something with the gripper open; `far` episodes push far from the latch."""
    return (e == 1 and 0.8 <= t < 1.0) or (e in far and FAR[0] <= t < FAR[1])


def _retry(t, e, retry=()):
    """The failed try's push, N, in `retry` episodes."""
    if e in retry and RETRY[0] <= t < RETRY[1]:
        return 6.0 * np.sin(np.pi * (t - RETRY[0]) / (RETRY[1] - RETRY[0]))
    return 0.0


def _both(t, e, far=(), miss=(), retry=()):
    """Both (counts) t s into episode e; the skins of `miss` episodes do not see the press."""
    if _early(t, e, far):
        return 1000.0
    return 0.0 if e in miss else _press(t, e) + 100.0 * _retry(t, e, retry)


def _push(t, e, far=(), retry=()):
    """The push along TCP z, N: Both / 100, and the same where the skins miss the press."""
    if _early(t, e, far):
        return 10.0
    pull = 8.0 if e in retry and PULL[0] <= t < PULL[1] else 0.0
    return _press(t, e) / 100.0 + _retry(t, e, retry) - pull


def _pads(t, e, far=(), miss=(), retry=()):
    left, right = np.zeros(72), np.zeros(72)
    left[UNTOUCHED] = 38.0
    b = _both(t, e, far, miss, retry)
    if e == 1 and 0.8 <= t < 1.0:
        right[EARLY] = b
    else:
        right[list(RIGHT)] = np.round(0.75 * b / len(RIGHT))
        left[list(LEFT)] = np.round(0.25 * b / len(LEFT))
    return left, right


def _q(e, t=0.0, shifted=(2,), far=()):
    """The joints: `shifted` episodes stand 0.1 rad round on joint 1, ~30 mm from the others."""
    turn = (0.1 if e in shifted else 0.0) + (FAR[2] if e in far and FAR[0] <= t < FAR[1] else 0.0)
    return HOME_Q + np.r_[turn, np.zeros(6)]


def _write_raw(raw, e, start, end, starts, far, miss, retry):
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
    stamps = np.arange(starts[e] - 70 * MS, end[-1] + 50 * MS, 5 * MS, dtype=np.int64)
    pads = [_pads((s - starts[e]) / 1e9, e, far, miss, retry) for s in stamps]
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


def _write(
    root, torque_sign=1.0, starts=STARTS, shifted=(2,), far=(), miss=(), torques=True, retry=()
):
    raw = root / "tactile_raw"
    raw.mkdir(parents=True)
    rows = []
    for e in range(len(starts)):
        start = starts[e] + np.round(np.arange(FRAMES) * 1e9 / FPS).astype(np.int64)
        end = start + 2 * MS
        stamps, pads = _write_raw(raw, e, start, end, starts, far, miss, retry)
        for f in range(FRAMES):
            t = (start[f] - starts[e]) / 1e9
            q = _q(e, t, shifted, far)
            _, flange = audit.fr3_joint_frames(q[None])
            tcp = flange[0].copy()
            tcp[:3, 3] += tcp[:3, 2] * 0.1034
            J = audit.fr3_jacobian_at(q[None], tcp[None, :3, 3])[0]
            push = _push(t, e, far, retry)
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
            if not torques:
                del rows[-1]["extra.ext_torque"]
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
    assert blocks[0]["spread_mm"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    _, flange = audit.fr3_joint_frames(_q(2)[None])
    tcp = flange[0][:3, 3] + flange[0][:3, 2] * 0.1034
    assert blocks[1]["median_mm"] == pytest.approx((tcp * 1e3).tolist(), abs=1e-3)


def test_the_latch_position_and_its_spread_ignore_a_far_touch():
    import latch_summary

    xs = [-2.0, -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 300.0]  # the last touched elsewhere
    reports = [
        {"episode": k, "press": {"tcp_mm_at_touch": [x, 0.0, 0.0]}} for k, x in enumerate(xs)
    ]
    got = latch_summary.latch_position(reports, {k: 1 for k in range(len(xs))}, far_mm=15.0)
    b = got["blocks"][0]
    assert b["presses"] == 9 and b["far"] == [8]
    assert b["median_mm"] == pytest.approx([0.0, 0.0, 0.0])
    # 1.4826 x the median distance from the median: the standard deviation of a normal spread
    assert b["spread_mm"] == pytest.approx([1.4826, 0.0, 0.0])
    assert got["all"]["median_mm"] == b["median_mm"]


def test_the_skins_follow_the_push_on_the_press_frames(run):
    s = run["skins_vs_push"]
    assert s["frames"] > 10
    assert s["spearman"] == pytest.approx(1.0, abs=0.01)
    assert s["counts_per_newton"]["median"] == pytest.approx(100.0, rel=0.02)


def test_the_report_prints_the_summary_and_the_episodes_shown(tmp_path, capsys):
    root = _write(tmp_path / "franka")
    assert lp.main([str(root), "--zero-s", "0.5", "--show", "1", "--per-episode"]) == 0
    text = capsys.readouterr().out
    assert "latch press found by the arm in 3 of 3 episodes" in text
    assert "the skins saw it in 3 of 3" in text
    assert "episode 1" in text and "6 rows of 12" in text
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


ONE_BLOCK = [MONO0 + k * 60_000 * MS for k in range(4)]  # four episodes a minute apart


@pytest.fixture(scope="module")
def arm_first(tmp_path_factory):
    """Episode 0 pushes ~90 mm from the latch first (the skins see it); episode 1's skins miss
    the latch press the arm makes."""
    root = _write(tmp_path_factory.mktemp("arm"), starts=ONE_BLOCK, shifted=(), far=(0,), miss=(1,))
    out = root / "report.json"
    assert lp.main([str(root), "--zero-s", "0.5", "--json", str(out)]) == 0
    return json.loads(out.read_text())


def test_the_latch_press_is_the_arms_first_push_near_the_latch(arm_first):
    eps = arm_first["episodes"]
    _, flange = audit.fr3_joint_frames(HOME_Q[None])
    latch = (flange[0][:3, 3] + flange[0][:3, 2] * 0.1034) * 1e3
    assert arm_first["latch_prior_mm"] == {"1": pytest.approx(latch.tolist(), abs=1e-3)}
    assert [len(e["arm_presses"]) for e in eps] == [2, 1, 1, 1]
    assert eps[0]["arm_presses"][0]["largest_push_z"] == pytest.approx(10.0, abs=1e-3)
    assert eps[0]["arm_press_of"] == 1  # not the push ~90 mm away, which the skins saw
    assert eps[0]["arm_presses"][0]["from_latch_mm"] > 80
    assert [e["press_of"] for e in eps] == [1, None, 0, 0]
    for e in (eps[0], eps[2], eps[3]):
        assert e["skins_saw"] is True
        assert e["press"]["click_s"] == pytest.approx(2.08, abs=1e-6)
        assert -0.1 < e["arm_press"]["start_minus_touch_s"] < 0.3


def test_a_press_the_skins_miss_keeps_the_arms_numbers(arm_first):
    e = arm_first["episodes"][1]
    assert e["skins_saw"] is False and e["press"] is None
    a = e["arm_press"]
    assert a["largest_push_z"] == pytest.approx(_push(31 / FPS, 1), rel=1e-3)
    assert a["hardest_s"] == pytest.approx(31 / FPS, abs=1e-6)
    assert a["both_max"] == 0.0  # the skins read nothing
    assert a["from_latch_mm"] == pytest.approx(0.0, abs=1e-3)
    p = arm_first["presses"]
    assert (p["by_arm"], p["skins_saw"], p["skins_missed"], p["no_arm_press"]) == (4, 3, [1], [])


def test_the_summary_says_how_often_the_skins_saw_the_arms_press(tmp_path, capsys):
    root = _write(tmp_path / "arm", starts=ONE_BLOCK, shifted=(), far=(0,), miss=(1,))
    assert lp.main([str(root), "--zero-s", "0.5", "--per-episode", "--show", "1"]) == 0
    text = capsys.readouterr().out
    assert "latch press found by the arm in 4 of 4 episodes" in text
    assert "the skins saw it in 3 of 4; not in [1]" in text
    assert "the skins missed it" in text  # in the table and in episode 1 shown


def test_without_joint_torques_the_press_is_the_skins_first_closed_contact(tmp_path, capsys):
    root = _write(tmp_path / "franka", torques=False)
    out = tmp_path / "report.json"
    assert lp.main([str(root), "--zero-s", "0.5", "--json", str(out)]) == 0
    assert "latch press found in 3 of 3 episodes (no joint torques" in capsys.readouterr().out
    got = json.loads(out.read_text())
    assert [e["press_of"] for e in got["episodes"]] == [0, 1, 0]
    assert all(e["arm_press"] is None and e["skins_saw"] is None for e in got["episodes"])


@pytest.fixture(scope="module")
def retried(tmp_path_factory):
    """Episode 0 tries the latch and fails, presses it, then pulls the door."""
    root = _write(tmp_path_factory.mktemp("retry"), starts=ONE_BLOCK, shifted=(), retry=(0,))
    out = root / "report.json"
    assert lp.main([str(root), "--zero-s", "0.5", "--json", str(out)]) == 0
    return root, json.loads(out.read_text())


def test_every_try_is_listed_and_the_rule_takes_the_last_before_the_doors_pull(retried):
    _, got = retried
    e = got["episodes"][0]
    a, (x0, x1) = e["attempts"], e["arm_presses"]
    assert a["tries"] == [0, 1] and (x0["try"], x1["try"]) == (0, 1)
    assert 11 <= x0["frames"][0] <= x0["frames"][1] <= x0["frames"][2] <= 16  # 0.7-1.1 s
    assert x0["largest_push_z"] == pytest.approx(6.0 * np.sin(np.pi * 5 / 12), abs=1e-3)
    assert x1["frames"][1] == 31  # the frame nearest the click at 2.08 s
    assert a["pull_s"] == pytest.approx(47 / FPS, abs=1e-6)  # the first frame from 3.1 s
    assert (x0["skins_of"], x0["snapped"], x1["skins_of"], x1["snapped"]) == (0, False, 1, True)
    assert a["rule_picks"] == {
        "last_before_pull": 1,
        "last": 1,
        "first": 0,
        "hardest": 1,
        "snap": 1,
    }
    assert (a["success_by"], a["success_of"], e["arm_press_of"], e["press_of"]) == (
        "last_before_pull",
        1,
        1,
        1,
    )
    assert e["press"]["click_s"] == pytest.approx(2.08, abs=1e-6)
    for e in got["episodes"][1:]:
        assert e["attempts"]["tries"] == [0] and e["attempts"]["pull_s"] is None
    t = got["tries"]
    assert (t["tries_per_episode"], t["pull_found"], t["not_the_first_try"]) == (
        [0, 3, 1, 0],
        1,
        [0],
    )
    assert t["by_marks"] == 0


def test_the_owners_marks_override_the_rule_and_score_every_rule(retried, tmp_path, capsys):
    root, got = retried
    retry = got["episodes"][0]["arm_presses"][0]["frames"]
    marks = tmp_path / "attempts.csv"
    marks.write_text(
        "episode,try,start_frame,hardest_frame,end_frame,largest_push_n,from_latch_mm,"
        f"skins_saw,success\n0,0,{retry[0]},{retry[1]},{retry[2]},5.8,0.0,yes,1\n"
        "0,1,23,31,41,20.0,0.0,yes,\n1,0,23,31,41,21.0,0.0,yes,\n2,0,23,31,41,22.0,0.0,yes,1\n"
    )
    out = tmp_path / "marked.json"
    args = [str(root), "--zero-s", "0.5", "--success", str(marks), "--json", str(out)]
    assert lp.main([*args, "--show", "0"]) == 0
    text = capsys.readouterr().out
    got = json.loads(out.read_text())
    e, a = got["episodes"][0], got["episodes"][0]["attempts"]
    assert (a["success_by"], a["success_of"], a["mark"]) == (
        "marks",
        0,
        {"frame": retry[1], "of": 0},
    )
    assert (e["arm_press_of"], e["press_of"]) == (0, 0)  # the failed try, as marked
    assert e["press"]["touch_s"] == pytest.approx(0.72, abs=0.01)
    one = got["episodes"][1]  # looked at: none of its tries worked
    assert (one["attempts"]["success_by"], one["arm_press"], one["press"]) == ("marks", None, None)
    assert got["presses"]["no_arm_press"] == [] and got["tries"]["marked_none_worked"] == [1]
    assert "tries at the latch (arm presses pushing hardest within 40 mm of it)" in text
    assert "one 3, two 1, three or more 0" in text
    assert "your mark in 3 episodes, the rule last_before_pull in the others" in text
    assert "latch press found by the arm in 3 of 4 episodes" in text
    assert "marked as none worked: [1]" in text and "no try at the latch" not in text
    assert (
        "each rule against your marks (2 episodes with a marked try): last_before_pull 1, "
        "last 1, first 2, hardest 1, snap 1" in text
    )
    assert "tries 2; the door's pull at 3.13 s; the one that worked by your mark" in text
    assert f"arm press 0 (try 0): frames {retry[0]}-{retry[2]}" in text
