"""crisp_gym/scripts/latch_attempts.py: the tries at the latch and the one that worked.

Checked on hand-made frames whose answer is known: each press keeps its
dataset frames; a pull back along the fingertips after the first try is the
door's pull, one before it is not; presses far from the latch are no tries;
the owner's marks are read from the CSV latch_frames.py writes (every episode
in it counts as looked at, a blank `success` meaning no try worked); a mark
finds its try by frame and overrides the rule, which still records every
rule's pick for the agreement.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import latch_attempts as la  # noqa: E402

FPS = 15.0
ARGS = argparse.Namespace(push_n=2.0, press_n=5.0, merge_s=0.3, min_s=0.1, near_mm=40.0)
HEADER = (
    "episode,try,start_frame,hardest_frame,end_frame,largest_push_n,from_latch_mm,skins_saw,success"
)


def _fr(push_z):
    """Frames 100, 101, ... at 15 fps, the gripper closed, the TCP z along base +x."""
    n = len(push_z)
    return {
        "t": (np.arange(n) * 1e9 / FPS).astype(np.int64),
        "frame": np.arange(n) + 100,
        "pose": np.c_[np.zeros((n, 3)), np.tile([0.0, 0.0, 1.0, 0.0, 1.0, 0.0], (n, 1))],
        "cmd": None,
        "closed": np.ones(n, dtype=bool),
        "arm": np.abs(push_z) > 1.0,
        "good": np.ones(n, dtype=bool),
        "push": np.c_[np.zeros((n, 2)), push_z],
    }


def test_the_doors_pull_is_the_first_pull_after_the_first_try():
    push = np.zeros(60)
    push[3:6] = -8.0  # a pull before any try: not the door
    push[10:16] = [3.0, 8.0, 9.0, 8.0, 4.0, 3.0]  # a try
    push[30:36] = -8.0  # the door's pull
    push[45:50] = -8.0
    fr = _fr(push)
    arms = la.arm_presses(fr, FPS, ARGS)
    assert [x["frames"] for x in arms] == [[110, 112, 115]]  # start, hardest push, end
    assert arms[0]["largest_push_z"] == 9.0
    pulls = la.pulls(fr, FPS, ARGS)
    assert pulls == pytest.approx([3 / FPS, 30 / FPS, 45 / FPS])
    assert la.first_after(pulls, arms[0]["start_s"]) == pytest.approx(30 / FPS)
    assert la.first_after(pulls, None) is None
    fr["push"] = None  # no joint torques
    assert la.arm_presses(fr, FPS, ARGS) == [] and la.pulls(fr, FPS, ARGS) == []


def test_presses_far_from_the_latch_are_no_tries():
    arms = [{"tcp_mm_at_hardest": p} for p in ([100.0, 0, 0], [5.0, 0, 0], [0.0, 30.0, 0])]
    assert la.mark_tries(arms, [0.0, 0.0, 0.0], 40.0) == [1, 2]
    assert [x["try"] for x in arms] == [None, 0, 1]
    assert arms[0]["from_latch_mm"] == pytest.approx(100.0)


def test_the_marks_are_read_by_episode_and_every_episode_in_the_file_was_looked_at(tmp_path):
    first, second = tmp_path / "attempts.csv", tmp_path / "attempts_1.csv"
    first.write_text(
        f"{HEADER}\n3,0,10,12,15,8.0,2.0,yes,\n3,1,40,44,50,9.0,1.0,yes,1\n7,0,20,22,25,6.0,3.0,no, \n"
    )
    second.write_text(f"{HEADER}\n9,0,5,6,8,7.0,1.0,yes,Y\n")
    assert la.read_marks([first, second]) == {3: 44, 7: None, 9: 6}


def test_a_mark_finds_its_try_by_frame_and_overrides_the_rule():
    arms = [
        {"frames": [10, 12, 15], "start_s": 0.7, "largest_push_z": 9.0, "snap_pct": 0.0},
        {"frames": [40, 44, 50], "start_s": 2.7, "largest_push_z": 8.0, "snap_pct": 30.0},
    ]
    assert la.match_mark(arms, [0, 1], 44) == 1
    assert la.match_mark(arms, [0, 1], 20) == 0  # 5 frames after try 0
    assert la.match_mark(arms, [0, 1], 90) is None  # over a second from both
    got = la.choose(arms, [0, 1], None, "last_before_pull", {}, 3)
    assert (got["success_by"], got["success_of"], got["mark"]) == ("last_before_pull", 1, None)
    assert got["rule_picks"] == {
        "last_before_pull": 1,
        "last": 1,
        "first": 0,
        "hardest": 0,
        "snap": 1,
    }
    got = la.choose(arms, [0, 1], None, "last_before_pull", {3: 12}, 3)
    assert (got["success_by"], got["success_of"], got["mark"]) == (
        "marks",
        0,
        {"frame": 12, "of": 0},
    )
    got = la.choose(arms, [0, 1], None, "last_before_pull", {3: None}, 3)  # looked at: none worked
    assert (got["success_by"], got["success_of"]) == ("marks", None)


def test_a_mark_that_is_not_1_or_blank_and_two_marks_in_an_episode_are_errors(tmp_path):
    path = tmp_path / "attempts.csv"
    path.write_text(f"{HEADER}\n3,0,10,12,15,8.0,2.0,yes,maybe\n")
    with pytest.raises(ValueError, match="1 or blank"):
        la.read_marks([path])
    path.write_text(f"{HEADER}\n3,0,10,12,15,8.0,2.0,yes,1\n3,1,40,44,50,9.0,1.0,yes,1\n")
    with pytest.raises(ValueError, match="two tries"):
        la.read_marks([path])


def _try(start, push, snapped):
    return {
        "start_s": start,
        "largest_push_z": push,
        "snap_pct": 30.0 if snapped else 0.0,
        "snapped": snapped,
        "skins_of": 0,
        "centroid": {"left": [2.0, 4.0], "right": None},
    }


def test_the_tries_that_worked_are_set_against_those_that_failed_before_them():
    reports = [
        {  # try 1 worked: try 0 failed before it, try 2 came after it
            "arm_presses": [_try(1.0, 5.0, False), _try(2.0, 9.0, True), _try(3.0, 7.0, False)],
            "attempts": {"tries": [0, 1, 2], "success_of": 1, "mark": {"frame": 30, "of": 1}},
        },
        {  # marked as none worked: its try failed
            "arm_presses": [_try(1.0, 4.0, False)],
            "attempts": {"tries": [0], "success_of": None, "mark": {"frame": None, "of": None}},
        },
        {  # the mark is no try now: left out
            "arm_presses": [_try(1.0, 30.0, True)],
            "attempts": {"tries": [0], "success_of": None, "mark": {"frame": 99, "of": None}},
        },
    ]
    got = la.worked_vs_failed(reports)
    w, f = got["worked"], got["failed"]
    assert (w["n"], w["snapped"], f["n"], f["snapped"], f["skins_saw"]) == (1, 1, 2, 0, 2)
    assert w["largest_push_z"]["median"] == 9.0
    assert f["largest_push_z"]["median"] == pytest.approx(4.5)
    assert f["left_row"]["median"] == 2.0 and f["right_row"] == {"n": 0}
