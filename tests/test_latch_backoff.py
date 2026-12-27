"""crisp_gym/scripts/latch_backoff.py: how the operators backed off at the latch.

Checked on hand-made frames whose answer is known: a failed try pushing over
18 N on four frames without moving, pulled back 12 mm, then a try that moved
5 mm once its push reached 9 N. Pinned: each try's longest stretch over the
limit, the time from its hardest push to its end, how far the TCP went back
before the next try and when that try began; the labels from the marks
(worked, failed before it, after it) or from an episode's single try; where
the back-off rule fires; the rule chosen, ties to the lower force, then the
lower travel; each episode left out scored with the rule chosen on the others.
Then once on latch_presses' fake Franka dataset (tests/test_latch_presses.py):
episode 0 fails a 6 N try before the latch press, which is marked.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import latch_attempts as la  # noqa: E402
import latch_backoff as lb  # noqa: E402
import latch_presses as lp  # noqa: E402
from test_latch_presses import DROPPED, ONE_BLOCK, _write  # noqa: E402

FPS = 15.0
FORCES, TRAVELS = [6.0, 8.0, 10.0, 20.0, 25.0], [0.5, 1.0, 3.0]
ARGS = argparse.Namespace(
    push_n=2.0,
    press_n=5.0,
    merge_s=0.3,
    min_s=0.1,
    near_mm=40.0,
    rule="last_before_pull",
    limit_n=18.0,
    limit_s=0.5,
    forces=FORCES,
    travels=TRAVELS,
)
F = {v: k for k, v in enumerate(FORCES)}
D = {v: k for k, v in enumerate(TRAVELS)}


def _fr(push_z, x_mm):
    """Frames 100, 101, ... at 15 fps, the gripper closed; the TCP z along base +x, at x_mm."""
    n = len(push_z)
    rot = np.tile([0.0, 0.0, 1.0, 0.0, 1.0, 0.0], (n, 1))
    return {
        "t": (np.arange(n) * 1e9 / FPS).astype(np.int64),
        "frame": np.arange(n) + 100,
        "pose": np.c_[np.asarray(x_mm, dtype=float) / 1e3, np.zeros((n, 2)), rot],
        "cmd": None,
        "closed": np.ones(n, dtype=bool),
        "arm": np.abs(push_z) > 1.0,
        "good": np.ones(n, dtype=bool),
        "push": np.c_[np.zeros((n, 2)), push_z],
    }


def _retried():
    """A failed try (frames 10-19, over 18 N on 14-17, hardest 15, no travel), pulled back
    12 mm, then a try (frames 36-45, hardest 42) that moved 5 mm once its push reached 9 N."""
    push, x = np.zeros(60), np.zeros(60)
    push[10:20] = [3, 6, 10, 14, 19, 20, 19, 18.5, 12, 4]
    x[22:34] = [-2, -5, -8, -11, -12, -12, -10, -8, -6, -4, -2, 0]
    push[36:46] = [3, 6, 9, 12, 10, 14, 16, 12, 6, 3]
    x[38], x[39], x[40:] = 1.0, 3.0, 5.0
    return _fr(push, x)


def _episode(fr, marks):
    arms = la.arm_presses(fr, FPS, ARGS)
    att = lb.find_tries(arms, la.pulls(fr, FPS, ARGS), None, ARGS, marks, 0)
    return lb.episode_backoff(0, fr, arms, att, ARGS, FPS)


def test_each_try_gets_its_time_over_the_limit_its_ease_its_pull_back_and_the_next_try():
    e = _episode(_retried(), {0: 142})
    assert e["labelled_by"] == "marks"
    failed, worked = e["tries"]
    assert (failed["label"], worked["label"]) == ("failed", "worked")
    assert failed["frames"] == [110, 115, 119] and worked["frames"] == [136, 142, 145]
    assert failed["over_s"] == pytest.approx(4 / FPS)  # frames 14-17
    assert failed["ease_s"] == pytest.approx(4 / FPS)  # hardest at 15, last over 2 N at 19
    assert failed["pullback_mm"] == pytest.approx(12.0)
    assert failed["next_try_s"] == pytest.approx(17 / FPS)  # from frame 19 to 36
    assert worked["over_s"] == 0.0 and worked["travel_mm"] == pytest.approx(5.0)
    assert worked["ease_s"] == pytest.approx(3 / FPS)
    assert worked["pullback_mm"] is None and worked["next_try_s"] is None


def test_the_rule_fires_once_the_push_reaches_f_while_the_tcp_has_moved_under_d():
    failed, worked = _episode(_retried(), {0: 142})["tries"]
    f, w = failed["fire_s"], worked["fire_s"]
    assert f[F[10.0], D[1.0]] == pytest.approx(-3 / FPS)  # frame 12, 3 before the hardest
    assert f[F[20.0], D[0.5]] == pytest.approx(0.0)
    assert np.isnan(f[F[25.0]]).all()  # it never pushed 25 N
    assert w[F[6.0], D[0.5]] == pytest.approx(-5 / FPS)  # 6 N at frame 37, not moved yet
    assert np.isnan(w[F[8.0], D[0.5]]) and w[F[8.0], D[1.0]] == pytest.approx(-4 / FPS)
    assert np.isnan(w[F[10.0], D[1.0]]) and w[F[10.0], D[3.0]] == pytest.approx(-3 / FPS)


def test_the_labels_come_from_the_marks_or_from_a_single_try():
    arms = [{"start_s": float(s)} for s in range(4)]

    def att(tries, of, frame="unmarked"):
        mark = None if frame == "unmarked" else {"frame": frame, "of": of}
        return {"tries": tries, "success_of": of, "mark": mark}

    four = {0: "failed", 1: "failed", 2: "worked", 3: "after"}
    assert lb.label_tries(att([0, 1, 2, 3], 2, 150), arms) == ("marks", four)
    assert lb.label_tries(att([0, 1], None, None), arms) == ("marks", {0: "failed", 1: "failed"})
    assert lb.label_tries(att([1], 1), arms) == ("one try", {1: "worked"})
    assert lb.label_tries(att([0, 1], 1), arms) == ("more tries, no mark", {})
    assert lb.label_tries(att([0, 1], None, 150), arms) == ("the mark is no try now", {})
    assert lb.label_tries(att([], None), arms) == ("no try", {})


def test_the_rule_catches_most_failed_tries_less_the_share_of_worked_ones_it_stops():
    tries = _episode(_retried(), {0: 142})["tries"]
    rule = lb.the_rule(tries, FORCES, TRAVELS)
    # 6 N stops both tries (score 0); 8 N under 0.5 mm stops only the failed one, and so
    # do higher forces: ties go to the lower force, then the lower travel
    assert (rule["force_n"], rule["travel_mm"]) == (8.0, 0.5)
    assert (rule["hits"], rule["failed"], rule["alarms"], rule["worked"]) == (1, 1, 0, 1)
    assert rule["score"] == pytest.approx(1.0)  # all failed caught, no worked one stopped
    assert rule["before_hardest_s"]["median"] == pytest.approx(3 / FPS)  # frame 12, 10 N
    assert rule["their_hardest_n"]["median"] == pytest.approx(20.0)


def _rec(ep, label, fires_upto, forces=(5.0, 10.0, 15.0)):
    """A try whose rule fires 0.1 s before its hardest push at each force up to fires_upto."""
    fire = np.array([[-0.1 if f <= fires_upto else np.nan] for f in forces])
    return {"episode": ep, "label": label, "fire_s": fire, "largest_push_z": 20.0}


def test_each_episode_left_out_is_scored_with_the_rule_chosen_on_the_others():
    forces, travels = [5.0, 10.0, 15.0], [1.0]
    tries = [
        *(_rec(0, "failed", 10), _rec(0, "worked", 5)),
        *(_rec(1, "failed", 10), _rec(1, "worked", 5)),
        *(_rec(2, "worked", 10), _rec(2, "worked", 10)),
        *(_rec(3, "failed", 15), _rec(3, "worked", 5)),
        *(_rec(5, "failed", 15), _rec(5, "worked", 5), _rec(5, "after", 15)),
    ]
    rule = lb.the_rule(tries, forces, travels)
    assert (rule["force_n"], rule["hits"], rule["failed"], rule["alarms"], rule["worked"]) == (
        10.0,
        4,
        4,
        2,
        6,
    )
    out = lb.leave_one_out(tries, forces, travels)
    # without episode 0 or 1, 15 N scores higher (2 of 3 caught, none stopped) and misses theirs
    assert (out["hits"], out["failed"], out["alarms"], out["worked"]) == (2, 4, 2, 6)
    assert out["choices"] == {"10 N, 1 mm": 3, "15 N, 1 mm": 2}
    assert rule["score"] == pytest.approx(4 / 4 - 2 / 6)
    assert out["score"] == pytest.approx(2 / 4 - 2 / 6)


def test_the_tries_are_found_with_sheet_27s_settings():
    ours, theirs = lb.build_parser(), lp.build_parser()
    for name in ("push_n", "press_n", "merge_s", "min_s", "near_mm", "block_gap_s"):
        assert ours.get_default(name) == theirs.get_default(name), name


@pytest.fixture(scope="module")
def marked(tmp_path_factory):
    """latch_presses' fake Franka set: episode 0 fails a 6 N try, then presses the latch."""
    root = _write(tmp_path_factory.mktemp("backoff"), starts=ONE_BLOCK, shifted=(), retry=(0,))
    marks = root / "attempts.csv"
    marks.write_text(
        "episode,try,start_frame,hardest_frame,end_frame,largest_push_n,from_latch_mm,"
        "skins_saw,success\n0,0,11,13,16,5.8,0.0,yes,\n0,1,24,31,41,19.5,0.0,yes,1\n"
    )
    return root, marks


def test_the_report_on_a_marked_recording(marked, capsys):
    root, marks = marked
    out = root / "backoff.json"
    assert lb.main([str(root), "--success", str(marks), "--json", str(out), "--show", "0"]) == 0
    text = capsys.readouterr().out
    got = json.loads(out.read_text())
    eps = {e["episode"]: e for e in got["episodes"]}
    assert [eps[k]["labelled_by"] for k in range(4)] == ["marks", "one try", "one try", "one try"]
    failed, worked = eps[0]["tries"]
    assert (failed["label"], worked["label"]) == ("failed", "worked")
    assert failed["largest_push_z"] == pytest.approx(6.0 * np.sin(np.pi * 5 / 12), abs=1e-3)
    assert failed["over_s"] == 0.0 and failed["pullback_mm"] == pytest.approx(0.0, abs=1e-6)
    assert failed["next_try_s"] > 0.0
    assert worked["over_s"] == pytest.approx(1 / FPS)  # 19.5 N on frame 31 only
    # over 18 N on frames 30-31 in episodes 1-3; episode 2's frame 30 has no time
    assert DROPPED == 30
    over = [eps[k]["tries"][0]["over_s"] for k in (1, 2, 3)]
    assert over == pytest.approx([2 / FPS, 1 / FPS, 2 / FPS])
    s = got["summary"]
    assert (s["tries"]["worked"]["n"], s["tries"]["failed"]["n"]) == (4, 1)
    assert s["tries"]["worked"]["over_limit"] == 0
    assert "labelled: 1 by your marks, 3 with one try" in text
    assert "over 18 N for more than 0.5 s (the simulation's bar): worked 0 of 4" in text
    assert "episode 0 (by your marks)" in text and "try 0 failed: frames" in text
    # nothing moves in this recording: no F and D tell the tries apart
    assert "score +0.00" in text


def test_a_recording_without_joint_torques_is_refused(tmp_path):
    root = _write(tmp_path / "plain", starts=ONE_BLOCK, shifted=(), torques=False)
    marks = tmp_path / "attempts.csv"
    marks.write_text("episode,hardest_frame,success\n")
    with pytest.raises(SystemExit, match="joint torques"):
        lb.main([str(root), "--success", str(marks)])
