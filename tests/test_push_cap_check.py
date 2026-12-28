"""crisp_gym/scripts/push_cap_check.py: what a push cap would have touched in a recording.

Checked on hand-made frames whose answer is known: the failed and the worked
try of tests/test_latch_backoff.py, with a command that leads the fingertips
30 mm in the failed try, 45 mm at the worked try's hardest push and 80 mm
after it; 25 mm of lead with no contact on the way in; 35 mm at a contact with
the gripper open, which is no try. Pinned: each try's largest lead before its
hardest push; the frames split into the tries, other contact and no contact;
the line through push against lead and the push per band of lead; per cap
lead, the push the line gives and what the cap would have touched; the lead
the line gives for a force. Then once on latch_presses' fake Franka dataset
(tests/test_latch_presses.py), whose command leads by push / 400 N/m along the
fingertips and by 20 mm for 0.4 s of free motion.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import latch_attempts as la  # noqa: E402
import latch_backoff as lb  # noqa: E402
import latch_presses as lp  # noqa: E402
import push_cap_check as pc  # noqa: E402
from test_latch_presses import ONE_BLOCK, _write  # noqa: E402

FPS = 15.0
ARGS = argparse.Namespace(
    push_n=2.0, press_n=5.0, merge_s=0.3, min_s=0.1, near_mm=40.0, rule="last_before_pull"
)


def _frames():
    """60 frames at 15 fps; the TCP z along base +x, the TCP still at 0; the command leads it.

    Pushes as in test_latch_backoff: a failed try on frames 10-19 (hardest 15),
    a try that worked on 36-45 (hardest 42); in the failed try the joint torques
    feel no contact on frame 13 (0.5 N), which stays the try's. No push, 25 mm of
    lead on 3-6; a 10 N contact with the gripper open, 35 mm of lead, on 25-27.
    """
    n = 60
    push, lead = np.zeros(n), np.zeros(n)
    push[10:20] = [3, 6, 10, 0.5, 19, 20, 19, 18.5, 12, 4]
    lead[10:20] = [5, 10, 20, 25, 30, 28, 26, 24, 10, 5]
    push[36:46] = [3, 6, 9, 12, 10, 14, 16, 12, 6, 3]
    lead[36:46] = [5, 10, 15, 25, 30, 40, 45, 80, 20, 5]  # 80 after the hardest push
    lead[3:7] = 25.0
    push[25:28], lead[25:28] = 10.0, 35.0
    closed = np.ones(n, dtype=bool)
    closed[25:28] = False
    rot = np.tile([0.0, 0.0, 1.0, 0.0, 1.0, 0.0], (n, 1))
    pose = np.c_[np.zeros((n, 3)), rot]
    return {
        "t": (np.arange(n) * 1e9 / FPS).astype(np.int64),
        "frame": np.arange(n) + 100,
        "pose": pose,
        "cmd": np.c_[lead / 1e3, np.zeros((n, 2)), rot],
        "closed": closed,
        "arm": np.abs(push) > 1.0,
        "good": np.ones(n, dtype=bool),
        "push": np.c_[np.zeros((n, 2)), push],
    }


def _episode(marks=None):
    fr = _frames()
    arms = la.arm_presses(fr, FPS, ARGS)
    marks = {0: 142} if marks is None else marks
    att = lb.find_tries(arms, la.pulls(fr, FPS, ARGS), None, ARGS, marks, 0)
    return pc.episode_numbers(0, fr, arms, att)


def test_each_try_gets_its_largest_lead_before_its_hardest_push():
    e = _episode()
    assert e["labelled_by"] == "marks"
    failed, worked = e["tries"]
    assert (failed["label"], worked["label"]) == ("failed", "worked")
    assert failed["frames"] == [110, 115, 119] and worked["frames"] == [136, 142, 145]
    assert failed["largest_lead_mm"] == pytest.approx(30.0)
    assert failed["lead_at_hardest_mm"] == pytest.approx(28.0)
    assert worked["largest_lead_mm"] == pytest.approx(45.0)  # not the 80 mm after it
    assert worked["largest_push_z"] == pytest.approx(16.0)


def test_unlabelled_tries_keep_their_numbers_without_a_label():
    e = _episode(marks={})  # two tries, no mark: neither is counted as worked or failed
    assert e["labelled_by"] == "more tries, no mark"
    assert [t["label"] for t in e["tries"]] == [None, None]
    assert [t["largest_lead_mm"] for t in e["tries"]] == pytest.approx([30.0, 45.0])


def test_the_frames_split_into_the_tries_other_contact_and_no_contact():
    e = _episode()
    assert len(e["latch_lead"]) == 20  # frames 10-19 and 36-45
    assert e["latch_lead"][:3] == pytest.approx([5.0, 10.0, 20.0])
    assert e["latch_push"][:3] == pytest.approx([3.0, 6.0, 10.0])
    assert e["other_lead"] == pytest.approx([35.0, 35.0, 35.0])  # the gripper open
    assert len(e["free_lead"]) == 60 - 20 - 3  # not frame 13: a dip inside a try
    assert np.sort(e["free_lead"])[-4:] == pytest.approx([25.0] * 4)
    assert np.count_nonzero(e["free_lead"]) == 4


def test_a_line_through_push_against_lead():
    lead = np.array([0.0, 10.0, 20.0, 40.0, 60.0])
    fit = pc.line(lead, 0.26 * lead + 3.0)
    assert fit["frames"] == 5 and fit["spearman"] == pytest.approx(1.0)
    assert fit["n_per_m"] == pytest.approx(260.0) and fit["at_zero_n"] == pytest.approx(3.0)
    assert fit["off_line"]["p90"] == pytest.approx(0.0, abs=1e-9)
    nan = pc.line(np.array([1.0, np.nan, 3.0, 4.0]), np.array([2.0, 5.0, np.nan, 8.0]))
    assert nan["frames"] == 2 and nan["n_per_m"] is None  # under 3 frames with both
    assert pc.lead_for(fit, 20.0) == pytest.approx((20.0 - 3.0) / 260.0 * 1e3)
    assert pc.lead_for({"n_per_m": -5.0, "at_zero_n": 0.0}, 20.0) is None
    assert pc.lead_for({"n_per_m": None, "at_zero_n": None}, 20.0) is None


def test_the_push_per_band_of_lead():
    lead = np.array([-5.0, 2.0, 8.0, 12.0, 25.0, 31.0, 90.0])
    push = np.array([0.0, 1.0, 3.0, 5.0, 9.0, 11.0, 30.0])
    out = pc.bands(lead, push, width_mm=10.0, top_mm=30.0)
    assert [(b["from_mm"], b["to_mm"]) for b in out] == [
        (0.0, 10.0),
        (10.0, 20.0),
        (20.0, 30.0),
        (30.0, None),
    ]
    assert [b["push"]["n"] for b in out] == [2, 1, 1, 2]  # a lead behind the TCP is left out
    assert out[0]["push"]["median"] == pytest.approx(2.0)
    assert out[3]["push"]["max"] == pytest.approx(30.0)


def test_what_a_cap_at_each_lead_would_have_touched():
    e = _episode()
    rows = pc.caps([e], [10.0, 20.0, 30.0, 40.0, 50.0], {"n_per_m": 400.0, "at_zero_n": 0.0})
    assert [r["push_n"] for r in rows] == pytest.approx([4.0, 8.0, 12.0, 16.0, 20.0])
    assert [r["no_contact"]["over"] for r in rows] == [4, 4, 0, 0, 0]
    assert {r["no_contact"]["of"] for r in rows} == {37}
    assert [r["other_contact"]["over"] for r in rows] == [3, 3, 3, 0, 0]
    assert [r["worked"]["over"] for r in rows] == [1, 1, 1, 1, 0]
    assert [r["failed"]["over"] for r in rows] == [1, 1, 0, 0, 0]  # 30 mm is not over 30
    assert {(r["worked"]["of"], r["failed"]["of"]) for r in rows} == {(1, 1)}
    none = pc.caps([e], [10.0], {"n_per_m": None, "at_zero_n": None})
    assert none[0]["push_n"] is None


def test_the_tries_are_found_with_sheet_27s_settings():
    ours, theirs = pc.build_parser(), lp.build_parser()
    for name in ("push_n", "press_n", "merge_s", "min_s", "near_mm", "block_gap_s"):
        assert ours.get_default(name) == theirs.get_default(name), name


MARKS = (
    "episode,try,start_frame,hardest_frame,end_frame,largest_push_n,from_latch_mm,"
    "skins_saw,success\n0,0,11,13,16,5.8,0.0,yes,\n0,1,24,31,41,19.5,0.0,yes,1\n"
)


@pytest.fixture(scope="module")
def marked(tmp_path_factory):
    """latch_presses' fake Franka set: episode 0 fails a 6 N try, then presses the latch."""
    root = _write(tmp_path_factory.mktemp("pushcap"), starts=ONE_BLOCK, shifted=(), retry=(0,))
    marks = root / "attempts.csv"
    marks.write_text(MARKS)
    return root, marks


def test_the_report_on_a_marked_recording(marked, capsys):
    root, marks = marked
    out = root / "push_cap.json"
    argv = [str(root), "--success", str(marks), "--leads", "10", "30", "60", "--json", str(out)]
    assert pc.main(argv) == 0
    text = capsys.readouterr().out
    got = json.loads(out.read_text())
    fit = got["line"]
    assert fit["n_per_m"] == pytest.approx(400.0, rel=0.02)  # the fake command's K
    assert fit["at_zero_n"] == pytest.approx(0.0, abs=0.3)
    rows = {r["lead_mm"]: r for r in got["caps"]}
    # the latch press: 19.5-22.5 N at its hardest frame, 49-56 mm of lead; the failed try 15 mm
    assert (rows[30.0]["worked"]["over"], rows[30.0]["worked"]["of"]) == (4, 4)
    assert rows[60.0]["worked"]["over"] == 0
    assert (rows[10.0]["failed"]["over"], rows[30.0]["failed"]["over"]) == (1, 0)
    # 20 mm of teleop lag on frames 5-10 of each episode, nothing touched
    assert (rows[10.0]["no_contact"]["over"], rows[30.0]["no_contact"]["over"]) == (24, 0)
    # episode 1 touches something with the gripper open: 10 N, 25 mm, frames 12-14
    assert (rows[10.0]["other_contact"]["over"], rows[30.0]["other_contact"]["over"]) == (3, 0)
    tries = {(t["episode"], t["try"]): t for t in got["tries"]}
    assert tries[(0, 0)]["label"] == "failed" and tries[(0, 1)]["label"] == "worked"
    assert tries[(0, 1)]["largest_lead_mm"] == pytest.approx(19.54 / 400 * 1e3, abs=0.2)
    assert "a line through them: 400 N/m" in text
    assert "the lead the line gives for 20 N: 50 mm" in text
    assert "cap 30 mm" in text and "worked: 4 of 4" in text


def test_a_recording_without_joint_torques_is_refused(tmp_path):
    root = _write(tmp_path / "plain", starts=ONE_BLOCK, shifted=(), torques=False)
    marks = tmp_path / "attempts.csv"
    marks.write_text(MARKS)
    with pytest.raises(SystemExit, match="joint torques"):
        pc.main([str(root), "--success", str(marks)])


def test_a_recording_without_the_command_is_refused(tmp_path):
    root = _write(tmp_path / "nocmd", starts=ONE_BLOCK, shifted=())
    data = root / "data" / "chunk-000" / "file-000.parquet"
    pd.read_parquet(data).drop(columns=["extra.target_cartesian"]).to_parquet(data, index=False)
    info = json.loads((root / "meta" / "info.json").read_text())
    del info["features"]["extra.target_cartesian"]
    (root / "meta" / "info.json").write_text(json.dumps(info))
    marks = tmp_path / "attempts.csv"
    marks.write_text(MARKS)
    with pytest.raises(SystemExit, match="command"):
        pc.main([str(root), "--success", str(marks)])
