"""crisp_gym/scripts/addon_replay.py: the live rule over recorded frames, and what they tell of it.

Checked on made-up episodes with known answers. Pinned: the rule starts afresh
in every episode and sees what the robot would see, the last command from where
the fingertips are now; where the slow forward move would have started is told
from where the press that worked began, in front of it and beside it, and apart
from one that starts once the handle is out; for each press how long the push
would have waited after the touch, whether its 2 s would have been enough, and
a press the skins did not feel; how far the operators' command had gone before
the picture saw the handle out, with the pictures' lag taken off; a press seen
out too early tells nothing of that; the lines name the episodes.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_live as lv  # noqa: E402
import addon_replay as rp  # noqa: E402

RULE = lv.Rule()
FRAMES = 100
START, HARDEST, LET_GO = 60, 70, 76  # the press that worked
TILT = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # the fingertips along +x


def _episode(e, stop=None, felt=True, before=2, seen=80):
    """One recording: in at 4 mm a frame, a stop at `stop` mm (in front, beside), the press.

    The skins feel the press from `before` frames before its start; the picture
    reads the handle out from frame `seen` on.
    """
    along = np.minimum(-4.0 * (START - np.arange(FRAMES)), 0.0)  # at the latch from START on
    beside = np.zeros(FRAMES)
    if stop:
        k = START - 15  # stands there from frame k - 20 to k, then goes to the latch
        along[: k - 20] = -4.0 * (k - 20 - np.arange(k - 20)) - stop[0]
        along[k - 20 : k], beside[k - 20 : k] = -stop[0], stop[1]
        along[k:START] = np.linspace(-stop[0], 0, 15)
        beside[k:START] = np.linspace(stop[1], 0, 15)
    pos = np.c_[np.zeros(FRAMES), beside, along] @ TILT.T
    touch = np.zeros(FRAMES, bool)
    touch[START - before : LET_GO + 3] = felt
    prob = np.where(np.arange(FRAMES)[:, None] < seen, [0.1, 0.9, 0.0], [0.0, 0.05, 0.95])
    asked = np.zeros((FRAMES, 3))
    asked[START - before : HARDEST + 1, 2] = 2.0 * np.arange(1, HARDEST - START + before + 2)
    which = np.full(FRAMES, -1)
    which[START - before if felt else START : HARDEST + 1] = e
    opened = {"start": START, "hardest": HARDEST, "let_go": LET_GO, "misses": 0}
    nxt = np.minimum(np.arange(FRAMES) + 1, FRAMES - 1)
    data = {
        "episode": np.full(FRAMES, e),
        "frame": np.arange(FRAMES),
        "pos_mm": pos,
        "rot": np.tile(TILT, (FRAMES, 1, 1)),
        "plan": (pos[nxt] - pos) @ TILT,
        "touch": touch,
        "asked": asked,
        "try": which,
    }
    return prob, data, opened


def _join(*episodes):
    """(the readings, the data) of several recordings, one after the other."""
    probs, datas, presses = zip(*episodes, strict=True)
    data = {k: np.concatenate([d[k] for d in datas]) for k in datas[0]}
    data["fps"] = 15.0
    data["opened"] = [
        {
            "episode": int(d["episode"][0]),
            **{k: v + i * FRAMES if k != "misses" else v for k, v in p.items()},
        }
        for i, (d, p) in enumerate(zip(datas, presses, strict=True))
    ]
    return np.concatenate(probs), data


def _all(*episodes, rule=RULE):
    """What the replay says of these recordings."""
    prob, data = _join(*episodes)
    act = rp.acts(prob, data, rule)
    return act, rp.told(act, prob, data, rule)


# ---- the rule over the frames ----


def test_the_push_runs_in_the_press_and_starts_afresh_in_every_episode():
    act, _ = _all(_episode(0), _episode(1))
    for a in (act[:FRAMES], act[FRAMES:]):
        assert (a[: START - 2] == lv.NOTHING).all()  # the arm never stood still before it
        assert (a[START - 2 : LET_GO + 3] == lv.PUSH).all()
        assert (a[84:] == lv.NOTHING).all()  # out after five sure readings, nothing touched


def test_what_the_arm_went_by_itself_does_not_count_to_the_slow_move():
    # it stands, the move starts, then the arm comes in by itself over 40 mm: no giving up
    act, r = _all(_episode(0, stop=(40.0, 0.0)))
    k = START - 15
    assert (act[k - 5 : START - 2] == lv.FORWARD).all()  # it stood from k - 20 on
    assert (act[START - 2 : LET_GO] == lv.PUSH).all()
    assert r["presses"][0]["wait_s"] == 0.0


# ---- where the slow forward move would have started ----


def test_the_slow_moves_start_is_told_from_where_the_press_that_worked_began():
    _, r = _all(_episode(0, stop=(12.0, 5.0)), _episode(1), _episode(2, stop=(20.0, 13.0)))
    assert [m["episode"] for m in r["moves"]] == [0, 2]
    got = [(m["when"], m["in_front_mm"], m["beside_mm"]) for m in r["moves"]]
    assert got[0] == ("before", pytest.approx(12.0), pytest.approx(5.0))
    assert got[1] == ("before", pytest.approx(20.0), pytest.approx(13.0))
    text = "\n".join(rp.describe(r))
    assert "the slow move starts 2 times before that press, in 2 episodes" in text
    assert "over 10 mm beside: 1 (episode 2)" in text


def test_a_move_once_the_handle_is_out_is_told_apart():
    prob, data, opened = _episode(0, seen=FRAMES + 1)  # the picture never sees it
    _, r = _all((prob, data, opened))
    assert [m["when"] for m in r["moves"]] == ["after"]
    text = "\n".join(rp.describe(r))
    assert "during the press: 0; after the let-go: 1 (episode 0)" in text


# ---- the presses ----


def test_each_press_tells_when_the_push_would_have_begun():
    late = _episode(1)
    late[0][: START + 1] = [0.9, 0.1, 0.0]  # the picture says "on the way" until then
    never = _episode(2)
    never[0][: LET_GO + 5] = [0.9, 0.1, 0.0]
    unfelt = _episode(3, felt=False)
    _, r = _all(_episode(0), late, never, unfelt)
    assert [p["wait_s"] for p in r["presses"]] == [0.0, pytest.approx(3 / 15), None, None]
    assert [p["felt"] for p in r["presses"]] == [True, True, True, False]
    text = "\n".join(rp.describe(r))
    assert "begins in 2 of the 4 presses that opened the latch; not in 1 (episode 2)" in text
    assert "the skins did not feel 1 (episode 3)" in text
    assert "during the press: 1 (episode 3)" in text  # still, at the latch, nothing felt


def test_a_press_longer_than_the_pushs_2_s_is_told():
    _, r = _all(_episode(0), _episode(1, before=25))
    assert [p["to_hardest_s"] for p in r["presses"]] == [pytest.approx(0.8), pytest.approx(35 / 15)]
    assert "later than the push's 2 s in 1 (episode 1)" in "\n".join(rp.describe(r))


def test_how_far_the_command_went_before_the_handle_was_seen_out():
    # it went 2, 4 ... 26 mm ahead up to the hardest push; the pictures lag 0.16 s: 2 frames
    seen = START + 5  # the first sure reading: the handle was out by frame 63 at the latest
    _, r = _all(_episode(0, seen=seen), _episode(1), _episode(2, seen=START - 9))
    ahead = [(p["ahead_mm"], p["ahead_seen_mm"]) for p in r["presses"]]
    assert ahead[0] == (pytest.approx(26.0), pytest.approx(12.0))
    assert ahead[1] == (pytest.approx(26.0), pytest.approx(26.0))
    assert ahead[2] == (pytest.approx(26.0), None)  # seen before the press: a wrong reading
    text = "\n".join(rp.describe(r))
    assert "within 20 mm ahead in 0 of 3 presses" in text  # up to the hardest push
    assert "saw the handle out in 1 of 2" in text


def test_the_numbers_can_go_into_the_json():
    import json

    _, r = _all(_episode(0, stop=(12.0, 5.0)), _episode(1, felt=False))
    assert json.loads(json.dumps(r)) == r
    assert all(len(line) <= 100 for line in rp.describe(r))


def test_no_move_and_no_reading_leave_the_lines_whole():
    prob, data, opened = _episode(0)
    prob[:] = np.nan  # a video without pictures
    _, r = _all((prob, data, opened))
    text = "\n".join(rp.describe(r))
    assert "begins in 0 of the 1 presses" in text
    assert "starts 0 times before that press, in 0 episodes" in text
    assert "its push begins, s after the touch" in text
