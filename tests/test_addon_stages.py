"""crisp_gym/scripts/addon_stages.py: the stages of opening the latch, and how they are followed live.

Checked on small made-up episodes with known answers. Pinned: a frame is at the
latch from `near_mm` before a try and through a missed one, on the way before
that, and the handle is out only once the try that worked is over; from the
start of that try to its let-go, and in a belt round `near_mm`, no stage is
claimed; after a miss the way back counts as on the way; a push after the
handle came out does not put it back in; an episode without a try that worked
has no stages; the pictures to learn from cover every stage of every episode;
how far the command went counts per try, up to its hardest push; "handle out"
needs five sure readings in a row, holds until the episode ends and starts
afresh in the next; it counts as too early if those readings began before the
press that worked, however often they are right, and is told apart where a
miss came first.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_stages as st  # noqa: E402

NEAR, SETTLE = 30.0, 3


def _episode(e, along, tries, worked):
    """(the report's entry, its columns): the TCP `along` mm on its way, tries (start, k, end)."""
    n = len(along)
    presses = [{"frames": list(t)} for t in tries]
    of = {"tries": list(range(len(tries))), "success_of": worked}
    cols = {
        "episode": np.full(n, e),
        "frame": np.arange(n),
        "pos_mm": np.c_[np.asarray(along, float), np.full(n, -120.0), np.full(n, 400.0)],
    }
    return {"episode": e, "attempts": of, "arm_presses": presses}, cols


def _join(*episodes):
    report = {"episodes": [r for r, _ in episodes]}
    return report, {k: np.concatenate([c[k] for _, c in episodes]) for k in episodes[0][1]}


def _straight(e=0, worked=0):
    """In at 2 mm a frame, at the latch from frame 50 on, one try."""
    return _episode(e, np.minimum(np.arange(100) * 2.0, 100.0), [(50, 56, 62)], worked)


# ---- what the recordings say ----


def test_one_press_goes_from_on_the_way_to_at_the_latch_to_handle_out():
    report, data = _join(_straight())
    stage, opened = st.label(report, data, NEAR, SETTLE)
    assert (stage[:28] == st.AWAY).all()  # over 45 mm off
    assert (stage[28:35] == st.UNKNOWN).all()  # 45 to 30 mm: neither
    assert (stage[35:51] == st.AT).all()  # within 30 mm, to the first frame of the push
    assert (stage[51:66] == st.UNKNOWN).all()  # the handle comes out somewhere in here
    assert (stage[66:] == st.OUT).all()
    assert opened == [{"episode": 0, "start": 50, "hardest": 56, "let_go": 62, "misses": 0}]


def test_backing_off_after_a_miss_is_on_the_way_again():
    along = np.r_[np.arange(0, 100, 2.0), np.full(10, 100.0)]  # in, a miss at frames 50-59
    along = np.r_[along, np.arange(100, 40, -3.0), np.arange(40, 100, 3.0), np.full(40, 100.0)]
    report, data = _join(_episode(0, along, [(50, 54, 59), (101, 106, 110)], worked=1))
    stage, opened = st.label(report, data, NEAR, SETTLE)
    assert (stage[50:60] == st.AT).all()  # the miss: at the latch, the handle still in
    assert (stage[78:83] == st.AWAY).all()  # 60 mm back
    assert (stage[92:102] == st.AT).all()
    assert (stage[102:114] == st.UNKNOWN).all()
    assert (stage[114:] == st.OUT).all()
    assert not (stage[:107] == st.OUT).any()
    assert opened[0]["hardest"] == 106
    assert opened[0]["misses"] == 1


def test_a_miss_far_beside_is_at_the_latch_too():
    along = np.r_[
        np.linspace(0, 50, 30), np.full(10, 50), np.linspace(50, 100, 20), np.full(40, 100)
    ]
    report, data = _join(_episode(0, along, [(30, 33, 38), (60, 66, 72)], worked=1))
    stage, _ = st.label(report, data, NEAR, SETTLE)
    assert (stage[30:39] == st.AT).all()  # 50 mm from where the press that worked began


def test_a_push_after_the_handle_came_out_does_not_put_it_back_in():
    report, data = _join(
        _episode(0, np.minimum(np.arange(100) * 2.0, 100.0), [(50, 56, 60), (70, 74, 78)], 0)
    )
    stage, opened = st.label(report, data, NEAR, SETTLE)
    assert (stage[64:] == st.OUT).all()
    assert opened[0]["misses"] == 0  # the second push came after it, not before


def test_without_a_try_that_worked_an_episode_has_no_stages():
    none, no_arm = _episode(1, np.zeros(20), [], None), _episode(2, np.zeros(20), [], None)
    no_arm[0]["attempts"] = None  # recorded without joint torques
    report, data = _join(_straight(0), none, no_arm, _straight(3))
    stage, opened = st.label(report, data, NEAR, SETTLE)
    for e in (1, 2):
        assert (stage[data["episode"] == e] == st.UNKNOWN).all()
    assert [o["episode"] for o in opened] == [0, 3]
    assert opened[1]["hardest"] == 140 + 56  # rows of the whole dataset, not of the episode


def test_the_report_has_to_be_of_this_dataset():
    report, data = _join(_straight(0))
    report["episodes"][0]["episode"] = 7
    with pytest.raises(SystemExit, match="no episode 7"):
        st.label(report, data, NEAR, SETTLE)


def test_the_pictures_to_learn_from_cover_every_stage_of_every_episode():
    report, data = _join(_straight(0), _straight(4))
    stage, opened = st.label(report, data, NEAR, SETTLE)
    rows = st.pick(stage, data["episode"], opened, most=10)
    assert (np.diff(rows) > 0).all()  # in order, none twice
    assert (stage[rows] != st.UNKNOWN).all()
    for e in (0, 4):
        for s in (st.AWAY, st.AT, st.OUT):
            every = np.flatnonzero((data["episode"] == e) & (stage == s))
            got = rows[(data["episode"][rows] == e) & (stage[rows] == s)]
            assert 7 <= len(got) <= 10
            assert (got[0], got[-1]) == (every[0], every[-1])  # over all of it, both ends too
    few = st.pick(stage, data["episode"], opened, most=1000)
    np.testing.assert_array_equal(few, np.flatnonzero(stage != st.UNKNOWN))


def test_half_the_pictures_are_of_the_moments_next_to_the_press():
    along = np.minimum(np.arange(400) * 1.0, 250.0)
    report, data = _join(_episode(0, along, [(250, 256, 262)], 0))
    stage, opened = st.label(report, data, NEAR, SETTLE)
    rows = st.pick(stage, data["episode"], opened, most=20)
    for s, near in ((st.OUT, slice(None, 20)), (st.AWAY, slice(-20, None))):
        every, got = np.flatnonzero(stage == s), rows[stage[rows] == s]
        close = np.isin(got, every[near]).sum()
        assert len(every) > 100
        assert close >= 10 and len(got) - close >= 7


def test_how_far_the_command_went_is_told_per_try_up_to_its_hardest_push():
    along = np.zeros(60)
    tries = [(10, 14, 18), (21, 24, 30), (40, 44, 50)]
    report, data = _join(_episode(0, along, tries, 2), _episode(1, along, [(10, 14, 18)], 0))
    data["touch"] = np.zeros(120, bool)
    for on, off in ((7, 19), (20, 31), (38, 51), (67, 79)):
        data["touch"][on:off] = True
    lead = np.zeros(120)
    lead[[8, 12, 16]] = 9.0, 7.0, 30.0  # 16: after the hardest push
    lead[[20, 23]] = 4.0, 6.0
    lead[[36, 39, 44]] = 50.0, 11.0, 12.0  # 36: nothing touched yet
    lead[60 + 12] = 21.0
    which = st.rising(report, data, margin=5)
    want = np.full(120, -1)
    want[7:15], want[20:25], want[38:45], want[67:75] = 0, 1, 2, 3
    np.testing.assert_array_equal(which, want)
    far = np.array([9.0, 6.0, 12.0, 21.0, np.nan])
    np.testing.assert_array_equal(st.farthest(which, lead), far[want])


def test_a_push_after_the_handle_came_out_is_no_try_to_learn_from():
    report, data = _join(_episode(0, np.zeros(60), [(10, 14, 18), (30, 34, 38)], 0))
    data["touch"] = np.ones(60, bool)
    assert set(np.flatnonzero(st.rising(report, data, margin=3) >= 0)) == set(range(7, 15))


# ---- following it live ----

IN, SEEN_OUT = [0.1, 0.9, 0.0], [0.02, 0.03, 0.95]


def test_handle_out_needs_five_sure_readings_in_a_row_and_then_holds():
    live = st.Follower()
    for p in [SEEN_OUT] * 4 + [IN] + [SEEN_OUT] * 4:  # never five in a row
        assert live.step(p)[1] is False
    assert live.step(SEEN_OUT)[1] is True
    assert live.step(IN) == (False, True)  # out stays out, and nothing is at the latch any more
    live.reset()
    assert live.step(IN) == (True, False)


def test_a_reading_that_is_not_sure_does_not_count():
    live = st.Follower()
    for _ in range(20):  # likely out: not the switch, but no longer at the latch either
        assert live.step([0.1, 0.11, 0.79]) == (False, False)
    assert live.step([0.3, 0.4, 0.3]) == (True, False)
    assert live.step([0.6, 0.4, 0.0]) == (False, False)  # on the way


def test_every_episode_starts_with_the_handle_in():
    prob = np.array([SEEN_OUT] * 6 + [IN] * 3 + [SEEN_OUT] * 4 + [IN] * 2)
    episode = np.r_[np.zeros(9, int), np.ones(6, int)]
    at, out = st.follow(prob, episode)
    np.testing.assert_array_equal(np.flatnonzero(out), np.arange(4, 9))
    np.testing.assert_array_equal(np.flatnonzero(at), [13, 14])


# ---- how good the readings are ----


def _readings(stage):
    """Readings that say what the stage is; "at the latch" where it is unknown."""
    prob = np.full((len(stage), 3), 0.02)
    prob[np.arange(len(stage)), np.where(stage == st.UNKNOWN, st.AT, stage)] = 0.96
    return prob


def test_right_readings_switch_after_the_let_go():
    report, data = _join(_straight(0), _straight(1))
    stage, opened = st.label(report, data, NEAR, SETTLE)
    prob = _readings(stage)
    j = st.judge(prob, stage, opened, data, fps=10.0)
    assert j["right"] == {name: 1.0 for name in st.NAMES}
    assert j["episodes"] == 2
    assert (j["early"], j["never"]) == ([], [])
    # out from frame 66, five in a row by frame 70, eight frames after the let-go at 62
    assert j["late_s"] == {0: pytest.approx(0.8), 1: pytest.approx(0.8)}


def test_a_switch_whose_readings_began_before_the_press_is_too_early():
    report, data = _join(_straight(0), _straight(1), _straight(2))
    stage, opened = st.label(report, data, NEAR, SETTLE)
    prob = _readings(stage)
    prob[49:54] = SEEN_OUT  # episode 0: five readings, the first before the push began
    prob[100 + 50 : 100 + 55] = SEEN_OUT  # episode 1: from its first frame, so not too early
    prob[200:, :] = IN  # episode 2 never sees it
    j = st.judge(prob, stage, opened, data, fps=10.0)
    assert j["early"] == [0]
    assert j["late_s"] == {1: pytest.approx(-0.8)}  # frame 54 against the let-go at 62
    assert j["never"] == [2]
    assert j["right"]["at the latch"] < 1.0
    text = "\n".join(st.describe(j))
    assert "too early in 1 of 3" in text and "episode 0" in text
    assert "in 1 while still pressing" in text
    assert "never in 1" in text and "episode 2" in text


def test_only_the_episodes_read_are_judged():
    report, data = _join(_straight(0), _straight(1))
    stage, opened = st.label(report, data, NEAR, SETTLE)
    prob = _readings(stage)
    prob[:100] = np.nan  # episode 0 was not read
    j = st.judge(prob, stage, opened, data, fps=10.0)
    assert j["episodes"] == 1
    assert list(j["late_s"]) == [1]
    assert j["right"]["handle out"] == 1.0


def test_too_early_after_a_miss_is_told():
    along = np.minimum(np.arange(100) * 2.0, 100.0)
    missed = _episode(1, along, [(50, 53, 56), (60, 66, 70)], worked=1)
    report, data = _join(_straight(0), missed)
    stage, opened = st.label(report, data, NEAR, SETTLE)
    prob = _readings(stage)
    prob[100 + 57 : 100 + 62] = SEEN_OUT  # after the miss: taken for the handle coming out
    j = st.judge(prob, stage, opened, data, fps=10.0)
    assert (j["early"], j["missed_first"]) == ([1], [1])
    assert "1 of the 1 that missed first" in "\n".join(st.describe(j))
    prob[100 + 57 : 100 + 62] = IN
    j = st.judge(prob, stage, opened, data, fps=10.0)
    assert (j["early"], j["missed_first"]) == ([], [1])
