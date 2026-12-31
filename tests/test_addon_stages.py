"""crisp_gym/scripts/addon_stages.py: the stages of opening the latch, and how they are followed live.

Checked on small made-up episodes with known answers. Pinned: a frame is at the
latch from `near_mm` before a try to its let-go, on the way before that, and
the handle is out only once the try that worked is over; between its hardest
push and its let-go, and in a belt round `near_mm`, no stage is claimed; after a
miss the way back counts as on the way; a push after the handle came out does
not put it back in; an episode without a try that worked has no stages; the
pictures to learn from cover every stage of every episode; "handle out" needs
five sure readings in a row, holds until the episode ends and starts afresh in
the next; a switch before the hardest push counts as too early, however often
the readings are right, and is told apart where a miss came first; each stage
lets the add-on do its own part only: never back in front of the latch, never
forward once the handle is out, nothing without either, and sideways and back
no further than the limit.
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
    assert (stage[35:57] == st.AT).all()  # within 30 mm, and pushing up to its hardest
    assert (stage[57:66] == st.UNKNOWN).all()  # the handle comes out somewhere in here
    assert (stage[66:] == st.OUT).all()
    assert opened == [{"episode": 0, "hardest": 56, "let_go": 62, "misses": 0}]


def test_backing_off_after_a_miss_is_on_the_way_again():
    along = np.r_[np.arange(0, 100, 2.0), np.full(10, 100.0)]  # in, a miss at frames 50-59
    along = np.r_[along, np.arange(100, 40, -3.0), np.arange(40, 100, 3.0), np.full(40, 100.0)]
    report, data = _join(_episode(0, along, [(50, 54, 59), (101, 106, 110)], worked=1))
    stage, opened = st.label(report, data, NEAR, SETTLE)
    assert (stage[50:60] == st.AT).all()  # the miss: at the latch, the handle still in
    assert (stage[78:83] == st.AWAY).all()  # 60 mm back
    assert (stage[92:107] == st.AT).all()
    assert (stage[114:] == st.OUT).all()
    assert not (stage[:107] == st.OUT).any()
    assert opened[0]["hardest"] == 106
    assert opened[0]["misses"] == 1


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


def test_a_switch_before_the_hardest_push_is_too_early():
    report, data = _join(_straight(0), _straight(1), _straight(2))
    stage, opened = st.label(report, data, NEAR, SETTLE)
    prob = _readings(stage)
    prob[52:57] = SEEN_OUT  # episode 0: five readings, the last at the hardest push
    prob[100 + 53 : 100 + 58] = SEEN_OUT  # episode 1: one frame past it, so not too early
    prob[200:, :] = IN  # episode 2 never sees it
    j = st.judge(prob, stage, opened, data, fps=10.0)
    assert j["early"] == [0]
    assert j["late_s"] == {1: pytest.approx(-0.5)}  # frame 57 against the let-go at 62
    assert j["never"] == [2]
    assert j["right"]["at the latch"] < 1.0
    text = "\n".join(st.describe(j))
    assert "too early in 1 of 3" in text and "episode 0" in text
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


# ---- what each stage lets the add-on do ----


def _allowed(added, touch=False, at=False, out=False, side_mm=15.0):
    row = [np.array([x]) for x in (added, touch, at, out)]
    return st.allowed(*row, side_mm)[0].tolist()


def test_each_stage_lets_through_its_own_part():
    forward, back = [3.0, -4.0, 10.0], [3.0, -4.0, -6.0]
    for added in (forward, back):
        assert _allowed(added) == [0, 0, 0]  # on the way
        assert _allowed(added, out=True) == [0, 0, 0]  # the handle out, nothing touched
        assert _allowed(added, at=True, out=True) == [0, 0, 0]
        for at in (False, True):  # touching with the handle in is pressing, whatever else is read
            assert _allowed(added, touch=True, at=at) == added
    assert _allowed(forward, at=True) == forward  # in front of the latch
    assert _allowed(back, at=True) == [3.0, -4.0, 0.0]  # but never held back
    assert _allowed(back, touch=True, out=True) == back  # the door's pull
    assert _allowed(forward, touch=True, out=True) == [3.0, -4.0, 0.0]  # but no push


def test_sideways_and_back_are_held_as_one_length_and_the_push_is_left_to_the_cap():
    # 3, 4 sideways and 12 back are 13 long
    got = _allowed([3.0, 4.0, -12.0], touch=True, side_mm=6.5)
    np.testing.assert_allclose(got, [1.5, 2.0, -6.0])
    got = _allowed([30.0, 40.0, 60.0], touch=True, side_mm=5.0)
    np.testing.assert_allclose(got, [3.0, 4.0, 60.0])  # the robot's push cap holds the 60


def test_the_rows_do_not_mix():
    rng = np.random.default_rng(0)
    added = rng.normal(0, 20, (200, 3))
    flags = rng.random((3, 200)) < 0.5
    before = added.copy()
    together = st.allowed(added, *flags, 15.0)
    alone = [_allowed(x, *f) for x, f in zip(added, flags.T, strict=True)]
    np.testing.assert_allclose(together, alone)
    assert (added == before).all()
