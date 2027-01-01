"""crisp_gym/scripts/addon_live.py: what the add-on commands, step by step.

Checked on made-up steps with known answers, and in a closed loop on a small
arm model (sheet 32's numbers, settled at every step). Pinned: GR00T drives
alone on the way, and touching something there is no press; in front of the
latch the slow forward move waits for a second of standing still, goes on from
where the command stands, 1 mm a step, and ends at the touch, after 3 cm or
after 5 s, not counting what GR00T went by itself; a wrong reading of the
picture now and then breaks neither off; the push counts from the fingertips,
so GR00T's target cannot pull it back; neither ends because GR00T goes back;
the push does not ease on a weak reading; it grows 2 mm a step to the
network's lead, ends when the picture shows the handle out or after 2 s, and
goes on through a touch that flickers; when the latch gives, the command does
not run after the fingertips; after a push or a move that reached nothing the add-on rests until
the fingertips are 1 cm away; in the door's pull it adds sideways and back
only, within the limit; the speeds hold at another frame rate; the push
network never sees how far along GR00T's targets stand while the handle is in.
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_live as lv  # noqa: E402

RULE = lv.Rule()
STILL = 15  # the steps of the slow move's wait: 1 s
AWAY, AT, OUT = [0.9, 0.1, 0.0], [0.1, 0.9, 0.0], [0.0, 0.05, 0.95]
UNSEEN = [np.nan] * 3
HERE = np.array([0.0, 0.0, -10.0])  # the fingertips, mm; the latch is at 0
PLAN = np.array([1.0, -2.0, -10.0])  # GR00T's target, 10 mm behind them
LEAD = np.array([3.0, 0.0, 12.0])  # what the push network says


def _acts(live, steps):
    """The acts over (reading, touch, position) steps."""
    return [live.act(p, touch, pos) for p, touch, pos in steps]


def _pressing(rule=RULE):
    """A rule in its first step of a push."""
    live = lv.Live(rule)
    assert live.act(AT, True, HERE) == lv.PUSH
    return live


def test_the_cap_and_the_wait_are_the_owners():
    assert (RULE.cap_mm, RULE.still_s) == (20.0, 1.0)  # 2027-01-01, after sheet 37
    assert RULE.steps(RULE.still_s) == STILL


# ---- on the way ----


def test_on_the_way_gr00t_drives_alone():
    live = lv.Live(RULE)
    assert _acts(live, [(AWAY, False, HERE)] * 40) == [lv.NOTHING] * 40
    got = live.command(lv.NOTHING, PLAN, LEAD, np.zeros(3))
    np.testing.assert_allclose(got, PLAN)


def test_a_touch_on_the_way_is_no_press():
    live = lv.Live(RULE)
    assert _acts(live, [(AWAY, True, HERE)] * 20) == [lv.NOTHING] * 20
    assert live.act(AT, True, HERE) == lv.PUSH  # at the latch it is one


# ---- the slow forward move ----


def test_the_slow_move_waits_for_a_second_of_standing_still():
    acts = _acts(lv.Live(RULE), [(AT, False, HERE)] * 19)
    assert acts == [lv.NOTHING] * 15 + [lv.FORWARD] * 4
    jitter = np.random.default_rng(0).uniform(-0.4, 0.4, (19, 3))
    assert _acts(lv.Live(RULE), [(AT, False, HERE + j) for j in jitter])[-1] == lv.FORWARD


@pytest.mark.parametrize(
    "steps",
    [
        [(AT, False, HERE + [0, 0, 0.2 * k]) for k in range(40)],  # still coming in, 3 mm a second
        [(AT, False, HERE + [2.5 * (k % 5 == 0), 0, 0]) for k in range(40)],  # moves and comes back
        [(AT if k % 10 < 3 else AWAY, False, HERE) for k in range(40)],  # not at the latch for long
        [(AT if k % 10 < 3 else UNSEEN, False, HERE) for k in range(40)],  # pictures missing
        [(UNSEEN, False, HERE)] * 40,
    ],
)
def test_it_does_not_start_while(steps):
    assert set(_acts(lv.Live(RULE), steps)) == {lv.NOTHING}


def test_it_goes_on_from_where_the_command_stands():
    live = lv.Live(RULE)
    go = lambda plan, last: live.command(lv.FORWARD, np.array(plan), LEAD, np.array(last))  # noqa: E731
    np.testing.assert_allclose(go(PLAN, [9.0, 9.0, -9.5]), [1.0, -2.0, -8.5])  # sideways: GR00T
    assert go([0, 0, 4.0], [0, 0, -9.5])[2] == 4.0  # GR00T itself goes farther
    assert go(PLAN, [0, 0, 19.6])[2] == RULE.cap_mm


def test_the_slow_move_ends_at_the_touch_and_the_push_takes_over():
    live = lv.Live(RULE)
    assert _acts(live, [(AT, False, HERE)] * (STILL + 2))[-1] == lv.FORWARD
    assert live.act(AT, True, HERE) == lv.PUSH


def test_it_ends_after_3_cm_and_rests_until_the_fingertips_are_away():
    live = lv.Live(RULE)
    _acts(live, [(AT, False, HERE)] * STILL)
    acts = _acts(live, [(AT, False, HERE + [0, 0, float(k)]) for k in range(40)])
    assert acts == [lv.FORWARD] * 31 + [lv.NOTHING] * 9  # up to 30 mm on
    end = HERE + [0, 0, 31.0]
    assert _acts(live, [(AT, False, end)] * 40) == [lv.NOTHING] * 40
    assert live.act(AT, True, end) == lv.NOTHING and live.rests  # nor does it push there
    away = end + [0, 10.5, 0]
    assert _acts(live, [(AT, False, away)] * (STILL + 1))[-1] == lv.FORWARD and not live.rests


def test_a_blocked_arm_is_let_go_after_5_s():
    acts = _acts(lv.Live(RULE), [(AT, False, HERE)] * 120)  # the skins feel nothing
    assert acts == [lv.NOTHING] * STILL + [lv.FORWARD] * 75 + [lv.NOTHING] * 30


def test_what_gr00t_goes_by_itself_does_not_count_to_the_3_cm():
    live, last = lv.Live(RULE), np.array([0.0, 0.0, -8.0])
    _acts(live, [(AT, False, HERE)] * (STILL + 1))
    z, acts = 0.0, []
    for k in range(60):
        plan = [0.0, 0.0, 4.0 if k < 10 else -8.0]  # GR00T goes on for 10 steps, then stands
        live.command(lv.FORWARD, np.array(plan), LEAD, last)
        z += 2.0 if k < 10 else 1.0
        acts.append(live.act(AT, False, HERE + [0, 0, z]))
    # 20 mm with GR00T, the count starts at its last step, 30 mm more
    assert acts == [lv.FORWARD] * 40 + [lv.NOTHING] * 20


def test_leaving_the_latch_ends_the_move():
    live = lv.Live(RULE)
    _acts(live, [(AT, False, HERE)] * (STILL + 2))
    assert _acts(live, [(AWAY, False, HERE)] * 8) == [lv.FORWARD] * 4 + [lv.NOTHING] * 4
    again = _acts(live, [(AT, False, HERE)] * (STILL + 1))
    assert again == [lv.NOTHING] * STILL + [lv.FORWARD]


@pytest.mark.parametrize("wrong", [AWAY, OUT, UNSEEN])
def test_a_wrong_reading_now_and_then_breaks_nothing_off(wrong):
    live = lv.Live(RULE)
    acts = _acts(live, [(wrong if k % 5 == 3 else AT, False, HERE) for k in range(40)])
    assert acts == [lv.NOTHING] * STILL + [lv.FORWARD] * 25
    assert live.act(wrong, True, HERE) == lv.PUSH  # nor does it hold the push up at the touch
    live.reset()
    assert live.act(wrong, True, HERE) == lv.NOTHING  # but a new episode begins on the way


# ---- the push ----


@pytest.mark.parametrize("behind", [0.0, 5.0, 30.0])
def test_the_push_counts_from_the_fingertips_not_from_gr00ts_target(behind):
    live, last, got = _pressing(), np.array([0.0, 0.0, -8.0]), []
    for _ in range(15):
        last = live.command(lv.PUSH, np.array([1.0, -2.0, -behind]), LEAD, last)
        got.append(last.copy())
    np.testing.assert_allclose([x[2] for x in got], [min(-6.0 + 2 * k, 12.0) for k in range(15)])
    np.testing.assert_allclose(np.array(got)[:, :2], [[4.0, -2.0]] * 15)  # sideways over GR00T's


def test_a_push_is_never_behind_the_fingertips_nor_past_the_cap():
    live, there = _pressing(), np.array([0.0, 0.0, 19.0])
    assert live.command(lv.PUSH, PLAN, np.array([0, 0, -20.0]), there)[2] == 0.0
    assert live.command(lv.PUSH, PLAN, np.array([0, 0, 40.0]), there)[2] == RULE.cap_mm


def test_the_push_ends_when_the_picture_shows_the_handle_out():
    live = _pressing()
    acts = _acts(live, [(OUT, True, HERE)] * 6)
    assert acts == [lv.PUSH] * 4 + [lv.PULL] * 2  # five sure readings in a row
    assert _acts(live, [(AT, True, HERE)] * 40) == [lv.PULL] * 40  # and never again
    assert live.act(AT, False, HERE) == lv.NOTHING
    live.reset()
    assert live.act(AT, True, HERE) == lv.PUSH  # the next episode


def test_the_push_ends_after_2_s_and_rests_until_the_fingertips_are_away():
    live = lv.Live(RULE)
    acts = _acts(live, [(AT, True, HERE)] * 60)
    assert acts == [lv.PUSH] * 30 + [lv.NOTHING] * 30
    assert _acts(live, [(AT, False, HERE + [0, 0, -9.0])] * 40) == [lv.NOTHING] * 40
    assert live.rests
    away = HERE + [0, 0, -11.0]
    assert live.act(AT, False, away) == lv.NOTHING and not live.rests
    assert _acts(live, [(AT, True, HERE)] * 31) == [lv.PUSH] * 30 + [lv.NOTHING]  # a new one


def test_a_new_episode_forgets_where_a_push_reached_nothing():
    live = lv.Live(RULE)
    assert _acts(live, [(AT, True, HERE)] * 31)[-1] == lv.NOTHING and live.rests
    live.reset()
    assert not live.rests
    assert live.act(AT, True, HERE) == lv.PUSH  # at the very same place


def test_a_touch_that_flickers_is_one_push():
    live = _pressing()
    acts = _acts(live, [(AT, k % 6 > 2, HERE) for k in range(29)])
    assert set(acts) == {lv.PUSH, lv.WAIT}
    assert [a == lv.WAIT for a in acts] == [k % 6 <= 2 for k in range(29)]
    assert live.act(AT, True, HERE) == lv.NOTHING  # its 2 s ran on


def test_while_the_touch_is_gone_the_command_waits_at_the_fingertips():
    live = _pressing()  # the latch gives: what stood on ahead would hit its end stop
    np.testing.assert_allclose(live.command(lv.WAIT, PLAN, LEAD, [5.0, -1.0, 9.0]), [5, -1, 0])
    np.testing.assert_allclose(live.command(lv.WAIT, PLAN, LEAD, [5.0, -1.0, -3.0]), [5, -1, -3])


def test_the_push_does_not_ease_on_a_weak_reading():
    live, last, got = _pressing(), np.array([0.0, 0.0, 6.0]), []
    for says in (10.0, 10.0, 10.0, 1.0, 0.0, 10.0):
        last = live.command(lv.PUSH, PLAN, np.array([0.0, 0.0, says]), last)
        got.append(last[2])
    assert got == [8.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    _acts(live, [(AT, False, HERE)] * 5)  # this push is over; the next one starts afresh
    assert live.act(AT, True, HERE) == lv.PUSH
    assert live.command(lv.PUSH, PLAN, np.array([0.0, 0.0, 3.0]), last)[2] == 3.0


def test_a_touch_that_stays_away_ends_the_push():
    live = _pressing()
    acts = _acts(live, [(AT, False, HERE)] * (STILL + 6))
    assert acts == [lv.WAIT] * 4 + [lv.NOTHING] * STILL + [lv.FORWARD] * 2


def test_once_begun_a_push_does_not_need_the_picture_to_say_at_the_latch():
    live = _pressing()
    half_out = [0.0, 0.4, 0.6]  # the handle swinging out: not sure yet
    assert _acts(live, [(p, True, HERE) for p in (half_out, UNSEEN, AWAY)]) == [lv.PUSH] * 3


def test_when_the_latch_gives_the_command_does_not_run_after_the_fingertips():
    live = _pressing()
    x, command, moved = 0.0, 17.0, []
    for jump in (0.0, 0.0, 6.0, 6.0, 3.0, 0.0):  # the fingertips, mm a step
        x += jump
        lead = live.command(lv.PUSH, PLAN, np.array([0, 0, 20.0]), np.array([0, 0, command - x]))
        moved.append(x + lead[2] - command)
        command = x + lead[2]
    assert max(moved) <= 2.0 + 1e-9
    assert command == pytest.approx(17.0 + 2.0 * 6 - 1.0)  # the second step met the cap


# ---- the door's pull ----


def _one(act, added, side_mm=15.0, plan=(0, 0, 0)):
    rule = dataclasses.replace(RULE, side_mm=side_mm)
    row = [np.array([x], dtype=float) for x in (plan, added)]
    return lv.leads(np.array([act]), *row, rule)[0]


def test_in_the_doors_pull_it_adds_sideways_and_back_only():
    np.testing.assert_allclose(_one(lv.PULL, [3, -4, -6], plan=[1, 1, -5]), [4, -3, -11])
    np.testing.assert_allclose(_one(lv.PULL, [3, -4, 10], plan=[1, 1, -5]), [4, -3, -5])
    np.testing.assert_allclose(_one(lv.PULL, [3, 4, -12], side_mm=6.5), [1.5, 2, -6])  # 13 long


def test_sideways_the_push_is_held_too_and_nothing_else_adds():
    np.testing.assert_allclose(_one(lv.PUSH, [30, 40, 9], side_mm=5.0), [3, 4, 9])
    np.testing.assert_allclose(_one(lv.PUSH, [0, 0, -9], plan=PLAN), [1, -2, 0])  # never back
    for act in (lv.NOTHING, lv.FORWARD):
        np.testing.assert_allclose(_one(act, [3, 4, 9], plan=PLAN), PLAN)
        np.testing.assert_allclose(_one(act, [3, 4, 9], plan=[0, 0, 30]), [0, 0, 20])  # the cap
    np.testing.assert_allclose(_one(lv.WAIT, [3, 4, 9], plan=[1, 2, 5]), [1, 2, 0])


def test_the_rows_do_not_mix():
    rng = np.random.default_rng(0)
    act, plan, added = rng.integers(0, 5, 200), *rng.normal(0, 20, (2, 200, 3))
    before = added.copy(), plan.copy()
    together = lv.leads(act, plan, added, RULE)
    alone = [_one(a, x, plan=p) for a, p, x in zip(act, plan, added, strict=True)]
    np.testing.assert_allclose(together, alone)
    assert (added == before[0]).all() and (plan == before[1]).all()


# ---- what the push network reads, and the settings ----


def test_gr00ts_targets_along_the_fingertips_are_hidden_while_the_handle_is_in():
    motion = np.arange(1.0, 37.0).reshape(2, 18)
    got = lv.reads(motion, np.array([False, True]))
    assert got.shape == (2, 19)
    np.testing.assert_array_equal(got[:, 18], [0, 1])
    np.testing.assert_array_equal(got[1, :18], motion[1])
    assert np.flatnonzero(got[0, :18] == 0).tolist() == [8, 11, 14, 17]
    kept = np.delete(np.arange(18), [8, 11, 14, 17])
    np.testing.assert_array_equal(got[0, kept], motion[0, kept])
    assert (motion != 0).all()


def test_the_speeds_and_times_hold_at_another_frame_rate():
    rule = dataclasses.replace(RULE, fps=30.0)
    live = lv.Live(rule)
    acts = _acts(live, [(AT, False, HERE)] * 200)
    assert (acts.index(lv.FORWARD), acts.count(lv.FORWARD)) == (2 * STILL, 150)
    last = np.array([0.0, 0.0, -9.0])
    assert live.command(lv.FORWARD, PLAN, LEAD, last)[2] == pytest.approx(-8.5)
    assert live.command(lv.PUSH, PLAN, LEAD, last)[2] == pytest.approx(-8.0)


def test_the_settings_survive_the_file():
    rule = dataclasses.replace(RULE, press_s=1.5, side_mm=8.0)
    assert lv.Rule(**json.loads(json.dumps(dataclasses.asdict(rule)))) == rule


# ---- closed loop on a small arm ----


class Arm:
    """Sheet 32's arm along the fingertips, settled at every step; mm and N, the latch's face at 0.

    400 N/m, a steady 7.5 N forward, 5 N of friction. The latch pushes back
    2 N a mm until it gives; then 3 mm free and a hard stop.
    """

    def __init__(self, x, gives):
        self.x, self.gives, self.opened, self.hardest = x, gives, 0, 0.0

    def contact(self):
        if self.opened:
            return 20.0 * max(self.x - self.gives / 2.0 - 3.0, 0.0)
        return 2.0 * max(self.x, 0.0)

    def step(self, command):
        for _ in range(200):  # at most 10 mm a step
            net = 0.4 * (command - self.x) + 7.5 - self.contact()
            if abs(net) <= 5.0:
                break
            self.x += 0.05 * np.sign(net)
            self.hardest = max(self.hardest, self.contact())
            self.opened = self.opened or int(self.contact() >= self.gives)
        self.opened += self.opened > 0


def _drive(arm, targets, rule=RULE):
    """(the acts, the largest lead): GR00T's target stands at `targets`, mm, one per step."""
    live, last, acts, ahead = lv.Live(rule), targets[0], [], -np.inf
    for target in targets:
        reading = OUT if arm.opened > 3 else AT  # the picture runs a little behind
        act = live.act(reading, arm.contact() > 0.7, [0.0, 0.0, arm.x])
        plan, before = np.array([0.0, 0.0, target - arm.x]), np.array([0.0, 0.0, last - arm.x])
        lead = live.command(act, plan, np.array([0.0, 0.0, rule.cap_mm]), before)[2]
        last, ahead = arm.x + lead, max(ahead, lead)
        acts.append(act)
        arm.step(last)
    return acts, ahead


def test_gr00t_stops_short_and_the_add_on_opens_the_latch():
    target = -10.0 - 7.8  # the arm rests 7.8 mm ahead of its command: 10 mm short of the latch
    alone = Arm(-10.0, gives=7.0)
    for _ in range(120):
        alone.step(target)
    assert alone.x == -10.0 and not alone.opened

    arm = Arm(-10.0, gives=7.0)
    acts, ahead = _drive(arm, [target] * 120)
    assert arm.opened
    assert ahead <= RULE.cap_mm and arm.hardest < 15.0
    order = [a for a, before in zip(acts, [None, *acts], strict=False) if a != before]
    assert order[:3] == [lv.NOTHING, lv.FORWARD, lv.PUSH]
    assert order.count(lv.PUSH) == 1 and acts.count(lv.PUSH) < 30  # ended by the picture


def test_gr00t_going_back_too_soon_does_not_end_the_move_or_the_push():
    away = np.maximum(-17.8 - 4.0 * np.arange(120), -80.0)
    for waits in (19, 37):  # steps until GR00T goes back: in the slow move, in the push
        arm = Arm(-10.0, gives=7.0)
        acts, _ = _drive(arm, [-17.8] * waits + away.tolist())
        assert acts[waits - 1] == (lv.FORWARD if waits == 19 else lv.PUSH)
        assert arm.opened


def test_a_latch_that_does_not_give_is_left_to_gr00t_after_one_push():
    arm = Arm(-10.0, gives=1e9)
    stop, back = -17.8, -70.0
    acts, _ = _drive(arm, [stop] * 150)
    assert not arm.opened and acts.count(lv.PUSH) == 30
    assert acts[-60:] == [lv.NOTHING] * 60  # it stays there with GR00T
    acts, _ = _drive(Arm(-10.0, gives=1e9), [stop] * 100 + [back] * 20 + [stop] * 120)
    assert acts.count(lv.PUSH) == 60  # GR00T went back and came again: a second one
