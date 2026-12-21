"""crisp_gym/scripts/rest_offset_readings.py: readings taken from the arm's motion.

rest_offset_live.py (RUN_SHEETS sheet 24) feeds it the arm on the robot. Here a
fake arm with a known steady force, friction and stiffness is nudged, held,
pulled and left alone along a timeline, with a hand's torques while a hand is
on it. The readings have to come out named from the motion: a nudge once the
arm rests again (not while a hand holds it still, which is said once), named
after the push it came back from; each typed force once its pull is held,
against the torques when the forces were typed; a note after its countdown.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import rest_offset_readings as rr  # noqa: E402

K = 250.0  # N/m the fake arm delivers
STEADY = 2.0  # N, pushes the arm along +x
FRICTION = 0.5  # N, static friction along every axis
COMMAND = np.array([0.45, 0.0, 0.40])  # m
Q = [0.1, -0.2, 0.3, -2.0, 0.0, 2.0, 0.7]  # rad
TAU_OFF = np.array([0.2, -0.8, 0.1, 0.5, 0.0, 0.1, 0.0])  # Nm, the torques with no hand on
HAND = np.array([0.0, 2.5, 0.0, -1.5, 0.0, 0.3, 0.0])  # Nm, what a hand on the arm adds
# Nm, hands off, at a rest away from the start: the torques follow the pose (robot: 0.29–1.1)
POSE_SHIFT = np.array([0.0, -1.1, 0.0, 0.4, 0.0, 0.0, 0.0])
LIGHT = np.array([0.0, 0.3, 0.0, 0.8, 0.0, 0.2, 0.0])  # Nm, what a 5 N pull along x can add
PERIOD = 1 / 30
REST = 1000 * STEADY / K  # mm along x where the steady force holds the arm: 8
AFTER_PLUS = 1000 * (STEADY + FRICTION) / K  # back from a +x nudge, friction stops it at 10
AFTER_MINUS = 1000 * (STEADY - FRICTION) / K  # back from a -x nudge: 6


def x(mm):
    return [mm, 0.0, 0.0]


def pulled(sign, newtons):
    """Where a slow pull of `newtons` along sign·x holds the arm, mm along x."""
    if sign > 0:  # P = K s − F_st + F_f
        return 1000 * (newtons + STEADY - FRICTION) / K
    return -1000 * (newtons - STEADY - FRICTION) / K


class Timeline:
    """Where the arm is from the command (mm, x y z) and whether a hand is on it, over time.

    Each step moves it in a straight line to a place over some seconds, the
    hand on or off meanwhile (or, instead of True, the torques added); after
    the last step it stays, as that step left it.
    """

    def __init__(self, place=x(REST), torques=True):
        self.steps = [(0.0, np.array(place, float), False)]
        self.torques = torques

    @property
    def end(self):
        return self.steps[-1][0]

    def to(self, seconds, place, hand=False):
        self.steps.append((self.end + seconds, np.array(place, float), hand))
        return self

    def stay(self, seconds, hand=False):
        return self.to(seconds, self.steps[-1][1], hand)

    def place(self, t):
        for (t0, p0, _), (t1, p1, hand) in zip(self.steps, self.steps[1:]):
            if t <= t1:
                return p0 + min(max((t - t0) / (t1 - t0), 0.0), 1.0) * (p1 - p0), hand
        return self.steps[-1][1], self.steps[-1][2]

    def state(self, t):
        """read_state() at `t`: measured, command, joint angles, external torques."""
        place, hand = self.place(t)
        added = HAND if hand is True else 0.0 if hand is False else np.asarray(hand)
        tau = TAU_OFF + added if self.torques else None
        return COMMAND + place / 1000.0, COMMAND.copy(), Q, tau


def nudge(timeline, axis, sign, back, push_mm=12.0):
    """Push along sign·axis, let go: the arm comes back to `back` (mm on that axis) and stays."""
    i = "xyz".index(axis)
    out, rest = timeline.steps[-1][1].copy(), timeline.steps[-1][1].copy()
    out[i] += sign * push_mm
    rest[i] = back
    return timeline.to(0.5, out, hand=True).to(0.2, rest).stay(2.5)


def drive(timeline, lines=(), tuning=None):
    """A Loop over the timeline at 30 Hz, after 3 s at its start: (readings, printed, loop)."""
    tuning = tuning or rr.Tuning()
    history = [rr.Sample.of(-3.0 + i * PERIOD, timeline.state(0.0)) for i in range(90)]
    readings, printed = [], []
    hand = rr.HandGauge.from_samples(history, tuning.hand_nm)
    loop = rr.Loop(tuning, readings, printed.append, hand, history)
    pending = sorted(lines)
    for i in range(int(timeline.end / PERIOD) + 1):
        t = i * PERIOD
        loop.tick(rr.Sample.of(t, timeline.state(t)))
        while pending and t >= pending[0][0]:
            loop.typed(pending.pop(0)[1])
    return readings, printed, loop


@pytest.mark.parametrize(
    ("text", "parsed"),
    [
        ("+x", {"kind": "nudge", "axis": "x", "sign": 1}),
        ("−z", {"kind": "nudge", "axis": "z", "sign": -1}),  # a typographic minus
        ("-Z 4.9 N", {"kind": "pull", "axis": "z", "sign": -1, "newtons": 4.9}),
        ("cables held", {"kind": "note"}),
        ("", {"kind": "note"}),
    ],
)
def test_labels_are_read_as_nudges_pulls_or_notes(text, parsed):
    assert rr.parse_label(text) == parsed


@pytest.mark.parametrize(
    ("text", "asked"),
    [
        ("q\n", {"do": "quit"}),
        ("Exit", {"do": "quit"}),
        ("\n", {"do": "reading"}),
        ("5 10 15\n", {"do": "pulls", "forces": [5.0, 10.0, 15.0], "axis": None, "sign": None}),
        ("4.9, 9.8 N", {"do": "pulls", "forces": [4.9, 9.8], "axis": None, "sign": None}),
        ("+x 5 10", {"do": "pulls", "forces": [5.0, 10.0], "axis": "x", "sign": 1}),
        ("−z4.9n", {"do": "pulls", "forces": [4.9], "axis": "z", "sign": -1}),
        ("-y", {"do": "nudge", "axis": "y", "sign": -1}),
        ("cables held", {"do": "note"}),
        ("=x", {"do": "note"}),
        ("x", {"do": "note"}),
    ],
)
def test_typed_lines_ask_for_quit_a_reading_forces_a_nudge_or_a_note(text, asked):
    assert rr.parse_line(text) == asked


@pytest.mark.parametrize(
    ("move", "named"),
    [([-12, 1, 0], ("x", 1, True)), ([0, 9, -2], ("y", -1, True)), ([-5, -4, 0], ("x", 1, False))],
)
def test_a_move_is_named_by_the_axis_it_went_along_most(move, named):
    assert rr.direction(move) == named  # command − measured falls as the arm moves along +axis


def test_a_reading_is_the_median_of_the_last_window_with_the_joints_and_torques():
    old = [rr.Sample(t, COMMAND + [0.009, 0, 0], COMMAND) for t in np.arange(0, 2, PERIOD)]
    new = [
        rr.Sample(t, COMMAND + [0.003, 0, 0], COMMAND, np.array(Q), TAU_OFF + HAND)
        for t in np.arange(2, 4, PERIOD)
    ]
    reading = rr.take_reading(old + new, "  +x \n", 1.0, rr.HandGauge(TAU_OFF, 1.0))
    assert reading["label"] == "+x" and reading["kind"] == "nudge"
    assert reading["gap_mm"]["x"] == pytest.approx(-3.0)
    assert 30 <= reading["samples"] <= 31  # one second at 30 Hz, both ends counted
    assert reading["q_rad"] == pytest.approx(Q)
    assert reading["ext_torque_nm"] == pytest.approx(TAU_OFF + HAND)
    assert reading["hand_nm"] == pytest.approx(2.5)
    assert "torque change 2.5 Nm" in rr.reading_line(1, reading)

    drifting = [rr.Sample(t, COMMAND + [0.005 * t, 0, 0], COMMAND) for t in np.arange(0, 2, 0.1)]
    moving = rr.take_reading(drifting, "+x", 1.0)
    assert moving["drift_mm_s"] == pytest.approx(5.0)
    assert "still moving" in rr.reading_line(1, moving)
    assert "still moving" not in rr.reading_line(1, reading) and "q_rad" not in moving


def test_the_hand_gauge_needs_torques_and_tells_a_touch_from_a_hold():
    on = rr.Sample(0.0, COMMAND, COMMAND, tau=TAU_OFF + HAND)
    off = rr.Sample(0.0, COMMAND, COMMAND, tau=TAU_OFF)
    blind = rr.HandGauge(None, 1.0)
    assert blind.touched([on]) is None and blind.pressing([on]) is None
    gauge = rr.HandGauge(TAU_OFF, 1.0)
    assert gauge.touched([off, off, on]) is True and gauge.pressing([off, off, on]) is False
    assert gauge.pressing([on, on, off]) is True and gauge.touched([off]) is False


def test_nudges_are_read_once_the_arm_rests_and_named_from_the_motion():
    timeline = Timeline().stay(2.0)
    for _ in range(2):
        nudge(timeline, "x", 1, AFTER_PLUS)
        nudge(timeline, "x", -1, AFTER_MINUS)
    nudge(timeline, "y", -1, 0.0)
    readings, printed, _ = drive(timeline)

    assert [r["label"] for r in readings] == ["+x", "-x", "+x", "-x", "-y"]
    assert all(r["kind"] == "nudge" and r["auto"] for r in readings)
    gaps = [r["gap_mm"]["x"] for r in readings[:4]]
    assert gaps == pytest.approx([-AFTER_PLUS, -AFTER_MINUS] * 2)
    assert readings[0]["from_mm"]["x"] == pytest.approx(-REST)
    assert readings[0]["back_from_mm"]["x"] == pytest.approx(-(REST + 12))
    assert readings[0]["hand_nm"] == pytest.approx(0.0)  # read with the hand off
    assert readings[0]["q_rad"] == pytest.approx(Q)
    assert 'reading 1 "+x" (nudge, from the motion)' in "\n".join(printed)


def test_a_nudge_is_named_after_the_push_it_came_back_from_not_the_farthest_one():
    # The robot's second run: along +x, then -x, a lift and a press down with no rest between;
    # the arm came to rest from the press, though the +x push had gone farthest.
    timeline = Timeline().stay(2.0)
    timeline.to(0.6, x(REST + 33), hand=True).to(0.6, x(REST - 20), hand=True)
    timeline.to(0.6, [REST, 0, 15], hand=True).to(0.6, [REST, 0, -25], hand=True)
    timeline.to(0.2, [REST, 0, -2]).stay(2.5)  # let go: back up to the press side of the band
    readings, _, _ = drive(timeline)
    assert [r["label"] for r in readings] == ["-z"]
    assert readings[0]["back_from_mm"]["z"] == pytest.approx(25.0)


def test_a_rest_whose_torques_moved_with_the_pose_is_read():
    timeline = Timeline().stay(2.0).to(0.5, x(REST + 12), hand=True)
    timeline.to(0.2, x(AFTER_PLUS), hand=POSE_SHIFT).stay(2.5, hand=POSE_SHIFT)  # hands off
    readings, _, _ = drive(timeline)
    assert [r["label"] for r in readings] == ["+x"]  # 1.1 Nm is no hand (over 2 Nm is)
    assert readings[0]["hand_nm"] == pytest.approx(1.1)


def test_an_arm_held_still_by_a_hand_waits_says_so_once_and_without_torques_reads_as_a_rest():
    def held(torques):
        timeline = Timeline(torques=torques).stay(2.0)
        timeline.to(0.5, x(REST + 12), hand=True).stay(3.0, hand=True)  # pushed, held still
        timeline.to(0.2, x(AFTER_PLUS)).stay(2.5)  # let go
        return drive(timeline)[:2]

    sensed, printed = held(True)
    assert [r["label"] for r in sensed] == ["+x"]
    assert sensed[0]["gap_mm"]["x"] == pytest.approx(-AFTER_PLUS)
    told = [line for line in printed if "not read" in line]
    assert told == ["   still, but the torques read a hand (2.5 Nm): not read until it is off"]
    blind, printed = held(False)  # the hold read as a rest (pushed there along +x), the let-go too
    assert [r["label"] for r in blind] == ["-x", "+x"]
    assert blind[0]["gap_mm"]["x"] == pytest.approx(-(REST + 12))
    assert not any("not read" in line for line in printed)


def test_a_motion_not_mainly_along_one_axis_is_unclear_and_small_moves_are_no_nudge():
    timeline = Timeline().stay(2.0)
    timeline.to(0.5, [REST + 12, 9, 0], hand=True).to(0.2, [AFTER_PLUS, 1, 0]).stay(2.5)
    readings, printed, _ = drive(timeline)
    assert [(r["label"], r["kind"]) for r in readings] == [("+x?", "unclear")]
    assert "unclear: not mainly along one axis" in "\n".join(printed)

    small = Timeline().stay(2.0).to(0.5, x(REST + 2), hand=True).to(0.2, x(REST + 1)).stay(3.0)
    small.to(20.0, x(REST + 1.8)).stay(2.0)  # then a creep of 0.8 mm
    assert drive(small)[0] == []


def test_typed_forces_are_read_as_each_pull_is_held_further_out():
    timeline = Timeline().stay(2.0)
    for newtons in (5, 10, 15):
        timeline.to(1.0, x(pulled(1, newtons)), hand=True).stay(2.0, hand=True)
    timeline.to(0.5, x(AFTER_PLUS)).stay(3.0)  # let go: no nudge
    readings, printed, loop = drive(timeline, [(1.0, "5 10 15\n")])

    assert [(r["label"], r["newtons"]) for r in readings] == [
        ("+x 5", 5.0),
        ("+x 10", 10.0),
        ("+x 15", 15.0),
    ]
    assert all(r["kind"] == "pull" and r["axis"] == "x" and r["sign"] == 1 for r in readings)
    gaps = [r["gap_mm"]["x"] for r in readings]
    assert gaps == pytest.approx([-pulled(1, n) for n in (5, 10, 15)])
    assert readings[0]["along_mm"] == pytest.approx(pulled(1, 5) - REST)
    text = "\n".join(printed)
    assert "pulls at 5, 10, 15 N" in text and "now on to 10 N, without easing off" in text
    assert "all forces read: let go slowly" in text and loop.plan is None


def test_a_light_pull_is_told_from_the_torques_when_the_forces_were_typed():
    timeline = Timeline().stay(2.0).to(0.5, x(REST + 12), hand=True)
    timeline.to(0.2, x(AFTER_PLUS), hand=POSE_SHIFT).stay(2.5, hand=POSE_SHIFT)  # 1.1 Nm off
    for newtons in (5, 10):  # the scale adds 0.8 Nm to the level there
        pull = POSE_SHIFT + LIGHT
        timeline.to(1.0, x(pulled(1, newtons)), hand=pull).stay(2.0, hand=pull)
    readings, _, _ = drive(timeline, [(5.0, "5 10\n")])  # typed at that rest, hands off
    assert [r["label"] for r in readings] == ["+x", "+x 5", "+x 10"]
    assert readings[1]["hand_nm"] == pytest.approx(0.8)  # 1.2 against the start's level


def test_a_pull_from_the_near_edge_of_the_friction_band_is_read_once_the_arm_slides():
    timeline = Timeline(x(24.0)).stay(2.0).to(0.5, x(24.0), hand=True).stay(2.0, hand=True)
    timeline.to(0.5, x(26.0), hand=True).stay(2.0, hand=True)  # friction gives way: 2 mm
    readings, _, _ = drive(timeline, [(1.0, "5\n")])
    assert [r["label"] for r in readings] == ["+x 5"]  # not the hold before it slid
    assert readings[0]["gap_mm"]["x"] == pytest.approx(-26.0)


def test_a_still_arm_with_no_hand_on_is_no_pull_and_forces_not_held_are_dropped():
    timeline = Timeline().stay(1.0).to(1.0, x(26.0), hand=True).to(0.1, x(26.0)).stay(65.0)
    readings, printed, loop = drive(timeline, [(0.5, "5\n")])  # pulled out, then stuck there
    assert readings == [] and loop.plan is None
    assert "nothing held for 60 s: 5 N dropped" in "\n".join(printed)


def test_a_note_is_read_after_its_countdown_enter_and_a_typed_nudge_at_once():
    timeline = Timeline().stay(3.0).to(0.5, x(REST - 1)).stay(5.0)  # cables lifted: 1 mm back
    lines = [(2.0, "\n"), (2.2, "+x\n"), (2.5, "cables held\n")]
    readings, printed, _ = drive(timeline, lines)

    assert [r["label"] for r in readings] == ["", "+x", "cables held"]
    assert readings[0]["gap_mm"]["x"] == pytest.approx(-REST)
    assert readings[1]["kind"] == "nudge" and "auto" not in readings[1]
    assert readings[2]["kind"] == "note"
    assert readings[2]["gap_mm"]["x"] == pytest.approx(-(REST - 1))
    assert readings[2]["t_s"] == pytest.approx(2.5 + 3.0 + 1.0, abs=PERIOD)
    assert '"cables held": read in 3 s, get ready' in "\n".join(printed)


def test_live_lines_come_while_the_arm_moves_and_every_10_s_while_it_is_still():
    _, printed, _ = drive(Timeline().stay(25.0))
    assert sum(p.startswith("   live") for p in printed) == 3  # at 0, 10 and 20 s
    _, printed, _ = drive(Timeline().to(6.0, x(REST + 30), hand=True))  # 5 mm/s for 6 s
    assert sum(p.startswith("   live") for p in printed) in (6, 7)  # about once a second


def test_live_lines_show_how_far_the_torques_are_from_hands_off():
    _, printed, _ = drive(Timeline().stay(2.0).to(3.0, x(REST + 15), hand=True))
    live = [p for p in printed if p.startswith("   live")]
    assert live[0].endswith("torque change 0.0 Nm") and live[-1].endswith("torque change 2.5 Nm")
    _, printed, _ = drive(Timeline(torques=False).stay(1.0))
    assert "torque" not in printed[0]
