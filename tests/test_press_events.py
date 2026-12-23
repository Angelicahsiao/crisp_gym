"""crisp_gym/util/press_events.py: the numbers RUN_SHEETS sheet 26 defines for a press.

Checked on hand-built pad sums whose answer is known: contact stretches merge
and drop as defined, the snap is the largest fall that ends above 30 % of the
peak (so never the release), the click is the snap's start or else the peak,
lit taxels need 5 x their noise AND one count, the centroid uses the 6 x 12
layout, row by row (RUN_SHEETS sheet 27 step 7), a trace is the median per bin, the latch press is the
first contact with the gripper closed and the arm feeling it (without joint
torques); an arm press must reach the press force but spans the lower one, the
first press near the latch is taken, and the skins' contact linked to it is
the largest that overlaps it. numpy only.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
RATE = 200.0  # grid points per second


def _load_by_path(name, path):
    """Import the file at `path` as module `name`."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # registered first: dataclasses and pickle look a module up by its name
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


pe = _load_by_path("press_events", REPO / "crisp_gym" / "util" / "press_events.py")


def test_zero_and_noise_are_the_median_and_spread_of_untouched_rows():
    rows = np.array([[0, 10], [0, 12], [0, 14], [0, 1000]], dtype=float)
    zero, noise = pe.zero_and_noise(rows)
    assert zero.tolist() == [0.0, 13.0]  # the median shrugs off one spike
    assert noise[0] == 0.0 and noise[1] > 0
    with pytest.raises(ValueError):
        pe.zero_and_noise(np.empty((0, 2)))


def test_stretches_merge_close_runs_and_drop_short_ones():
    a = np.zeros(400, dtype=bool)
    a[10:50] = True  # 0.2 s
    a[60:100] = True  # 50 ms after: merged with the first
    a[200:210] = True  # 50 ms long, alone: dropped
    a[300:400] = True  # runs to the end
    got = pe.stretches(a, RATE, merge_s=0.1, min_s=0.1)
    assert got == [(10, 100), (300, 400)]
    assert pe.stretches(a, RATE, merge_s=0.0, min_s=0.0) == [
        (10, 50),
        (60, 100),
        (200, 210),
        (300, 400),
    ]
    assert pe.stretches(np.zeros(5, dtype=bool), RATE, merge_s=1, min_s=0) == []


def _press_with_snap(drop):
    """Both rises 0 -> 1000 over 100 points, falls by `drop` in 4 points, holds, releases."""
    both = np.zeros(400)
    both[50:150] = np.linspace(0, 1000, 100)
    both[150:154] = np.linspace(1000, 1000 - drop, 4)
    both[154:250] = 1000 - drop
    both[250:260] = np.linspace(1000 - drop, 0, 10)  # the release: a fall to 0
    return both


def test_the_snap_is_the_largest_fall_that_ends_above_30_percent_of_the_peak():
    s = pe.snap(_press_with_snap(400), 50, 260, RATE)
    assert s["peak"] == pytest.approx(1000.0)
    assert s["snap_pct"] == pytest.approx(40.0)
    assert s["snap_i"] == 149 and s["click_i"] == 149  # the last point at the peak


def test_without_a_visible_snap_the_click_is_the_peak():
    s = pe.snap(_press_with_snap(20), 50, 260, RATE)  # 2 %: not visible
    assert s["snap_pct"] == pytest.approx(2.0)
    assert s["snap_i"] is None
    assert s["click_i"] == s["peak_i"] == 149


def test_the_release_is_never_taken_for_a_snap():
    both = np.zeros(300)
    both[50:150] = np.linspace(0, 1000, 100)
    both[150:160] = 1000.0
    both[160:164] = np.linspace(1000, 0, 4)  # a fast fall to 0 within 0.2 s
    s = pe.snap(both, 50, 164, RATE)
    assert s["snap_i"] is None and s["click_i"] == s["peak_i"]


def test_a_click_before_the_peak_is_the_snap_not_the_peak():
    # a detent clicks at 800, then the latch bottoms out at 1000
    both = np.zeros(400)
    both[50:120] = np.linspace(0, 800, 70)
    both[120:124] = np.linspace(800, 500, 4)
    both[124:160] = 500.0
    both[160:200] = np.linspace(500, 1000, 40)
    both[200:260] = 1000.0
    both[260:270] = np.linspace(1000, 0, 10)
    s = pe.snap(both, 50, 270, RATE)
    assert s["peak_i"] == 199
    assert s["snap_pct"] == pytest.approx(37.5)
    assert s["click_i"] == s["snap_i"] == 119


def test_a_slow_release_is_not_a_snap():
    # a hold, then 1 s down to 0: each 0.2 s falls 20 % and stays above 30 %,
    # but Both keeps falling after it, where a snap settles
    both = np.zeros(600)
    both[50:150] = np.linspace(0, 1000, 100)
    both[150:250] = 1000.0
    both[250:450] = np.linspace(1000, 0, 200)
    s = pe.snap(both, 50, 450, RATE)
    assert s["snap_i"] is None and s["snap_pct"] < 5.0


def test_a_lit_taxel_needs_five_times_its_noise_and_one_count():
    delta = np.array([0.5, 3.0, 3.0, 20.0])
    noise = np.array([0.0, 0.0, 1.0, 1.0])
    # 0.5: under one count; 3.0 with no noise: lit; 3.0 with noise 1: under 5; 20: lit
    assert pe.lit(delta, noise).tolist() == [False, True, False, True]


def test_the_centroid_uses_rows_of_twelve_and_ignores_negatives():
    # the skins store 6 rows of 12, row by row (RUN_SHEETS sheet 27 step 7)
    delta = np.zeros(72)
    delta[27] = 10.0  # row 2, column 3
    delta[5] = -50.0
    assert pe.centroid(delta) == pytest.approx((2.0, 3.0))
    delta[29] = 10.0  # row 2, column 5
    assert pe.centroid(delta) == pytest.approx((2.0, 4.0))
    assert pe.centroid(np.zeros(72)) is None


def test_a_trace_is_the_median_of_each_bin():
    t = np.arange(0, 1.0, 0.01)
    v = np.where(t < 0.5, 1.0, 3.0)
    v[3] = 100.0  # one spike in the first bin
    got = pe.trace(t, v, 0.0, 1.0, 0.25)
    assert got == [1.0, 1.0, 3.0, 3.0]
    assert pe.trace(t, v, 2.0, 2.5, 0.25) == [None, None]


def test_the_latch_press_is_the_first_closed_contact_the_arm_feels():
    c = [
        {"closed_at_touch": False, "arm_feels": True},  # the gripper open
        {"closed_at_touch": True, "arm_feels": False},  # a brush
        {"closed_at_touch": True, "arm_feels": True},
        {"closed_at_touch": True, "arm_feels": True},
    ]
    assert pe.pick_press(c) == 2
    assert pe.pick_press(c[:2]) is None
    # unknown (no gripper or no joint torques recorded) does not exclude
    assert pe.pick_press([{"closed_at_touch": None, "arm_feels": None}]) == 0


def test_an_arm_press_reaches_the_press_force_and_spans_the_lower_one():
    fps = 15.0
    push = np.array([0, 3, 3, 3, 0, 0, 0, 0, 0, 2, 4, 6, 9, 6, 2, 1, 0, 0, 0, 0], dtype=float)
    felt = np.ones(len(push), dtype=bool)
    # frames 1-3 hold 3 N and never reach 5 N: a model bias, not a press
    got = pe.arm_presses(felt, push, fps, low_n=2.0, high_n=5.0, merge_s=0.2, min_s=0.1)
    assert got == [(9, 15)]
    felt[11:14] = False  # the gripper is open over the peak
    got = pe.arm_presses(felt, push, fps, low_n=2.0, high_n=5.0, merge_s=0.0, min_s=0.1)
    assert got == []  # frames 9-10 hold 4 N at most; frame 14 alone is too short


def test_the_skins_contact_linked_to_an_arm_press_is_the_largest_that_overlaps_it():
    spans = [(0.2, 0.5, 900.0), (1.0, 1.4, 300.0), (1.5, 2.6, 8000.0), (3.5, 3.9, 9000.0)]
    assert pe.link(1.6, 2.4, spans, margin=0.3) == 2
    assert pe.link(0.9, 1.05, spans, margin=0.0) == 1  # only the second overlaps
    assert pe.link(2.95, 3.1, spans, margin=0.3) is None  # 0.35 and 0.4 s from its neighbours


def test_each_rule_picks_its_try():
    tries = [
        {"start_s": 1.0, "largest_push_z": 9.0, "snap_pct": 0.0},  # a retry
        {"start_s": 3.0, "largest_push_z": 7.0, "snap_pct": 25.0},  # the handle pops out
        {"start_s": 6.0, "largest_push_z": 6.0, "snap_pct": None},  # a bump while taking the handle
    ]
    assert pe.pick_try(tries, 5.0, "last_before_pull") == 1
    assert pe.pick_try(tries, None, "last_before_pull") == 2  # no pull: the last
    assert pe.pick_try(tries, 5.0, "last") == 2
    assert pe.pick_try(tries, 5.0, "first") == 0
    assert pe.pick_try(tries, 5.0, "hardest") == 0
    assert pe.pick_try(tries, 5.0, "snap") == 1
    assert pe.pick_try([tries[2]], None, "snap") is None  # the skins saw no try
    assert pe.pick_try([], None, "last") is None
    assert set(pe.RULES) == {"last_before_pull", "last", "first", "hardest", "snap"}
    with pytest.raises(ValueError, match="rule"):
        pe.pick_try(tries, None, "best")
