"""crisp_gym/scripts/rest_offset_summary.py: what a rest_offset_live.py run shows.

RUN_SHEETS sheet 24. The first seconds after the controller took over, the
rests with the hands off, and the scale pulls. A fake arm with a known steady
force, friction and stiffness gives the readings, and the summary has to give
them back. Every hands-off rest lies inside the friction band, so the lowest
and the highest rest bound it from inside, whatever push came before them; a
fast return overshoots into the band, so means of the rests would shrink it.
The start counts as a rest: the steady force slides the arm off a fresh
command to the near edge, as a return from a push the other way does.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import rest_offset_readings as rr  # noqa: E402
import rest_offset_summary as rs  # noqa: E402

K = 250.0  # N/m the fake arm delivers
STEADY = 2.0  # N, pushes the arm along +x
FRICTION = 0.5  # N, static friction along every axis
COMMAND = np.array([0.45, 0.0, 0.40])  # m
PERIOD = 1 / 30
# where the arm rests along +x from the command, mm: on the steady force alone, back from a +x
# push (the + edge of the band), back from a −x push or slid off a fresh command (the − edge)
REST, AFTER_PLUS, AFTER_MINUS = (
    1000 * f / K for f in (STEADY, STEADY + FRICTION, STEADY - FRICTION)
)


def pulled(sign, newtons):
    """Where a slow pull of `newtons` along sign·x holds the arm, mm along x."""
    if sign > 0:  # P = K s − F_st + F_f
        return 1000 * (newtons + STEADY - FRICTION) / K
    return -1000 * (newtons - STEADY - FRICTION) / K


def reading(label, place_mm, **fields):
    """A reading taken with the arm `place_mm` (x y z) from its command."""
    place = np.array(place_mm, float) / 1000.0
    samples = [rr.Sample(t, COMMAND + place, COMMAND) for t in (0.0, 0.5, 1.0)]
    return rr.take_reading(samples, label, 1.0, **fields)


def nudged(label, place_mm):
    """A nudge read from the motion: "+x" after a push along +x, "+x?" if not mainly along x."""
    kind = "unclear" if label.endswith("?") else "nudge"
    sign, axis = (1 if label[0] == "+" else -1), label[1]
    return reading(label, place_mm, kind=kind, axis=axis, sign=sign, auto=True)


def test_the_first_seconds_show_the_arm_leaving_a_command_set_at_its_own_pose():
    clock, kept = [0.0], []

    def state():  # slides 8 mm along +x over 0.3 s, then stays
        place = min(clock[0] / 0.3, 1.0) * REST / 1000
        return COMMAND + [place, 0, 0], COMMAND.copy()

    def sleep(seconds):
        clock[0] += seconds

    samples = rs.watch(state, lambda: clock[0], sleep, 3.0, PERIOD, kept.append)
    assert len(kept) == len(samples) and all(a is b for a, b in zip(kept, samples))
    summary = rs.watch_summary(samples)
    assert [row["t_s"] for row in summary["marks"]] == list(rs.MARKS_S)
    assert summary["marks"][0]["gap_mm"]["x"] == pytest.approx(0.0, abs=1e-9)
    assert summary["marks"][-1]["gap_mm"]["x"] == pytest.approx(-REST)
    assert summary["tcp_moved_mm"]["x"] == pytest.approx(REST) and summary["command_moved_mm"] == 0


def test_the_rests_bound_the_band_from_inside_and_the_start_counts_as_one():
    readings = [
        nudged("+x", [AFTER_PLUS, 0, 0]),  # came back slowly: on the + edge
        nudged("+x", [AFTER_PLUS - 1.4, 0, 0]),  # came back fast: overshot into the band
        nudged("-x", [AFTER_MINUS + 1.0, 0, 0]),  # fast too
        nudged("-y", [REST - 0.1, -0.5, 0]),
        nudged("+x?", [REST + 0.2, 0.3, 0]),
        reading("cables held", [AFTER_PLUS + 4, 0, 0]),  # a hand on the cables: not a rest
        reading("+x 5", [pulled(1, 5), 0, 0]),  # the scale on: not a rest
    ]
    start = {  # the steady force slid it 6 mm along +x off a fresh command
        "at_rest": reading("hands off", [AFTER_MINUS, 0, 0], kind="note"),
        "tcp_moved_mm": {"x": AFTER_MINUS, "y": 0.0, "z": 0.0},
    }
    rests = rs.rest_summary(readings, start)

    x = rests["x"]
    assert [r["reading"] for r in x["rests"]] == [0, 1, 2, 3, 4, 5]  # the start is 0
    assert [r["side"] for r in x["rests"]] == [-1, 1, 1, -1, 0, 0]
    assert (x["low"]["reading"], x["high"]["reading"]) == (1, 0) and x["edges_named"]
    assert x["steady_mm"] == pytest.approx(-REST)  # the means of the two sides: −8.15
    assert x["band_mm"] == pytest.approx(1000 * FRICTION / K)  # and 1.15
    y = rests["y"]  # the lowest came after an unclear push, not one along +y
    assert y["low"]["label"] == "+x?" and y["high"]["label"] == "-y" and not y["edges_named"]
    assert rs.rest_summary(readings[:1], None) == {}  # one rest bounds nothing

    report = {"readings": readings, "rests": rests, "pulls": rs.pull_summary(readings)}
    text = rs.describe_summary(report)
    assert "5 nudge(s) read from the motion, 1 unclear" in text
    assert (
        "x   -10.00 (1 +x)  -8.60 (2 +x)  -8.20 (5 +x?)  -7.90 (4 -y)  -7.00 (3 -x)  -6.00 (start)"
        in text
    )
    assert "steady -8.00, band at least ±2.00 (the lowest came back from +x, " in text
    assert "not both edges seen: push along +y and -y, let it come back slowly" in text


def test_pulls_give_the_stiffness_the_steady_force_and_the_friction():
    readings = [
        reading(f"{'+' if sign > 0 else '-'}x {newtons}", [pulled(sign, newtons), 0, 0])
        for sign in (1, -1)
        for newtons in (5, 10, 15)
    ]
    readings.append(reading("+y 10", [0, 0, 0]))  # one force only: no line
    summary = rs.pull_summary(readings)

    assert set(summary["directions"]) == {"+x", "-x"}
    for key in ("+x", "-x"):
        assert summary["directions"][key]["stiffness_n_m"] == pytest.approx(K)
    assert summary["directions"]["+x"]["at_zero_n"] == pytest.approx(FRICTION - STEADY)
    assert summary["directions"]["-x"]["at_zero_n"] == pytest.approx(FRICTION + STEADY)
    assert summary["axes"]["x"]["steady_force_n"] == pytest.approx(STEADY)
    assert summary["axes"]["x"]["friction_n"] == pytest.approx(FRICTION)
    stuck = rs.pull_summary([reading("+z 5", [0, 0, 0]), reading("+z 10", [0, 0, 0])])
    assert stuck["directions"]["+z"]["stiffness_n_m"] is None and stuck["axes"] == {}
