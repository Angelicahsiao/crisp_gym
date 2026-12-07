"""check_policy_openloop.py: the chunk-smoothness section.

Measures one chunk's position path the way the rollout hesitation check
measures an episode (path, progress over ~1 s windows, share of moves that
turn back), so a model whose chunks zigzag can be told apart from a deploy
loop that adds the zigzag. Numpy only; main() is covered end to end in
test_check_policy_openloop.py.

Run: python -m pytest tests/test_openloop_smoothness.py -v
"""

from __future__ import annotations

import logging
import sys
import types
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

SCRIPTS = Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"


def _load_openloop():
    stub = types.ModuleType("lerobot_relative_pose")
    stub.POSE_ACTION_KEY = "action"
    saved = sys.modules.get("lerobot_relative_pose")
    sys.modules["lerobot_relative_pose"] = stub
    try:
        return SourceFileLoader(
            "check_policy_openloop_smoothness_under_test", str(SCRIPTS / "check_policy_openloop.py")
        ).load_module()
    finally:
        if saved is None:
            sys.modules.pop("lerobot_relative_pose", None)
        else:
            sys.modules["lerobot_relative_pose"] = saved


ol = _load_openloop()


def path_along_x(steps_mm):
    """Positions [K, 3] in metres after each step along x (the start is the origin)."""
    x = np.cumsum(np.asarray(steps_mm, dtype=float)) / 1000.0
    return np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)


def test_a_straight_chunk_moves_as_fast_as_it_gets_somewhere():
    s = ol.chunk_smoothness(path_along_x([3.0] * 40), start=np.zeros(3), fps=15.0)
    assert s["step_len"] == pytest.approx([0.003] * 40)
    assert not s["pair_back"].any() and len(s["pair_back"]) == 39
    assert s["window_speed"] == pytest.approx([0.045] * 26)  # 41 points, 15-step windows
    summary = ol.smoothness_summary([s], fps=15.0, steps=40)
    assert summary["path"] == pytest.approx(0.045)
    assert summary["progress"] == pytest.approx(0.045)
    assert summary["progress_over_path"] == pytest.approx(1.0)
    assert summary["reversals"] == 0.0 and summary["pairs"] == 39


def test_a_zigzag_chunk_moves_a_lot_but_gets_little_further():
    s = ol.chunk_smoothness(path_along_x([3.0, -2.0] * 20), start=np.zeros(3), fps=15.0)
    summary = ol.smoothness_summary([s], fps=15.0, steps=40)
    assert summary["reversals"] == 1.0                        # every move turns back
    assert summary["path"] == pytest.approx(0.0375)           # 2.5 mm per step
    assert summary["progress"] == pytest.approx(0.0075, rel=0.1)  # 0.5 mm per step net
    assert summary["progress_over_path"] < 0.3                # hesitation.py's BACK-AND-FORTH
    assert ol.smoothness_verdict(summary["reversals"]) == "ZIGZAG"


def test_the_move_from_the_current_pose_counts_when_the_start_is_known():
    """With a start, the first move (current pose -> step 0) is chunk step 0;
    without one the path begins at step 0, so the first move is step 1."""
    xyz = path_along_x([3.0, -3.0, 3.0])  # positions 3, 0, 3 mm
    with_start = ol.chunk_smoothness(xyz, start=np.zeros(3))
    assert with_start["pair_back"].tolist() == [True, True]
    assert with_start["pair_step"].tolist() == [1, 2]
    without = ol.chunk_smoothness(xyz, start=None)
    assert without["pair_back"].tolist() == [True]
    assert without["pair_step"].tolist() == [2]
    assert len(without["step_len"]) == 2


def test_trembles_and_still_steps_are_not_reversals():
    # 0.1 mm back and forth is below the 0.2 mm move threshold: no turn
    tremble = ol.chunk_smoothness(path_along_x([3.0, 0.1, -0.1, 3.0]), start=np.zeros(3))
    assert tremble["pair_back"].tolist() == [False]
    # a still step between two opposite moves: still a turn (each move is
    # compared with the previous MOVE, as in hesitation.py)
    pause = ol.chunk_smoothness(path_along_x([3.0, 0.0, -3.0]), start=np.zeros(3))
    assert pause["pair_back"].tolist() == [True]
    assert pause["pair_step"].tolist() == [2]


def test_turns_in_other_directions_count_by_angle_not_axis():
    xyz = np.array([[0.003, 0, 0], [0.003, 0.003, 0], [0.006, 0.003, 0]])  # right angles: no reversal
    assert not ol.chunk_smoothness(xyz, start=np.zeros(3))["pair_back"].any()
    back = np.array([[0.003, 0, 0], [0.001, 0.0005, 0]])  # turns back at an angle (cosine < 0)
    assert ol.chunk_smoothness(back, start=np.zeros(3))["pair_back"].tolist() == [True]


def test_a_chunk_shorter_than_a_second_is_one_window():
    s = ol.chunk_smoothness(path_along_x([2.0] * 5), start=np.zeros(3), fps=15.0)
    assert s["window_speed"] == pytest.approx([0.030])  # 10 mm over 5 steps at 15 fps


def test_reversals_are_split_over_the_start_middle_and_end_of_the_chunk():
    steps = [3.0, -2.0] * 6 + [3.0] * 18  # zigzag over the first 12 steps only
    summary = ol.smoothness_summary(
        [ol.chunk_smoothness(path_along_x(steps), start=np.zeros(3))], fps=15.0, steps=30
    )
    parts = summary["by_part"]
    assert [p["steps"] for p in parts] == [(0, 9), (10, 19), (20, 29)]
    assert parts[0]["reversals"] == 1.0
    assert 0.0 < parts[1]["reversals"] < 1.0  # steps 10-11 still zigzag
    assert parts[2]["reversals"] == 0.0


def test_reversals_are_pooled_over_chunks_not_averaged_per_chunk():
    straight = ol.chunk_smoothness(path_along_x([3.0] * 11), start=np.zeros(3))  # 10 pairs, 0 back
    zigzag = ol.chunk_smoothness(path_along_x([3.0, -2.0]), start=np.zeros(3))   # 1 pair, 1 back
    summary = ol.smoothness_summary([straight, zigzag], fps=15.0, steps=11)
    assert summary["pairs"] == 11
    assert summary["reversals"] == pytest.approx(1 / 11)


def test_a_chunk_that_never_moves_has_no_reversal_figure():
    summary = ol.smoothness_summary(
        [ol.chunk_smoothness(np.zeros((8, 3)), start=np.zeros(3))], fps=15.0, steps=8
    )
    assert summary["pairs"] == 0 and np.isnan(summary["reversals"])
    assert summary["path"] == 0.0 and np.isnan(summary["progress_over_path"])
    assert ol.smoothness_verdict(summary["reversals"]) == "UNKNOWN"
    assert ol.smoothness_summary([], fps=15.0, steps=8)["pairs"] == 0


def test_the_verdict_threshold():
    assert ol.smoothness_verdict(0.0) == "SMOOTH"
    assert ol.smoothness_verdict(ol.SMOOTH_ZIGZAG_REVERSALS) == "SMOOTH"
    assert ol.smoothness_verdict(ol.SMOOTH_ZIGZAG_REVERSALS + 0.01) == "ZIGZAG"
    assert ol.smoothness_verdict(float("nan")) == "UNKNOWN"


def test_the_report_names_both_rows_and_the_verdict(caplog):
    pred = ol.smoothness_summary(
        [ol.chunk_smoothness(path_along_x([3.0, -2.0] * 20), start=np.zeros(3))], fps=15.0, steps=40)
    rec = ol.smoothness_summary(
        [ol.chunk_smoothness(path_along_x([3.0] * 40), start=np.zeros(3))], fps=15.0, steps=40)
    with caplog.at_level(logging.INFO):
        verdict = ol.log_smoothness(pred, rec, steps=16, chunk_len=40)
    text = caplog.text
    assert verdict == "ZIGZAG"
    assert "the first 16 of each chunk's 40 steps" in text
    assert "smoothness: ZIGZAG" in text
    assert "turn back on 100% of their moves, the recorded ones on 0%" in text
    assert "steps 0-12: 100% / 0%" in text
    assert "'recorded' is what the robot was commanded" in text
