"""check_policy_openloop.py --track-score: is the model sure where the points are?

Self-consistency pairs two chunks that both describe the SAME image (the
earlier one's step d, the later one's step 0), so a model that tracks a moving
point perfectly scores 0 however the point moves. These tests build chunks with
known positions and check each measure, the summary and the JSON record. Only
numpy is needed.

Run: python -m pytest tests/test_openloop_track_score.py -v
"""

from __future__ import annotations

import json
import logging
import sys
import types
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[1]


def _load_openloop():
    stub = types.ModuleType("lerobot_relative_pose")
    stub.POSE_ACTION_KEY = "action"
    saved = sys.modules.get("lerobot_relative_pose")
    sys.modules["lerobot_relative_pose"] = stub
    try:
        return SourceFileLoader(
            "check_policy_openloop_score_under_test",
            str(REPO / "crisp_gym" / "scripts" / "check_policy_openloop.py"),
        ).load_module()
    finally:
        if saved is None:
            sys.modules.pop("lerobot_relative_pose", None)
        else:
            sys.modules["lerobot_relative_pose"] = saved


ol = _load_openloop()
H, W = 480, 640
LAYOUT = {
    "points": ["button_a", "door_a"],
    "position_dims": {"button_a": [9, 10], "door_a": [12, 13]},
    "visibility_dims": {"button_a": 11, "door_a": 14},
    "image_size": [H, W],
}
K = 8  # chunk length


def _chunk(row, *, shift_step0=0.0, door_visible=True, x_of_image=lambda img: 100 + 2.0 * img):
    """A chunk predicted at ``row``: step k shows image row + k + 1, where button_a sits at x_of_image(image)."""
    c = np.zeros((K, 16))
    for k in range(K):
        x = x_of_image(row + k + 1) + (shift_step0 if k == 0 else 0.0)
        c[k, 9], c[k, 10], c[k, 11] = x / (W - 1), 200 / (H - 1), 1.0
        c[k, 12], c[k, 13], c[k, 14] = 300 / (W - 1), 100 / (H - 1), 1.0 if door_visible else 0.0
    return c


# ── the measures ──────────────────────────────────────────────────────────────


def test_a_model_that_agrees_with_itself_scores_zero_however_the_point_moves():
    entries = [(0, r, _chunk(r)) for r in (10, 15, 20, 25)]
    cons = ol.self_consistency(entries, LAYOUT)
    assert cons.shape == (3, 2)
    np.testing.assert_allclose(cons, 0.0, atol=1e-9)


def test_a_step0_that_disagrees_with_the_earlier_forecast_is_measured_in_pixels():
    entries = [(0, 10, _chunk(10)), (0, 15, _chunk(15, shift_step0=6.0))]
    np.testing.assert_allclose(ol.self_consistency(entries, LAYOUT)[0], [6.0, 0.0], atol=1e-6)


def test_pairs_need_one_episode_a_gap_inside_the_chunk_and_both_visible():
    assert ol.self_consistency([(0, 10, _chunk(10)), (1, 15, _chunk(15))], LAYOUT).shape == (0, 2)
    assert ol.self_consistency([(0, 10, _chunk(10)), (0, 10 + K, _chunk(10 + K))], LAYOUT).shape == (0, 2)
    cons = ol.self_consistency([(0, 10, _chunk(10)), (0, 12, _chunk(12, door_visible=False))], LAYOUT)
    assert np.isfinite(cons[0, 0]) and np.isnan(cons[0, 1])


def test_visibility_flips_count_changes_between_consecutive_frames():
    entries = [(0, 0, _chunk(0)), (0, 5, _chunk(5, door_visible=False)),
               (0, 10, _chunk(10, door_visible=False)), (1, 0, _chunk(0))]
    flips = ol.visibility_flips(entries, LAYOUT)
    np.testing.assert_array_equal(flips, [[0, 1], [0, 0]])  # the episode change is not a pair


def test_seed_spread_is_the_mean_distance_from_the_seeds_average():
    chunks = [_chunk(0, shift_step0=s) for s in (-2.0, 0.0, 2.0)]
    np.testing.assert_allclose(ol.seed_spread(chunks, LAYOUT), [4.0 / 3.0, 0.0], atol=1e-6)
    hidden_once = [_chunk(0), _chunk(0, door_visible=False)]
    assert np.isnan(ol.seed_spread(hidden_once, LAYOUT)[1])


def test_the_summary_and_its_report(caplog):
    entries = [(0, r, _chunk(r, shift_step0=float(r % 3))) for r in range(0, 60, 5)]
    spreads = [ol.seed_spread([_chunk(0, shift_step0=s) for s in (0.0, 3.0)], LAYOUT)] * 4
    summary = ol.track_score_summary(entries, spreads, LAYOUT)
    a = summary["button_a"]
    assert a["self_consistency_pairs"] == 11 and a["seed_spread_frames"] == 4
    assert a["seed_spread_px"] == pytest.approx(1.5)
    assert 0 <= a["self_consistency_median_px"] <= a["self_consistency_p90_px"] <= 2.0 + 1e-9
    assert summary["door_a"]["self_consistency_median_px"] == pytest.approx(0.0)
    with caplog.at_level(logging.INFO):
        ol.log_track_score(summary, seeds=2)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "TRACK SCORE" in text and "button_a" in text and "across 2 random seeds" in text


def test_a_point_never_seen_has_no_numbers():
    entries = [(0, r, _chunk(r, door_visible=False)) for r in (0, 5, 10)]
    summary = ol.track_score_summary(entries, [], LAYOUT)
    assert summary["door_a"]["self_consistency_median_px"] is None
    assert summary["door_a"]["seed_spread_px"] is None


# ── the JSON record ───────────────────────────────────────────────────────────


def test_the_record_holds_the_score_and_the_tracker_comparison(tmp_path):
    entries = [(0, r, _chunk(r)) for r in (0, 5, 10)]
    summary = ol.track_score_summary(entries, [], LAYOUT)
    frame = {"err": np.full((2, 4), 3.0), "move": np.full((2, 4), 6.0),
             "agree": np.ones((2, 4)), "seen": np.ones((2, 4))}
    frame["err"][1] = np.nan  # door never seen by the tracker
    frame["move"][1] = np.nan
    stacked = ol.stack_track_metrics([frame, frame])
    path = tmp_path / "scene" / "score.json"
    ol.write_track_score_json(path, summary, LAYOUT, stacked, exec_steps=3,
                              checkpoint=str(tmp_path), dataset="d", episodes=[0], stride=5,
                              frames=3, seeds=3)
    data = json.loads(path.read_text())  # valid JSON: no NaN
    assert data["score"]["button_a"]["self_consistency_median_px"] == pytest.approx(0.0)
    t = data["tracker"]
    assert t["reobs_step"] == 2
    assert t["button_a"]["err_step0_px"] == pytest.approx(3.0)
    assert t["button_a"]["err_over_move_reobs"] == pytest.approx(0.5)
    assert t["door_a"]["err_step0_px"] is None
    assert data["checkpoint"] == str(tmp_path.resolve()) and data["seeds"] == 3


def test_without_recorded_tracks_the_record_has_no_tracker_part(tmp_path):
    summary = ol.track_score_summary([(0, 0, _chunk(0)), (0, 5, _chunk(5))], [], LAYOUT)
    rec = ol.write_track_score_json(tmp_path / "s.json", summary, LAYOUT, None, exec_steps=3,
                                    checkpoint=str(tmp_path), dataset="d")
    assert rec["tracker"] is None and json.loads((tmp_path / "s.json").read_text())["tracker"] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
