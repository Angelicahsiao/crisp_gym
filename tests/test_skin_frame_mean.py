"""crisp_gym/scripts/skin_frame_mean.py: one raw skin row per frame against the mean of the frame's raw rows.

Checked on a small Franka-like recording written here in the owner's layout (as tests/test_latch_presses.py):
`tactile_raw/episode_<N>_frames.csv` with the frames' monotonic times, `_left/_right.csv` with
`receive_monotonic_ns` and `taxel_00 .. taxel_71`, a row every 5 ms, and the dataset holding each frame's latest
raw row. Every taxel reads 30 untouched; taxels 0-9 of both pads rise by 2000 counts/s from 0.7 s to 600 above the
zero at 1.0 s, hold to 1.6 s and drop. While held, the right pad's taxels 0-9 alternate +-60 from one raw row to the
next; the left pad stays clean. Episode 1 has no raw row in frame 20's period. Pinned: the rows per frame, the
join, the ages of the row and of the mean, the gap skipped, untouched rows equal to their mean, the flicker measured
per pad while held (right 0.1 of the mean, left 0), the row ahead of the mean on the rise and behind on the fall,
and the summary printed.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import skin_frame_mean as sfm  # noqa: E402

FPS, FRAMES = 15, 30
MS = 1_000_000
MONO0 = 4_325_796_732_235_277  # a real data_fn_start_monotonic_ns
STARTS = [MONO0, MONO0 + 60_000 * MS]
ZERO, PEAK, FLICKER = 30, 600, 60
GAP = (1, 20)  # episode 1: no raw row in frame 20's period
PERIOD_NS = int(round(1e9 / FPS))


def _value(t):
    """Counts above the zero on taxels 0-9: a rise of 2000 counts/s from 0.7 s, held from 1.0 s to 1.6 s."""
    if t < 0.7 or t >= 1.6:
        return 0
    return int(round(min(PEAK, 2000.0 * (t - 0.7))))


def _pads(t, k):
    left = np.full(72, ZERO, dtype=np.int64)
    left[:10] += _value(t)
    right = left.copy()
    if 1.0 <= t < 1.6:
        right[:10] += FLICKER if k % 2 == 0 else -FLICKER
    return left, right


def _write(root):
    raw = root / "tactile_raw"
    raw.mkdir(parents=True)
    rows = []
    for e, t0 in enumerate(STARTS):
        start = t0 + np.round(np.arange(FRAMES) * 1e9 / FPS).astype(np.int64)
        end = start + 2 * MS
        times = {
            "frame_index": np.arange(FRAMES),
            "data_fn_start_monotonic_ns": start,
            "data_fn_end_monotonic_ns": end,
        }
        pd.DataFrame(times).to_csv(raw / f"episode_{e:06d}_frames.csv", index=False)
        stamps = np.arange(t0 - 100 * MS, end[-1] + 50 * MS, 5 * MS, dtype=np.int64)
        if e == GAP[0]:
            f = GAP[1]
            stamps = stamps[(stamps <= end[f] - PERIOD_NS) | (stamps > end[f])]
        pads = [_pads((s - t0) / 1e9, k) for k, s in enumerate(stamps)]
        for j, side in enumerate(("left", "right")):
            df = pd.DataFrame(
                {
                    "episode_index": e,
                    "receive_monotonic_ns": stamps,
                    "source_stamp_ns": stamps + 5 * 10**17,
                }
            )
            values = np.array([p[j] for p in pads], dtype=np.int64)
            for i in range(72):
                df[f"taxel_{i:02d}"] = values[:, i]
            df.to_csv(raw / f"episode_{e:06d}_{side}.csv", index=False)
        for f in range(FRAMES):
            held = pads[np.searchsorted(stamps, end[f], side="right") - 1]
            rows.append(
                {
                    "observation.state.cartesian": np.zeros(9, np.float32),
                    "extra.tactile.left": held[0].astype(np.float32),
                    "extra.tactile.right": held[1].astype(np.float32),
                    "episode_index": e,
                    "frame_index": f,
                    "index": len(rows),
                }
            )
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)
    (root / "meta").mkdir()
    features = {k: {"dtype": "float32", "shape": [1]} for k in rows[0]}
    (root / "meta" / "info.json").write_text(json.dumps({"fps": FPS, "features": features}))
    return root


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = _write(tmp_path_factory.mktemp("franka"))
    out = root / "report.json"
    assert sfm.main([str(root), "--zero-s", "0.5", "--json", str(out)]) == 0
    return json.loads(out.read_text())


def test_a_frames_rows_are_those_received_in_the_period_before_it():
    stamps = np.arange(0, 201, 10, dtype=np.int64)  # a row every 10 ns, value = its stamp
    taxels = np.stack([stamps, 2 * stamps], axis=1).astype(np.float64)
    w = sfm.frame_rows(stamps, taxels, np.array([100, 150, 205], dtype=np.int64), period_ns=50)
    assert w["count"].tolist() == [5, 5, 5]  # (50, 100], (100, 150], (155, 205]
    assert w["mean"][0].tolist() == [80.0, 160.0]  # rows 60..100
    assert w["latest"][2].tolist() == [200.0, 400.0]
    assert w["row_age_ns"].tolist() == [0, 0, 5]
    assert w["mean_age_ns"].tolist() == [20.0, 20.0, 25.0]
    gap = sfm.frame_rows(stamps, taxels, np.array([100, 103], dtype=np.int64), period_ns=2)
    assert gap["count"].tolist() == [1, 0] and np.isnan(gap["mean"][1]).all()
    assert gap["latest"][1].tolist() == [100.0, 200.0]  # the row a frame holds still exists


def test_each_frame_has_the_rows_of_its_period_and_the_gap_has_none(run):
    rows = run["rows_per_frame"]
    assert rows["median"] in (13, 14)  # 66.7 ms of rows every 5 ms
    assert rows["none"] == 1
    assert run["frames"] == 2 * FRAMES and run["episodes"] == 2


def test_each_frames_skins_are_the_latest_raw_row(run):
    assert run["join"]["share"] == 1.0


def test_the_mean_is_about_half_a_frame_older_than_the_row(run):
    age = run["age_ms"]
    assert 0.0 <= age["row_median"] < 5.0
    assert 28.0 <= age["mean_median"] - age["row_median"] <= 36.0


def test_untouched_rows_equal_their_mean(run):
    for side in ("left", "right"):
        assert run["quiet"]["sum_diff_counts"][side]["median"] == 0.0


def test_the_flicker_while_held_is_measured_per_pad(run):
    steady = run["contact"]["steady"]
    assert steady["frames"] >= 10
    assert steady["left"]["median"] == pytest.approx(0.0, abs=1e-9)
    assert 0.09 <= steady["right"]["median"] <= 0.11  # 600 counts against 6000
    assert 0.04 <= steady["both"]["median"] <= 0.06


def test_the_row_leads_the_mean_on_the_rise_and_lags_on_the_fall(run):
    changing = run["contact"]["changing"]
    assert changing["rising"] >= 6 and changing["falling"] >= 2
    assert changing["lead_on_rise"] == 1.0
    assert changing["lag_on_fall"] == 1.0
    assert changing["both"]["median"] > 0.1


def test_the_report_prints_the_summary(tmp_path, capsys):
    root = _write(tmp_path / "franka")
    assert sfm.main([str(root), "--zero-s", "0.5"]) == 0
    text = capsys.readouterr().out
    for line in (
        "2 episodes, 60 frames at 15 fps",
        "raw rows per frame",
        "the latest raw row",
        "untouched",
        "in contact",
        "steady",
        "changing",
    ):
        assert line in text
