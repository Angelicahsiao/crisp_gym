"""High-rate tactile CSVs recorded next to a LeRobot dataset (`tactile_raw/`).

The dataset stores ONE tactile sample per frame (15 Hz) under
`extra.tactile.<side>` together with `extra.tactile.<side>.source_stamp_ns`,
the stamp of the sample that was picked. The full stream (~200 Hz, with gaps)
sits in

    <dataset>/tactile_raw/episode_<NNNNNN>_<side>.csv

with the columns `episode_index, raw_episode_index, source_stamp_ns, ...,
taxel_0 .. taxel_<T-1>`. `source_stamp_ns` is int64 Unix-epoch nanoseconds and
is the SAME clock as the per-frame stamp in the dataset, so a frame is joined to
its CSV row by exact stamp equality — no value matching, no resampling of the
dataset. The number of taxels is read from the file.

The Franka recordings (`franka_electricbox`, owner 2026-12-22) have no stamp
column in the dataset. Their CSVs carry `receive_monotonic_ns`, the recording
PC's `time.monotonic_ns()` when a message arrived (before `source_stamp_ns`, the
sensor's own), and `episode_<NNNNNN>_frames.csv` gives each frame a time on that
clock too, by its timing (episode 0: the skins start 70 ms before the first frame
and end 58 ms after the last): `frame_index, data_fn_start_monotonic_ns,
data_fn_end_monotonic_ns`, when the recorder gathered it. Read the skins with
`stamp_column=RECEIVE_COLUMN` and the frames with `load_frames_csv`;
`match_by_value` finds the row a frame holds, which proves the join
(`latch_presses.py`, RUN_SHEETS sheet 27).

Two things this module is careful about:

  * CAUSALITY. `windows()` holds the last sample AT OR BEFORE each grid time.
    It never interpolates towards a later sample, so a window is exactly what a
    process running online at that instant could have seen.
  * GAPS. The stream is bursty (median interval ~5 ms, single intervals of
    30 ms and more). Windows are therefore cut on a fixed TIME grid, not by row
    count, and the age of every held sample is returned so a caller can mask or
    weight stale values.

numpy + pandas only. No ROS, no crisp_py, no lerobot: runs on the GPU PC.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

STAMP_COLUMN = "source_stamp_ns"
RECEIVE_COLUMN = "receive_monotonic_ns"
TAXEL_PREFIX = "taxel_"
FRAMES_SIDE = "frames"
FRAME_COLUMNS = ("frame_index", "data_fn_start_monotonic_ns", "data_fn_end_monotonic_ns")


def side_of(key: str) -> str:
    """Dataset column -> the <side> used in the CSV file name.

    `extra.tactile.left` -> `left`; `left_tactile` / `extra.left_tactile` -> `left`.
    """
    last = key.split(".")[-1]
    for affix in ("_tactile", "tactile_"):
        last = last.replace(affix, "")
    return last


def csv_path(raw_dir: Path | str, episode: int, side: str) -> Path:
    """Path of one episode's stream for one sensor."""
    return Path(raw_dir) / f"episode_{int(episode):06d}_{side}.csv"


def frames_csv_path(raw_dir: Path | str, episode: int) -> Path:
    """Path of one episode's frame times (the Franka recordings)."""
    return csv_path(raw_dir, episode, FRAMES_SIDE)


def load_csv(path: Path | str, stamp_column: str = STAMP_COLUMN) -> tuple[np.ndarray, np.ndarray]:
    """Read one stream. Returns (stamps int64 [M], taxels float32 [M, T]).

    `stamp_column`: the clock to use, `RECEIVE_COLUMN` for the Franka recordings.
    Rows are sorted by stamp (stable), taxel columns by their index.
    """
    import pandas as pd

    df = pd.read_csv(path, dtype={stamp_column: "int64"})
    if stamp_column not in df.columns:
        raise KeyError(f"{path}: no '{stamp_column}' column. Columns: {list(df.columns)[:8]} ...")
    taxel_cols = [c for c in df.columns if c.startswith(TAXEL_PREFIX)]
    if not taxel_cols:
        raise KeyError(f"{path}: no '{TAXEL_PREFIX}*' columns.")
    taxel_cols.sort(key=lambda c: int(c[len(TAXEL_PREFIX) :]))
    stamps = df[stamp_column].to_numpy(np.int64)
    order = np.argsort(stamps, kind="stable")
    return stamps[order], df[taxel_cols].to_numpy(np.float32)[order]


def load_frames_csv(path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(frame_index, data_fn_start, data_fn_end), int64 [N] each, sorted by frame."""
    import pandas as pd

    df = pd.read_csv(path, dtype=dict.fromkeys(FRAME_COLUMNS, "int64"))
    missing = [c for c in FRAME_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"{path}: no {missing} column. Columns: {list(df.columns)}")
    df = df.sort_values(FRAME_COLUMNS[0], kind="stable")
    return tuple(df[c].to_numpy(np.int64) for c in FRAME_COLUMNS)


def match_by_value(
    stamps: np.ndarray, taxels: np.ndarray, frame_taxels: np.ndarray, before_ns: np.ndarray
) -> np.ndarray:
    """Per frame, the LAST row at or before `before_ns` whose taxels equal the frame's; -1 if none.

    For a dataset that keeps no stamp of the sample it picked. Equal is exact in
    float32 (raw counts are), with -0.0 taken as 0.0. Rows of identical taxels
    (untouched pads) cannot be told apart, so the latest is taken.
    """
    stamps = np.asarray(stamps, dtype=np.int64)
    rows = np.ascontiguousarray(np.asarray(taxels, dtype=np.float32) + np.float32(0.0))
    wanted = np.ascontiguousarray(np.asarray(frame_taxels, dtype=np.float32) + np.float32(0.0))
    before = np.asarray(before_ns, dtype=np.int64).reshape(-1)
    by_value: dict[bytes, list[int]] = {}
    for i, row in enumerate(rows):
        by_value.setdefault(row.tobytes(), []).append(i)
    out = np.full(len(wanted), -1, dtype=np.int64)
    for n, row in enumerate(wanted):
        hits = np.asarray(by_value.get(row.tobytes(), []), dtype=np.int64)
        hits = hits[stamps[hits] <= before[n]]
        if hits.size:
            out[n] = hits[np.argmax(stamps[hits])]
    return out


def match_frames(stamps: np.ndarray, frame_stamps: np.ndarray) -> np.ndarray:
    """CSV row of each frame by EXACT stamp equality; -1 where there is none.

    Compare in int64: a stamp that went through float32 has a resolution of
    minutes and must not be accepted as a match.
    """
    stamps = np.asarray(stamps, dtype=np.int64)
    frame_stamps = np.asarray(frame_stamps, dtype=np.int64).reshape(-1)
    if len(stamps) == 0:
        return np.full(len(frame_stamps), -1, dtype=np.int64)
    i = np.clip(np.searchsorted(stamps, frame_stamps), 0, len(stamps) - 1)
    return np.where(stamps[i] == frame_stamps, i, -1)


def interval_stats(dt_ms: np.ndarray, *, gap_factor: float = 2.0) -> dict:
    """Statistics of sample intervals (ms), e.g. pooled over many episodes.

    `gap_time_fraction` is the share of the recording spent inside intervals
    longer than `gap_factor` x the median interval.
    """
    dt = np.asarray(dt_ms, dtype=np.float64)
    if len(dt) == 0:
        return {"intervals": 0}
    med = float(np.median(dt))
    total = float(dt.sum())
    return {
        "intervals": int(len(dt)),
        "mean_rate_hz": float(len(dt) / total * 1e3) if total > 0 else float("nan"),
        "dt_ms_median": med,
        "dt_ms_p99": float(np.percentile(dt, 99)),
        "dt_ms_max": float(dt.max()),
        "gap_time_fraction": float(dt[dt > gap_factor * med].sum() / total) if total > 0 else 0.0,
    }


def stream_stats(stamps: np.ndarray, *, gap_factor: float = 2.0) -> dict:
    """Rate and gaps of ONE stream (see `interval_stats`)."""
    stamps = np.asarray(stamps, dtype=np.int64)
    return interval_stats(np.diff(stamps) / 1e6, gap_factor=gap_factor)


def windows(
    stamps: np.ndarray,
    taxels: np.ndarray,
    end_stamps: np.ndarray,
    *,
    length: int,
    rate_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-length causal windows on a time grid ending at each `end_stamps`.

    Grid time j of window n is  end_stamps[n] - (length - 1 - j) / rate_hz, so
    the LAST column is the instant `end_stamps[n]` itself. Each grid point takes
    the last sample at or before it (zero-order hold).

    Returns:
        values  float32 [N, length, T]
        age_ms  float32 [N, length]   grid time minus the stamp of the held
                sample. Large = a gap in the stream. NEGATIVE = the grid point
                lies before the first sample of the stream (the first sample
                was used); treat those as padding.
    """
    stamps = np.asarray(stamps, dtype=np.int64)
    taxels = np.asarray(taxels)
    end_stamps = np.asarray(end_stamps, dtype=np.int64).reshape(-1)
    if length < 1:
        raise ValueError("length must be >= 1")
    if len(stamps) == 0:
        raise ValueError("empty stream")
    if len(stamps) != len(taxels):
        raise ValueError(f"{len(stamps)} stamps but {len(taxels)} taxel rows")
    period_ns = 1e9 / float(rate_hz)
    back = np.round((length - 1 - np.arange(length)) * period_ns).astype(np.int64)
    grid = end_stamps[:, None] - back[None, :]
    idx = np.searchsorted(stamps, grid, side="right") - 1
    idx = np.clip(idx, 0, len(stamps) - 1)
    age_ms = ((grid - stamps[idx]) / 1e6).astype(np.float32)
    return taxels[idx].astype(np.float32, copy=False), age_ms
