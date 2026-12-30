#!/usr/bin/env python3
"""Does the recorded gripper width follow the fingers seen by the camera?

For a gripper whose width comes from a sensor (e.g. the distance sensor of a
handheld UMI). track_points.py followed one point on each finger; this script
compares the distance between the two points with the recorded gripper width,
frame by frame, and shows where they do not move together: a sensor that
freezes, spikes, jumps or reports late. Nothing is calibrated and nothing is
converted to millimetres; only the trend is compared. The dataset is only read.

    # 1. click one point on each finger (the same spot in every episode)
    python crisp_gym/scripts/click_track_points.py \\
        --root /workspace/datasets/umi_electricbox/lerobot \\
        --camera observation.images.oakw_cam --points left_hole right_hole \\
        --out /workspace/datasets/umi_electricbox/finger_queries.json
    # 2. follow them (GPU)
    python crisp_gym/scripts/track_points.py \\
        --root /workspace/datasets/umi_electricbox/lerobot \\
        --queries /workspace/datasets/umi_electricbox/finger_queries.json \\
        --robotrack-repo /workspace/team/anglica/robotrack \\
        --out /workspace/datasets/umi_electricbox/finger_tracks --preview 0 1 2
    # 3. compare
    python crisp_gym/scripts/check_gripper_width.py \\
        --root /workspace/datasets/umi_electricbox/lerobot \\
        --tracks /workspace/datasets/umi_electricbox/finger_tracks \\
        --out /workspace/datasets/umi_electricbox/gripper_check

HOW THEY ARE COMPARED

    The camera is fixed to the gripper, so one finger distance in the image
    always means one gripper width. That relation is read off the recording
    itself: for each finger distance, the usual sensor value (a smooth curve
    through all episodes that a minority of bad values does not pull). A frame
    differs when the sensor is more than --tolerance of its range away from the
    usual value for that finger distance, also allowing --slack frames of
    timing. Frames where a finger point is hidden are left out.

    A fault that is the same in every episode becomes "usual" and is not
    marked: look at all_episodes.png, where a healthy sensor gives one
    rising band. The more episodes, the better the usual value; with one or two
    a long fault can pull it.

WRITTEN (--out)

    episode_000012.png   the sensor, and the finger distance drawn on the
                         sensor's scale, over the episode; frames that differ
                         are shaded
    all_episodes.png     sensor against finger distance in pixels, every frame
    summary.csv          one row per episode, the numbers printed

PRINTED, per episode

    r        correlation of the finger distance (pixels) with the sensor
    lag      frames the sensor is behind the camera (+) or ahead of it (-)
    differ   frames that differ, and where
    verdict  ok, or CHECK with the reason

A CHECK says that the two disagree, not which one is wrong: look at those
frames in track_points.py's preview before blaming the sensor. The recorded
gripper value is usually clipped to 0..1, so a sensor reading beyond the limits
shows as a flat top or bottom. Exit status 1 when an episode needs a look.

Needs numpy, pandas/pyarrow and matplotlib; no GPU and no lerobot. Keep
check_dataset_timing.py in the same folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_dataset_timing import runs  # noqa: E402

logger = logging.getLogger("check_gripper_width")

STATE = "observation.state"
GRIPPER = "observation.state.gripper"
MIN_R = 0.9  # below this the two do not share a trend
MAX_LAG = 2.0  # frames
MIN_MOTION = 0.1  # share of the whole range that counts as "it moved"
SENSOR, FINGERS, DIFFERS = "#257de0", "#f47230", "#dc3c3d"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


@dataclass
class Episode:
    """One episode: the finger distance in pixels (NaN = a point hidden) and the sensor."""

    index: int
    fingers: np.ndarray
    sensor: np.ndarray
    expected: np.ndarray = field(default_factory=lambda: np.empty(0))
    differs: np.ndarray = field(default_factory=lambda: np.empty(0, bool))


# ── the comparison (numpy only) ───────────────────────────────────────────────


def finger_distance(tracks: np.ndarray, visible: np.ndarray, a: int, b: int) -> np.ndarray:
    """Distance in pixels between points a and b per frame; NaN where either is hidden."""
    d = np.linalg.norm(np.asarray(tracks[:, a] - tracks[:, b], np.float64), axis=1)
    d[~(visible[:, a] & visible[:, b])] = np.nan
    return d


def span(values: np.ndarray) -> float:
    """The range of the finite values without their most extreme 1 % (0 when there are none)."""
    v = values[np.isfinite(values)]
    return float(np.subtract(*np.percentile(v, [99.5, 0.5]))) if v.size else 0.0


def usual_sensor(episodes: list[Episode], bins: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """The usual sensor value per finger distance, as a curve (distances, values).

    Every episode gives its median per bin of finger distance, so the long
    stretches with the gripper open or closed do not outweigh the movement. A
    smooth curve (a cubic) goes through those medians with the least sum of
    ABSOLUTE errors, so a minority of bad ones does not pull it.
    """
    x = np.concatenate([e.fingers for e in episodes])
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise SystemExit("both finger points are never visible together: nothing to compare")
    first, last = np.percentile(x, [0.5, 99.5])
    if last <= first:
        raise SystemExit("the finger distance never changes: nothing to compare")
    at, value = [], []
    for e in episodes:
        ok = np.isfinite(e.fingers) & np.isfinite(e.sensor)
        where = np.clip((e.fingers[ok] - first) / (last - first) * bins, 0, bins - 1).astype(int)
        for k in np.unique(where):
            at.append(np.median(e.fingers[ok][where == k]))
            value.append(np.median(e.sensor[ok][where == k]))
    if not at:
        raise SystemExit("the sensor has no value in any tracked frame: nothing to compare")
    value = np.asarray(value)

    def terms(d):
        return np.vander((np.asarray(d) - first) / (last - first) * 2 - 1, 4)

    A, weight = terms(at), np.ones(len(value))
    floor = 1e-4 * max(float(np.ptp(value)), 1e-9)
    for _ in range(100):  # least absolute error, by reweighted least squares
        w = np.sqrt(weight)
        coef = np.linalg.lstsq(A * w[:, None], value * w, rcond=None)[0]
        weight = 1 / np.maximum(np.abs(A @ coef - value), floor)
    grid = np.linspace(first, last, 200)
    return grid, np.clip(terms(grid) @ coef, value.min(), value.max())


def differing(sensor: np.ndarray, expected: np.ndarray, tolerance: float, slack: int) -> np.ndarray:
    """Frames whose sensor value is beyond ``tolerance`` of every expected value within ``slack`` frames.

    A frame without a sensor value differs; one without a finger distance cannot be judged.
    """
    n = len(sensor)
    seen = np.isfinite(expected)
    # Bridged, so a hidden neighbour does not narrow the slack of a visible frame.
    bridged = fill_gaps(expected)
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    for k in range(-slack, slack + 1):
        src = np.clip(np.arange(n) + k, 0, n - 1)
        lo, hi = np.fmin(lo, bridged[src]), np.fmax(hi, bridged[src])
    return seen & ~((sensor >= lo - tolerance) & (sensor <= hi + tolerance))


def fill_gaps(values: np.ndarray) -> np.ndarray:
    """Linear interpolation over the non-finite entries."""
    ok = np.isfinite(values)
    return np.interp(np.arange(len(values)), np.flatnonzero(ok), values[ok]) if ok.any() else values


def sensor_lag(e: Episode, most: int = 10) -> float:
    """Frames the sensor is behind the fingers (+): the shift with the least mean difference.

    It compares the values, not their speeds: in a slow grip the speeds are
    mostly tracker noise.
    """
    t = np.arange(len(e.sensor))
    expected = fill_gaps(e.expected)
    ok = np.isfinite(e.sensor) & (t >= most) & (t < len(t) - most)
    if not ok.any() or not np.isfinite(expected).all():
        return float("nan")
    shifts = np.arange(-4 * most, 4 * most + 1) / 4
    miss = [np.abs(e.sensor[ok] - np.interp(t[ok] - k, t, expected)).mean() for k in shifts]
    return float(shifts[int(np.argmin(miss))])


def judge(e: Episode, sensor_span: float, finger_span: float) -> dict:
    """One episode's numbers and verdict."""
    both = np.isfinite(e.fingers) & np.isfinite(e.sensor)
    seen = float(np.isfinite(e.fingers).mean())
    fingers_moved = span(e.fingers) > MIN_MOTION * finger_span
    sensor_moved = span(e.sensor) > MIN_MOTION * sensor_span and sensor_span > 0
    r = lag = float("nan")
    reasons = []
    if seen < 0.5:
        reasons.append(f"the fingers are tracked in only {seen:.0%} of the frames")
    if not both.any():
        pass  # nothing to compare
    elif fingers_moved and not sensor_moved:
        reasons.append("the sensor hardly moves while the fingers do")
    elif sensor_moved and not fingers_moved:
        reasons.append("the sensor moves while the fingers hardly do")
    elif fingers_moved and both.sum() > 10:
        r = float(np.corrcoef(e.fingers[both], e.sensor[both])[0, 1])
        lag = sensor_lag(e)
        if r < 0:
            reasons.append("the sensor moves the opposite way")
        elif r < MIN_R:
            reasons.append("the trends differ")
        if abs(lag) >= MAX_LAG:
            reasons.append(f"the sensor is {abs(lag):.1f} frames {'late' if lag > 0 else 'early'}")
    stretches = runs(e.differs)
    if stretches:
        shown = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in stretches[:6])
        more = f" and {len(stretches) - 6} more" if len(stretches) > 6 else ""
        reasons.append(f"differs at frame(s) {shown}{more}")
    return {
        "episode": e.index,
        "frames": len(e.sensor),
        "tracked_share": round(seen, 3),
        "r": round(r, 3),
        "lag_frames": round(lag, 2),
        "differing_frames": int(e.differs.sum()),
        "verdict": "CHECK" if reasons else "ok",
        "reason": "; ".join(reasons),
    }


def compare(episodes: list[Episode], tolerance: float = 0.1, slack: int = 2):
    """Fill in every episode's expected value and differing frames.

    Returns (the usual curve, one row of numbers per episode).
    """
    curve = usual_sensor(episodes)
    sensor_span = span(np.concatenate([e.sensor for e in episodes]))
    finger_span = span(np.concatenate([e.fingers for e in episodes]))
    for e in episodes:
        e.expected = np.interp(e.fingers, *curve)
        e.expected[~np.isfinite(e.fingers)] = np.nan
        e.differs = differing(e.sensor, e.expected, tolerance * sensor_span, slack)
    return curve, [judge(e, sensor_span, finger_span) for e in episodes]


# ── reading ───────────────────────────────────────────────────────────────────


def gripper_column(root: Path, asked: str | None) -> tuple[str, int]:
    """(column, index within it) of the recorded gripper width."""
    info = root / "meta" / "info.json"
    if not info.is_file():
        raise SystemExit(f"{info} does not exist: --root is the folder with meta/ and data/")
    features = json.loads(info.read_text()).get("features", {})
    if asked:
        if asked not in features:
            raise SystemExit(f"{asked!r} is not a column; gripper-like ones: "
                             f"{[k for k in features if 'grip' in k.lower()]}")
        return asked, 0
    if GRIPPER in features:
        return GRIPPER, 0
    names = (features.get(STATE) or {}).get("names")
    if isinstance(names, list):
        hits = [i for i, n in enumerate(names) if "gripper" in str(n).lower()]
        if len(hits) == 1:
            return STATE, hits[0]
    raise SystemExit("cannot tell which column is the gripper width; choose one with --gripper: "
                     f"{[k for k in features if 'grip' in k.lower()] or list(features)}")


def read_sensor(root: Path, column: str, dim: int, wanted: set[int]) -> dict[int, np.ndarray]:
    """{episode: the gripper width per frame}."""
    import pandas as pd

    files = sorted((root / "data").glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"no data/*/*.parquet under {root}")
    parts = []
    for f in files:
        df = pd.read_parquet(f, columns=["episode_index", "frame_index", column])
        parts.append(df[df["episode_index"].isin(wanted)])
    df = pd.concat(parts, ignore_index=True).sort_values(["episode_index", "frame_index"])
    return {
        int(ep): np.asarray([np.ravel(v)[dim] for v in rows[column]], np.float64)
        for ep, rows in df.groupby("episode_index")
    }


def load_episodes(root: Path, tracks: Path, points, column: str, dim: int, only) -> list[Episode]:
    """The tracked episodes with their sensor values."""
    files = {int(p.stem.split("_")[-1]): p for p in sorted(tracks.glob("episode_*.npz"))}
    if only is not None:
        missing = sorted(set(only) - set(files))
        if missing:
            logger.warning("no tracks for episode(s) %s: skipped", missing)
        files = {ep: p for ep, p in files.items() if ep in set(only)}
    if not files:
        raise SystemExit(f"no episode_*.npz to compare in {tracks}: run track_points.py first")
    sensor = read_sensor(root, column, dim, set(files))
    out = []
    for ep, path in files.items():
        with np.load(path) as z:
            names = [str(p) for p in z["points"]]
            pair = list(points) if points else names
            if len(pair) != 2 or not set(pair) <= set(names):
                raise SystemExit(f"{path.name} has the points {names}: name the two finger points "
                                 "with --points A B")
            d = finger_distance(z["tracks"], z["visible"], *(names.index(p) for p in pair))
        if ep not in sensor or len(sensor[ep]) != len(d):
            logger.warning("episode %d: %d tracked frames but %d rows in the dataset: skipped "
                           "(tracks of another version of it?)", ep, len(d), len(sensor.get(ep, [])))
            continue
        out.append(Episode(ep, d, sensor[ep]))
    if not out:
        raise SystemExit("no episode of the tracks fits this dataset")
    return out


# ── pictures ──────────────────────────────────────────────────────────────────


def _axes(width: float, height: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    return plt, fig, ax


def plot_episode(e: Episode, row: dict, label: str, path: Path) -> None:
    """The sensor and the fingers over one episode, on the sensor's scale."""
    plt, fig, ax = _axes(11, 3.8)
    t = np.arange(len(e.sensor))
    for k, (a, b) in enumerate(runs(e.differs)):
        ax.axvspan(a - 0.5, b + 0.5, color=DIFFERS, alpha=0.18, linewidth=0,
                   label="they differ" if k == 0 else None)
    # The fingers are the wider line underneath, so both show where they agree.
    ax.plot(t, e.expected, color=FINGERS, linewidth=4.5, solid_capstyle="round",
            label="fingers in the image (on the sensor's scale)")
    ax.plot(t, e.sensor, color=SENSOR, linewidth=1.6, label="sensor (recorded)")
    ax.set_xlabel("frame", color=MUTED)
    ax.set_ylabel(label, color=MUTED)
    ax.set_xlim(0, max(len(t) - 1, 1))
    ax.margins(y=0.08)
    ax.set_title(f"Episode {e.index}: {row['reason'] or 'same trend'}", loc="left", color=INK,
                 fontsize=11, wrap=True)
    fig.legend(loc="outside lower left", ncols=3, frameon=False, labelcolor=INK, fontsize=9)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_all(episodes: list[Episode], curve, label: str, path: Path) -> None:
    """Every frame: the sensor against the finger distance in pixels."""
    plt, fig, ax = _axes(6.8, 5.2)
    x = np.concatenate([e.fingers for e in episodes])
    y = np.concatenate([e.sensor for e in episodes])
    bad = np.concatenate([e.differs for e in episodes])
    ax.scatter(x[~bad], y[~bad], s=9, color=SENSOR, alpha=0.35, linewidths=0, label="frames")
    ax.scatter(x[bad], y[bad], s=16, color=DIFFERS, marker="x", linewidths=1.1,
               label="frames that differ")
    ax.plot(*curve, color=INK, linewidth=1.4, label="usual value")
    ax.set_xlabel("distance between the finger points (pixels)", color=MUTED)
    ax.set_ylabel(label, color=MUTED)
    ax.set_title(f"Sensor against fingers, {len(episodes)} episode(s)", loc="left", color=INK,
                 fontsize=11)
    fig.legend(loc="outside lower left", ncols=3, frameon=False, labelcolor=INK, fontsize=9)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ── the run ───────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Does the recorded gripper width follow the fingers seen by the camera?",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See the module docstring for how they are compared.",
    )
    p.add_argument("--root", required=True, help="LeRobot dataset folder (only read)")
    p.add_argument("--tracks", required=True, help="the --out folder of track_points.py")
    p.add_argument("--out", required=True, help="folder for the pictures and summary.csv")
    p.add_argument("--points", nargs=2, default=None, metavar=("A", "B"),
                   help="the two finger points (default: the tracks' only two)")
    p.add_argument("--gripper", default=None, metavar="COLUMN",
                   help=f"the recorded width (default: {GRIPPER}, else the gripper in {STATE})")
    p.add_argument("--episodes", type=int, nargs="*", default=None, help="only these episodes")
    p.add_argument("--tolerance", type=float, default=0.1,
                   help="how far off counts as different, as a share of the sensor's range")
    p.add_argument("--slack", type=int, default=2, help="frames of timing difference to allow")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0 < args.tolerance < 1 or args.slack < 0:
        raise SystemExit("--tolerance is a share between 0 and 1, and --slack is not negative")
    logging.basicConfig(level="INFO", force=True, format="%(levelname)s %(message)s")
    root, out = Path(args.root), Path(args.out)
    column, dim = gripper_column(root, args.gripper)
    label = column if column != STATE else f"{column}[{dim}]"
    episodes = load_episodes(root, Path(args.tracks), args.points, column, dim, args.episodes)
    curve, rows = compare(episodes, args.tolerance, args.slack)

    out.mkdir(parents=True, exist_ok=True)
    for e, row in zip(episodes, rows):
        plot_episode(e, row, label, out / f"episode_{e.index:06d}.png")
    plot_all(episodes, curve, label, out / "all_episodes.png")
    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"gripper width: {label}, against the finger distance in {len(rows)} episode(s)\n")
    print(f"{'ep':>5} {'frames':>6} {'tracked':>7} {'r':>6} {'lag':>5} {'differ':>6}  verdict")
    for row in rows:
        print(f"{row['episode']:>5} {row['frames']:>6} {row['tracked_share']:>7.0%} {row['r']:>6.3f} "
              f"{row['lag_frames']:>5.1f} {row['differing_frames']:>6}  {row['verdict']}"
              + (f": {row['reason']}" if row["reason"] else ""))
    bad = [r["episode"] for r in rows if r["verdict"] != "ok"]
    print(f"\n{'all episodes follow the fingers' if not bad else f'look at episode(s) {bad}'}; "
          f"pictures in {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
