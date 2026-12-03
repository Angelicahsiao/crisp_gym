#!/usr/bin/env python3
"""Check a LeRobot dataset's timing: its timestamps, its episode ends, and the camera's lag behind the pose.

Three checks, for problems the training loader does not notice:

  stamps  every episode, no video decoding: the timestamp column starts at 0
          and steps by 1/fps, frame_index runs 0..n-1 without gaps, and the
          episode's stretch of video is as long as its rows. LeRobot writes
          timestamp = frame_index / fps, so this checks the bookkeeping, not
          when the frames were captured. The lag check measures that.

  ends    every episode: rows at the end that show the NEXT episode's image
          (its stretch of video runs into the next episode's) or have no image
          at all. Training uses such rows as observations of this episode.

  lag     8 evenly spaced episodes (or --episodes / --all-episodes): how many
          frames the camera is AHEAD of (+) or BEHIND (-) the pose. The
          estimate is the shift k at which the image change between rows
          correlates best with the pose speed k rows later, for the whole
          episode and for each third, with r = that best correlation. Also
          lists stretches where the image froze while the hand moved (a camera
          stall). --windows prints the lag in 6 s windows along each episode;
          --out DIR writes a picture per episode (pose speed, image change,
          the window lags, and frames where the lag changes most).

READING THE LAG: a steady value close to 0 (for example +0.5) in every third
and every episode is a constant offset of under a frame. Values that change
from episode to episode, or within one, are not one fixed delay. The estimate
needs the picture to change when the hand moves; it is unreliable (low r, or
values that jump back and forth) where it does not: a camera pulling a door
that moves with it (the door-pull phase of umi_electricbox), gripper motion
(not in the pose speed), or the hand standing still. Look at the picture
(--out) before trimming data over a lag.

    python crisp_gym/scripts/check_dataset_timing.py /workspace/datasets/umi_electricbox/lerobot \\
        --camera observation.images.oakw_cam

    # the same windows and pictures as the umi_electricbox investigation
    python crisp_gym/scripts/check_dataset_timing.py /workspace/datasets/umi_electricbox/lerobot \\
        --checks lag --episodes 41 96 69 27 --windows --out /workspace/team/anglica/lag_check

Exit status 1 when stamps or ends find a problem (the lag is information only).
Needs lerobot (and OpenCV for the frames); runs on the GPU PC or anywhere the
dataset is, without a GPU.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

logger = logging.getLogger("check_dataset_timing")

CHECKS = ("stamps", "ends", "lag")
DOWN = 4  # images are compared at 1/4 of their size


# ── the lag (numpy only) ──────────────────────────────────────────────────────


def pose_speed(pose: np.ndarray) -> np.ndarray:
    """Speed between consecutive rows, position and rotation each scaled to unit spread.

    ``pose`` is [T, D]: position in dims 0-2 and, if present, a rotation
    (rot6d, or any other form) in dims 3 and up. Returns [T - 1].
    """
    pose = np.asarray(pose, np.float64)
    v = np.linalg.norm(np.diff(pose[:, :3], axis=0), axis=1)
    v = v / (v.std() + 1e-12)
    if pose.shape[1] > 3:
        w = np.linalg.norm(np.diff(pose[:, 3:9], axis=0), axis=1)
        v = v + w / (w.std() + 1e-12)
    return v


def image_change(gray: np.ndarray) -> np.ndarray:
    """Mean absolute change between consecutive grey frames [T, h, w] -> [T - 1]."""
    gray = np.asarray(gray, np.float32)
    return np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))


def estimate_lag(img: np.ndarray, v: np.ndarray, scan=(-8, 20)) -> tuple[float, float, bool]:
    """(lag, r, at_edge): the shift k where corr(img[t], v[t + k]) peaks, refined to a fraction.

    Positive k: the image changes k rows BEFORE the pose does, i.e. the images
    are ahead of the pose. ``at_edge`` means the peak is at the end of the
    scanned range, so the true lag is at least that far.
    """
    ks = list(range(int(scan[0]), int(scan[1]) + 1))
    img, v = np.asarray(img, np.float64), np.asarray(v, np.float64)
    r = []
    for k in ks:
        a, b = (img[: len(img) - k], v[k:]) if k >= 0 else (img[-k:], v[: len(v) + k])
        n = min(len(a), len(b))
        if n > 10 and a[:n].std() > 0 and b[:n].std() > 0:
            r.append(np.corrcoef(a[:n], b[:n])[0, 1])
        else:
            r.append(np.nan)
    r = np.asarray(r)
    if not np.isfinite(r).any():
        return float("nan"), float("nan"), False
    i = int(np.nanargmax(r))
    peak = float(ks[i])
    if 0 < i < len(r) - 1 and np.isfinite(r[i - 1] + r[i + 1]):
        curve = r[i - 1] - 2 * r[i] + r[i + 1]
        if curve != 0:
            peak += 0.5 * (r[i - 1] - r[i + 1]) / curve
    return peak, float(r[i]), i in (0, len(r) - 1)


def thirds(img: np.ndarray, v: np.ndarray, scan=(-8, 20)) -> list[tuple[float, float, bool]]:
    """The lag of each third of the episode."""
    return [estimate_lag(img[p[0]: p[-1] + 1], v[p[0]: p[-1] + 1], scan)
            for p in np.array_split(np.arange(len(img)), 3) if len(p)]


def windows(img: np.ndarray, v: np.ndarray, win: int = 90, step: int = 15, scan=(-8, 8)):
    """[(start row, lag, r)] in windows of ``win`` rows every ``step`` rows."""
    return [(s, *estimate_lag(img[s: s + win], v[s: s + win], scan)[:2])
            for s in range(0, len(img) - win + 1, step)]


def runs(mask) -> list[tuple[int, int]]:
    """Stretches of True as (first, last) indices."""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def frozen_while_moving(img: np.ndarray, pose: np.ndarray):
    """Stretches where the image did not change while the hand clearly moved.

    Returns (stretches of 2+ frozen frames as (first, last, hand motion in mm),
    the number of single frozen frames, the typical hand motion per row in mm).
    A frozen frame is one whose change is under 10% of the episode's median;
    the hand moved clearly when it travelled over half its typical step per
    frozen frame (+-1 row for timing). A single frozen frame is usually just a
    motion stop; two or more in a row while moving point to a camera stall.
    """
    img = np.asarray(img, np.float64)
    mm = np.linalg.norm(np.diff(np.asarray(pose, np.float64)[:, :3], axis=0), axis=1) * 1000.0
    step = float(np.median(mm)) if len(mm) else 0.0
    out, singles = [], 0
    for a, b in runs(img < 0.1 * np.median(img)):
        moved = float(mm[max(0, a - 1): b + 2].sum())
        if moved > 0.5 * step * (b - a + 3):
            if b > a:
                out.append((a, b, moved))
            else:
                singles += 1
    return out, singles, step


# ── the stamps and the ends (numpy only) ──────────────────────────────────────


def stamp_problems(timestamps, frame_index, fps: float, video_frames: float | None = None,
                   tolerance_s: float = 1e-4) -> list[str]:
    """What is wrong with one episode's timestamp / frame_index columns and video length."""
    ts = np.asarray(timestamps, np.float64).reshape(-1)
    fi = np.asarray(frame_index, np.int64).reshape(-1)
    n, out = len(ts), []
    if n == 0:
        return ["no rows"]
    if abs(ts[0]) > tolerance_s:
        out.append(f"starts at {ts[0]:.4f} s, not 0")
    dt = np.diff(ts)
    bad = np.flatnonzero(np.abs(dt - 1.0 / fps) > tolerance_s)
    if bad.size:
        worst = int(bad[np.argmax(np.abs(dt[bad] - 1.0 / fps))])
        out.append(f"{bad.size} step(s) not 1/fps: rows {worst}->{worst + 1} are {dt[worst] * 1000:.1f} ms apart "
                   f"(expected {1000.0 / fps:.1f})")
    if not np.array_equal(fi, np.arange(n)):
        gaps = int(np.count_nonzero(np.diff(fi) != 1))
        out.append(f"frame_index is not 0..{n - 1} ({gaps} break(s), starts at {fi[0]})")
    if video_frames is not None and abs(video_frames - n) > 1:
        out.append(f"its video covers {video_frames:.1f} frames for {n} rows")
    return out


def overflow_rows(tail: list, head: list) -> int:
    """How many of this episode's last rows show exactly the next episode's first images.

    ``tail`` and ``head`` are downscaled images (None where a row has no image).
    The largest m with tail[-m:] == head[:m] frame for frame.
    """
    for m in range(min(len(tail), len(head)), 0, -1):
        if all(a is not None and b is not None and np.array_equal(a, b)
               for a, b in zip(tail[-m:], head[:m])):
            return m
    return 0


# ── the dataset ───────────────────────────────────────────────────────────────


def default_camera(root, camera: str | None) -> str:
    """--camera, or the dataset's only camera (read from meta/info.json, without loading the dataset)."""
    if camera:
        return camera
    import json

    info = Path(root) / "meta" / "info.json"
    if not info.is_file():
        raise SystemExit(f"{info} does not exist: is {root} a LeRobot dataset (the folder with meta/ and data/)?")
    features = json.loads(info.read_text()).get("features", {})
    cameras = [k for k, f in features.items() if isinstance(f, dict) and f.get("dtype") in ("video", "image")]
    if len(cameras) == 1:
        return cameras[0]
    raise SystemExit(f"the dataset has {len(cameras)} cameras {cameras}: choose one with --camera")


def default_pose_key(ds, pose_key: str | None) -> str:
    features = ds.meta.features
    if pose_key:
        if pose_key not in features:
            raise SystemExit(f"{pose_key!r} is not a column of this dataset")
        return pose_key
    for key in ("observation.state.cartesian", "observation.state"):
        if key in features:
            return key
    raise SystemExit("no observation.state.cartesian or observation.state column: choose one with --pose-key")


def video_frames_of(ds, episode: int, camera: str, fps: float) -> float | None:
    """The length of the episode's stretch of video in frames (v3.0 metadata), or None."""
    try:
        e = ds.meta.episodes[int(episode)]
        return float(e[f"videos/{camera}/to_timestamp"] - e[f"videos/{camera}/from_timestamp"]) * fps
    except Exception:  # noqa: BLE001 — older layouts do not store it
        return None


def video_file_of(ds, episode: int, camera: str):
    try:
        e = ds.meta.episodes[int(episode)]
        return (e[f"videos/{camera}/chunk_index"], e[f"videos/{camera}/file_index"])
    except Exception:  # noqa: BLE001
        return None


def evenly(episodes: list[int], n: int) -> list[int]:
    if len(episodes) <= n:
        return list(episodes)
    return [episodes[i] for i in np.unique(np.linspace(0, len(episodes) - 1, n).round().astype(int))]


def check_stamps(ds, ranges: dict, camera: str, fps: float, tolerance_s: float) -> list[int]:
    from check_policy_openloop import dataset_column

    ts, fi = dataset_column(ds, "timestamp"), dataset_column(ds, "frame_index")
    print(f"\n== stamps: {len(ranges)} episodes, fps {fps:g} (timestamp, frame_index, video length)")
    flagged = []
    for ep, (lo, hi) in sorted(ranges.items()):
        problems = stamp_problems(ts[lo:hi], fi[lo:hi], fps, video_frames_of(ds, ep, camera, fps), tolerance_s)
        if problems:
            flagged.append(ep)
            print(f"  episode {ep}: " + "; ".join(problems))
    print(f"  {'all fine' if not flagged else f'{len(flagged)} episode(s) with a problem: {flagged}'}")
    return flagged


def check_ends(src, ranges: dict, episodes: list[int], camera: str, fps: float, end_rows: int,
               drop_last: int) -> list[int]:
    ds = src.ds

    def image(ep, index):
        try:
            return src.frame(ep, index)[::DOWN, ::DOWN]
        except Exception:  # noqa: BLE001 — a row without an image is what this looks for
            return None

    order = sorted(ranges)
    print(f"\n== ends: the last {end_rows} rows of {len(episodes)} episode(s) "
          "(rows showing the next episode's image, or no image)")
    header = (f"  {'ep':>4} {'rows':>5} {'video frames':>12} {'next ep image':>13} {'no image':>8} "
              f"{'as observations':>15}")
    flagged, total_used = [], 0
    for ep in episodes:
        lo, hi = ranges[ep]
        n = hi - lo
        tail = [image(ep, i) for i in range(max(0, n - end_rows), n)]
        later = [e for e in order if e > ep]
        overflow = 0
        if later and video_file_of(ds, later[0], camera) == video_file_of(ds, ep, camera):
            nxt = later[0]
            nlo, nhi = ranges[nxt]
            head = [image(nxt, i) for i in range(min(end_rows, nhi - nlo))]
            overflow = overflow_rows(tail, head)
        missing = sum(t is None for t in tail)
        bad = overflow + missing
        used = max(0, bad - drop_last)
        total_used += used
        video = video_frames_of(ds, ep, camera, fps)
        if bad:
            if not flagged:
                print(header)
            flagged.append(ep)
            note = f"  <- at least {end_rows}: look with --end-rows {2 * end_rows}" if overflow == end_rows else ""
            print(f"  {ep:>4} {n:>5} {'n/a' if video is None else f'{video:.1f}':>12} {overflow:>13} "
                  f"{missing:>8} {used:>15}{note}")
    print(f"  {'all clean' if not flagged else f'{len(flagged)} episode(s) with bad end rows: {flagged}'}"
          + (f"; {total_used} of those rows are used as observations (after --drop-last {drop_last})"
             if flagged else ""))
    return flagged


def episode_lag(src, video, ep: int, pose_all: np.ndarray, tail: int, scan, win: int, step: int, wscan):
    """Everything the lag check measures for one episode."""
    lo, hi = src.ranges[ep]
    pose = pose_all[lo:hi]
    h, w = src.frame(ep, 0).shape[:2]
    small = video.frames(ep, [(max(1, h // DOWN), max(1, w // DOWN))])[0]
    gray = small.astype(np.float32).mean(-1)
    img, v = image_change(gray), pose_speed(pose)
    keep = max(len(img) - tail, 0)
    frozen, singles, typical = frozen_while_moving(img, pose)
    return {
        "episode": ep, "rows": hi - lo, "img": img, "v": v,
        "whole": estimate_lag(img[:keep], v[:keep], scan),
        "thirds": thirds(img[:keep], v[:keep], scan),
        "windows": windows(img, v, win, step, wscan),
        "frozen": frozen, "singles": singles, "typical_mm": typical,
        "missing": list(getattr(video, "last_missing", [])),
    }


def _cell(lag) -> str:
    peak, r, edge = lag
    if not np.isfinite(peak):
        return "n/a"
    return f"{peak:+6.2f} (r {r:.2f}){'*' if edge else ' '}"


def check_lag(src, episodes: list[int], pose_key: str, args) -> list[dict]:
    from check_policy_openloop import dataset_column
    from track_points import EpisodeVideo

    pose_all = dataset_column(src.ds, pose_key)
    if pose_all.ndim == 1:
        pose_all = pose_all[:, None]
    video = EpisodeVideo(src)
    scan, wscan = tuple(args.scan), tuple(args.window_scan)
    print(f"\n== lag: {len(episodes)} episode(s), pose from {pose_key}")
    print("  lag = images AHEAD of the pose, in frames (negative = images behind); "
          f"last {args.tail} rows left out of whole / thirds")
    print(f"  {'ep':>4} {'rows':>5}   {'whole episode':>18} {'first third':>18} {'middle third':>18} "
          f"{'last third':>18}   frozen while moving")
    results = []
    for ep in episodes:
        res = episode_lag(src, video, ep, pose_all, args.tail, scan, args.window, args.window_step, wscan)
        results.append(res)
        frozen = (", ".join(f"rows {a}-{b + 1}" for a, b, _ in res["frozen"]) if res["frozen"] else "never")
        print(f"  {ep:>4} {res['rows']:>5}   {_cell(res['whole']):>18} "
              + " ".join(f"{_cell(t):>18}" for t in res["thirds"]) + f"   {frozen}"
              + (f"   [{len(res['missing'])} row(s) without image]" if res["missing"] else ""))
    print("  * = peak at the end of the scan (--scan): the true lag is at least that far.")
    if args.windows:
        for res in results:
            print(f"\n  episode {res['episode']}: lag in {args.window}-row windows (start row: lag r)")
            for i in range(0, len(res["windows"]), 6):
                print("   " + "  ".join(f"{s:>4}: {lag:+5.1f} {r:.2f}" for s, lag, r in res["windows"][i:i + 6]))
            for a, b, moved in res["frozen"]:
                print(f"   image frozen rows {a}-{b + 1} ({b - a + 1} frames) while the hand moved {moved:.1f} mm "
                      f"(typical {res['typical_mm']:.2f} mm/row)")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        for res in results:
            path = write_picture(src, res, args.out, args.window, wscan)
            print(f"  wrote {path}")
    return results


def write_picture(src, res: dict, out_dir, win: int, wscan) -> str:
    """Pose speed and image change, the window lags, and 8 frames where the lag changes most."""
    import cv2

    ep, T, img, v = res["episode"], res["rows"], res["img"], res["v"]
    W, HC, HL = 1200, 170, 130
    sheet = np.full((HC + HL + 40, W, 3), 255, np.uint8)

    def x(t):
        return int(round(10 + (W - 20) * t / max(1, T - 1)))

    for arr, col in ((v, (200, 120, 0)), (img, (0, 0, 220))):
        y = np.clip(arr / (np.percentile(arr, 95) + 1e-12), 0, 1.2)
        pts = np.array([[x(t), int(HC - 10 - y[t] * (HC - 40) / 1.2)] for t in range(len(y))], np.int32)
        cv2.polylines(sheet, [pts], False, col, 1, cv2.LINE_AA)
    for a, b, _ in res["frozen"]:
        cv2.rectangle(sheet, (x(a), 22), (x(b + 1), HC - 8), (0, 0, 0), 2)
    cv2.putText(sheet, f"episode {ep}: pose speed (blue), image change (red), black box = image frozen while moving",
                (10, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    top = max(abs(int(wscan[0])), abs(int(wscan[1])), 1)

    def ly(lag):
        return int(HC + HL / 2 - lag * (HL / 2 - 8) / top)

    cv2.line(sheet, (10, ly(0)), (W - 10, ly(0)), (180, 180, 180), 1)
    for lag in (top, top // 2, -(top // 2), -top):
        cv2.line(sheet, (W - 14, ly(lag)), (W - 4, ly(lag)), (120, 120, 120), 1)
        cv2.putText(sheet, f"{lag:+d}", (W - 44, ly(lag) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1,
                    cv2.LINE_AA)
    for s, lag, r in res["windows"]:
        if np.isfinite(lag):
            cv2.circle(sheet, (x(s + win / 2), ly(lag)), 4, (0, 140, 0) if r > 0.5 else (0, 200, 255), -1)
    cv2.putText(sheet, f"lag per {win}-row window (dots, {-top:+d}..{top:+d} frames; grey line = 0; "
                "orange = weak, r <= 0.5)", (10, HC + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    lags = [lag for _, lag, _ in res["windows"]]
    if len(lags) > 1 and np.isfinite(lags).any():
        jumps = np.nan_to_num(np.abs(np.diff(lags)), nan=-1.0)
        centre = int(res["windows"][int(np.argmax(jumps)) + 1][0] + win / 2)
    else:
        centre = T // 2
    picks = np.clip(np.linspace(centre - 45, centre + 45, 8).round().astype(int), 0, T - 1)
    tw = W // 8
    strip = []
    for t in picks:
        try:
            f = src.frame(ep, int(t))
        except Exception:  # noqa: BLE001
            f = np.zeros((tw * 3 // 4, tw, 3), np.uint8)
        f = cv2.resize(f, (tw, int(tw * f.shape[0] / f.shape[1])))[:, :, ::-1].copy()
        cv2.putText(f, f"row {t}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(f, f"row {t}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        strip.append(f)
    strip = np.concatenate(strip, 1)
    sheet = np.concatenate([sheet, np.pad(strip, ((0, 0), (0, W - strip.shape[1]), (0, 0)), constant_values=255)], 0)
    path = os.path.join(str(out_dir), f"lag_episode_{ep:03d}.png")
    cv2.imwrite(path, sheet)
    return path


# ── command line ──────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See the module docstring for how to read the lag.")
    p.add_argument("root", help="the LeRobot dataset (the folder with meta/ and data/)")
    p.add_argument("--repo-id", default=None)
    p.add_argument("--camera", default=None, help="the image key (default: the dataset's only camera)")
    p.add_argument("--pose-key", default=None,
                   help="pose column for the lag (default: observation.state.cartesian, else observation.state; "
                   "position in dims 0-2, rotation from dim 3)")
    p.add_argument("--checks", nargs="+", choices=CHECKS, default=list(CHECKS))
    p.add_argument("--episodes", type=int, nargs="+", default=None,
                   help="only these episodes for ends and lag (stamps always checks every episode)")
    p.add_argument("--lag-episodes", type=int, default=8,
                   help="without --episodes: this many evenly spaced episodes for the lag")
    p.add_argument("--all-episodes", action="store_true", help="the lag of every episode")
    p.add_argument("--tolerance-s", type=float, default=1e-4, help="timestamp tolerance (LeRobot's default)")
    p.add_argument("--end-rows", type=int, default=40, help="rows looked at at each episode end")
    p.add_argument("--drop-last", type=int, default=0,
                   help="rows at each episode end the training never uses as observations (diffusion's "
                   "drop_n_last_frames, e.g. 7 for horizon 32, n_action_steps 24, n_obs_steps 2); only "
                   "changes the 'as observations' count")
    p.add_argument("--tail", type=int, default=25, help="rows at each end left out of the whole / thirds lag")
    p.add_argument("--scan", type=int, nargs=2, default=[-8, 20], metavar=("LO", "HI"),
                   help="lags scanned for the whole episode and the thirds, in frames")
    p.add_argument("--windows", action="store_true", help="also print the lag in windows along each episode")
    p.add_argument("--window", type=int, default=90, help="window length in rows (90 = 6 s at 15 fps)")
    p.add_argument("--window-step", type=int, default=15)
    p.add_argument("--window-scan", type=int, nargs=2, default=[-8, 8], metavar=("LO", "HI"))
    p.add_argument("--out", default=None, help="write a picture per lag episode here (lag_episode_NNN.png)")
    p.add_argument("--log-level", default="WARNING")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from click_track_points import LerobotFrameSource

    camera = default_camera(args.root, args.camera)
    src = LerobotFrameSource(args.root, camera, repo_id=args.repo_id)
    ds, fps, ranges = src.ds, float(src.ds.meta.fps), src.ranges
    every = sorted(ranges)
    if args.episodes:
        unknown = sorted(set(args.episodes) - set(every))
        if unknown:
            raise SystemExit(f"episode(s) {unknown} are not in this dataset ({len(every)} episodes, "
                             f"{every[0]}..{every[-1]})")
    chosen = sorted(args.episodes) if args.episodes else every
    print(f"{args.root}: {len(every)} episodes, {len(ds)} rows, fps {fps:g}, camera {camera}")

    problems = False
    if "stamps" in args.checks:
        problems |= bool(check_stamps(ds, ranges, camera, fps, args.tolerance_s))
    if "ends" in args.checks:
        problems |= bool(check_ends(src, ranges, chosen, camera, fps, args.end_rows, args.drop_last))
    if "lag" in args.checks:
        lag_eps = chosen if (args.episodes or args.all_episodes) else evenly(every, args.lag_episodes)
        check_lag(src, lag_eps, default_pose_key(ds, args.pose_key), args)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
