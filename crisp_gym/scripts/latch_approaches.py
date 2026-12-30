"""The wrist pictures on the way to the latch, each with where the latch was.

What it is: the data side of latch_camera_check.py (beside it; ROADMAP F8; no
command line). READ-ONLY. The latch's place is known afterwards: it is where
the TCP stood when the skins first touched it in the try that worked, from the
JSON latch_presses.py wrote with the owner's marks. So each picture before an
episode's first try has a label: that point seen from the TCP at the moment
the picture shows, 3 numbers in mm (z: along the fingertips). The pictures lag
the poses recorded with them. The lag is measured: the one at which the
pictures change as the latch moves in the TCP frame.
Runs on: the original GPU PC (the dataset with its videos).
Imports: numpy; beside this file latch_presses.py (frames and their times),
latch_frames.py (where the videos are) and inspect_tactile.py (column names);
crisp_gym/util/rot6d.py; PyAV once it reads a video.
Tested by: tests/test_latch_camera_check.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import argparse
    from collections.abc import Iterator

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import inspect_tactile as it  # noqa: E402 - beside this file
import latch_frames as lf  # noqa: E402 - beside this file
import latch_presses as lp  # noqa: E402 - beside this file

from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

FEWEST = 5  # pictures an episode needs: one reading is the median of as many estimates
LAGS_S = np.arange(-20, 81) * 0.005  # the lags tried: -100 to 400 ms
CLEAR = 0.3  # a lag counts as found from this correlation
SMALL = {"width": 64, "height": 40, "format": "gray"}  # the pictures compared for the lag


def say(text: str) -> None:
    """Progress, on stderr: the report alone goes to stdout."""
    print(text, file=sys.stderr, flush=True)


def source(args: argparse.Namespace) -> tuple[dict, Path, dict, str]:
    """(the presses' report, the dataset, its info.json, the video feature)."""
    report = json.loads(args.report.read_text())
    root = args.dataset or Path(report["dataset"])
    info = json.loads((root / "meta" / "info.json").read_text())
    return report, root, info, lf.camera(info, args.camera)


def choose(report: dict) -> tuple[list[dict], dict[str, list[int]]]:
    """The episodes whose touch is known, and the others by reason."""
    use, skipped = [], {}
    for ep in report["episodes"]:
        if ep.get("press") is not None:
            use.append(ep)
            continue
        why = "the skins missed it" if ep.get("skins_saw") is False else "no try at the latch"
        skipped.setdefault(why, []).append(ep["episode"])
    return use, skipped


def first_touch_s(ep: dict) -> float:
    """When an episode's first try at the latch begins: the skins' touch, or the arm's push."""
    times = [ep["press"]["touch_s"]]
    for i in ep["attempts"]["tries"]:
        press = ep["arm_presses"][i]
        times.append(press["start_s"])
        if press["skins_of"] is not None:
            times.append(ep["contacts"][press["skins_of"]]["touch_s"])
    return min(times)


def latch_at(part: dict, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(TCP in the base frame, mm; its axes as columns; the latch in the TCP frame, mm) at t."""
    pose = np.stack([np.interp(t, part["t"], c) for c in part["pose"].T], axis=1)
    p, R = pose[:, :3] * 1e3, rot6d_to_mat(pose[:, 3:9])
    return p, R, np.einsum("nji,nj->ni", R, part["touch"] - p)


def labels(part: dict, delay_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`latch_at` for each kept frame at the moment its picture shows: delay_s before its pose."""
    return latch_at(part, part["t"][part["keep"]] - delay_s)


def approaches(root: Path, eps: list[dict], skipped: dict, args: argparse.Namespace) -> list[dict]:
    """Per episode its poses, times and touch, and `keep`: the frames before the first try.

    Within --max-mm of the latch, every --every-th counted back from the last.
    `first` is where the TCP stood as that try began: beside the latch if it missed.
    """
    parts = []
    cols = lp.read_frames(root, [ep["episode"] for ep in eps])[1]
    for ep in eps:
        times = lp.load_times(root / lp.RAW_DIR, ep["episode"])
        if times is None:
            skipped.setdefault("no frame times", []).append(ep["episode"])
            continue
        rows = np.flatnonzero(cols["episode"] == ep["episode"])
        frame, i, j = np.intersect1d(cols["frame"][rows], times["frame"], return_indices=True)
        part = {
            "episode": ep["episode"],
            "frame": frame,
            "t": (times["start"][j] - ep["start_ns"]) / 1e9,
            "pose": cols[it.POSE_KEY][rows[i]],
            "touch": np.array(ep["press"]["tcp_mm_at_touch"]),
        }
        first_s = first_touch_s(ep)
        part["first"] = latch_at(part, np.array([first_s]))[0][0]
        near = np.linalg.norm(latch_at(part, part["t"])[2], axis=1) <= args.max_mm
        keep = np.flatnonzero(near & (part["t"] < first_s))
        part["keep"] = keep[::-1][:: args.every][::-1]
        if len(part["keep"]) < FEWEST:
            why = f"fewer than {FEWEST} frames before the first try"
            skipped.setdefault(why, []).append(ep["episode"])
            continue
        parts.append(part)
    return parts


def decode(path: Path, start_s: float, fps: float, first: int, last: int) -> Iterator[tuple]:
    """(frame index in the episode, PyAV frame) from `first` to `last`."""
    import av  # PyAV, which lerobot installs

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        before = max(0.0, start_s + first / fps - 1.0)
        container.seek(int(before / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            i = round((frame.time - start_s) * fps)
            if i > last:
                return
            if i >= first:
                yield i, frame


def read_images(
    parts: list[dict], where: dict, fps: float, height: int, skipped: dict
) -> tuple[np.ndarray, list[dict]]:
    """(the kept frames' pictures `height` high, the parts that have them).

    Each part gets `rows` (its pictures) and `moved`: per pair of frames in a
    row their two times and how much the picture changed.
    """
    total, images, used, done = sum(len(p["keep"]) for p in parts), None, 0, []
    for n, part in enumerate(parts):
        path, start_s = where.get(part["episode"], (None, 0.0))
        if path is None or not path.exists():
            skipped.setdefault("no video", []).append(part["episode"])
            continue
        if n % 10 == 0:
            say(f"reading the pictures: episode {n + 1} of {len(parts)}")
        at = dict(zip(part["frame"][part["keep"]].tolist(), part["keep"].tolist(), strict=True))
        got, moved, last = [], [], (None, None)
        for i, shot in decode(path, start_s, fps, min(at), max(at)):
            small = shot.reformat(**SMALL).to_ndarray().astype(np.float64)
            if last[0] == i - 1:
                moved.append((i - 1, i, np.abs(small - last[1]).mean()))
            last = (i, small)
            if i not in at:
                continue
            width = 2 * round(shot.width * height / shot.height / 2)
            if images is None:
                images = np.empty((total, height, width, 3), np.uint8)
            shot = shot.reformat(width=width, height=height, format="rgb24")
            images[used + len(got)] = shot.to_ndarray()
            got.append(at[i])
        part["keep"], part["rows"] = np.array(got, int), np.arange(used, used + len(got))
        a, b, change = np.array(moved).reshape(-1, 3).T
        times = [np.interp(x, part["frame"], part["t"]) for x in (a, b)]
        part["moved"] = np.stack([*times, change], axis=1)
        used += len(got)
        if got:
            done.append(part)
        else:
            skipped.setdefault("no video", []).append(part["episode"])
    if not done:
        raise SystemExit("no episode has both a touch at the latch and its video")
    return images[:used], done


def load(args: argparse.Namespace) -> dict:
    """The approaches with their pictures: images, each one's episode, the parts, who is out."""
    report, root, info, key = source(args)
    eps, skipped = choose(report)
    parts = approaches(root, eps, skipped, args)
    where = lf.videos(root, info, key, [p["episode"] for p in parts])
    fps = float(info.get("fps") or 15)
    images, parts = read_images(parts, where, fps, args.height, skipped)
    episode = np.concatenate([np.full(len(p["rows"]), p["episode"]) for p in parts])
    out = {"dataset": str(root), "images": images, "episode": episode, "parts": parts}
    return {**out, "skipped": skipped}


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / max(float(x.std()), 1e-9)


def delay(parts: list[dict]) -> dict:
    """How long the pictures lag the poses: ms, None if no lag stands out.

    The lag at which the pictures change as the latch moves in the TCP frame:
    the largest correlation inside the episodes, pooled over them.
    """
    total, n = np.zeros(len(LAGS_S)), 0
    for part in parts:
        t0, t1, change = part["moved"].T
        if len(change) < FEWEST:
            continue
        for k, lag in enumerate(LAGS_S):
            step = latch_at(part, t1 - lag)[2] - latch_at(part, t0 - lag)[2]
            total[k] += (_z(change) * _z(np.linalg.norm(step, axis=1))).sum()
        n += len(change)
    corr = total / max(n, 1)
    k = int(corr.argmax())
    found = corr[k] >= CLEAR and 0 < k < len(LAGS_S) - 1
    at_0 = float(corr[np.abs(LAGS_S).argmin()])
    return {"ms": float(1e3 * LAGS_S[k]) if found else None, "corr": corr[k], "corr_at_0": at_0}
