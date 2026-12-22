"""The wrist camera at every try at the latch, and a CSV to mark the one that worked.

What it is: a READ-ONLY helper for RUN_SHEETS sheet 27 (ROADMAP F11). It reads
the JSON latch_presses.py wrote (`--json`), picks episodes (`--count`, spread
over those with more than one try first, then those with one; any episode
already in a CSV here is skipped), and draws each as one picture with a row
per try at the latch: the wrist camera 0.5 s before the try, at its hardest
push, and 0.5 s and 2 s after it ends. It also writes `attempts.csv`, one line
per try, its `success` column empty: put 1 on the try after which the handle
is out, leave the episode's lines blank if none of them did it, and pass the
file to latch_presses.py `--success`. Neither says which try a rule picks, so
the marks are blind to the rules they score. A CSV is never overwritten: the
next is attempts_1.csv, and so on.
Runs on: the original GPU PC, where the dataset's videos and lerobot's PyAV are.
Imports: numpy, pandas; PIL and av (PyAV) only when it draws, so --help works
without them; nothing from ROS, crisp_py or lerobot.
Tested by: tests/test_latch_frames.py (a small video made with PyAV).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from PIL import Image

KEY = "observation.images.oakw_cam"  # franka_electricbox's wrist camera
V3 = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
TILE_W, TITLE_H, LABEL_H, CAPTION_H, FONT = 320, 26, 22, 22, 15  # pixels
COLUMNS = (  # (caption, the try's frame it counts from: start, hardest, end; s after it)
    ("0.5 s before it", 0, -0.5),
    ("its hardest push", 1, 0.0),
    ("0.5 s after it ends", 2, 0.5),
    ("2 s after it ends", 2, 2.0),
)
FIELDS = ["episode", "try", "start_frame", "hardest_frame", "end_frame", "start_s", "success"]


def _spaced(xs: list[int], n: int) -> list[int]:
    """Pick n of xs, evenly spread (all of them if n is not less)."""
    if n >= len(xs):
        return list(xs)
    return [xs[i] for i in np.linspace(0, len(xs) - 1, n).round().astype(int)] if n > 0 else []


def pick_episodes(reports: list[dict], count: int, seen: set[int]) -> list[int]:
    """Up to `count` episodes with a try, not in `seen`: spread over those with retries first."""
    tries = {r["episode"]: len((r.get("attempts") or {}).get("tries", [])) for r in reports}
    multi = [ep for ep, n in tries.items() if n > 1 and ep not in seen]
    single = [ep for ep, n in tries.items() if n == 1 and ep not in seen]
    picked = _spaced(multi, count)
    return sorted(picked + _spaced(single, count - len(picked)))


def videos(root: Path, info: dict, key: str, episodes: list[int]) -> dict[int, tuple[Path, float]]:
    """{episode: (the video file holding its frames, its start in that file, s)}.

    v3.0 (lerobot >= 0.4): meta/episodes/*.parquet says which file and where;
    v2.1: a file per episode, starting at 0 s.
    """
    template = info.get("video_path") or V3
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        size = int(info.get("chunks_size") or 1000)
        return {
            ep: (
                root / template.format(episode_chunk=ep // size, video_key=key, episode_index=ep),
                0.0,
            )
            for ep in episodes
        }
    cols = [f"videos/{key}/{c}" for c in ("chunk_index", "file_index", "from_timestamp")]
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", *cols]) for f in files])
    out = {}
    for _, row in df[df["episode_index"].isin(episodes)].iterrows():
        rel = template.format(
            video_key=key, chunk_index=int(row[cols[0]]), file_index=int(row[cols[1]])
        )
        out[int(row["episode_index"])] = (root / rel, float(row[cols[2]]))
    return out


def grab(path: Path, times: list[float]) -> dict:
    """{time, s: the frame shown then (PIL image)}: the first frame from half a frame before it."""
    import av  # PyAV, which lerobot installs

    want = iter(sorted(set(times)))
    t, out = next(want, None), {}
    if t is None:
        return out
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        half = 0.5 / float(stream.average_rate or 30)
        container.seek(int(max(0.0, t - 1.0) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            while t is not None and frame.time is not None and frame.time >= t - half:
                out[t] = frame.to_image()
                t = next(want, None)
            if t is None:
                break
    return out


def tile_origin(row: int, col: int, tile_h: int) -> tuple[int, int]:
    """The top-left pixel of a tile: a title, then per try a label, its tiles, their captions."""
    return col * TILE_W, TITLE_H + row * (LABEL_H + tile_h + CAPTION_H) + LABEL_H


def draw(report: dict, video: tuple[Path, float], fps: float) -> Image.Image:
    """One episode's picture: a row per try, a tile per COLUMNS, frames kept in the episode."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=FONT)  # Pillow 10.1 and later
    except TypeError:
        font = ImageFont.load_default()

    last = report["frames"] + report["frames_without_time"] - 1  # the episode's last frame_index
    tries = [report["arm_presses"][i] for i in report["attempts"]["tries"]]
    cells = [
        [min(max(x["frames"][at] + round(after * fps), 0), last) for _, at, after in COLUMNS]
        for x in tries
    ]
    path, start = video
    shots = grab(path, [start + f / fps for row in cells for f in row])
    w, h = next(iter(shots.values())).size if shots else (4, 3)
    tile_h = TILE_W * h // w
    size = (len(COLUMNS) * TILE_W, tile_origin(len(tries), 0, tile_h)[1] - LABEL_H)
    img = Image.new("RGB", size, "white")
    pen = ImageDraw.Draw(img)
    n = f"{len(tries)} tr{'y' if len(tries) == 1 else 'ies'}"
    pen.text(
        (4, 5),
        f"episode {report['episode']}: {n} at the latch. After which is the handle out? "
        "Put 1 in its `success` in the CSV.",
        fill="black",
        font=font,
    )
    for k, (x, row) in enumerate(zip(tries, cells, strict=True)):
        _, y = tile_origin(k, 0, tile_h)
        label = f"try {k}: frames {x['frames'][0]}-{x['frames'][2]}, from {x['start_s']:.1f} s"
        pen.text((4, y - LABEL_H + 3), label, fill="black", font=font)
        for c, ((caption, _, _), f) in enumerate(zip(COLUMNS, row, strict=True)):
            x0, y0 = tile_origin(k, c, tile_h)
            shot = shots.get(start + f / fps)
            tile = (
                shot.resize((TILE_W, tile_h))
                if shot
                else Image.new("RGB", (TILE_W, tile_h), "gray")
            )
            img.paste(tile, (x0, y0))
            pen.text((x0 + 4, y0 + tile_h + 3), f"{caption}: frame {f}", fill="black", font=font)
    return img


def csv_rows(report: dict) -> list[dict]:
    """One line per try, its `success` empty for the owner's mark."""
    rows = []
    for k, i in enumerate(report["attempts"]["tries"]):
        x = report["arm_presses"][i]
        start, hardest, end = x["frames"]
        rows.append(
            dict(
                zip(FIELDS, [report["episode"], k, start, hardest, end, round(x["start_s"], 2), ""])
            )
        )
    return rows


def episodes_in_csvs(out: Path) -> set[int]:
    """The episodes already in a CSV here: drawn before, perhaps marked."""
    seen = set()
    for path in sorted(out.glob("attempts*.csv")):
        with open(path, newline="") as f:
            seen |= {int(row["episode"]) for row in csv.DictReader(f)}
    return seen


def next_csv(out: Path) -> Path:
    """attempts.csv, or the first of attempts_1.csv, attempts_2.csv ... not there yet."""
    path, n = out / "attempts.csv", 0
    while path.exists():
        n += 1
        path = out / f"attempts_{n}.csv"
    return path


def camera(info: dict, wanted: str) -> str:
    """The video feature to draw; an error naming the dataset's if it has no such one."""
    keys = [k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"]
    if wanted not in keys:
        raise SystemExit(f"no video feature {wanted!r}; the dataset has {keys}")
    return wanted


def build_parser() -> argparse.ArgumentParser:
    """The command line; the defaults are sheet 27's."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("report", type=Path, help="the JSON latch_presses.py --json wrote")
    p.add_argument("--dataset", type=Path, help="the dataset (default: the one the report names)")
    p.add_argument("--out", type=Path, help="where to write (default: latch_frames/ beside it)")
    p.add_argument("--count", type=int, default=20, help="episodes to draw (default 20)")
    p.add_argument("--episodes", type=int, nargs="+", help="these episodes instead")
    p.add_argument("--camera", default=KEY, help=f"the video feature (default {KEY})")
    return p


def main(argv: list[str] | None = None) -> int:
    """Draw the episodes picked and write the CSV to mark; 1 if no episode had its video."""
    args = build_parser().parse_args(argv)
    report = json.loads(args.report.read_text())
    root = args.dataset or Path(report["dataset"])
    out = args.out or args.report.parent / "latch_frames"
    info = json.loads((root / "meta" / "info.json").read_text())
    fps, key = float(info.get("fps") or report.get("fps") or 15), camera(info, args.camera)
    out.mkdir(parents=True, exist_ok=True)
    by_ep = {r["episode"]: r for r in report["episodes"] if r.get("attempts")}
    if args.episodes:
        eps = [ep for ep in args.episodes if ep in by_ep and by_ep[ep]["attempts"]["tries"]]
    else:
        eps = pick_episodes(list(by_ep.values()), args.count, episodes_in_csvs(out))
    if not eps:
        print(f"no new episode with a try to draw: each is in a CSV in {out} already")
        return 0
    where, rows, drawn = videos(root, info, key, eps), [], 0
    for ep in eps:
        if ep not in where or not where[ep][0].exists():
            print(f"episode {ep}: no video of {key} for it ({where.get(ep, ['-'])[0]}); skipped")
            continue
        draw(by_ep[ep], where[ep], fps).save(out / f"episode_{ep:06d}.png")
        rows, drawn = rows + csv_rows(by_ep[ep]), drawn + 1
    if not rows:
        return 1
    path = next_csv(out)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*FIELDS, "note"])
        writer.writeheader()
        writer.writerows({**row, "note": ""} for row in rows)
    print(f"{drawn} episodes, {len(rows)} tries: the pictures in {out}, to mark: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
