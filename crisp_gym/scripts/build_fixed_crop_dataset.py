#!/usr/bin/env python3
"""Add fixed close-up crops of one camera (e.g. each gripper fingertip) as extra cameras.

No detection: a wrist camera sees the fingertips at (nearly) the same pixels in
every frame, so a fixed region per fingertip is a close-up of whatever that
finger touches. Policies that take several cameras (multi_task_dit) then see
the full wrist image and each fingertip close-up side by side.

1. Choose the regions on a few episodes (no dataset is written):

    python crisp_gym/scripts/build_fixed_crop_dataset.py \\
        --root /workspace/datasets/franka_electricbox/lerobot \\
        --crops left_tip=0.25,0.55,0.50,1.0 right_tip=0.45,0.55,0.70,1.0 \\
        --preview 0 24 48 --preview-dir /workspace/datasets/franka_electricbox/fixed_crop_preview

   Each preview_episode_*.png shows 8 frames with a 10 % grid (to read the
   fractions off), the crop boxes, and the crops beside the frame; the .mp4
   every frame. Check that each fingertip stays inside its box when the
   gripper opens and closes.

2. Build the training copy:

    python crisp_gym/scripts/build_fixed_crop_dataset.py \\
        --root /workspace/datasets/franka_electricbox/lerobot \\
        --crops left_tip=0.25,0.55,0.50,1.0 right_tip=0.45,0.55,0.70,1.0 \\
        --out /workspace/datasets/franka_electricbox_tips/lerobot

The copy keeps every column and video and adds, per crop,
observation.images.<camera>_<name>: that region of every frame, resized to the
camera resolution (all cameras of a policy share one shape; a box whose aspect
ratio differs from the camera's is stretched), encoded like the source camera.
Statistics (stats.json and per episode) and video metadata are updated, and
meta/fixed_crops.json records the boxes. The training wrapper copies that
record next to the checkpoint. Deploy the trained checkpoint with
deploy_policy_crops.py (relative_crop_lerobot_policy): its worker cuts the
same crops from each frame it feeds the policy (object_targets.py, shared by
all three), so the robot needs no new camera.

Boxes are fractions of the image: NAME=x0,y0,x1,y1 with 0 <= x0 < x1 <= 1 and
0 <= y0 < y1 <= 1, (0, 0) the top-left corner. Folders outside data/, meta/
and videos/ (e.g. tactile_raw) are not copied. Needs lerobot 0.6.x (v3.0
layout), PyAV and OpenCV.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_object_dataset as bod  # noqa: E402
import object_targets as ot  # noqa: E402

logger = logging.getLogger("build_fixed_crop_dataset")

BOX_BGR = [(0, 215, 255), (255, 0, 255), (0, 200, 0), (255, 90, 0), (40, 40, 255), (255, 255, 0)]


# ── previews ─────────────────────────────────────────────────────────────────


def draw_tile(frame_rgb, crops, t: int):
    """One preview tile (BGR): the frame with a 10 % grid and the boxes, then each crop."""
    import cv2

    img = cv2.cvtColor(np.asarray(frame_rgb, np.uint8), cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    grid = img.copy()
    for k in range(1, 10):
        x, y = int(round(k * W / 10)), int(round(k * H / 10))
        cv2.line(grid, (x, 0), (x, H - 1), (255, 255, 255), 1)
        cv2.line(grid, (0, y), (W - 1, y), (255, 255, 255), 1)
    img = cv2.addWeighted(grid, 0.35, img, 0.65, 0)
    for k in range(1, 10):
        ot_label(img, f"{k / 10:.1f}", (int(round(k * W / 10)) + 2, 12), (255, 255, 255), 0.35)
        ot_label(img, f"{k / 10:.1f}", (2, int(round(k * H / 10)) - 2), (255, 255, 255), 0.35)
    panels = []
    for i, (name, box) in enumerate(crops):
        color = BOX_BGR[i % len(BOX_BGR)]
        x0, y0, x1, y1 = (int(v) for v in ot.fixed_pixel_box(box, (H, W)))
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        ot_label(img, name, (x0 + 3, max(14, y0 + 14)), color, 0.5)
        crop = cv2.cvtColor(ot.crop_image(frame_rgb, [x0, y0, x1, y1], (H, W)), cv2.COLOR_RGB2BGR)
        ot_label(crop, f"{name}  {x1 - x0}x{y1 - y0} px -> {W}x{H}", (8, 22), color, 0.6)
        panels.append(crop)
    ot_label(img, f"frame {t}", (8, H - 10), (255, 255, 255), 0.55)
    return np.concatenate([img, *panels], axis=1)


def ot_label(img, text, xy, color, scale=0.5):
    import cv2

    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def write_preview(out_dir: Path, episode: int, frames, crops, fps: float) -> list[Path]:
    """An MP4 of every frame and a PNG sheet of 8 evenly spread ones (one per row, half size)."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = [draw_tile(frames[t], crops, t) for t in range(len(frames))]
    h, w = tiles[0].shape[:2]
    mp4 = out_dir / f"preview_episode_{episode:06d}.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for tile in tiles:
        writer.write(tile)
    writer.release()
    picks = np.linspace(0, len(tiles) - 1, min(8, len(tiles))).round().astype(int)
    sheet = np.concatenate([cv2.resize(tiles[i], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                            for i in picks], axis=0)
    png = out_dir / f"preview_episode_{episode:06d}.png"
    cv2.imwrite(str(png), sheet)
    return [mp4, png]


# ── the copy ─────────────────────────────────────────────────────────────────


def _camera(meta, camera: str | None) -> str:
    cams = list(meta.camera_keys)
    if camera:
        if camera not in cams:
            raise SystemExit(f"{camera!r} is not a camera of this dataset; it has {cams}")
        return camera
    if len(cams) != 1:
        raise SystemExit(f"the dataset has {len(cams)} cameras {cams}: choose one with --camera")
    return cams[0]


def _camera_hw(meta, camera: str) -> tuple[int, int]:
    ft = meta.features[camera]
    names = list(ft.get("names") or [])
    shape = [int(v) for v in ft["shape"]]
    return (shape[1], shape[2]) if names and names[0] in ("channels", "channel") else (shape[0], shape[1])


def build(root: Path, crops, out: Path, *, camera: str | None = None, repo_id: str | None = None,
          video=None) -> dict:
    """Write the copy; returns its meta/fixed_crops.json record."""
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.datasets.video_utils import get_video_info

    if out.exists():
        raise SystemExit(f"{out} exists already; give a new --out (the source is never overwritten)")
    if (root / ot.FIXED_STAMP).exists():
        raise SystemExit(f"{root} already has {ot.FIXED_STAMP}: build from the original dataset")
    src_meta = LeRobotDatasetMetadata(repo_id or f"local/{root.name}", root=root)
    camera = _camera(src_meta, camera)
    hw = _camera_hw(src_meta, camera)
    keys = {name: ot.fixed_crop_key(camera, name) for name, _ in crops}
    clash = [k for k in keys.values() if k in src_meta.features]
    if clash:
        raise SystemExit(f"{root} already has {clash} (a copy of a copy?)")
    fps = float(src_meta.fps)
    if video is None:
        from click_track_points import LerobotFrameSource
        from track_points import EpisodeVideo

        video = EpisodeVideo(LerobotFrameSource(root, camera, repo_id=repo_id))
    episodes = sorted(video.source.ranges)

    # 1. copy the LeRobot parts; everything else stays behind
    out.mkdir(parents=True)
    for part in ("data", "meta", "videos"):
        if (root / part).exists():
            shutil.copytree(root / part, out / part)
    skipped = sorted(p.name for p in root.iterdir() if p.name not in ("data", "meta", "videos", "images"))
    if skipped:
        logger.info("not copied (not part of the LeRobot format): %s", ", ".join(skipped))

    # 2. one camera feature per crop, shaped like the source camera
    info_path = out / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    feats = info["features"]
    encoder = bod.video_encoder_for(feats[camera].get("info") or {})
    for key in keys.values():
        feats[key] = {k: v for k, v in feats[camera].items() if k != "info"}
    info_path.write_text(json.dumps(info, indent=4))

    # 3. the crops: one video file per episode and crop
    chunks = int(info.get("chunks_size", 1000))
    per_video = {name: {} for name in keys}
    per_image = {name: {} for name in keys}
    first_file = {}
    for n, ep in enumerate(episodes, 1):
        frames = video.frames(ep, [hw])[0]
        chunk_index, file_index = ep // chunks, ep % chunks
        made = {name: [] for name in keys}
        for frame in frames:
            for name, crop in ot.fixed_crops_of(frame, crops, hw).items():
                made[name].append(crop)
        for name, key in keys.items():
            arr = np.stack(made[name])
            rel = info["video_path"].format(video_key=key, chunk_index=chunk_index, file_index=file_index)
            bod.encode_frames(arr, out / rel, fps, encoder)
            first_file.setdefault(name, out / rel)
            per_video[name][ep] = {"chunk_index": chunk_index, "file_index": file_index,
                                   "from_timestamp": 0.0, "to_timestamp": len(arr) / fps}
            per_image[name][ep] = bod.image_stats(arr)
        logger.info("[%d/%d] episode %d: %d frames x %d crops", n, len(episodes), ep, len(frames), len(keys))

    # 4. episode metadata, statistics, video info
    stats_path = out / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    info = json.loads(info_path.read_text())
    for name, key in keys.items():
        bod._set_episode_videos(out, key, per_video[name])
        bod._set_episode_stats(out, key, per_image[name], camera)
        agg = aggregate_stats([{key: s} for s in per_image[name].values()])[key]
        stats[key] = {k: np.asarray(v).tolist() for k, v in agg.items()}
        info["features"][key]["info"] = get_video_info(first_file[name], encoder)
    info_path.write_text(json.dumps(info, indent=4))
    stats_path.write_text(json.dumps(stats, indent=4))

    record = {
        "version": 1,
        "camera": camera,
        "image_size": list(hw),
        "crops": [{"name": name, "box": [float(v) for v in box], "key": keys[name],
                   "pixels": [int(v) for v in ot.fixed_pixel_box(box, hw)]} for name, box in crops],
        "source": {"dataset": str(root.resolve())},
    }
    (out / ot.FIXED_STAMP).write_text(json.dumps(record, indent=1))
    return record


def preview(root: Path, crops, out_dir: Path, episodes, *, camera: str | None = None,
            repo_id: str | None = None, video=None) -> list[Path]:
    """Preview sheets and videos for some episodes; nothing else is written."""
    if video is None:
        from click_track_points import LerobotFrameSource
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        from track_points import EpisodeVideo

        meta = LeRobotDatasetMetadata(repo_id or f"local/{root.name}", root=root)
        camera = _camera(meta, camera)
        video = EpisodeVideo(LerobotFrameSource(root, camera, repo_id=repo_id))
    meta = video.source.ds.meta
    camera = camera or video.source.camera
    hw = _camera_hw(meta, camera)
    fps = float(getattr(meta, "fps", 15) or 15)
    missing = [e for e in episodes if e not in video.source.ranges]
    if missing:
        raise SystemExit(f"episode(s) {missing} are not in the dataset")
    made = []
    for ep in episodes:
        frames = video.frames(ep, [hw])[0]
        made += write_preview(out_dir, ep, frames, crops, fps)
        logger.info("episode %d: %s", ep, ", ".join(p.name for p in made[-2:]))
    return made


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See the module docstring for the steps.")
    p.add_argument("--root", required=True, help="source LeRobot dataset (not changed)")
    p.add_argument("--repo-id", default=None)
    p.add_argument("--camera", default=None, help="camera to crop (default: the only camera)")
    p.add_argument("--crops", nargs="+", required=True, metavar="NAME=x0,y0,x1,y1",
                   help="regions as fractions of the image, e.g. left_tip=0.25,0.55,0.50,1.0")
    p.add_argument("--out", default=None, help="new dataset folder (must not exist); omit to only preview")
    p.add_argument("--preview", type=int, nargs="*", default=[], help="episodes to draw (PNG + MP4)")
    p.add_argument("--preview-dir", default=None, help="folder for the previews (default: <out>_preview)")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv=None, video=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), force=True,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        crops = ot.parse_fixed_crops(args.crops)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.out is None and not args.preview:
        raise SystemExit("give --preview EPISODES to look at the crops, or --out to build the copy")
    if args.preview:
        if args.preview_dir is None and args.out is None:
            raise SystemExit("--preview needs --preview-dir (or --out, next to which the previews go)")
        out_dir = Path(args.preview_dir) if args.preview_dir else Path(f"{Path(args.out)}_preview")
        preview(Path(args.root), crops, out_dir, args.preview, camera=args.camera, repo_id=args.repo_id,
                video=video)
        logger.info("previews in %s", out_dir)
    if args.out is not None:
        record = build(Path(args.root), crops, Path(args.out), camera=args.camera, repo_id=args.repo_id,
                       video=video)
        logger.info("wrote %s: cameras %s", args.out, ", ".join(c["key"] for c in record["crops"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
