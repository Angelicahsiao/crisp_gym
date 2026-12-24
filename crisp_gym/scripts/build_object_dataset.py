#!/usr/bin/env python3
"""Build a training copy that gives the policy each target's position and a crop around one target.

Step 2 of object-centric conditioning (step 1: segment_objects.py). The
source dataset is not changed. The copy has the same data and videos, plus:

    observation.state.objects   (x, y, visible) per target, in the order of
                                segment_objects.py --targets: x / (W - 1),
                                y / (H - 1) of the target's centre; (0.5, 0.5, 0)
                                in a frame where SAM3 did not find it
    observation.state           the same values appended at its end, so
                                [cartesian9, gripper1, (other parts...), objects]
                                on disk; the relative-pose wrapper passes them
                                through and appends wrt-start after them
    observation.images.<camera>_crop
                                a crop with the camera's aspect ratio around the
                                crop target, resized to the camera resolution
                                (a centred crop when it was not found), as a
                                regular video stream: policies that take several
                                cameras (multi_task_dit) see it beside the
                                original image

    python crisp_gym/scripts/build_object_dataset.py \\
        --root /workspace/datasets/franka_electricbox/lerobot \\
        --objects /workspace/datasets/franka_electricbox/objects \\
        --out /workspace/datasets/franka_electricbox_objects/lerobot

The targets, distractors, --inside containers, camera, crop target and crop
settings come from the detections' objects.json, so the crop in the copy is the
one in segment_objects.py's previews. meta/object_targets.json describes the
layout; the training wrapper records it next to the checkpoint and the deploy
worker reproduces the same values on the robot (object_targets.py, shared by
all three).

Every episode needs complete detections (segment_objects.py without
--max-frames). Files outside data/, meta/ and videos/ (e.g. tactile_raw) are
not copied. Needs lerobot 0.6.x (v3.0 layout), PyAV and OpenCV.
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
import object_targets as ot  # noqa: E402

logger = logging.getLogger("build_object_dataset")

STATE = "observation.state"
STAT_QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
# lerobot 0.6 codec names for a camera info "video.codec" (h264, hevc pass through as they are)
CODEC_ENCODERS = {"av1": "libsvtav1"}


def stats_of(values: np.ndarray, keys) -> dict:
    """The statistics lerobot stores for a 1-D feature, for the given stat names."""
    v = np.asarray(values, np.float64)
    out = {}
    for k in keys:
        if k == "min":
            out[k] = v.min(0)
        elif k == "max":
            out[k] = v.max(0)
        elif k == "mean":
            out[k] = v.mean(0)
        elif k == "std":
            out[k] = v.std(0)
        elif k == "count":
            out[k] = np.array([len(v)])
        elif k in STAT_QUANTILES:
            out[k] = np.quantile(v, STAT_QUANTILES[k], axis=0)
    return out


def image_stats(frames_hwc: np.ndarray) -> dict:
    """Per-channel stats of an episode's frames, computed exactly as lerobot does for a camera."""
    from lerobot.datasets.compute_stats import (
        auto_downsample_height_width,
        get_feature_stats,
        sample_indices,
    )

    picks = sample_indices(len(frames_hwc))
    images = np.stack([auto_downsample_height_width(np.transpose(frames_hwc[i], (2, 0, 1))) for i in picks])
    stats = get_feature_stats(images, axis=(0, 2, 3), keepdims=True,
                              quantile_list=list(STAT_QUANTILES.values()))
    return {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in stats.items()}


def video_encoder_for(camera_info: dict):
    """The source camera's encoder settings (codec, pixel format, GOP, CRF, extra options).

    Uses lerobot's own RGBEncoderConfig.from_video_info, which reads the
    camera's info block with lerobot's codec names ("h264", "hevc",
    "libsvtav1"; "av1" is an alias). Falls back to lerobot's defaults (AV1,
    CRF 30) only when the settings cannot be reused, with a warning: a crop
    stream then differs from its source in codec and quality.
    """
    from lerobot.configs.video import RGBEncoderConfig, rgb_encoder_defaults

    info = camera_info or {}
    if not info.get("video.codec"):
        logger.warning("the source camera's info has no video.codec; encoding new streams with lerobot's "
                       "defaults (AV1, CRF 30)")
        return rgb_encoder_defaults()
    try:
        if hasattr(RGBEncoderConfig, "from_video_info"):
            return RGBEncoderConfig.from_video_info(info)
        kwargs = {"vcodec": CODEC_ENCODERS.get(str(info["video.codec"]), str(info["video.codec"])),
                  "pix_fmt": info.get("video.pix_fmt", "yuv420p")}
        for key, name in (("video.g", "g"), ("video.crf", "crf"), ("video.preset", "preset"),
                          ("video.fast_decode", "fast_decode"), ("video.extra_options", "extra_options")):
            if info.get(key) not in (None, {}):
                kwargs[name] = info[key]
        return RGBEncoderConfig(**kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("the source camera's encoder settings (codec %s, CRF %s) cannot be reused here (%s); "
                       "encoding new streams with lerobot's defaults (AV1, CRF 30) instead",
                       info.get("video.codec"), info.get("video.crf"), exc)
        return rgb_encoder_defaults()


def encode_frames(frames_hwc, path: Path, fps: float, encoder) -> None:
    """Encode HWC uint8 RGB frames to an MP4 the way lerobot's encode_video_frames does."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    H, W = frames_hwc[0].shape[:2]
    with av.open(str(path), "w") as out:
        stream = out.add_stream(encoder.vcodec, int(round(fps)),
                                options=encoder.get_codec_options(None, as_strings=True))
        stream.pix_fmt = encoder.pix_fmt
        stream.width, stream.height = W, H
        for frame in frames_hwc:
            packet = stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24"))
            if packet:
                out.mux(packet)
        packet = stream.encode()
        if packet:
            out.mux(packet)


def _read_columns(root: Path) -> dict:
    import pandas as pd

    files = sorted((root / "data").glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"no data/*/*.parquet under {root}")
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "index", STATE]) for f in files],
                   ignore_index=True)
    return {
        "episode_index": df["episode_index"].to_numpy().astype(np.int64),
        "frame_index": df["frame_index"].to_numpy().astype(np.int64),
        "index": df["index"].to_numpy().astype(np.int64),
        STATE: np.stack(df[STATE].to_numpy()).astype(np.float64),
    }


def load_detections(objects_dir: Path, episode: int, rows: int, settings: dict) -> dict:
    path = objects_dir / f"episode_{episode:06d}.npz"
    if not path.exists():
        raise SystemExit(f"no detections for episode {episode} in {objects_dir}: run segment_objects.py on it")
    with np.load(path) as d:
        arrays = {k: d[k] for k in ("score", "box", "centre", "area")}
        names = [str(n) for n in d["targets"]]
    if names != [n for n, _ in settings["targets"]]:
        raise SystemExit(f"{path}: targets {names}, objects.json says {settings['targets']}")
    if len(arrays["score"]) != rows:
        raise SystemExit(
            f"episode {episode}: {len(arrays['score'])} frames detected but {rows} rows; the copy needs "
            "every frame (rerun segment_objects.py on it without --max-frames, with --overwrite)"
        )
    return arrays


def object_columns(columns: dict, objects_dir: Path, settings: dict) -> tuple[np.ndarray, dict]:
    """The objects state of every row (indexed by the global row id) and the detections per episode."""
    import segment_objects as so

    ep_col, fr_col, ix_col = columns["episode_index"], columns["frame_index"], columns["index"]
    hw = tuple(settings["image_size"])
    n = len(settings["targets"])
    values = np.zeros((int(ix_col.max()) + 1, 3 * n), np.float32)
    per_episode = {}
    for ep in sorted(set(ep_col.tolist())):
        rows = np.flatnonzero(ep_col == ep)
        rows = rows[np.argsort(fr_col[rows])]
        arrays = load_detections(objects_dir, ep, len(rows), settings)
        per_episode[ep] = arrays
        for t, r in enumerate(rows):
            values[ix_col[r]] = ot.object_state(so.arrays_to_detections(arrays, t), hw)
    return values, per_episode


def _set_episode_stats(out: Path, key: str, per_ep: dict, template_key: str) -> None:
    """Write stats/<key>/<stat> columns in meta/episodes (replacing them when present)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for path in sorted((out / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(path)
        eps = table.column("episode_index").to_numpy()
        prefix = f"stats/{template_key}/"
        for name in [n for n in table.column_names if n.startswith(prefix)]:
            stat = name[len(prefix):]
            values = [np.asarray(per_ep[int(e)][stat]).tolist() for e in eps]
            ttype = table.schema.field(name).type
            if pa.types.is_fixed_size_list(ttype):
                ttype = pa.list_(ttype.value_type, len(values[0]))
            column = pa.array(values, type=ttype)
            target = f"stats/{key}/{stat}"
            field = pa.field(target, ttype)
            if target in table.column_names:
                table = table.set_column(table.schema.get_field_index(target), field, column)
            else:
                table = table.append_column(field, column)
        pq.write_table(table, path)


def _set_episode_videos(out: Path, key: str, per_ep: dict) -> None:
    """videos/<key>/{chunk_index, file_index, from_timestamp, to_timestamp} in meta/episodes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for path in sorted((out / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(path)
        eps = table.column("episode_index").to_numpy()
        for col, typ in (("chunk_index", pa.int64()), ("file_index", pa.int64()),
                         ("from_timestamp", pa.float64()), ("to_timestamp", pa.float64())):
            name = f"videos/{key}/{col}"
            column = pa.array([per_ep[int(e)][col] for e in eps], type=typ)
            if name in table.column_names:
                table = table.set_column(table.schema.get_field_index(name), pa.field(name, typ), column)
            else:
                table = table.append_column(pa.field(name, typ), column)
        pq.write_table(table, path)


def build(root: Path, objects_dir: Path, out: Path, *, repo_id: str | None = None,
          crop_target: str | None = "", crop_key: str | None = None) -> dict:
    """Write the copy; returns its stamp. ``crop_target``: "" = objects.json's, None = no crop camera."""
    import pandas as pd
    from lerobot.datasets import dataset_tools as dt
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.datasets.video_utils import get_video_info

    if out.exists():
        raise SystemExit(f"{out} exists already; give a new --out (the source is never overwritten)")
    settings_path = objects_dir / "objects.json"
    if not settings_path.exists():
        raise SystemExit(f"{settings_path} not found: --objects is the folder segment_objects.py wrote")
    settings = json.loads(settings_path.read_text())
    targets = [tuple(t) for t in settings["targets"]]
    names = [n for n, _ in targets]
    camera = settings["camera"]
    hw = tuple(int(v) for v in settings["image_size"])
    if crop_target == "":
        crop_target = settings.get("crop_target")
    if crop_target is not None and crop_target not in names:
        raise SystemExit(f"crop target {crop_target!r} is not one of the targets {names}")
    crop_index = None if crop_target is None else names.index(crop_target)
    crop_params = dict(settings.get("crop") or {})
    crop_key = crop_key or f"{camera}_crop"

    src_meta = LeRobotDatasetMetadata(repo_id or f"local/{root.name}", root=root)
    if camera not in src_meta.camera_keys:
        raise SystemExit(f"{camera!r} (from objects.json) is not a camera of {root}")
    if STATE not in src_meta.features:
        raise SystemExit(f"{root} has no {STATE}")
    if ot.STATE_KEY in src_meta.features:
        raise SystemExit(f"{root} already has {ot.STATE_KEY} (a copy of a copy?)")
    columns = _read_columns(root)
    values, per_episode = object_columns(columns, objects_dir, settings)
    fps = float(src_meta.fps)

    # 1. copy the LeRobot parts; everything else stays behind
    out.mkdir(parents=True)
    for part in ("data", "meta", "videos"):
        if (root / part).exists():
            shutil.copytree(root / part, out / part)
    skipped = sorted(p.name for p in root.iterdir() if p.name not in ("data", "meta", "videos", "images"))
    if skipped:
        logger.info("not copied (not part of the LeRobot format): %s", ", ".join(skipped))

    # 2. features: the objects sub-key, the wider observation.state, the crop camera
    info_path = out / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    feats = info["features"]
    old_dim = int(np.prod(feats[STATE]["shape"]))
    snames = ot.state_names(targets)
    feats[ot.STATE_KEY] = {"dtype": "float32", "shape": [len(snames)], "names": snames}
    state_names = feats[STATE].get("names")
    feats[STATE] = {**feats[STATE], "shape": [old_dim + len(snames)],
                    "names": (list(state_names) + snames) if isinstance(state_names, list) else state_names}
    encoder = video_encoder_for(feats[camera].get("info") or {})
    if crop_index is not None:
        feats[crop_key] = {k: v for k, v in feats[camera].items() if k != "info"}
    info_path.write_text(json.dumps(info, indent=4))
    out_meta = LeRobotDatasetMetadata(repo_id or f"local/{out.name}", root=out)

    # 3. data: the new column and the wider state
    ix_of = columns["index"]
    for path in sorted((out / "data").glob("*/*.parquet")):
        df = pd.read_parquet(path)
        rows = df["index"].to_numpy().astype(np.int64)
        obj = values[rows]
        df[ot.STATE_KEY] = list(obj)
        df[STATE] = [np.concatenate([np.asarray(s, np.float32), o]) for s, o in zip(df[STATE], obj)]
        dt._write_parquet(df, path, out_meta)
    new_state = np.concatenate([columns[STATE], values[ix_of]], axis=1)

    # 4. statistics: observation.state (wider) and the objects sub-key
    stats_path = out / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    keys = list(stats.get(STATE, {})) or ["min", "max", "mean", "std", "count"]
    stats[STATE] = {k: np.asarray(v).tolist() for k, v in stats_of(new_state, keys).items()}
    stats[ot.STATE_KEY] = {k: np.asarray(v).tolist() for k, v in stats_of(values[ix_of], keys).items()}
    ep_col = columns["episode_index"]
    per_state = {int(e): stats_of(new_state[ep_col == e], keys) for e in per_episode}
    per_obj = {int(e): stats_of(values[ix_of][ep_col == e], keys) for e in per_episode}
    _set_episode_stats(out, STATE, per_state, STATE)
    _set_episode_stats(out, ot.STATE_KEY, per_obj, STATE)

    # 5. the crop camera: one video file per episode, from the source camera's frames
    if crop_index is not None:
        import segment_objects as so
        from click_track_points import LerobotFrameSource
        from track_points import EpisodeVideo

        video = EpisodeVideo(LerobotFrameSource(root, camera, repo_id=repo_id))
        chunks = int(info.get("chunks_size", 1000))
        per_video, per_image = {}, {}
        first_file = None
        for n, ep in enumerate(sorted(per_episode), 1):
            frames = video.frames(ep, [hw])[0]
            arrays = per_episode[ep]
            crops = np.stack([
                ot.crop_image(frames[t], ot.crop_box(so.arrays_to_detections(arrays, t)[crop_index], hw,
                                                     **crop_params), hw)
                for t in range(len(frames))
            ])
            chunk_index, file_index = ep // chunks, ep % chunks
            rel = info["video_path"].format(video_key=crop_key, chunk_index=chunk_index, file_index=file_index)
            encode_frames(crops, out / rel, fps, encoder)
            first_file = first_file or out / rel
            per_video[ep] = {"chunk_index": chunk_index, "file_index": file_index,
                             "from_timestamp": 0.0, "to_timestamp": len(crops) / fps}
            per_image[ep] = image_stats(crops)
            logger.info("[%d/%d] episode %d: %d crop frames", n, len(per_episode), ep, len(crops))
        _set_episode_videos(out, crop_key, per_video)
        _set_episode_stats(out, crop_key, per_image, camera)
        agg = aggregate_stats([{crop_key: s} for s in per_image.values()])[crop_key]
        stats[crop_key] = {k: np.asarray(v).tolist() for k, v in agg.items()}
        info = json.loads(info_path.read_text())
        info["features"][crop_key]["info"] = get_video_info(first_file, encoder)
        info_path.write_text(json.dumps(info, indent=4))
    stats_path.write_text(json.dumps(stats, indent=4))

    stamp = {
        "version": 1,
        "targets": [list(t) for t in targets],
        "camera": camera,
        "image_size": list(hw),
        "state_key": ot.STATE_KEY,
        "state_names": snames,
        "state_dims": list(range(old_dim, old_dim + len(snames))),
        "placeholder": list(ot.PLACEHOLDER_XY),
        "crop_target": crop_target,
        "crop_key": crop_key if crop_index is not None else None,
        "crop": crop_params,
        # look-alike prompts the deploy worker must also ask (segment_objects.py --distractors)
        "distractors": [list(d) for d in (settings.get("distractors") or [])],
        # container prompts per target (segment_objects.py --inside) and their margin
        "inside": settings.get("inside") or {},
        "inside_margin": settings.get("inside_margin"),
        "threshold": settings.get("threshold"),
        "sam3": settings.get("sam3"),
        "source": {"dataset": str(root.resolve()), "objects": str(objects_dir.resolve())},
    }
    (out / ot.STAMP).write_text(json.dumps(stamp, indent=1))
    found = {n: float((values[ix_of][:, 3 * i + 2] > 0.5).mean()) for i, n in enumerate(names)}
    logger.info("objects state: %s; found in %s of the frames", snames,
                ", ".join(f"{n} {v:.0%}" for n, v in found.items()))
    return stamp


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="source LeRobot dataset (not changed)")
    p.add_argument("--repo-id", default=None)
    p.add_argument("--objects", required=True, help="folder segment_objects.py wrote")
    p.add_argument("--out", required=True, help="new dataset folder (must not exist)")
    p.add_argument("--crop-target", default="",
                   help="target to crop around (default: objects.json's; 'none' = no crop camera)")
    p.add_argument("--crop-key", default=None, help="crop camera key (default: <camera>_crop)")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), force=True,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    crop = None if args.crop_target == "none" else args.crop_target
    stamp = build(Path(args.root), Path(args.objects), Path(args.out), repo_id=args.repo_id,
                  crop_target=crop, crop_key=args.crop_key)
    logger.info("wrote %s: %s appended to observation.state (dims %d..%d)%s", args.out,
                stamp["state_key"], stamp["state_dims"][0], stamp["state_dims"][-1],
                f", crop camera {stamp['crop_key']}" if stamp["crop_key"] else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
