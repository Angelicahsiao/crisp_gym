#!/usr/bin/env python3
"""Find named objects in every frame of a LeRobot dataset with SAM3 text prompts.

Step 1 of object-centric conditioning (step 2: build_object_dataset.py). For
each frame and each target ("button" = "red button", ...) SAM3 returns its
best instance: mask, box and score. Nothing in the dataset changes: the
detections go to their own folder, to be checked (previews, summary) before a
training copy is built from them.

    python crisp_gym/scripts/segment_objects.py \\
        --root /workspace/datasets/franka_electricbox/lerobot \\
        --targets button="red button" handle="door handle" \\
        --crop-target button \\
        --out /workspace/datasets/franka_electricbox/objects \\
        --preview 0 24 48

Run it on a few episodes first (--episodes 0 24 48 --preview 0 24 48) to
check the prompts, then on all of them (already finished episodes are kept).

A prompt that also matches a look-alike (e.g. "red button" landing on the
emergency stop) gets --distractors estop="emergency stop button": SAM3 is
asked for the look-alike too, and a target instance lying mostly inside a
higher-scoring look-alike instance is skipped (the target's next-best instance
is taken, or none). Distractors are not part of the state; the deploy worker
asks the same prompts.

When the look-alike is not always recognized (the emergency stop seen edge-on
is just a red knob), tie the target to the part it sits on instead:
--inside button="white latch" counts a "red button" instance only when it lies
mostly inside a "white latch" instance (grown by --inside-margin of its size on
each side); no latch in the frame -> no button. Several --inside prompts for
one target: any of them. Not part of the state either.

Needs SAM3 in the Python that has lerobot, a GPU, and access to the gated
checkpoint (request it on huggingface.co/facebook/sam3, then `hf auth login`).
Install SAM3 without its dependencies, because its package pins numpy<2 and
lerobot 0.6.1 needs numpy>=2.0:

    git clone https://github.com/facebookresearch/sam3
    pip install --no-deps -e sam3
    pip install 'timm>=1.0.17' ftfy==6.1.1 regex iopath pycocotools
--sam3-checkpoint PATH uses a local checkpoint; --sam3-version sam3.1 the
newer weights.

OUTPUT (--out)

    episode_000012.npz, one per episode (T frames, N targets in --targets order):
        score     float32 [T, N]     best instance's score; 0 = not found
        box       float32 [T, N, 4]  x0, y0, x1, y1 in camera pixels; NaN = not found
        centre    float32 [T, N, 2]  mask centroid in pixels; NaN = not found
        area      float32 [T, N]     mask pixels / image pixels
        undecodable_frames int32 [k] frames whose image could not be decoded
                                     (marked not found; see track_points.py)
        targets, prompts, camera, image_size, threshold, episode
        with --distractors also distractor_score / _box / _centre / _area
        (each distractor's own best instance) and distractors, distractor_prompts;
        with --inside also container_score / _box / _centre / _area (each
        container prompt's best instance) and container_prompts
    objects.json   the run's settings; a later run into the same folder must
                   use the same targets, distractors, --inside, camera and threshold
    summary.csv    per episode and target: share of frames found, mean score,
                   jumps (centre moving more than --jump-fraction of the image
                   width between consecutive frames); distractors as
                   "<name> (distractor)" rows, containers as "<prompt> (container)"
    preview_episode_000012.png / .mp4  for the --preview episodes: each target's
                   mask, box, centre and score on the frame ("not found" when
                   SAM3 has none), each distractor's best instance as a thin
                   grey dashed box, each container prompt's best instance as a
                   thin light-blue dashed box, the crop box of --crop-target, and beside
                   each frame the crop the policy will be given. The PNG is 8
                   evenly spread frames, the MP4 every frame.

The state values and the crop are computed by object_targets.py, the same
code the training copy and the robot use.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import object_targets as ot  # noqa: E402

logger = logging.getLogger("segment_objects")

# BGR, one per target: 10 distinct colours, none grey or white (a grey mask
# disappears on a white latch), so a prompt comparison stays readable.
COLORS_BGR = [(40, 40, 255), (0, 200, 0), (255, 90, 0), (0, 215, 255), (255, 0, 255),
              (255, 255, 0), (0, 130, 255), (160, 0, 110), (130, 255, 130), (120, 60, 0)]
MISSING_BGR = (170, 170, 170)


# ── drawing ──────────────────────────────────────────────────────────────────


def _label(img, text, xy, color, scale=0.5):
    import cv2

    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _dashed_rect(img, box, color, dash=8, thickness=2):
    import cv2

    x0, y0, x1, y1 = (int(v) for v in box)
    x1, y1 = x1 - 1, y1 - 1
    for (a, b) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        length = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])))
        for s in range(0, max(length, 1), dash * 2):
            e = min(s + dash, length)
            p = (int(a[0] + (b[0] - a[0]) * s / max(length, 1)), int(a[1] + (b[1] - a[1]) * s / max(length, 1)))
            q = (int(a[0] + (b[0] - a[0]) * e / max(length, 1)), int(a[1] + (b[1] - a[1]) * e / max(length, 1)))
            cv2.line(img, p, q, color, thickness, cv2.LINE_AA)


RIVAL_BGR = (210, 210, 210)
HOLDER_BGR = (255, 200, 120)


def draw_frame(image_rgb, detections, names, t: int, crop_index: int | None, crop_params: dict | None,
               rivals=(), rival_names=(), holders=(), holder_prompts=()):
    """One preview tile (BGR): the annotated frame and, beside it, the crop the policy gets.

    ``rivals``: each distractor's best instance (or None), drawn as a thin grey
    dashed box: what the targets were kept off. ``holders``: each container
    prompt's best instance (or None), a thin light-blue dashed box: what the
    targets must sit in.
    """
    import cv2

    img = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    overlay = img.copy()
    for i, det in enumerate(detections):
        if det is not None and det.mask is not None:
            overlay[det.mask] = COLORS_BGR[i % len(COLORS_BGR)]
    img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
    r = max(4, W // 110)
    # legend: every target with its colour and score ("-" = not found)
    for i, (det, name) in enumerate(zip(detections, names)):
        color = COLORS_BGR[i % len(COLORS_BGR)]
        y = 40 + 18 * i
        cv2.rectangle(img, (8, y - 10), (18, y), color if det is not None else MISSING_BGR, -1)
        _label(img, f"{name} {det.score:.2f}" if det is not None else f"{name} -", (24, y),
               color if det is not None else MISSING_BGR, 0.45)
    for k, (det, name) in enumerate(zip(rivals, rival_names)):
        y = 40 + 18 * (len(names) + k)
        _label(img, f"not {name} {det.score:.2f}" if det is not None else f"not {name} -", (24, y),
               RIVAL_BGR if det is not None else MISSING_BGR, 0.45)
        if det is not None:
            _dashed_rect(img, [int(round(v)) for v in det.box], RIVAL_BGR, dash=4, thickness=1)
            x0, y0 = (int(round(v)) for v in det.box[:2])
            _label(img, f"not {name}", (x0, max(14, y0 - 6)), RIVAL_BGR, 0.4)
    for k, (det, prompt) in enumerate(zip(holders, holder_prompts)):
        y = 40 + 18 * (len(names) + len(rival_names) + k)
        _label(img, f"in {prompt} {det.score:.2f}" if det is not None else f"in {prompt} -", (24, y),
               HOLDER_BGR if det is not None else MISSING_BGR, 0.45)
        if det is not None:
            _dashed_rect(img, [int(round(v)) for v in det.box], HOLDER_BGR, dash=4, thickness=1)
    for i, (det, name) in enumerate(zip(detections, names)):
        color = COLORS_BGR[i % len(COLORS_BGR)]
        if det is None:
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in det.box)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        cx, cy = (int(round(v)) for v in det.centre)
        cv2.circle(img, (cx, cy), r + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        _label(img, name, (x0, max(14, y0 - 6)), color, 0.5)
    crop = None
    if crop_index is not None:
        box = ot.crop_box(detections[crop_index], (H, W), **(crop_params or {}))
        _dashed_rect(img, box, (255, 255, 255))
        crop = cv2.cvtColor(ot.crop_image(image_rgb, box, (H, W)), cv2.COLOR_RGB2BGR)
        _label(crop, f"crop: {names[crop_index]}" + ("" if detections[crop_index] is not None else " (not found: centre)"),
               (8, 20), (255, 255, 255), 0.55)
    _label(img, f"frame {t}", (8, 20), (255, 255, 255), 0.55)
    _label(img, "dot = centre, number = score, dashes = crop", (8, H - 10), (255, 255, 255), 0.4)
    return img if crop is None else np.concatenate([img, crop], axis=1)


def write_preview(out_dir: Path, episode: int, tiles: list, fps: float) -> list[Path]:
    """An MP4 of every tile and a PNG sheet of 8 evenly spread ones (2 per row)."""
    import cv2

    h, w = tiles[0].shape[:2]
    mp4 = out_dir / f"preview_episode_{episode:06d}.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for tile in tiles:
        writer.write(tile)
    writer.release()
    picks = np.linspace(0, len(tiles) - 1, min(8, len(tiles))).round().astype(int)
    chosen = [tiles[i] for i in picks]
    if len(chosen) % 2:
        chosen.append(np.zeros_like(chosen[0]))
    rows = [np.concatenate(chosen[k : k + 2], axis=1) for k in range(0, len(chosen), 2)]
    png = out_dir / f"preview_episode_{episode:06d}.png"
    cv2.imwrite(str(png), np.concatenate(rows, axis=0))
    return [mp4, png]


# ── the run ──────────────────────────────────────────────────────────────────


def detections_to_arrays(per_frame, n: int) -> dict[str, np.ndarray]:
    """[[Detection | None] * N] * T -> the npz arrays."""
    T = len(per_frame)
    score = np.zeros((T, n), np.float32)
    box = np.full((T, n, 4), np.nan, np.float32)
    centre = np.full((T, n, 2), np.nan, np.float32)
    area = np.zeros((T, n), np.float32)
    for t, dets in enumerate(per_frame):
        for i, det in enumerate(dets):
            if det is None:
                continue
            score[t, i] = det.score
            box[t, i] = det.box
            centre[t, i] = det.centre
            area[t, i] = det.area
    return {"score": score, "box": box, "centre": centre, "area": area}


def arrays_to_detections(arrays: dict, t: int) -> list[ot.Detection | None]:
    """The detections of frame t back from the npz arrays (masks are not stored)."""
    out = []
    for i in range(arrays["score"].shape[1]):
        if not np.isfinite(arrays["centre"][t, i]).all():
            out.append(None)
        else:
            out.append(ot.Detection(
                score=float(arrays["score"][t, i]),
                box=np.asarray(arrays["box"][t, i], np.float64),
                centre=np.asarray(arrays["centre"][t, i], np.float64),
                area=float(arrays["area"][t, i]),
            ))
    return out


def summarize(arrays: dict, names, image_w: int, jump_fraction: float) -> list[dict]:
    rows = []
    for i, name in enumerate(names):
        found = np.isfinite(arrays["centre"][:, i]).all(axis=1)
        step = np.linalg.norm(np.diff(arrays["centre"][:, i], axis=0), axis=1)
        both = found[1:] & found[:-1]
        rows.append({
            "target": name,
            "frames": int(found.size),
            "found_share": round(float(found.mean()) if found.size else 0.0, 4),
            "mean_score": round(float(arrays["score"][found, i].mean()) if found.any() else 0.0, 4),
            "jumps": int(np.sum(both & (np.nan_to_num(step) > jump_fraction * image_w))),
        })
    return rows


def check_settings(out_dir: Path, settings: dict) -> None:
    """Refuse to mix detections made with other targets, prompts, camera or threshold."""
    path = out_dir / "objects.json"
    if path.exists():
        old = json.loads(path.read_text())
        keys = ("targets", "distractors", "inside", "inside_margin", "camera", "threshold", "image_size")
        # a folder from before distractors / --inside existed has none
        norm = {"distractors": lambda v: v or [], "inside": lambda v: v or {}}
        diff = [k for k in keys
                if norm.get(k, lambda v: v)(old.get(k)) != norm.get(k, lambda v: v)(settings.get(k))]
        if diff:
            raise SystemExit(
                f"{out_dir} holds detections made with other settings ({', '.join(diff)}: "
                f"{[old.get(k) for k in diff]} there, {[settings.get(k) for k in diff]} now). "
                "Use a new --out, or --overwrite to redo every episode."
            )
    path.write_text(json.dumps(settings, indent=1))


def run(video, detector, targets, out_dir: Path, *, camera: str, image_hw, fps: float,
        episodes=None, preview=(), overwrite: bool = False, max_frames: int | None = None,
        threshold: float = ot.DEFAULT_THRESHOLD, crop_target: str | None = None,
        crop_params: dict | None = None, jump_fraction: float = 0.05, sam3: str = "",
        distractors=(), inside: dict | None = None, inside_margin: float = ot.INSIDE_MARGIN) -> list[dict]:
    """Detect every target in every frame of the chosen episodes. Returns the summary rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n, _ in targets]
    prompts = [p for _, p in targets]
    rnames = [n for n, _ in distractors]
    rprompts = [p for _, p in distractors]
    rlabels = [f"{n} (distractor)" for n in rnames]
    inside = {k: list(v) for k, v in (inside or {}).items() if v}
    need = ot.inside_lists(inside, names)
    hprompts = ot.container_prompts(need)
    hlabels = [f"{p} (container)" for p in hprompts]
    crop_index = names.index(crop_target) if crop_target else None
    settings = {
        "version": 1, "targets": [list(t) for t in targets], "camera": camera,
        "image_size": [int(v) for v in image_hw], "threshold": float(threshold), "sam3": sam3,
        "crop_target": crop_target, "crop": crop_params or {},
        "distractors": [list(d) for d in distractors],
        "inside": inside, "inside_margin": float(inside_margin) if inside else None,
    }
    if overwrite and (out_dir / "objects.json").exists():
        (out_dir / "objects.json").unlink()
    check_settings(out_dir, settings)

    available = sorted(video.source.ranges)
    todo = available if episodes is None else [int(e) for e in episodes]
    missing = [e for e in todo if e not in video.source.ranges]
    if missing:
        raise SystemExit(f"episode(s) {missing} are not in the dataset (it has {len(available)}: "
                         f"{available[0]}..{available[-1]})")
    preview = {int(e) for e in preview}
    rows: list[dict] = []
    t_run = time.time()
    for n, ep in enumerate(todo, 1):
        path = out_dir / f"episode_{ep:06d}.npz"
        if path.exists() and not overwrite and ep not in preview:
            with np.load(path) as old:
                arrays = {k: old[k] for k in ("score", "box", "centre", "area")}
                rarrays = ({k: old[f"distractor_{k}"] for k in ("score", "box", "centre", "area")}
                           if rnames and "distractor_score" in old.files else None)
                harrays = ({k: old[f"container_{k}"] for k in ("score", "box", "centre", "area")}
                           if hprompts and "container_score" in old.files else None)
            rows += [{"episode": ep, **r} for r in summarize(arrays, names, image_hw[1], jump_fraction)]
            if rarrays is not None:
                rows += [{"episode": ep, **r} for r in summarize(rarrays, rlabels, image_hw[1], jump_fraction)]
            if harrays is not None:
                rows += [{"episode": ep, **r} for r in summarize(harrays, hlabels, image_hw[1], jump_fraction)]
            logger.info("[%d/%d] episode %d: already done", n, len(todo), ep)
            continue
        t0 = time.time()
        frames = video.frames(ep, [tuple(image_hw)], limit=max_frames)[0]
        undecodable = sorted(getattr(video, "last_missing", []) or [])
        keep = ep in preview
        per_frame, per_frame_rivals, per_frame_holders, tiles = [], [], [], []
        t_warm = None
        for t in range(len(frames)):
            if t in undecodable:
                dets, rivals, holders = [None] * len(names), [None] * len(rnames), [None] * len(hprompts)
            else:
                dets, rivals, holders = ot.detect_targets(detector, frames[t], prompts, rprompts, keep_masks=keep,
                                                          inside=need, inside_margin=inside_margin)
            per_frame.append(dets)
            per_frame_rivals.append(rivals)
            per_frame_holders.append(holders)
            if keep:
                tiles.append(draw_frame(frames[t], dets, names, t, crop_index, crop_params,
                                        rivals=rivals, rival_names=rnames,
                                        holders=holders, holder_prompts=hprompts))
            # Time frames 5-24: the first ones carry SAM3's GPU warm-up, which
            # made an estimate from them several times too long.
            if n == 1 and t == 4:
                t_warm = time.time()
            if n == 1 and t == 24 and t_warm is not None:
                per = (time.time() - t_warm) / 20
                total = sum(hi - lo for lo, hi in (video.source.ranges[e] for e in todo))
                logger.info("SAM3: %.2f s per frame%s; about %.0f min for the %d frames of %d episode(s)",
                            per, " (with preview drawing)" if keep else "", per * total / 60, total, len(todo))
        arrays = detections_to_arrays(per_frame, len(names))
        extra = {}
        if rnames:
            rarrays = detections_to_arrays(per_frame_rivals, len(rnames))
            extra = {f"distractor_{k}": v for k, v in rarrays.items()}
            extra.update(distractors=np.asarray(rnames), distractor_prompts=np.asarray(rprompts))
        if hprompts:
            harrays = detections_to_arrays(per_frame_holders, len(hprompts))
            extra.update({f"container_{k}": v for k, v in harrays.items()})
            extra.update(container_prompts=np.asarray(hprompts))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, **arrays, **extra,
            undecodable_frames=np.asarray(undecodable, np.int32),
            targets=np.asarray(names), prompts=np.asarray(prompts), camera=np.asarray(camera),
            image_size=np.asarray(image_hw), threshold=np.asarray(threshold), episode=np.asarray(ep),
        )
        os.replace(tmp, path)
        summary = summarize(arrays, names, image_hw[1], jump_fraction)
        if rnames:
            summary += summarize(rarrays, rlabels, image_hw[1], jump_fraction)
        if hprompts:
            summary += summarize(harrays, hlabels, image_hw[1], jump_fraction)
        rows += [{"episode": ep, **r, "undecodable_frames": len(undecodable)} for r in summary]
        if keep:
            made = write_preview(out_dir, ep, tiles, fps)
            logger.info("  preview: %s", ", ".join(p.name for p in made))
        logger.info(
            "[%d/%d] episode %d: %d frames in %.0f s | found: %s", n, len(todo), ep, len(frames),
            time.time() - t0,
            ", ".join(f"{r['target']} {r['found_share']:.0%} (score {r['mean_score']:.2f}"
                      + (f", {r['jumps']} jumps" if r["jumps"] else "") + ")" for r in summary),
        )
    with open(out_dir / "summary.csv", "w", newline="") as f:
        fields = ["episode", "target", "frames", "found_share", "mean_score", "jumps", "undecodable_frames"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("done in %.0f min: %s", (time.time() - t_run) / 60, out_dir)
    return rows


def default_camera(meta, camera: str | None) -> str:
    cams = list(getattr(meta, "camera_keys", []) or [])
    if camera:
        if camera not in cams:
            raise SystemExit(f"{camera!r} is not a camera of this dataset; it has {cams}")
        return camera
    if len(cams) != 1:
        raise SystemExit(f"the dataset has {len(cams)} cameras {cams}: choose one with --camera")
    return cams[0]


def camera_hw(meta, camera: str) -> tuple[int, int]:
    """(H, W) of a camera from the dataset's features (shape is [H, W, C])."""
    ft = meta.features[camera]
    names = list(ft.get("names") or [])
    shape = [int(v) for v in ft["shape"]]
    if names and names[0] in ("channels", "channel"):
        return shape[1], shape[2]
    return shape[0], shape[1]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See the module docstring for the output.")
    p.add_argument("--root", required=True, help="LeRobot dataset folder")
    p.add_argument("--repo-id", default=None)
    p.add_argument("--camera", default=None, help="camera key (default: the only camera)")
    p.add_argument("--targets", nargs="+", required=True, metavar="NAME=PROMPT",
                   help='e.g. button="red button" handle="door handle"; their order is the state order')
    p.add_argument("--distractors", nargs="*", default=[], metavar="NAME=PROMPT",
                   help='look-alikes to keep the targets off, e.g. estop="emergency stop button": a '
                        "target instance mostly inside a higher-scoring distractor instance is skipped. "
                        "Not part of the state; the deploy worker asks them too")
    p.add_argument("--inside", nargs="*", default=[], metavar="TARGET=PROMPT",
                   help='e.g. button="white latch": a button instance counts only inside a "white latch" '
                        "instance (several for one target: any). Not part of the state; the deploy "
                        "worker asks them too")
    p.add_argument("--inside-margin", type=float, default=ot.INSIDE_MARGIN,
                   help="--inside boxes grow by this fraction of their size on each side")
    p.add_argument("--crop-target", default=None,
                   help="target to crop around for the crop camera (default: the first; 'none' = no crop)")
    p.add_argument("--crop-margin", type=float, default=ot.CROP_MARGIN,
                   help="crop grows the box by this fraction of its size on each side")
    p.add_argument("--crop-min", type=float, default=ot.CROP_MIN_FRAC,
                   help="smallest crop width, as a fraction of the image width")
    p.add_argument("--crop-fallback", type=float, default=ot.CROP_FALLBACK_FRAC,
                   help="width of the centred crop used when the target is not found")
    p.add_argument("--out", required=True, help="folder for the detections, summary and previews")
    p.add_argument("--episodes", type=int, nargs="*", default=None, help="only these episodes")
    p.add_argument("--preview", type=int, nargs="*", default=[], help="episodes to draw (MP4 + PNG)")
    p.add_argument("--overwrite", action="store_true", help="redo episodes that already have an .npz")
    p.add_argument("--max-frames", type=int, default=None,
                   help="only each episode's first N frames (for a quick look; not for building)")
    p.add_argument("--threshold", type=float, default=ot.DEFAULT_THRESHOLD, help="SAM3 confidence threshold")
    p.add_argument("--sam3-checkpoint", default=None, help="local SAM3 checkpoint (default: from Hugging Face)")
    p.add_argument("--sam3-version", default="sam3", choices=["sam3", "sam3.1"])
    p.add_argument("--jump-fraction", type=float, default=0.05)
    p.add_argument("--log-level", default="INFO")
    return p


def check_numpy() -> None:
    """Stop early when numpy is older than lerobot 0.6.1 allows (a plain `pip install -e sam3` does that)."""
    major = int(np.__version__.split(".")[0])
    if major < 2:
        raise SystemExit(
            f"numpy {np.__version__} is installed, but lerobot 0.6.1 needs numpy>=2.0 (scipy and every "
            "lerobot import break otherwise). A plain `pip install -e sam3` downgrades it: SAM3 pins "
            "numpy<2. Fix:\n    pip install 'numpy>=2.0,<2.3'\n    pip install --no-deps -e sam3\n"
            "    pip install 'timm>=1.0.17' ftfy==6.1.1 regex iopath pycocotools"
        )


def main(argv=None, detector=None, video=None) -> int:
    args = build_parser().parse_args(argv)
    if video is None:
        check_numpy()
    logging.basicConfig(level=args.log_level.upper(), force=True,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        targets = ot.parse_targets(args.targets)
        distractors = ot.parse_distractors(args.distractors, targets)
        inside = ot.parse_inside(args.inside, targets)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    names = [n for n, _ in targets]
    crop_target = names[0] if args.crop_target is None else (None if args.crop_target == "none" else args.crop_target)
    if crop_target is not None and crop_target not in names:
        raise SystemExit(f"--crop-target {crop_target!r} is not one of the targets {names}")
    if args.max_frames is not None and args.max_frames < 1:
        raise SystemExit("--max-frames must be at least 1")
    if video is None:
        from click_track_points import LerobotFrameSource
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        from track_points import EpisodeVideo

        meta = LeRobotDatasetMetadata(args.repo_id or f"local/{Path(args.root).name}", root=args.root)
        camera = default_camera(meta, args.camera)
        video = EpisodeVideo(LerobotFrameSource(args.root, camera, repo_id=args.repo_id))
    else:
        camera = args.camera or video.source.camera
    ds_meta = video.source.ds.meta
    image_hw = camera_hw(ds_meta, camera)
    fps = float(getattr(ds_meta, "fps", 15) or 15)
    if detector is None:
        detector = ot.Sam3Detector.load(checkpoint=args.sam3_checkpoint, version=args.sam3_version,
                                        threshold=args.threshold)
    crop_params = {"margin": args.crop_margin, "min_frac": args.crop_min, "fallback_frac": args.crop_fallback}
    logger.info("targets %s on %s (%dx%d), crop around %s%s", targets, camera, image_hw[1], image_hw[0],
                crop_target or "nothing", (f"; distractors {distractors}" if distractors else "")
                + (f"; inside {inside} (margin {args.inside_margin})" if inside else ""))
    run(video, detector, targets, Path(args.out), camera=camera, image_hw=image_hw, fps=fps,
        episodes=args.episodes, preview=args.preview, overwrite=args.overwrite,
        max_frames=args.max_frames, threshold=args.threshold, crop_target=crop_target,
        crop_params=crop_params, jump_fraction=args.jump_fraction,
        sam3=args.sam3_checkpoint or args.sam3_version, distractors=distractors,
        inside=inside, inside_margin=args.inside_margin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
