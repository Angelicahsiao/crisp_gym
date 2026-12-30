"""Object targets from SAM3 text prompts: per-frame (x, y, visible) and a crop around one target.

One module, three users, so training and the robot compute the SAME numbers:

    segment_objects.py         runs SAM3 over a LeRobot dataset, saves the
                               detections, draws previews
    build_object_dataset.py    turns the detections into a training copy:
                               (x, y, visible) per target appended to
                               observation.state, plus a crop camera
    relative_crop_lerobot_policy
                               the deploy worker (deploy_policy_crops.py) runs
                               SAM3 on the frames the policy is about to see
                               and builds the same state values and crop

Object-centric conditioning in the sense of SlotFlow (arXiv 2609.24155): the
policy is GIVEN where the target is ("where": its image position) and a
close-up of it ("what": the crop), instead of having to find it in the whole
frame among distractors.

CONVENTIONS (shared by every user of this file)

    state      per target, in --targets order: x / (W - 1), y / (H - 1) of the
               mask centroid (the box centre when the mask is empty), and
               visible = 1. A target SAM3 does not find in a frame is
               (0.5, 0.5, 0): a fixed placeholder, so the value of a frame never
               depends on other frames and deploy can reproduce it exactly.
    detection  the highest-scoring SAM3 instance above the threshold. With
               distractor prompts (look-alikes such as "emergency stop button"),
               an instance lying mostly inside (RIVAL_OVERLAP of its box) a
               HIGHER-scoring distractor instance is that object, not the
               target, and is skipped: the next-best instance is taken, or none.
               Distractors are not part of the state. With container prompts
               (--inside button="white latch"), a target instance counts only
               when it lies mostly inside an instance of one of its container
               prompts, grown by INSIDE_MARGIN of its size on each side; no
               container instance in the frame -> the target is not found.
    crop       a box with the camera's aspect ratio around the crop target's
               detection, grown by CROP_MARGIN of the box size on each side, at
               least CROP_MIN_FRAC of the image width, shifted to stay inside
               the image; resized to the camera resolution. Without a detection:
               a centred crop of CROP_FALLBACK_FRAC of the width (as SlotFlow).

Needs numpy; OpenCV for crops and drawing; SAM3 (github.com/facebookresearch/sam3,
gated checkpoint: request access on Hugging Face, then `hf auth login`) only
where detection runs. Install SAM3 WITHOUT its dependencies: its package pins
numpy<2, and pip would downgrade the numpy lerobot 0.6.1 needs (>=2.0), which
breaks scipy and every lerobot import:

    pip install --no-deps -e sam3
    pip install 'timm>=1.0.17' ftfy==6.1.1 regex iopath pycocotools

No ROS or crisp imports.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STAMP = "meta/object_targets.json"
STATE_KEY = "observation.state.objects"
PLACEHOLDER_XY = (0.5, 0.5)
DEFAULT_THRESHOLD = 0.5
CROP_MARGIN = 0.5
CROP_MIN_FRAC = 0.25
CROP_FALLBACK_FRAC = 0.5
RIVAL_OVERLAP = 0.5
INSIDE_MARGIN = 0.25

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


@dataclass
class Detection:
    """One target in one frame: the best SAM3 instance."""

    score: float
    box: np.ndarray  # [4] x0, y0, x1, y1 in pixels
    centre: np.ndarray  # [2] x, y in pixels
    area: float  # mask pixels / image pixels
    mask: np.ndarray | None = None  # [H, W] bool, kept only when asked


def parse_targets(specs) -> list[tuple[str, str]]:
    """``["button=red button", "handle=door handle"]`` -> [(name, prompt), ...], in order."""
    out: list[tuple[str, str]] = []
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"target {spec!r} is not NAME=PROMPT (e.g. button='red button')")
        name, prompt = (s.strip() for s in spec.split("=", 1))
        if not _NAME.match(name):
            raise ValueError(f"target name {name!r}: use letters, digits and _, starting with a letter")
        if not prompt:
            raise ValueError(f"target {name!r} has an empty prompt")
        if name in (n for n, _ in out):
            raise ValueError(f"target {name!r} is given twice")
        out.append((name, prompt))
    if not out:
        raise ValueError("give at least one target, e.g. --targets button='red button'")
    return out


def parse_distractors(specs, targets) -> list[tuple[str, str]]:
    """Distractor prompts (NAME=PROMPT, like targets); none is fine. Names must differ from the targets'."""
    if not specs:
        return []
    out = parse_targets(specs)
    clash = sorted({n for n, _ in out} & {n for n, _ in targets})
    if clash:
        raise ValueError(f"distractor name(s) {clash} are also target names")
    return out


def parse_inside(specs, targets) -> dict[str, list[str]]:
    """``["button=white latch", ...]`` -> {target: [container prompts]} (several per target = any of them)."""
    names = [n for n, _ in targets]
    out: dict[str, list[str]] = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"--inside {spec!r} is not TARGET=PROMPT (e.g. button='white latch')")
        name, prompt = (v.strip() for v in spec.split("=", 1))
        if name not in names:
            raise ValueError(f"--inside {spec!r}: {name!r} is not one of the targets {names}")
        if not prompt:
            raise ValueError(f"--inside {spec!r} has an empty prompt")
        if prompt not in out.setdefault(name, []):
            out[name].append(prompt)
    return out


def inside_lists(inside: dict | None, names) -> list[list[str]]:
    """{target: [prompts]} -> one list per target, in target order ([] = no requirement)."""
    inside = inside or {}
    return [list(inside.get(n) or []) for n in names]


def container_prompts(inside_per_target) -> list[str]:
    """The distinct container prompts, in first-seen order (the order of their records)."""
    return list(dict.fromkeys(p for lst in inside_per_target for p in lst))


def grow_box(box, margin: float) -> np.ndarray:
    """A box grown by ``margin`` of its width / height on each side."""
    x0, y0, x1, y1 = (float(v) for v in np.asarray(box).reshape(4))
    dw, dh = margin * (x1 - x0), margin * (y1 - y0)
    return np.array([x0 - dw, y0 - dh, x1 + dw, y1 + dh], dtype=np.float64)


def state_names(targets) -> list[str]:
    """Names of the state dims, 3 per target: <name>_x, <name>_y, <name>_visible."""
    return [f"{n}_{s}" for n, _ in targets for s in ("x", "y", "visible")]


def inside_share(box, other) -> float:
    """Share of ``box``'s area that lies inside ``other`` (both xyxy)."""
    box = np.asarray(box, dtype=np.float64).reshape(4)
    other = np.asarray(other, dtype=np.float64).reshape(4)
    iw = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    ih = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    return float(iw * ih / area)


def best_detection(masks, boxes, scores, image_hw, keep_mask: bool = False,
                   rivals=None, containers=None) -> Detection | None:
    """The highest-scoring instance of one prompt, or None when SAM3 returned none.

    masks [N, 1, H, W] or [N, H, W] (bool or probabilities), boxes [N, 4] xyxy
    pixels, scores [N]. ``rivals``: (box, score) instances of distractor
    prompts; an instance lying mostly inside a rival that scores higher is
    skipped (the rival's object, e.g. the emergency stop for "red button").
    ``containers``: boxes (already grown) an instance must lie mostly inside,
    or None for no such requirement; an empty list accepts nothing.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        return None
    boxes_all = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    i = None
    for j in np.argsort(-scores, kind="stable"):  # ties: the first, as argmax
        if any(float(r_score) > scores[j] and inside_share(boxes_all[j], r_box) >= RIVAL_OVERLAP
               for r_box, r_score in (rivals or ())):
            continue
        if containers is not None and not any(
                inside_share(boxes_all[j], c) >= RIVAL_OVERLAP for c in containers):
            continue
        i = int(j)
        break
    if i is None:
        return None
    H, W = (int(v) for v in image_hw)
    mask = np.asarray(masks[i])
    mask = mask.reshape(mask.shape[-2:]) > 0.5 if mask.dtype != bool else mask.reshape(mask.shape[-2:])
    box = np.asarray(boxes[i], dtype=np.float64).reshape(4)
    ys, xs = np.nonzero(mask)
    if xs.size:
        centre = np.array([xs.mean(), ys.mean()], dtype=np.float64)
    else:
        centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=np.float64)
    centre = np.clip(centre, [0, 0], [W - 1, H - 1])
    return Detection(
        score=float(scores[i]),
        box=box,
        centre=centre,
        area=float(xs.size) / float(H * W),
        mask=mask if keep_mask else None,
    )


def object_state(detections, image_hw) -> np.ndarray:
    """[3N] float32: (x / (W - 1), y / (H - 1), visible) per target; (0.5, 0.5, 0) when not found."""
    H, W = (int(v) for v in image_hw)
    out = []
    for det in detections:
        if det is None:
            out += [PLACEHOLDER_XY[0], PLACEHOLDER_XY[1], 0.0]
        else:
            x = float(np.clip(det.centre[0] / max(W - 1, 1), 0.0, 1.0))
            y = float(np.clip(det.centre[1] / max(H - 1, 1), 0.0, 1.0))
            out += [x, y, 1.0]
    return np.asarray(out, dtype=np.float32)


def crop_box(det: Detection | None, image_hw, margin: float = CROP_MARGIN,
             min_frac: float = CROP_MIN_FRAC, fallback_frac: float = CROP_FALLBACK_FRAC) -> np.ndarray:
    """[4] int x0, y0, x1, y1 (exclusive end) of a crop with the image's aspect ratio."""
    H, W = (int(v) for v in image_hw)
    aspect = W / H
    if det is None:
        w = fallback_frac * W
        cx, cy = W / 2.0, H / 2.0
    else:
        x0, y0, x1, y1 = (float(v) for v in det.box)
        bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        w = max(bw * (1 + 2 * margin), bh * (1 + 2 * margin) * aspect, min_frac * W)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    w = float(min(max(w, 2.0), W))
    h = min(w / aspect, float(H))
    wi, hi = max(1, int(round(w))), max(1, int(round(h)))
    x0 = int(round(cx - wi / 2.0))
    y0 = int(round(cy - hi / 2.0))
    x0 = min(max(x0, 0), W - wi)
    y0 = min(max(y0, 0), H - hi)
    return np.array([x0, y0, x0 + wi, y0 + hi], dtype=np.int64)


def crop_image(image, box, out_hw) -> np.ndarray:
    """The ``box`` region of an HWC uint8 image, resized to ``out_hw`` (H, W)."""
    import cv2

    x0, y0, x1, y1 = (int(v) for v in box)
    region = np.ascontiguousarray(np.asarray(image)[y0:y1, x0:x1])
    H, W = (int(v) for v in out_hw)
    return cv2.resize(region, (W, H), interpolation=cv2.INTER_LINEAR)


def frame_targets(detections, image, crop_index: int | None, crop_params: dict | None = None):
    """Everything the policy gets for one frame: (state [3N], crop image or None, crop box or None)."""
    image = np.asarray(image)
    hw = image.shape[:2]
    state = object_state(detections, hw)
    if crop_index is None:
        return state, None, None
    box = crop_box(detections[crop_index], hw, **(crop_params or {}))
    return state, crop_image(image, box, hw), box


def to_hwc_uint8(image) -> np.ndarray:
    """A camera frame as HWC uint8 RGB (accepts CHW / HWC, uint8 / float in [0, 1], torch or numpy)."""
    arr = image.numpy() if hasattr(image, "numpy") else np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float64)
        if arr.size and arr.max() <= 1.0 + 1e-6:
            arr = arr * 255.0
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return np.ascontiguousarray(arr)


def load_stamp(root) -> dict | None:
    """A dataset copy's meta/object_targets.json, or None."""
    path = Path(root) / STAMP
    return json.loads(path.read_text()) if path.exists() else None


# ── fixed crops: the same image region in every frame (e.g. each fingertip) ─
#
# No detection: a wrist camera sees the gripper's fingertips at (nearly) the
# same pixels in every frame, so a fixed region per fingertip is a close-up of
# whatever the finger touches. Boxes are fractions of the image (x0, y0, x1,
# y1); each crop is resized to the camera resolution (all cameras of a
# multi-camera policy have one shape), stretched if its aspect ratio differs.
# build_fixed_crop_dataset.py writes them as video streams; the deploy worker
# makes them from each frame with the same code.

FIXED_STAMP = "meta/fixed_crops.json"


def parse_fixed_crops(specs) -> list[tuple[str, list[float]]]:
    """``["left_tip=0.30,0.55,0.48,0.98", ...]`` -> [(name, [x0, y0, x1, y1]), ...], fractions of the image."""
    out: list[tuple[str, list[float]]] = []
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"crop {spec!r} is not NAME=x0,y0,x1,y1 (e.g. left_tip=0.30,0.55,0.48,0.98)")
        name, rest = (v.strip() for v in spec.split("=", 1))
        if not _NAME.match(name):
            raise ValueError(f"crop name {name!r}: use letters, digits and _, starting with a letter")
        try:
            box = [float(v) for v in rest.split(",")]
        except ValueError:
            raise ValueError(f"crop {name!r}: {rest!r} is not four numbers x0,y0,x1,y1") from None
        if len(box) != 4:
            raise ValueError(f"crop {name!r}: give four numbers x0,y0,x1,y1, not {len(box)}")
        x0, y0, x1, y1 = box
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(f"crop {name!r}: {box} must be fractions of the image with "
                             "0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        if name in (n for n, _ in out):
            raise ValueError(f"crop {name!r} is given twice")
        out.append((name, box))
    if not out:
        raise ValueError("give at least one crop, e.g. --crops left_tip=0.30,0.55,0.48,0.98")
    return out


def fixed_crop_key(camera: str, name: str) -> str:
    """observation.images.oakw_cam + left_tip -> observation.images.oakw_cam_left_tip."""
    return f"{camera}_{name}"


def fixed_pixel_box(frac, image_hw) -> np.ndarray:
    """[4] int x0, y0, x1, y1 (exclusive end) of a fractional box in an image of this size."""
    H, W = (int(v) for v in image_hw)
    x0, y0, x1, y1 = (float(v) for v in frac)
    px0, py0 = min(int(round(x0 * W)), W - 2), min(int(round(y0 * H)), H - 2)
    px1, py1 = max(int(round(x1 * W)), px0 + 2), max(int(round(y1 * H)), py0 + 2)
    return np.array([px0, py0, min(px1, W), min(py1, H)], dtype=np.int64)


def fixed_crops_of(image, crops, out_hw) -> dict[str, np.ndarray]:
    """{name: HWC uint8 crop at out_hw} for one frame; ``crops`` = [(name, frac box), ...]."""
    image = to_hwc_uint8(image)
    hw = image.shape[:2]
    return {name: crop_image(image, fixed_pixel_box(box, hw), out_hw) for name, box in crops}


def window_with_fixed_crops(window, record: dict, rename_map: dict | None = None) -> list[dict]:
    """The obs window with each fixed crop added under its camera key (a build_fixed_crop_dataset.py record)."""
    renames = rename_map or {}
    camera = renames.get(record["camera"], record["camera"])
    crops = [(c["name"], c["box"]) for c in record["crops"]]
    keys = {c["name"]: renames.get(c["key"], c["key"]) for c in record["crops"]}
    out_hw = tuple(int(v) for v in record["image_size"])
    out = []
    for frame in window:
        if camera not in frame:
            raise KeyError(
                f"fixed crops need camera {camera!r} in the observation window; it has "
                f"{sorted(k for k in frame if k.startswith('observation.images'))}"
            )
        f = dict(frame)
        for name, crop in fixed_crops_of(f[camera], crops, out_hw).items():
            f[keys[name]] = crop
        out.append(f)
    return out


# ── deploy: the same values for the frames the policy is about to see ───────

SAM3_CHECKPOINT_ENV = "CRISP_SAM3_CHECKPOINT"


def detector_for(record: dict, load=None):
    """The SAM3 detector a checkpoint's object_targets record asks for.

    The record's "sam3" is the weights the dataset was labelled with: a
    version name (sam3, sam3.1) or a checkpoint path. A path that does not
    exist on this machine can be replaced through the CRISP_SAM3_CHECKPOINT
    environment variable (the same weights, copied here).
    """
    import os

    load = load or Sam3Detector.load
    threshold = float(record.get("threshold") or DEFAULT_THRESHOLD)
    override = os.environ.get(SAM3_CHECKPOINT_ENV)
    used = str(record.get("sam3") or "sam3")
    if override:
        return load(checkpoint=override, threshold=threshold)
    if used in ("sam3", "sam3.1"):
        return load(version=used, threshold=threshold)
    if not Path(used).exists():
        raise FileNotFoundError(
            f"the dataset was labelled with SAM3 weights at {used}, which is not on this machine: "
            f"copy them here and set {SAM3_CHECKPOINT_ENV}=/path/to/them"
        )
    return load(checkpoint=used, threshold=threshold)


def window_with_objects(window, record: dict, detector, rename_map: dict | None = None) -> list[dict]:
    """The obs window with each frame's objects state appended to observation.state and its crop added.

    Mirrors build_object_dataset.py: the objects block goes at the END of the
    frame's observation.state (before the deploy worker appends wrt-start, as
    the training wrapper does), the same values go under the objects sub-key,
    and the crop camera gets the crop. Frames are copied, never changed.
    """
    renames = rename_map or {}
    names = [n for n, _ in record["targets"]]
    prompts = [p for _, p in record["targets"]]
    distractors = [p for _, p in (record.get("distractors") or [])]
    inside = inside_lists(record.get("inside"), names)
    inside_margin = float(record.get("inside_margin") or INSIDE_MARGIN)
    camera = renames.get(record["camera"], record["camera"])
    crop_key = record.get("crop_key")
    crop_index = names.index(record["crop_target"]) if crop_key else None
    crop_key = renames.get(crop_key, crop_key) if crop_key else None
    state_key = record.get("state_key", STATE_KEY)
    out = []
    for frame in window:
        if camera not in frame:
            raise KeyError(
                f"object targets need camera {camera!r} in the observation window; it has "
                f"{sorted(k for k in frame if k.startswith('observation.images'))}"
            )
        f = dict(frame)
        image = to_hwc_uint8(f[camera])
        dets, _, _ = detect_targets(detector, image, prompts, distractors, inside=inside,
                                    inside_margin=inside_margin)
        state, crop, _ = frame_targets(dets, image, crop_index, record.get("crop"))
        f["observation.state"] = np.concatenate(
            [np.asarray(f["observation.state"], np.float32).reshape(-1), state]
        )
        f[state_key] = state
        if crop is not None:
            f[crop_key] = crop
        out.append(f)
    return out


def detect_targets(detector, image, prompts, distractors=(), keep_masks: bool = False,
                   inside=None, inside_margin: float = INSIDE_MARGIN):
    """(target detections, distractor detections, container detections) for one frame.

    ``inside``: one list of container prompts per target (inside_lists). Without
    distractors and containers the detector is called as before (so any object
    with ``detect(image, prompts, keep_masks=...)`` works); with them, its
    detect returns the targets, then each distractor's best instance, then each
    container prompt's best instance (container_prompts order).
    """
    inside = [list(v) for v in (inside or [])] or [[] for _ in prompts]
    holders = container_prompts(inside)
    if not distractors and not holders:
        return detector.detect(image, prompts, keep_masks=keep_masks), [], []
    kw = {"distractors": list(distractors)}
    if holders:
        kw.update(inside=inside, inside_margin=inside_margin)
    dets = detector.detect(image, prompts, keep_masks=keep_masks, **kw)
    n, d = len(prompts), len(distractors)
    return dets[:n], dets[n:n + d], dets[n + d:]


class Sam3Detector:
    """SAM3 with text prompts: one image encode per frame, one grounding pass per prompt."""

    def __init__(self, processor, threshold: float = DEFAULT_THRESHOLD, device: str = "cuda"):
        self.processor = processor
        self.threshold = float(threshold)
        self.device = str(device)

    def _precision(self):
        """bfloat16 autocast on CUDA, as SAM3's own examples run it.

        Parts of SAM3 compute in bfloat16; without autocast a bf16 activation
        meets a float32 layer ("mat1 and mat2 must have the same dtype"). The
        context covers the SAM3 calls only, so a policy in the same process
        (the deploy worker) keeps its own precision.
        """
        import contextlib

        if not self.device.startswith("cuda"):
            return contextlib.nullcontext()
        import torch

        return torch.autocast("cuda", dtype=torch.bfloat16)

    @classmethod
    def load(cls, checkpoint: str | None = None, version: str = "sam3", device: str | None = None,
             threshold: float = DEFAULT_THRESHOLD, resolution: int = 1008) -> "Sam3Detector":
        try:
            import torch
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model, download_ckpt_from_hf
        except ImportError as exc:
            raise SystemExit(
                "SAM3 is not installed: git clone https://github.com/facebookresearch/sam3, then "
                "pip install --no-deps -e sam3 && pip install 'timm>=1.0.17' ftfy==6.1.1 regex "
                "iopath pycocotools (--no-deps: SAM3 pins numpy<2, lerobot 0.6.1 needs numpy>=2). "
                "Request checkpoint access on Hugging Face, then `hf auth login`. "
                f"Import error: {exc}"
            ) from exc
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if checkpoint is None and version != "sam3":
            checkpoint = download_ckpt_from_hf(version=version)
        model = build_sam3_image_model(
            checkpoint_path=checkpoint, load_from_HF=checkpoint is None, device=device
        )
        processor = Sam3Processor(
            model, resolution=resolution, device=device, confidence_threshold=threshold
        )
        return cls(processor, threshold, device=device)

    def detect(self, image, prompts, keep_masks: bool = False, distractors=(), inside=None,
               inside_margin: float = INSIDE_MARGIN) -> list[Detection | None]:
        """Best instance per prompt in one HWC uint8 RGB image.

        ``distractors`` (prompts for look-alikes): a target instance inside a
        higher-scoring distractor instance is skipped. ``inside`` (one list of
        container prompts per target): a target instance counts only inside an
        instance of one of its containers (grown by ``inside_margin``). With
        either, the list continues after the targets with each distractor's
        best instance, then each container prompt's (for previews and records).
        Each distinct prompt is asked once per frame.
        """
        from PIL import Image

        image = to_hwc_uint8(image)
        hw = image.shape[:2]
        inside = [list(v) for v in (inside or [])] or [[] for _ in prompts]
        holders = container_prompts(inside)
        asked: dict[str, tuple] = {}
        with self._precision():
            state = self.processor.set_image(Image.fromarray(image))

            def ask(prompt):
                if prompt not in asked:
                    self.processor.reset_all_prompts(state)
                    res = self.processor.set_text_prompt(prompt=prompt, state=state)
                    asked[prompt] = (_np(res["masks"]), _np(res["boxes"]).reshape(-1, 4),
                                     _np(res["scores"]).reshape(-1))
                return asked[prompt]

            rivals: list = []
            for prompt in distractors:
                _, boxes, scores = ask(prompt)
                rivals += list(zip(boxes, scores))
            for prompt in holders:
                ask(prompt)
            out: list[Detection | None] = []
            for prompt, need in zip(prompts, inside):
                masks, boxes, scores = ask(prompt)
                containers = ([grow_box(b, inside_margin) for p in need for b in asked[p][1]]
                              if need else None)
                out.append(best_detection(masks, boxes, scores, hw, keep_mask=keep_masks,
                                          rivals=rivals, containers=containers))
            extra = [best_detection(*ask(p), hw, keep_mask=keep_masks) for p in list(distractors) + holders]
        return out + extra if (distractors or holders) else out


def _np(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
        if hasattr(value, "float") and str(getattr(value, "dtype", "")) not in ("torch.bool",):
            value = value.float()
        value = value.cpu().numpy()
    return np.asarray(value)
