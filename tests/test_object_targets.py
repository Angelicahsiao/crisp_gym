"""Object-centric conditioning: SAM3 targets -> state values + crop camera, the same in training and deploy.

segment_objects.py runs a detector over a dataset, build_object_dataset.py
writes the training copy, and the deploy worker rebuilds the same values with
object_targets.window_with_objects. SAM3 itself needs a GPU and a gated
checkpoint, so a colour-threshold detector stands in for it: same interface,
known answers.

Run: python -m pytest tests/test_object_targets.py -v
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "crisp_gym" / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return sys.modules[name]


ot = _load("object_targets")
HAVE_CV2 = importlib.util.find_spec("cv2") is not None
HAVE_LEROBOT = importlib.util.find_spec("lerobot") is not None and importlib.util.find_spec("av") is not None
needs_cv2 = pytest.mark.skipif(not HAVE_CV2, reason="needs opencv")
needs_lerobot = pytest.mark.skipif(not (HAVE_LEROBOT and HAVE_CV2), reason="needs lerobot, PyAV and opencv")


class ColourDetector:
    """Stand-in for SAM3: the first word of a prompt names a colour, its pixels are the mask."""

    COLOURS = {"red": (230, 40, 40), "green": (40, 220, 40)}

    def __init__(self):
        self.calls = 0

    def detect(self, image, prompts, keep_masks=False):
        self.calls += 1
        image = np.asarray(image)
        out = []
        for prompt in prompts:
            mask = np.abs(image.astype(int) - np.array(self.COLOURS[prompt.split()[0]])).sum(-1) < 90
            if mask.sum() < 5:
                out.append(None)
                continue
            ys, xs = np.nonzero(mask)
            box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)
            out.append(ot.best_detection(mask[None, None], box[None], [0.9], image.shape[:2], keep_mask=keep_masks))
        return out


def scene(t, ep=0, H=240, W=320):
    """A frame: a red square moving right, a green bar that leaves after frame 19."""
    img = np.full((H, W, 3), 40, np.uint8)
    x, y = 60 + 4 * t, 80 + 20 * ep
    img[y - 6:y + 7, x - 6:x + 7] = (230, 40, 40)
    if t < 20:
        img[150:170, 200:230] = (40, 220, 40)
    return img


# ── the shared functions ─────────────────────────────────────────────────────


def test_targets_parse_in_order_and_bad_ones_are_refused():
    assert ot.parse_targets(["button=red button", "handle = door handle"]) == [
        ("button", "red button"), ("handle", "door handle")]
    for bad, msg in ((["button"], "NAME=PROMPT"), (["1x=a"], "letters"), (["a="], "empty"),
                     (["a=x", "a=y"], "twice"), ([], "at least one")):
        with pytest.raises(ValueError, match=msg):
            ot.parse_targets(bad)
    assert ot.state_names([("button", "b"), ("door", "d")]) == [
        "button_x", "button_y", "button_visible", "door_x", "door_y", "door_visible"]


def test_the_best_instance_and_its_mask_centroid_are_taken():
    masks = np.zeros((2, 1, 10, 20), bool)
    masks[0, 0, 2:4, 2:4] = True          # lower score
    masks[1, 0, 6:9, 10:16] = True        # best: centre (12.5, 7)
    boxes = np.array([[2, 2, 4, 4], [10, 6, 16, 9]], float)
    det = ot.best_detection(masks, boxes, [0.6, 0.8], (10, 20))
    assert det.score == pytest.approx(0.8)
    np.testing.assert_allclose(det.centre, [12.5, 7.0])
    assert det.area == pytest.approx(18 / 200) and det.mask is None
    empty = ot.best_detection(np.zeros((1, 10, 20)), [[0, 0, 4, 2]], [0.9], (10, 20))
    np.testing.assert_allclose(empty.centre, [2.0, 1.0])  # empty mask: the box centre
    assert ot.best_detection(np.zeros((0, 10, 20)), np.zeros((0, 4)), [], (10, 20)) is None


def test_state_is_normalized_and_a_missing_target_is_a_fixed_placeholder():
    det = ot.Detection(score=0.9, box=np.zeros(4), centre=np.array([319.0, 0.0]), area=0.1)
    np.testing.assert_allclose(ot.object_state([det, None], (240, 320)), [1.0, 0.0, 1.0, 0.5, 0.5, 0.0])


def test_the_crop_keeps_the_aspect_ratio_holds_the_box_and_stays_inside():
    hw = (480, 640)
    det = ot.Detection(score=0.9, box=np.array([600.0, 10.0, 630.0, 40.0]), centre=np.zeros(2), area=0.0)
    x0, y0, x1, y1 = ot.crop_box(det, hw)
    assert (x1 - x0) / (y1 - y0) == pytest.approx(640 / 480, abs=0.01)
    assert x1 - x0 >= 0.25 * 640 - 1                          # the minimum size
    assert 0 <= x0 and x1 <= 640 and 0 <= y0 and y1 <= 480    # shifted inside, near the corner
    assert x0 <= 600 and x1 >= 630 and y0 <= 10 and y1 >= 40  # the box is in the crop
    big = ot.Detection(score=0.9, box=np.array([50.0, 50.0, 500.0, 400.0]), centre=np.zeros(2), area=0.0)
    bx0, by0, bx1, by1 = ot.crop_box(big, hw, margin=0.5)
    assert bx1 - bx0 == 640 and by1 - by0 == 480             # grown past the image: the whole frame
    fx0, fy0, fx1, fy1 = ot.crop_box(None, hw)
    assert (fx1 - fx0, fy1 - fy0) == (320, 240) and (fx0 + fx1) / 2 == 320 and (fy0 + fy1) / 2 == 240


@needs_cv2
def test_a_crop_is_resized_to_the_camera_resolution():
    img = scene(0)
    crop = ot.crop_image(img, [40, 60, 120, 120], (240, 320))
    assert crop.shape == (240, 320, 3) and crop.dtype == np.uint8
    assert crop[60:100, 60:100].mean(axis=(0, 1))[0] > 150   # the square (x 54-66, y 74-86), 4x larger


class FakeProcessor:
    """Sam3Processor's interface: set_image, reset_all_prompts, set_text_prompt -> masks/boxes/scores."""

    def __init__(self):
        self.calls = []

    def set_image(self, image):
        self.calls.append(("image", image.size))
        return {"backbone_out": {}}

    def reset_all_prompts(self, state):
        self.calls.append(("reset",))

    def set_text_prompt(self, prompt, state):
        self.calls.append(("prompt", prompt))
        if prompt == "nothing":
            return {"masks": np.zeros((0, 1, 240, 320), bool), "boxes": np.zeros((0, 4)), "scores": np.zeros(0)}
        masks = np.zeros((2, 1, 240, 320), bool)
        masks[0, 0, 10:20, 10:20] = True
        masks[1, 0, 100:110, 200:220] = True
        return {"masks": masks, "boxes": np.array([[10, 10, 20, 20], [200, 100, 220, 110]], float),
                "scores": np.array([0.6, 0.9])}


def test_the_sam3_wrapper_encodes_once_and_asks_each_prompt_fresh():
    proc = FakeProcessor()
    det = ot.Sam3Detector(proc, device="cpu")
    out = det.detect(scene(0), ["red button", "nothing"])
    assert proc.calls == [("image", (320, 240)), ("reset",), ("prompt", "red button"),
                          ("reset",), ("prompt", "nothing")]
    np.testing.assert_allclose(out[0].centre, [209.5, 104.5])   # the higher-scoring instance
    assert out[1] is None


def test_sam3_runs_under_bfloat16_autocast_on_cuda_only():
    torch = pytest.importorskip("torch")
    seen = []

    class Recording(FakeProcessor):
        def set_image(self, image):
            seen.append(torch.is_autocast_enabled("cuda"))
            return super().set_image(image)

    ot.Sam3Detector(Recording(), device="cuda").detect(scene(0), ["red"])
    ot.Sam3Detector(Recording(), device="cpu").detect(scene(0), ["red"])
    assert seen[1] is False
    if torch.cuda.is_available():
        assert seen[0] is True


def test_frames_arrive_in_any_layout():
    chw_float = np.transpose(scene(0), (2, 0, 1)).astype(np.float32) / 255.0
    np.testing.assert_array_equal(ot.to_hwc_uint8(chw_float), scene(0))


# ── deploy: the worker's window step ─────────────────────────────────────────

RECORD = {
    "targets": [["button", "red square"], ["bar", "green bar"]], "camera": "observation.images.cam",
    "state_key": ot.STATE_KEY, "state_names": ot.state_names([("button", ""), ("bar", "")]),
    "crop_target": "button", "crop_key": "observation.images.cam_crop", "crop": {},
    "threshold": 0.5, "sam3": "sam3",
}


@needs_cv2
def test_the_window_gets_the_objects_block_last_and_the_crop_and_frames_stay_untouched():
    frames = [{"observation.state": np.arange(10, dtype=np.float32), "observation.images.cam": scene(t)}
              for t in (5, 25)]
    out = ot.window_with_objects(frames, RECORD, ColourDetector())
    assert out[0]["observation.state"].shape == (16,)
    np.testing.assert_array_equal(out[0]["observation.state"][:10], np.arange(10))
    np.testing.assert_allclose(out[0]["observation.state"][10:13], [80 / 319, 80 / 239, 1.0], atol=1e-3)
    np.testing.assert_allclose(out[1]["observation.state"][13:], [0.5, 0.5, 0.0])   # the bar has gone
    np.testing.assert_array_equal(out[1][ot.STATE_KEY], out[1]["observation.state"][10:])
    assert out[0]["observation.images.cam_crop"].shape == (240, 320, 3)
    assert "observation.images.cam_crop" not in frames[0] and frames[0]["observation.state"].shape == (10,)


@needs_cv2
def test_the_window_follows_the_checkpoints_camera_renames():
    frame = {"observation.state": np.zeros(10, np.float32), "observation.images.front": scene(0)}
    renames = {"observation.images.cam": "observation.images.front",
               "observation.images.cam_crop": "observation.images.front_crop"}
    out = ot.window_with_objects([frame], RECORD, ColourDetector(), rename_map=renames)
    assert "observation.images.front_crop" in out[0]
    with pytest.raises(KeyError, match="need camera"):
        ot.window_with_objects([frame], RECORD, ColourDetector())


def test_the_deploy_detector_uses_the_labelling_weights(tmp_path, monkeypatch):
    calls = []

    def load(**kw):
        calls.append(kw)
        return "detector"

    monkeypatch.delenv(ot.SAM3_CHECKPOINT_ENV, raising=False)
    assert ot.detector_for({"sam3": "sam3.1", "threshold": 0.4}, load=load) == "detector"
    assert calls[-1] == {"version": "sam3.1", "threshold": 0.4}
    with pytest.raises(FileNotFoundError, match=ot.SAM3_CHECKPOINT_ENV):
        ot.detector_for({"sam3": str(tmp_path / "missing.pt")}, load=load)
    monkeypatch.setenv(ot.SAM3_CHECKPOINT_ENV, "/here/sam3.pt")
    ot.detector_for({"sam3": str(tmp_path / "missing.pt")}, load=load)
    assert calls[-1] == {"checkpoint": "/here/sam3.pt", "threshold": 0.5}


# ── segment_objects.py ───────────────────────────────────────────────────────


class FakeVideo:
    """track_points.EpisodeVideo's interface over in-memory scenes."""

    def __init__(self, lengths):
        self.source = SimpleNamespace(
            camera="observation.images.cam",
            ranges={ep: (sum(lengths[:ep]), sum(lengths[: ep + 1])) for ep in range(len(lengths))},
            ds=SimpleNamespace(meta=SimpleNamespace(
                fps=15, camera_keys=["observation.images.cam"],
                features={"observation.images.cam": {"shape": [240, 320, 3],
                                                     "names": ["height", "width", "channels"]}})),
        )
        self.last_missing = []

    def frames(self, ep, sizes, limit=None):
        lo, hi = self.source.ranges[ep]
        n = hi - lo if limit is None else min(hi - lo, limit)
        return [np.stack([scene(t, ep) for t in range(n)])]


def _segment(tmp_path, *extra, detector=None):
    so = _load("segment_objects")
    det = detector or ColourDetector()
    so.main(["--root", "unused", "--targets", "button=red square", "bar=green bar",
             "--out", str(tmp_path / "objects"), *extra], detector=det, video=FakeVideo([30, 30]))
    return so, det


@needs_cv2
def test_segmenting_writes_detections_summary_and_previews(tmp_path):
    so, _ = _segment(tmp_path, "--preview", "1")
    out = tmp_path / "objects"
    with np.load(out / "episode_000001.npz") as d:
        np.testing.assert_allclose(d["centre"][5, 0], [80, 100])
        assert np.isfinite(d["centre"][:20, 1]).all() and np.isnan(d["centre"][20:, 1]).all()
        assert (d["score"][20:, 1] == 0).all() and list(d["targets"]) == ["button", "bar"]
    rows = (out / "summary.csv").read_text().splitlines()
    assert rows[0].startswith("episode,target,frames,found_share") and "1,bar,30,0.6667" in rows[-1]
    assert (out / "preview_episode_000001.png").exists() and (out / "preview_episode_000001.mp4").exists()
    assert not (out / "preview_episode_000000.png").exists()
    settings = json.loads((out / "objects.json").read_text())
    assert settings["crop_target"] == "button" and settings["image_size"] == [240, 320]


@needs_cv2
def test_finished_episodes_are_kept_and_other_settings_are_refused(tmp_path):
    _segment(tmp_path)
    again = ColourDetector()
    _segment(tmp_path, detector=again)
    assert again.calls == 0                                   # nothing redone
    with pytest.raises(SystemExit, match="other settings"):
        _load("segment_objects").main(
            ["--root", "unused", "--targets", "button=red square", "--out", str(tmp_path / "objects")],
            detector=ColourDetector(), video=FakeVideo([30, 30]))


def test_bad_options_stop_before_any_work(tmp_path):
    so = _load("segment_objects")
    with pytest.raises(SystemExit, match="not one of the targets"):
        so.main(["--root", "r", "--targets", "a=red x", "--crop-target", "b", "--out", str(tmp_path)],
                detector=ColourDetector(), video=FakeVideo([5]))


def test_detections_round_trip_through_the_arrays():
    so = _load("segment_objects")
    det = ot.Detection(score=0.7, box=np.array([1.0, 2.0, 3.0, 4.0]), centre=np.array([2.0, 3.0]), area=0.01)
    arrays = so.detections_to_arrays([[det, None]], 2)
    back = so.arrays_to_detections(arrays, 0)
    assert back[1] is None and back[0].score == pytest.approx(0.7)
    np.testing.assert_allclose(back[0].centre, [2, 3])


# ── distractors: keeping a target off its look-alike ─────────────────────────


def test_distractor_names_must_differ_from_the_targets():
    targets = ot.parse_targets(["button=red button"])
    assert ot.parse_distractors([], targets) == []
    assert ot.parse_distractors(["estop=emergency stop button"], targets) == [("estop", "emergency stop button")]
    with pytest.raises(ValueError, match="also target names"):
        ot.parse_distractors(["button=emergency stop button"], targets)


def test_an_instance_inside_a_stronger_rival_is_skipped_for_the_next_best():
    masks = np.zeros((2, 1, 100, 200), bool)
    masks[0, 0, 10:20, 10:20] = True            # the real button, weaker
    masks[1, 0, 50:70, 150:170] = True          # the look-alike, stronger
    boxes = np.array([[10, 10, 20, 20], [150, 50, 170, 70]], float)
    estop = (np.array([140.0, 40.0, 180.0, 80.0]), 0.9)
    det = ot.best_detection(masks, boxes, [0.4, 0.6], (100, 200), rivals=[estop])
    np.testing.assert_allclose(det.centre, [14.5, 14.5])
    det = ot.best_detection(masks, boxes, [0.4, 0.6], (100, 200), rivals=[(estop[0], 0.5)])
    np.testing.assert_allclose(det.centre, [159.5, 59.5])                  # a weaker rival: kept
    det = ot.best_detection(masks, boxes, [0.4, 0.6], (100, 200), rivals=[(np.array([0.0, 0, 15, 15]), 0.9)])
    np.testing.assert_allclose(det.centre, [159.5, 59.5])                  # rival not around the best one
    assert ot.best_detection(masks[1:], boxes[1:], [0.6], (100, 200), rivals=[estop]) is None
    assert ot.inside_share([0, 0, 10, 10], [5, 0, 20, 10]) == pytest.approx(0.5)


class ColourProcessor:
    """Sam3Processor stand-in: one instance per connected blob of the prompt's colour (first word).

    Score 0.5 + 0.4 * blob area / largest blob area, so a big look-alike
    outscores the real target, as the emergency stop does for "red button".
    A prompt with "big" keeps blobs of at least 400 pixels, scored 0.95.
    """

    COLOURS = {"red": (230, 40, 40), "green": (40, 220, 40), "white": (240, 240, 240)}

    def __init__(self):
        self.asked = []

    def set_image(self, image):
        return {"image": np.asarray(image)}

    def reset_all_prompts(self, state):
        pass

    def set_text_prompt(self, prompt, state):
        import cv2

        self.asked.append(prompt)
        image = state["image"]
        words = prompt.split()
        mask = np.abs(image.astype(int) - np.array(self.COLOURS[words[0]])).sum(-1) < 90
        n, labels = cv2.connectedComponents(mask.astype(np.uint8))
        blobs = [labels == k for k in range(1, n)]
        if "big" in words:
            blobs = [b for b in blobs if b.sum() >= 400]
        if not blobs:
            return {"masks": np.zeros((0, 1) + mask.shape, bool), "boxes": np.zeros((0, 4)), "scores": np.zeros(0)}
        largest = max(b.sum() for b in blobs)
        boxes, scores = [], []
        for b in blobs:
            ys, xs = np.nonzero(b)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            scores.append(0.95 if "big" in words else 0.5 + 0.4 * b.sum() / largest)
        return {"masks": np.stack(blobs)[:, None], "boxes": np.asarray(boxes, float), "scores": np.asarray(scores)}


def estop_scene(t, ep=0):
    """scene() plus a big red disc (the emergency stop) on the right from frame 10."""
    import cv2

    img = scene(t, ep)
    if t >= 10:
        cv2.circle(img, (280, 200), 18, (230, 40, 40), -1)
    return img


def test_the_sam3_wrapper_keeps_the_target_off_the_distractor():
    det = ot.Sam3Detector(ColourProcessor(), device="cpu")
    plain = det.detect(estop_scene(12), ["red button"])
    np.testing.assert_allclose(plain[0].centre, [280, 200], atol=1)        # the failure: the e-stop wins
    out = det.detect(estop_scene(12), ["red button"], distractors=["red big disc"])
    assert len(out) == 2                                                    # target, then the distractor
    np.testing.assert_allclose(out[0].centre, [108, 80], atol=1)            # back on the real button
    np.testing.assert_allclose(out[1].centre, [280, 200], atol=1)
    targets, rivals, holders = ot.detect_targets(det, estop_scene(5), ["red button"], ["red big disc"])
    np.testing.assert_allclose(targets[0].centre, [80, 80], atol=1)
    assert rivals == [None] and holders == []                              # no e-stop in view yet


class EstopVideo(FakeVideo):
    def frames(self, ep, sizes, limit=None):
        lo, hi = self.source.ranges[ep]
        n = hi - lo if limit is None else min(hi - lo, limit)
        return [np.stack([estop_scene(t, ep) for t in range(n)])]


@needs_cv2
def test_segmenting_with_a_distractor_records_it_and_keeps_the_target_right(tmp_path):
    so = _load("segment_objects")
    out = tmp_path / "objects"
    det = ot.Sam3Detector(ColourProcessor(), device="cpu")
    so.main(["--root", "unused", "--targets", "button=red button", "--distractors", "estop=red big disc",
             "--out", str(out), "--preview", "0"], detector=det, video=EstopVideo([30]))
    with np.load(out / "episode_000000.npz") as d:
        np.testing.assert_allclose(d["centre"][:, 0, 0], 60 + 4 * np.arange(30), atol=1)  # never the e-stop
        assert np.isnan(d["distractor_centre"][:10, 0]).all() and np.isfinite(d["distractor_centre"][10:, 0]).all()
        assert list(d["distractors"]) == ["estop"]
    rows = (out / "summary.csv").read_text().splitlines()
    assert any(r.startswith("0,estop (distractor),30,0.6667") for r in rows)
    settings = json.loads((out / "objects.json").read_text())
    assert settings["distractors"] == [["estop", "red big disc"]]
    assert (out / "preview_episode_000000.png").exists()
    with pytest.raises(SystemExit, match="distractors"):                    # no mixing with other distractors
        so.main(["--root", "unused", "--targets", "button=red button", "--out", str(out)],
                detector=det, video=EstopVideo([30]))


@needs_cv2
def test_a_folder_from_before_distractors_continues_without_them(tmp_path):
    so = _load("segment_objects")
    out = tmp_path / "objects"
    so.main(["--root", "unused", "--targets", "button=red square", "--out", str(out), "--episodes", "0"],
            detector=ColourDetector(), video=FakeVideo([10, 10]))
    settings = json.loads((out / "objects.json").read_text())
    settings.pop("distractors")
    (out / "objects.json").write_text(json.dumps(settings))
    so.main(["--root", "unused", "--targets", "button=red square", "--out", str(out)],
            detector=ColourDetector(), video=FakeVideo([10, 10]))
    assert (out / "episode_000001.npz").exists()


@needs_cv2
def test_the_deploy_window_asks_the_records_distractors():
    record = {**RECORD, "targets": [["button", "red button"]], "distractors": [["estop", "red big disc"]],
              "state_names": ot.state_names([("button", "")])}
    frame = {"observation.state": np.zeros(10, np.float32), "observation.images.cam": estop_scene(12)}
    out = ot.window_with_objects([frame], record, ot.Sam3Detector(ColourProcessor(), device="cpu"))[0]
    np.testing.assert_allclose(out["observation.state"][10:], [108 / 319, 80 / 239, 1.0], atol=0.01)
    assert out["observation.state"].shape == (13,)                          # distractors add no state


# ── --inside: a target counts only on the part it sits on ────────────────────


def latch_scene(t, ep=0):
    """estop_scene() with a white latch around the red button for frames 0-19 (gone after)."""
    import cv2

    img = scene(t, ep)
    x, y = 60 + 4 * t, 80 + 20 * ep
    if t < 20:
        cv2.rectangle(img, (x - 15, y - 30), (x + 15, y + 12), (240, 240, 240), -1)
        img[y - 6:y + 7, x - 6:x + 7] = (230, 40, 40)
    if t >= 10:
        cv2.circle(img, (280, 200), 18, (230, 40, 40), -1)
    return img


def test_inside_options_parse_into_one_list_per_target():
    targets = ot.parse_targets(["button=red button", "lever=white lever"])
    inside = ot.parse_inside(["button=white latch", "button=white lever", "button=white latch"], targets)
    assert inside == {"button": ["white latch", "white lever"]}
    assert ot.inside_lists(inside, ["button", "lever"]) == [["white latch", "white lever"], []]
    assert ot.container_prompts([["b", "a"], ["a", "c"]]) == ["b", "a", "c"]
    for bad, msg in ((["door=white latch"], "not one of the targets"), (["button"], "TARGET=PROMPT"),
                     (["button="], "empty prompt")):
        with pytest.raises(ValueError, match=msg):
            ot.parse_inside(bad, targets)
    np.testing.assert_allclose(ot.grow_box([10, 10, 30, 50], 0.25), [5, 0, 35, 60])


def test_an_instance_outside_every_container_is_not_taken():
    masks = np.zeros((2, 1, 100, 200), bool)
    masks[0, 0, 10:20, 10:20] = True
    masks[1, 0, 50:70, 150:170] = True
    boxes = np.array([[10, 10, 20, 20], [150, 50, 170, 70]], float)
    latch = [np.array([0.0, 0, 30, 30])]
    det = ot.best_detection(masks, boxes, [0.4, 0.6], (100, 200), containers=latch)
    np.testing.assert_allclose(det.centre, [14.5, 14.5])                   # the weaker one, on the latch
    assert ot.best_detection(masks, boxes, [0.4, 0.6], (100, 200), containers=[]) is None
    det = ot.best_detection(masks, boxes, [0.4, 0.6], (100, 200), containers=None)
    np.testing.assert_allclose(det.centre, [159.5, 59.5])                  # no requirement: as before


def test_the_sam3_wrapper_keeps_the_target_on_its_container():
    proc = ColourProcessor()
    det = ot.Sam3Detector(proc, device="cpu")
    out = det.detect(latch_scene(12), ["red button"], inside=[["white latch"]])
    np.testing.assert_allclose(out[0].centre, [108, 80], atol=1)            # not the brighter e-stop
    np.testing.assert_allclose(out[1].box, [93, 50, 124, 93], atol=1)       # the latch's own record
    assert sorted(proc.asked) == ["red button", "white latch"]
    out = det.detect(latch_scene(25), ["red button"], inside=[["white latch"]])
    assert out[0] is None and out[1] is None                                # no latch: no button
    proc.asked.clear()
    det.detect(latch_scene(12), ["red button", "white latch"], inside=[["white latch"], []])
    assert sorted(proc.asked) == ["red button", "white latch"]              # each prompt asked once


@needs_cv2
def test_segmenting_inside_a_container_records_it_and_previews_it(tmp_path):
    class LatchVideo(FakeVideo):
        def frames(self, ep, sizes, limit=None):
            lo, hi = self.source.ranges[ep]
            return [np.stack([latch_scene(t, ep) for t in range(hi - lo)])]

    so = _load("segment_objects")
    out = tmp_path / "objects"
    det = ot.Sam3Detector(ColourProcessor(), device="cpu")
    so.main(["--root", "unused", "--targets", "button=red button", "--inside", "button=white latch",
             "--out", str(out), "--preview", "0"], detector=det, video=LatchVideo([30]))
    with np.load(out / "episode_000000.npz") as d:
        np.testing.assert_allclose(d["centre"][:20, 0, 0], 60 + 4 * np.arange(20), atol=1)
        assert np.isnan(d["centre"][20:, 0]).all()                          # the e-stop never counts
        assert list(d["container_prompts"]) == ["white latch"]
        assert np.isfinite(d["container_centre"][:20, 0]).all()
    rows = (out / "summary.csv").read_text().splitlines()
    assert any(r.startswith("0,button,30,0.6667") for r in rows)
    assert any(r.startswith("0,white latch (container),30,0.6667") for r in rows)
    settings = json.loads((out / "objects.json").read_text())
    assert settings["inside"] == {"button": ["white latch"]} and settings["inside_margin"] == ot.INSIDE_MARGIN
    assert (out / "preview_episode_000000.png").exists()
    with pytest.raises(SystemExit, match="inside"):
        so.main(["--root", "unused", "--targets", "button=red button", "--out", str(out)],
                detector=det, video=LatchVideo([30]))


@needs_cv2
def test_the_deploy_window_applies_the_records_containers():
    record = {**RECORD, "targets": [["button", "red button"]], "inside": {"button": ["white latch"]},
              "inside_margin": 0.25, "state_names": ot.state_names([("button", "")])}
    det = ot.Sam3Detector(ColourProcessor(), device="cpu")
    frames = [{"observation.state": np.zeros(10, np.float32), "observation.images.cam": latch_scene(t)}
              for t in (12, 25)]
    out = ot.window_with_objects(frames, record, det)
    np.testing.assert_allclose(out[0]["observation.state"][10:], [108 / 319, 80 / 239, 1.0], atol=0.01)
    np.testing.assert_allclose(out[1]["observation.state"][10:], [0.5, 0.5, 0.0])
    assert out[0]["observation.state"].shape == (13,)


# ── build_object_dataset.py, end to end with lerobot ─────────────────────────


def _make_dataset(root: Path, episodes=2, T=30):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.images.cam": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
        "observation.state.cartesian": {"dtype": "float32", "shape": (9,), "names": None},
        "observation.state": {"dtype": "float32", "shape": (10,), "names": [f"s{i}" for i in range(10)]},
        "action": {"dtype": "float32", "shape": (10,), "names": None},
    }
    ds = LeRobotDataset.create("local/src", fps=15, root=root, features=features, use_videos=True)
    for ep in range(episodes):
        for t in range(T):
            pose = np.array([0.01 * t + ep, 0, 0.3, 1, 0, 0, 0, 1, 0], np.float32)
            ds.add_frame({"observation.images.cam": scene(t, ep), "observation.state.cartesian": pose,
                          "observation.state": np.append(pose, 1).astype(np.float32),
                          "action": np.append(pose, 1).astype(np.float32), "task": "open the box"})
        ds.save_episode()
    ds.finalize()
    (root / "tactile_raw").mkdir()
    return root


def _real_lerobot_dataset() -> bool:
    """False when another test module replaced lerobot's LeRobotDataset with a stub in this process."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except Exception:  # noqa: BLE001
        return False
    return hasattr(LeRobotDataset, "create")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not (HAVE_LEROBOT and HAVE_CV2):
        pytest.skip("needs lerobot, PyAV and opencv")
    if not _real_lerobot_dataset():
        pytest.skip("lerobot's LeRobotDataset was replaced by a stub from another test module "
                    "(test_writer_throughput.py); run this file on its own")
    base = tmp_path_factory.mktemp("objects")
    src = _make_dataset(base / "src")
    so = _load("segment_objects")
    so.main(["--root", str(src), "--targets", "button=red square", "bar=green bar",
             "--out", str(base / "objects")], detector=ColourDetector())
    bod = _load("build_object_dataset")
    stamp = bod.build(src, base / "objects", base / "copy")
    return base, stamp


@needs_lerobot
def test_the_copy_loads_with_the_objects_state_and_the_crop_camera(built):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    base, stamp = built
    assert stamp["state_dims"] == list(range(10, 16)) and stamp["crop_key"] == "observation.images.cam_crop"
    assert stamp["distractors"] == [] and stamp["inside"] == {} and stamp["inside_margin"] is None
    ds = LeRobotDataset("local/copy", root=base / "copy", delta_timestamps={
        "observation.images.cam_crop": [-1 / 15, 0], "observation.state": [-1 / 15, 0]})
    assert ds.meta.camera_keys == ["observation.images.cam", "observation.images.cam_crop"]
    assert ds.meta.features["observation.state"]["names"][-3:] == ["bar_x", "bar_y", "bar_visible"]
    item = ds[30 + 5]                                            # episode 1, frame 5
    state = item["observation.state"].numpy()
    assert state.shape == (2, 16)
    np.testing.assert_allclose(state[-1, :10], np.append([0.05 + 1, 0, 0.3, 1, 0, 0, 0, 1, 0], 1), atol=1e-6)
    np.testing.assert_allclose(state[-1, 10:13], [80 / 319, 100 / 239, 1.0], atol=0.01)
    np.testing.assert_allclose(item["observation.state.objects"].numpy(), state[-1, 10:])
    assert tuple(item["observation.images.cam_crop"].shape) == (2, 3, 240, 320)
    late = ds[30 + 25]["observation.state"].numpy()
    np.testing.assert_allclose(late[-1, 13:], [0.5, 0.5, 0.0])  # the bar has gone: placeholder
    assert not (base / "copy" / "tactile_raw").exists()


@needs_lerobot
def test_the_copys_statistics_cover_the_new_features(built):
    import pyarrow.parquet as pq

    base, _ = built
    stats = json.loads((base / "copy" / "meta" / "stats.json").read_text())
    assert len(stats["observation.state"]["mean"]) == 16 and len(stats[ot.STATE_KEY]["max"]) == 6
    assert np.asarray(stats["observation.images.cam_crop"]["mean"]).shape == (3, 1, 1)
    table = pq.read_table(next((base / "copy" / "meta" / "episodes").glob("*/*.parquet")))
    names = table.column_names
    assert "videos/observation.images.cam_crop/file_index" in names
    assert "stats/observation.images.cam_crop/q99" in names and "stats/observation.state.objects/mean" in names
    assert len(table.column("stats/observation.state/mean")[0].as_py()) == 16
    stamp = json.loads((base / "copy" / ot.STAMP).read_text())
    assert stamp["targets"] == [["button", "red square"], ["bar", "green bar"]]


@needs_lerobot
def test_deploy_rebuilds_the_training_values_for_the_same_frame(built):
    """The worker's window step on a source frame == the copy's objects state for that frame."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    base, stamp = built
    src = LeRobotDataset("local/src", root=base / "src")
    copy = LeRobotDataset("local/copy", root=base / "copy")
    for row in (3, 30 + 12, 30 + 27):
        s = src[row]
        frame = {"observation.state": s["observation.state"].numpy(),
                 "observation.images.cam": ot.to_hwc_uint8(s["observation.images.cam"])}
        out = ot.window_with_objects([frame], stamp, ColourDetector())[0]
        np.testing.assert_allclose(out["observation.state"], copy[row]["observation.state"].numpy(), atol=1e-6)
        crop_train = ot.to_hwc_uint8(copy[row]["observation.images.cam_crop"]).astype(int)
        assert np.abs(out["observation.images.cam_crop"].astype(int) - crop_train).mean() < 6  # video codec only


@needs_lerobot
def test_incomplete_detections_and_an_existing_output_are_refused(built, tmp_path):
    base, _ = built
    bod = _load("build_object_dataset")
    with pytest.raises(SystemExit, match="exists already"):
        bod.build(base / "src", base / "objects", base / "copy")
    short = tmp_path / "short"
    _load("segment_objects").main(["--root", str(base / "src"), "--targets", "button=red square",
                                   "bar=green bar", "--out", str(short), "--max-frames", "10"],
                                  detector=ColourDetector())
    with pytest.raises(SystemExit, match="needs every frame"):
        bod.build(base / "src", short, tmp_path / "copy2")


# ── fixed crops (fingertip close-ups): build_fixed_crop_dataset.py ───────────


def test_fixed_crops_parse_as_image_fractions():
    assert ot.parse_fixed_crops(["left_tip=0.25,0.55,0.5,1", "right_tip = 0.5,0.55,0.75,1.0"]) == [
        ("left_tip", [0.25, 0.55, 0.5, 1.0]), ("right_tip", [0.5, 0.55, 0.75, 1.0])]
    for bad, msg in ((["tip"], "NAME=x0,y0,x1,y1"), (["tip=0.1,0.2,0.3"], "four numbers"),
                     (["tip=a,b,c,d"], "not four numbers"), (["tip=0.5,0.2,0.4,0.9"], "0 <= x0 < x1"),
                     (["tip=0,0,1,1.2"], "0 <= y0 < y1 <= 1"), (["1tip=0,0,1,1"], "letters"),
                     (["a=0,0,1,1", "a=0,0,.5,.5"], "twice"), ([], "at least one")):
        with pytest.raises(ValueError, match=msg):
            ot.parse_fixed_crops(bad)
    assert ot.fixed_crop_key("observation.images.oakw_cam", "left_tip") == "observation.images.oakw_cam_left_tip"


def test_a_fixed_box_in_pixels_is_rounded_and_stays_inside():
    np.testing.assert_array_equal(ot.fixed_pixel_box([0.25, 0.5, 0.5, 1.0], (480, 640)), [160, 240, 320, 480])
    np.testing.assert_array_equal(ot.fixed_pixel_box([0.999, 0.999, 1.0, 1.0], (480, 640)), [638, 478, 640, 480])


@needs_cv2
def test_fixed_crops_cut_the_same_region_of_any_frame_layout():
    img = scene(0)                                              # the red square spans x 54-66, y 74-86
    crops = ot.fixed_crops_of(img, [("tip", [0.125, 0.25, 0.25, 0.4167])], (240, 320))
    assert crops["tip"].shape == (240, 320, 3) and crops["tip"].dtype == np.uint8
    assert crops["tip"][100:140, 140:180].mean(axis=(0, 1))[0] > 150   # the square, 8x larger, in the middle
    chw = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
    again = ot.fixed_crops_of(chw, [("tip", [0.125, 0.25, 0.25, 0.4167])], (240, 320))
    np.testing.assert_array_equal(again["tip"], crops["tip"])


FIXED = {"camera": "observation.images.cam", "image_size": [240, 320],
         "crops": [{"name": "left_tip", "box": [0.1, 0.2, 0.3, 0.5], "key": "observation.images.cam_left_tip"},
                   {"name": "right_tip", "box": [0.5, 0.5, 0.9, 1.0], "key": "observation.images.cam_right_tip"}]}


@needs_cv2
def test_the_deploy_window_gets_every_fixed_crop_and_keeps_its_frames():
    frames = [{"observation.state": np.zeros(10, np.float32), "observation.images.cam": scene(t)} for t in (0, 5)]
    out = ot.window_with_fixed_crops(frames, FIXED)
    for f, src in zip(out, frames):
        for c in FIXED["crops"]:
            np.testing.assert_array_equal(f[c["key"]], ot.fixed_crops_of(src["observation.images.cam"],
                                                                          [(c["name"], c["box"])], (240, 320))[c["name"]])
        np.testing.assert_array_equal(f["observation.state"], np.zeros(10))
    assert "observation.images.cam_left_tip" not in frames[0]
    renames = {"observation.images.cam": "observation.images.front",
               "observation.images.cam_left_tip": "observation.images.front_left_tip"}
    renamed = ot.window_with_fixed_crops(
        [{"observation.images.front": scene(0)}], FIXED, rename_map=renames)[0]
    assert "observation.images.front_left_tip" in renamed and "observation.images.cam_right_tip" in renamed
    with pytest.raises(KeyError, match="fixed crops need camera"):
        ot.window_with_fixed_crops([{"observation.images.front": scene(0)}], FIXED)


@needs_cv2
def test_fixed_crop_previews_write_sheets_and_no_dataset(tmp_path):
    bfc = _load("build_fixed_crop_dataset")
    bfc.main(["--root", "unused", "--crops", "left_tip=0.1,0.2,0.3,0.5", "right_tip=0.5,0.5,0.9,1",
              "--preview", "1", "--preview-dir", str(tmp_path / "prev")], video=FakeVideo([10, 10]))
    assert sorted(p.name for p in (tmp_path / "prev").iterdir()) == [
        "preview_episode_000001.mp4", "preview_episode_000001.png"]
    with pytest.raises(SystemExit, match="--preview EPISODES"):
        bfc.main(["--root", "unused", "--crops", "tip=0,0,1,1"], video=FakeVideo([5]))
    with pytest.raises(SystemExit, match="0 <= x0 < x1"):
        bfc.main(["--root", "unused", "--crops", "tip=0.5,0,0.4,1", "--preview", "0",
                  "--preview-dir", str(tmp_path / "p2")], video=FakeVideo([5]))


@pytest.fixture(scope="module")
def tips_built(tmp_path_factory):
    if not (HAVE_LEROBOT and HAVE_CV2):
        pytest.skip("needs lerobot, PyAV and opencv")
    if not _real_lerobot_dataset():
        pytest.skip("lerobot's LeRobotDataset was replaced by a stub from another test module; run this file alone")
    base = tmp_path_factory.mktemp("tips")
    src = _make_dataset(base / "src")
    bfc = _load("build_fixed_crop_dataset")
    record = bfc.build(src, ot.parse_fixed_crops(["left_tip=0.1,0.2,0.3,0.5", "right_tip=0.5,0.5,0.9,1"]),
                       base / "copy")
    return base, record


@needs_lerobot
def test_the_fingertip_copy_loads_with_both_crop_cameras(tips_built):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    base, record = tips_built
    keys = ["observation.images.cam_left_tip", "observation.images.cam_right_tip"]
    assert [c["key"] for c in record["crops"]] == keys and record["crops"][0]["pixels"] == [32, 48, 96, 120]
    ds = LeRobotDataset("local/copy", root=base / "copy", delta_timestamps={k: [-1 / 15, 0] for k in keys})
    assert ds.meta.camera_keys == ["observation.images.cam", *keys]
    item = ds[30 + 5]
    for k in keys:
        assert tuple(item[k].shape) == (2, 3, 240, 320)
    np.testing.assert_allclose(item["observation.state"].numpy(),
                               np.append([0.05 + 1, 0, 0.3, 1, 0, 0, 0, 1, 0], 1), atol=1e-6)  # state untouched
    assert not (base / "copy" / "tactile_raw").exists()
    assert json.loads((base / "copy" / ot.FIXED_STAMP).read_text()) == record


@needs_lerobot
def test_the_fingertip_copys_statistics_and_episode_metadata(tips_built):
    import pyarrow.parquet as pq

    base, _ = tips_built
    stats = json.loads((base / "copy" / "meta" / "stats.json").read_text())
    for k in ("observation.images.cam_left_tip", "observation.images.cam_right_tip"):
        assert np.asarray(stats[k]["mean"]).shape == (3, 1, 1)
    table = pq.read_table(next((base / "copy" / "meta" / "episodes").glob("*/*.parquet")))
    assert "videos/observation.images.cam_right_tip/to_timestamp" in table.column_names
    assert "stats/observation.images.cam_left_tip/q01" in table.column_names
    info = json.loads((base / "copy" / "meta" / "info.json").read_text())
    assert info["features"]["observation.images.cam_left_tip"]["info"]["video.width"] == 320


@needs_lerobot
def test_deploy_cuts_the_crops_the_copy_trained_on(tips_built):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    base, record = tips_built
    src = LeRobotDataset("local/src", root=base / "src")
    copy = LeRobotDataset("local/copy", root=base / "copy")
    for row in (2, 30 + 17):
        frame = {"observation.images.cam": ot.to_hwc_uint8(src[row]["observation.images.cam"])}
        out = ot.window_with_fixed_crops([frame], record)[0]
        for c in record["crops"]:
            trained = ot.to_hwc_uint8(copy[row][c["key"]]).astype(int)
            assert np.abs(out[c["key"]].astype(int) - trained).mean() < 6     # video codec only


@needs_lerobot
def test_a_fingertip_copy_is_not_built_twice(tips_built, tmp_path):
    base, _ = tips_built
    bfc = _load("build_fixed_crop_dataset")
    crops = ot.parse_fixed_crops(["left_tip=0.1,0.2,0.3,0.5"])
    with pytest.raises(SystemExit, match="exists already"):
        bfc.build(base / "src", crops, base / "copy")
    with pytest.raises(SystemExit, match="already has"):
        bfc.build(base / "copy", crops, tmp_path / "copy2")


# ── crop streams are encoded like their source camera ────────────────────────

H264_INFO = {"video.height": 240, "video.width": 320, "video.codec": "h264", "video.pix_fmt": "yuv420p",
             "video.fps": 15, "video.channels": 3, "has_audio": False, "video.g": 2, "video.crf": 21,
             "video.preset": None, "video.fast_decode": 0, "video.video_backend": "pyav",
             "video.extra_options": {"bf": 0}, "is_depth_map": False}


@needs_lerobot
def test_an_h264_camera_gives_h264_crops_with_its_own_settings(tmp_path):
    from lerobot.datasets.video_utils import get_video_info

    bod = _load("build_object_dataset")
    enc = bod.video_encoder_for(H264_INFO)
    assert (enc.vcodec, enc.pix_fmt, enc.g, enc.crf, enc.extra_options) == ("h264", "yuv420p", 2, 21, {"bf": 0})
    path = tmp_path / "crop.mp4"
    bod.encode_frames(np.stack([scene(t) for t in range(20)]), path, 15, enc)
    info = get_video_info(path, enc)
    assert info["video.codec"] == "h264" and info["video.crf"] == 21 and info["video.g"] == 2


@needs_lerobot
def test_an_av1_camera_keeps_av1_and_a_bad_info_falls_back_loudly(caplog):
    bod = _load("build_object_dataset")
    enc = bod.video_encoder_for({**H264_INFO, "video.codec": "av1", "video.crf": 30, "video.preset": 12,
                                 "video.extra_options": {}})
    assert (enc.vcodec, enc.crf, enc.preset) == ("libsvtav1", 30, 12)
    with caplog.at_level("WARNING"):
        enc = bod.video_encoder_for({**H264_INFO, "video.codec": "mjpeg_xyz"})
    assert enc.vcodec == "libsvtav1" and "cannot be reused" in caplog.text


# ── training: the record goes next to the checkpoint ─────────────────────────


def test_the_training_wrapper_records_the_object_targets(tmp_path):
    pytest.importorskip("torch")
    lrp = _load("lerobot_relative_pose")
    root = tmp_path / "ds"
    (root / "meta").mkdir(parents=True)
    record = {"version": 1, "state_names": ["button_x", "button_y", "button_visible"]}
    (root / ot.STAMP).write_text(json.dumps(record))
    assert lrp.find_object_targets(SimpleNamespace(root=root)) == record
    assert lrp.find_object_targets(SimpleNamespace(root=tmp_path)) is None
    cfg = SimpleNamespace(output_dir=str(tmp_path / "run"), policy=SimpleNamespace(type="multi_task_dit"))
    dataset = SimpleNamespace(meta=SimpleNamespace(features={"observation.state": {"shape": [13]}}))
    lrp.stamp_pose_repr(cfg, dataset, object_targets=record)
    assert json.loads((tmp_path / "run" / "pose_repr.json").read_text())["object_targets"] == record
    crops = {"version": 1, "camera": "observation.images.cam", "crops": []}
    (root / ot.FIXED_STAMP).write_text(json.dumps(crops))
    assert lrp.find_fixed_crops(SimpleNamespace(root=root)) == crops
    assert lrp.find_fixed_crops(SimpleNamespace(root=tmp_path)) is None
    lrp.stamp_pose_repr(cfg, dataset, fixed_crops=crops)
    stamped = json.loads((tmp_path / "run" / "pose_repr.json").read_text())
    assert stamped["fixed_crops"] == crops and "object_targets" not in stamped


# ── deploy client: dims and cameras the worker adds ──────────────────────────


def _load_policy_module():
    pkg = types.ModuleType("crisp_gym")
    pol = types.ModuleType("crisp_gym.policy")
    polpol = types.ModuleType("crisp_gym.policy.policy")
    polpol.Policy, polpol.Action, polpol.Observation = object, object, dict
    polpol.register_policy = lambda name: (lambda cls: cls)
    saved = {k: sys.modules.get(k) for k in ("crisp_gym", "crisp_gym.policy", "crisp_gym.policy.policy")}
    sys.modules.update({"crisp_gym": pkg, "crisp_gym.policy": pol, "crisp_gym.policy.policy": polpol})
    try:
        spec = importlib.util.spec_from_file_location(
            "rlp_objects_test", REPO / "crisp_gym" / "policy" / "relative_lerobot_policy.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is not None:
                sys.modules[k] = v
            else:
                sys.modules.pop(k, None)


def test_the_client_counts_the_workers_object_dims_and_crop_camera():
    pytest.importorskip("scipy")
    rlp = _load_policy_module()
    cls = rlp.RelativeLerobotPolicy
    meta = {"state_dim": 22, "state_input": "relative_wrt_start", "object_dims": 6,
            "image_keys": ["observation.images.cam", "observation.images.cam_crop"],
            "object_image_keys": ["observation.images.cam_crop"]}
    fake = SimpleNamespace(meta=meta, _state_dim_checked=False, _image_keys_checked=False)
    frame = {"observation.state": np.zeros(10, np.float32), "observation.images.cam": scene(0)}
    cls._verify_state_dim(fake, frame)                        # 10 + 6 wrt + 6 objects = 22
    cls._verify_image_keys(fake, frame)                       # the crop comes from the worker
    fake = SimpleNamespace(meta={**meta, "object_dims": 0}, _state_dim_checked=False, _image_keys_checked=False)
    with pytest.raises(ValueError, match="dim mismatch"):
        cls._verify_state_dim(fake, frame)
    fake = SimpleNamespace(meta={**meta, "object_image_keys": []}, _state_dim_checked=False, _image_keys_checked=False)
    with pytest.raises(ValueError, match="camera key mismatch"):
        cls._verify_image_keys(fake, frame)
