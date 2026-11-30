"""check_policy_openloop.py --occlusion: which parts of the image the prediction uses.

The occlusion pass is checked with a stand-in model whose prediction depends on
ONE region of the image only: the map must light up exactly there and nowhere
else. Only numpy is needed; drawing and the full pass also need opencv and are
skipped without it.

The full script was also run end to end on CPU with real lerobot checkpoints
(see the commit message).

Run: python -m pytest tests/test_openloop_occlusion.py -v
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "crisp_gym" / "scripts"


def _load_openloop():
    stub = types.ModuleType("lerobot_relative_pose")
    stub.POSE_ACTION_KEY = "action"
    saved = sys.modules.get("lerobot_relative_pose")
    sys.modules["lerobot_relative_pose"] = stub
    try:
        return SourceFileLoader(
            "check_policy_openloop_occlusion_under_test", str(SCRIPTS / "check_policy_openloop.py")
        ).load_module()
    finally:
        if saved is None:
            sys.modules.pop("lerobot_relative_pose", None)
        else:
            sys.modules["lerobot_relative_pose"] = saved


ol = _load_openloop()
needs_cv2 = pytest.mark.skipif(
    importlib.util.find_spec("cv2") is None, reason="drawing needs opencv (lerobot brings it)"
)

H, W = 480, 640
CAM = "observation.images.oakw_cam"
LAYOUT = {
    "points": ["button_a", "door_a"],
    "position_dims": {"button_a": [9, 10], "door_a": [12, 13]},
    "visibility_dims": {"button_a": 11, "door_a": 14},
    "image_size": [H, W],
    "action_names": [f"d{i}" for i in range(16)],
}


# ── the grid and the cover ────────────────────────────────────────────────────


def test_the_cells_tile_the_image_exactly():
    boxes = ol.occlusion_boxes(H, W, 8, 6)
    assert len(boxes) == 48
    cover = np.zeros((H, W), int)
    for y0, y1, x0, x1 in boxes:
        cover[y0:y1, x0:x1] += 1
    assert (cover == 1).all()
    assert boxes[0] == (0, 80, 0, 80) and boxes[-1] == (400, 480, 560, 640)


def test_uneven_sizes_still_tile():
    boxes = ol.occlusion_boxes(97, 101, 7, 5)
    cover = np.zeros((97, 101), int)
    for y0, y1, x0, x1 in boxes:
        cover[y0:y1, x0:x1] += 1
    assert (cover == 1).all()


def test_occlude_fills_only_the_box_with_each_frames_mean_colour():
    rng = np.random.default_rng(0)
    value = rng.integers(0, 256, (2, 3, 8, 10), dtype=np.uint8)  # an n_obs window, CHW
    before = value.copy()
    out = ol.occlude(value, (2, 5, 3, 7))
    np.testing.assert_array_equal(value, before)  # the input is untouched
    assert out.dtype == np.uint8
    outside = np.ones((8, 10), bool)
    outside[2:5, 3:7] = False
    np.testing.assert_array_equal(out[..., outside], value[..., outside])
    for t in range(2):
        for c in range(3):
            assert (out[t, c, 2:5, 3:7] == np.rint(value[t, c].mean())).all()


def test_occlude_keeps_float_frames_float():
    value = np.linspace(0, 1, 3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    out = ol.occlude(value, (0, 2, 0, 2))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[:, :2, :2], value.mean(axis=(1, 2), keepdims=True).repeat(2, 1).repeat(2, 2))


# ── the measure ───────────────────────────────────────────────────────────────


def _chunk(K=6, dx_m=0.0, track_shift=0.0, visible=1.0):
    c = np.zeros((K, 16))
    c[:, 0] = np.arange(K) * 0.01 + dx_m
    for p, (ix, iy) in LAYOUT["position_dims"].items():
        c[:, ix] = (100 + track_shift) / (W - 1)
        c[:, iy] = 200 / (H - 1)
        c[:, LAYOUT["visibility_dims"][p]] = visible
    return c


def test_chunk_change_is_millimetres_and_pixels_over_the_executed_steps():
    pos, pts = ol.chunk_change(_chunk(), _chunk(dx_m=0.003, track_shift=5.0), LAYOUT, steps=4)
    assert pos == pytest.approx(3.0) and pts == pytest.approx(5.0)
    base = _chunk()
    other = base.copy()
    other[5, 0] += 1.0  # a change after the executed steps does not count
    assert ol.chunk_change(base, other, LAYOUT, steps=4)[0] == pytest.approx(0.0)


def test_chunk_change_has_no_point_value_without_tracks_or_visible_points():
    assert np.isnan(ol.chunk_change(_chunk(), _chunk(dx_m=0.001), None, 4)[1])
    assert np.isnan(ol.chunk_change(_chunk(visible=0.0), _chunk(track_shift=9.0), LAYOUT, 4)[1])


# ── the pass, with a stand-in model ───────────────────────────────────────────


def _region_model(region=(0, 80, 0, 80), calls=None):
    """Predicts from the mean brightness of ONE image region only; seed 1 adds 1 mm and 1 px."""
    y0, y1, x0, x1 = region

    def predict(item, seed=None):
        if calls is not None:
            calls.append(seed)
        img = np.asarray(item[CAM], dtype=float)
        f = img[..., y0:y1, x0:x1].mean() / 255.0  # 0..1
        extra = 0.001 * (seed or 0)
        return _chunk(dx_m=0.02 * f + extra, track_shift=30.0 * f + 1000 * extra)

    return predict


def _frames(region, n=10, seed=0):
    """Dark noisy frames with a bright ``region``, so covering it with the mean colour changes it."""
    rng = np.random.default_rng(seed)
    y0, y1, x0, x1 = region
    out = []
    for _ in range(n):
        img = rng.integers(0, 40, (3, H, W)).astype(np.uint8)
        img[:, y0:y1, x0:x1] = rng.integers(200, 256, (3, y1 - y0, x1 - x0))
        out.append({CAM: img})
    return out


@needs_cv2
def test_the_map_lights_up_exactly_where_the_model_looks(tmp_path, caplog):
    calls = []
    region = (80, 160, 160, 240)  # the cell in row 1, column 2 of an 8x6 grid
    args = types.SimpleNamespace(occlusion=str(tmp_path / "occ"), occlusion_frames=2,
                                 occlusion_grid=[8, 6], occlusion_camera=None)
    run = ol._make_occlusion_runner(
        args=args, wrapped=_frames(region), predict_item=_region_model(region, calls),
        image_features=[CAM], episode_ranges=[(3, 0, 10)], evaluated_rows=[0, 5, 9],
        exec_steps=4, layout=LAYOUT,
    )
    with caplog.at_level(logging.INFO):
        run()
    maps = np.load(tmp_path / "occ" / "occlusion_maps.npz")
    for frame in (0, 9):  # two frames, spread over the evaluated ones
        motion = maps[f"ep003_frame{frame:04d}_motion_mm"]
        points = maps[f"ep003_frame{frame:04d}_points_px"]
        assert motion.shape == (6, 8)
        assert np.unravel_index(np.argmax(motion), motion.shape) == (1, 2)
        assert motion[1, 2] > 0.5 and np.count_nonzero(motion) == 1
        assert np.unravel_index(np.argmax(points), points.shape) == (1, 2)
        np.testing.assert_allclose(maps[f"ep003_frame{frame:04d}_repeat"], [0.0, 0.0])
        np.testing.assert_allclose(maps[f"ep003_frame{frame:04d}_other_seed"], [1.0, 1.0], atol=1e-6)
        assert (tmp_path / "occ" / f"occlusion_ep003_frame{frame:04d}.png").exists()
    # every run of a frame uses seed 0, except the one "other seed" run
    assert calls.count(1) == 2 and len(calls) == 2 * (48 + 3)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "covering x 160-240, y 80-160 px" in text


@needs_cv2
def test_a_model_without_tracks_gets_the_motion_map_only(tmp_path):
    args = types.SimpleNamespace(occlusion=str(tmp_path), occlusion_frames=1,
                                 occlusion_grid=[4, 3], occlusion_camera=CAM)
    run = ol._make_occlusion_runner(
        args=args, wrapped=_frames((0, 160, 0, 160), n=3), predict_item=_region_model((0, 160, 0, 160)),
        image_features=[CAM], episode_ranges=[(0, 0, 3)], evaluated_rows=[0, 1, 2],
        exec_steps=4, layout=None,
    )
    run()
    maps = np.load(tmp_path / "occlusion_maps.npz")
    assert np.isnan(maps["ep000_frame0000_points_px"]).all()
    import cv2

    sheet = cv2.imread(str(tmp_path / "occlusion_ep000_frame0000.png"))
    assert sheet.shape[1] == 2 * W  # two panels: the frame and the motion map


@needs_cv2
def test_the_hot_cell_is_drawn_hot():
    image = np.full((H, W, 3), 128, np.uint8)
    boxes = ol.occlusion_boxes(H, W, 8, 6)
    grid = np.zeros(48)
    grid[0] = 5.0
    panel = ol.draw_occlusion_panel(image, boxes, grid, "t", "s")
    assert panel.shape == (H + 40, W, 3)
    body = panel[40:].astype(int)
    hot, cold = body[10:70, 10:70].mean(axis=(0, 1)), body[300:360, 300:360].mean(axis=(0, 1))
    assert hot[2] - hot[0] > 60  # JET's top end is red: red over blue (BGR)
    assert cold[0] >= cold[2]  # the bottom end is blue, and only faintly laid over


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
