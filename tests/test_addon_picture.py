"""crisp_gym/scripts/addon_picture.py: the wrist pictures of whole episodes, and what they show.

The first part needs PyAV, not torch: `shrink` is the mean of whole blocks of
pixels, so a live picture and a recorded one are made small in the same way;
an episode's pictures come from its own part of a shared video, each with its
own frame, several episodes in the order asked, and one the video lacks is left
out rather than replaced. The rest
needs torch and torchvision (skipped without them) and pins, on made-up
pictures whose handle stands in or out: the model tells the three stages apart
on pictures it never saw, learns from its own rows only, and gives the same
readings after its numbers were saved and loaded, without fetching any weights.
"""

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_picture as pic  # noqa: E402

FPS = 15


# ---- the pictures ----


def test_shrink_is_the_mean_of_whole_blocks():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (48, 64, 3), np.uint8)
    for by in (1, 2, 4, 16):
        small = pic.shrink(image, by)
        assert small.dtype == np.uint8 and small.shape == (48 // by, 64 // by, 3)
        blocks = image.reshape(48 // by, by, 64 // by, by, 3).astype(float).mean((1, 3))
        assert np.abs(small - blocks).max() <= 0.5
    assert (pic.shrink(np.full((32, 32, 3), 255, np.uint8), 16) == 255).all()  # no overflow
    with pytest.raises(SystemExit, match="480 x 640"):
        pic.shrink(np.zeros((480, 640, 3), np.uint8), 7)


def _video(path, levels):
    """A video of plain grey pictures, one level each."""
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=FPS)
        cc = s.codec_context
        cc.width, cc.height, cc.pix_fmt, cc.bit_rate = 64, 48, "yuv420p", 4_000_000
        for i, level in enumerate(levels):
            f = av.VideoFrame.from_ndarray(np.full((48, 64, 3), level, np.uint8), format="rgb24")
            f.pts, f.time_base = i, Fraction(1, FPS)
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def test_an_episode_gets_its_own_pictures_from_a_shared_video(tmp_path):
    first, second = np.linspace(20, 100, 30), np.linspace(120, 230, 40)
    _video(tmp_path / "file-000.mp4", np.r_[first, second])
    frames = np.array([0, 3, 4, 20, 39])
    got, images = pic.read_episode(tmp_path / "file-000.mp4", 30 / FPS, FPS, frames, by=2)
    np.testing.assert_array_equal(got, np.arange(5))
    assert images.shape == (5, 24, 32, 3)
    np.testing.assert_allclose(images.mean((1, 2, 3)), second[frames], atol=4)
    got, images = pic.read_episode(tmp_path / "file-000.mp4", 0.0, FPS, np.arange(30), by=2)
    np.testing.assert_allclose(images.mean((1, 2, 3)), first, atol=4)


def test_several_episodes_come_in_order_each_with_its_own_pictures(tmp_path):
    levels = np.linspace(20, 230, 60)
    _video(tmp_path / "file-000.mp4", levels)
    where = {e: (tmp_path / "file-000.mp4", 10 * e / FPS) for e in range(6)}
    frames = {e: np.arange(e % 3, 10, 2) for e in (4, 0, 5, 2, 1, 3)}
    seen = []
    for e, got, images in pic.read_episodes(where, FPS, frames, by=2):
        seen.append(e)
        np.testing.assert_array_equal(got, np.arange(len(frames[e])))
        np.testing.assert_allclose(images.mean((1, 2, 3)), levels[10 * e + frames[e]], atol=4)
    assert seen == list(frames)  # four are read at a time, but handed over in the order asked


def test_a_picture_the_video_lacks_is_left_out(tmp_path):
    _video(tmp_path / "short.mp4", np.linspace(20, 200, 25))
    frames = np.arange(20, 30)  # the video ends after frame 24
    got, images = pic.read_episode(tmp_path / "short.mp4", 0.0, FPS, frames, by=1)
    np.testing.assert_array_equal(got, np.arange(5))
    assert len(images) == 5


# ---- the model that reads them ----


def _boxes(n, seed=0):
    """Pictures of a latch: far and small, near and large, or near with the handle standing out."""
    rng = np.random.default_rng(seed)
    stage = np.arange(n) % 3
    images = np.empty((n, 48, 48, 3), np.uint8)
    for image, s in zip(images, stage, strict=True):
        image[:] = rng.integers(20, 60, (48, 48, 1))
        x, y = rng.integers(16, 24, 2)
        size = 5 if s == 0 else 12
        image[y : y + size, x : x + size] = (200, 30, 30)
        up = 12 if s == 2 else 2  # the white handle over the latch
        image[y - up - 4 : y - up, x : x + size] = 230
    return images, stage


def test_it_tells_the_stages_apart_on_pictures_it_never_saw():
    pytest.importorskip("torchvision")
    images, stage = _boxes(300)
    before = images.copy()
    train = np.arange(240)
    known = stage.copy()
    known[240:] = 7  # no such stage: would stop the fit if a row it was not given leaked in
    model = pic.StageReader(weights="none", epochs=5, batch=16, lr=1e-3, device="cpu")
    prob = model.fit(images, known, train).predict(images[240:])
    assert prob.shape == (60, 3) and prob.dtype == np.float64
    np.testing.assert_allclose(prob.sum(1), 1.0, atol=1e-6)
    assert (prob.argmax(1) == stage[240:]).mean() > 0.9
    assert (images == before).all()


def test_a_saved_reader_reads_the_same():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    images, stage = _boxes(24)
    model = pic.StageReader(weights="none", epochs=1, batch=8, lr=1e-3, device="cpu")
    model.fit(images, stage, np.arange(24))
    state = model.state()
    assert all(isinstance(v, torch.Tensor) and v.device.type == "cpu" for v in state.values())
    again = pic.StageReader.restored(state, device="cpu")
    np.testing.assert_allclose(again.predict(images), model.predict(images), atol=1e-6)


def test_a_stage_with_few_pictures_counts_as_much_as_the_others(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    images, _ = _boxes(24)
    stage = np.repeat([0, 1, 2, 1], [12, 2, 6, 4])
    known = np.arange(20)
    loss, used = torch.nn.functional.cross_entropy, []

    def spy(said, true, weight, **more):
        used.append(weight)
        return loss(said, true, weight=weight, **more)

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", spy)
    pic.StageReader(weights="none", epochs=1, batch=20, device="cpu").fit(images, stage, known)
    np.testing.assert_allclose(used[0].numpy() * [12, 2, 6], 20 / 3, rtol=1e-6)


def test_a_stage_without_pictures_is_named():
    pytest.importorskip("torchvision")
    images, stage = _boxes(24)
    with pytest.raises(SystemExit, match="every stage"):
        pic.StageReader(weights="none", device="cpu").fit(images, stage, np.flatnonzero(stage != 1))
