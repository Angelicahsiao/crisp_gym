"""crisp_gym/scripts/latch_finder.py: the small image model behind latch_camera_check.py.

Needs torch and torchvision (skipped without them; the check itself is tested
with a numpy model in tests/test_latch_camera_check.py). Pinned on made-up
images whose bright spot says where the latch is: it learns the position on
images it never saw, from its own rows only and without touching the images;
the same seed gives the same model; in a GPU's half precision the positions stay
in full precision; pretrained weights come from a file or the internet, and a
missing one is named instead of training without it.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import latch_finder as lf  # noqa: E402

H, W = 64, 96


def _spots(n, seed=0):
    """Images with one spot, and the latch it stands for: sideways its pixel, depth its size."""
    rng = np.random.default_rng(seed)
    y = np.c_[rng.uniform(-20, 20, n), rng.uniform(-35, 35, n), rng.uniform(10, 100, n)]
    rows, cols = np.mgrid[0:H, 0:W]
    images = np.empty((n, H, W, 3), np.uint8)
    for image, (v, u, z) in zip(images, y, strict=True):
        d = np.hypot(cols - (W / 2 + u), rows - (H / 2 + v))
        level = 30 + 190 * np.clip(3.0 + 500.0 / (z + 40.0) - d + 0.5, 0.0, 1.0)
        image[:] = (level + rng.normal(0, 4, level.shape)).clip(0, 255)[..., None]
    return images, y


def test_it_learns_the_position_on_images_it_never_saw():
    images, y = _spots(360)
    before = images.copy()
    train, test = np.arange(300), np.arange(300, 360)
    known = y.copy()
    known[test] = 1e5  # would wreck the fit if a row it was not given leaked in
    model = lf.LatchFinder(weights="none", epochs=12, batch=16, lr=1e-3, device="cpu")
    est = model.fit(images, known, train).predict(images, test)
    assert est.shape == (60, 3) and est.dtype == np.float64
    off = np.abs(est - y[test])
    spread = np.abs(y[test] - np.median(y[train], axis=0))
    assert np.median(off[:, :2]) < 2.0 < 0.25 * np.median(spread[:, :2])
    assert np.median(off[:, 2]) < 0.4 * np.median(spread[:, 2])
    assert (images == before).all()


def test_the_same_seed_gives_the_same_model():
    images, y = _spots(24)
    rows = np.arange(24)

    def fit(seed):
        model = lf.LatchFinder(weights="none", epochs=1, batch=8, seed=seed, device="cpu")
        return model.fit(images, y, rows).predict(images, rows)

    assert np.array_equal(fit(1), fit(1))
    assert not np.array_equal(fit(1), fit(2))


def test_half_precision_does_not_round_the_positions():
    torch.manual_seed(0)
    net = lf._net("none").eval()
    x = torch.rand(64, 3, H, W)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):  # what a GPU runs
        out = net(x)
    assert out.dtype == torch.float32
    # bfloat16 has 8 bits: 64 positions close together would fall on a few values
    assert len(torch.unique(out[:, 0])) > 60


def test_pretrained_weights_from_a_file_and_a_missing_one(tmp_path, monkeypatch):
    path = tmp_path / "resnet18.pth"
    torch.manual_seed(5)
    state = torchvision.models.resnet18().state_dict()
    torch.save(state, path)
    got = lf.backbone_weights(str(path))
    assert torch.equal(got["conv1.weight"], state["conv1.weight"])
    assert lf.backbone_weights("none") is None
    with pytest.raises(SystemExit, match="nowhere.pth"):
        lf.backbone_weights(str(tmp_path / "nowhere.pth"))

    def offline(*args, **kwargs):
        raise OSError("no route to host")

    monkeypatch.setattr("torchvision.models._api.load_state_dict_from_url", offline)
    with pytest.raises(SystemExit, match="--weights"):
        lf.backbone_weights("imagenet")
