"""The latch finder: a small image model that says where the latch is from one wrist image.

What it is: the model latch_camera_check.py (beside it) trains and scores
(ROADMAP F8; no command line). In simulation the tactile model on top of the
planner is handed the latch position, 3 numbers in the TCP frame; on the
robot they would come from this. A ResNet-18, its 1/8, 1/16 and 1/32 maps
added up at 1/8 so that a point is placed to a fraction of a cell, 32
keypoints by spatial softmax, and a small head from their pixels to x, y, z.
It sees one image and nothing else: no arm pose, no earlier frame. An error
counts in proportion to 1 / (distance + 30 mm), so that near the latch, where
the reading is used, a millimetre counts most. In training only brightness,
contrast, colour and noise vary: moving or turning the image would move the
latch while its label stays.
Runs on: the GPU PC (torch, torchvision); on a CPU far slower.
Imports: numpy; torch and torchvision only when a model is built, so --help
of the script that imports this works without them.
Tested by: tests/test_latch_finder.py.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

KEYPOINTS, WIDTH = 32, 128
NEAR_MM = 30.0
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # what ImageNet weights expect


def backbone_weights(weights: str) -> dict | None:
    """The ResNet-18 to start from: "imagenet" (downloaded once), a .pth file, or "none"."""
    if weights == "none":
        return None
    if weights == "imagenet":
        from torchvision.models import ResNet18_Weights

        try:
            return ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)
        except OSError as e:
            raise SystemExit(
                f"could not download the ImageNet weights ({e}). Fetch resnet18-f37072fd.pth on "
                "another machine and pass it with --weights FILE, or train from random ones with "
                "--weights none (expect a larger error)"
            ) from None
    if not Path(weights).exists():
        raise SystemExit(f"no weights file {weights}")
    import torch

    return torch.load(weights, map_location="cpu", weights_only=True)


def _net(weights: str) -> Any:
    import torch
    import torch.nn.functional as F  # noqa: N812 - torch's own name for it
    from torch import nn
    from torchvision.models import resnet18

    class Net(nn.Module):
        """Image [n, 3, h, w] -> [n, 3], the latch in units of the labels' spread."""

        def __init__(self) -> None:
            """The ResNet's stages, a side branch per stage, the keypoint maps, the head."""
            super().__init__()
            r = resnet18()
            state = backbone_weights(weights)
            if state is not None:
                r.load_state_dict(state)
            first = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
            self.stages = nn.ModuleList([first, r.layer3, r.layer4])
            self.sides = nn.ModuleList([nn.Conv2d(c, WIDTH, 1) for c in (128, 256, 512)])
            self.maps = nn.Sequential(nn.ReLU(), nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.ReLU())
            self.maps.append(nn.Conv2d(WIDTH, KEYPOINTS, 1))
            self.head = nn.Sequential(nn.Linear(2 * KEYPOINTS, 128), nn.ReLU(), nn.Linear(128, 3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Each map's expected pixel (-1 to 1 across the image), then the head."""
            found = []
            for stage in self.stages:
                x = stage(x)
                found.append(x)
            top = self.sides[2](found[2])
            for side, f in ((self.sides[1], found[1]), (self.sides[0], found[0])):
                top = side(f) + F.interpolate(top, size=f.shape[-2:], mode="bilinear")
            m = self.maps(top)
            h, w = m.shape[-2:]
            # in full precision: the 8 bits of bfloat16 would round a position to about a pixel
            with torch.autocast(m.device.type, enabled=False):
                p = m.float().flatten(2).softmax(-1).unflatten(2, (h, w))
                u = p.sum(2) @ torch.linspace(-1, 1, w, device=p.device)
                v = p.sum(3) @ torch.linspace(-1, 1, h, device=p.device)
                return self.head(torch.cat([u, v], dim=1))

    return Net()


def _vary(x: Any) -> Any:
    """Another light and another camera noise for each image; the picture stays in place."""
    import torch

    n = len(x)

    def draw(low: float, high: float, channels: int = 1) -> torch.Tensor:
        return torch.empty(n, channels, 1, 1, device=x.device).uniform_(low, high)

    middle = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - middle) * draw(0.7, 1.3) + middle) * draw(0.7, 1.3) * draw(0.9, 1.1, 3)
    return (x + torch.randn_like(x) * draw(0.0, 0.03)).clamp(0, 1)


class LatchFinder:
    """Fit on some rows of an image array, predict on others; positions in mm, TCP frame."""

    def __init__(
        self,
        weights: str = "imagenet",
        epochs: int = 20,
        batch: int = 64,
        lr: float = 3e-4,
        seed: int = 0,
        device: str | None = None,
    ) -> None:
        """`device`: cuda if there is one; `seed` makes a fit repeatable on a CPU."""
        import torch

        self.weights, self.epochs, self.batch = weights, epochs, batch
        self.lr, self.seed = lr, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.startswith("cuda")
        self._half = torch.autocast(
            self.device.split(":")[0],
            dtype=torch.bfloat16,
            enabled=gpu and torch.cuda.is_bf16_supported(),
        )
        self._to = {"device": self.device, "dtype": torch.float32}

    def _batch(self, images: np.ndarray, rows: np.ndarray) -> Any:
        """Rows of the uint8 images as [n, 3, h, w] in 0 to 1 on the device."""
        import torch

        x = torch.from_numpy(images[rows]).to(self.device, non_blocking=True)
        return x.permute(0, 3, 1, 2).float() / 255.0

    def _run(self, x: Any) -> Any:
        import torch

        mean, std = (torch.tensor(c, **self._to).view(1, 3, 1, 1) for c in (MEAN, STD))
        with self._half:
            out = self.net((x - mean) / std)
        return out.float() * self._scale + self._middle

    def fit(self, images: np.ndarray, y: np.ndarray, rows: np.ndarray) -> LatchFinder:
        """Train on images[rows] and y[rows] only, from the pretrained weights each time."""
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self._middle = torch.tensor(y[rows].mean(axis=0), **self._to)
        self._scale = torch.tensor(y[rows].std(axis=0) + 1e-6, **self._to)
        self.net = _net(self.weights).to(self.device).train()
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        steps = self.epochs * math.ceil(len(rows) / self.batch)
        plan = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=steps, pct_start=0.15
        )
        for _ in range(self.epochs):
            order = rng.permutation(rows)
            for i in range(0, len(order), self.batch):
                k = order[i : i + self.batch]
                true = torch.tensor(y[k], **self._to)
                off = (self._run(_vary(self._batch(images, k))) - true).abs().sum(dim=1)
                loss = (off / (true.norm(dim=1) + NEAR_MM)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                plan.step()
            if not torch.isfinite(loss):
                raise RuntimeError("the training blew up (the loss is no number): lower --lr")
        self.net.eval()
        return self

    def predict(self, images: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """[len(rows), 3]: where the latch is in each image, mm in the TCP frame."""
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(rows), self.batch):
                out.append(self._run(self._batch(images, rows[i : i + self.batch])).cpu())
        return torch.cat(out).numpy().astype(np.float64)
