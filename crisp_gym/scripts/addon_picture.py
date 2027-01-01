"""What stage the wrist picture shows: an episode's pictures, and the model that reads them.

What it is: the picture side of train_addon.py (beside it; ROADMAP F8; no
command line). A ResNet-18 that starts from ImageNet weights and says for one
wrist picture how likely the arm is on the way, at the latch, or past it with
the handle out (addon_stages.py). It sees one picture and nothing else: no arm
pose, no earlier picture. Each stage counts the same in training, however few
pictures it has. In training the light, the camera's noise, and a little the
framing and the distance vary; the stage of a picture stays the same.
Runs on: the GPU PC (torch, torchvision, PyAV); the robot PC reads one picture
at a time with it, on its CPU (torch, torchvision).
Imports: numpy; beside this file addon_stages.py and latch_finder.py (the
weights, the changes of light); torch and torchvision only when a model is
built; latch_approaches.py and with it PyAV only when a video is read, which
the robot PC never does.
Tested by: tests/test_addon_picture.py.
"""

from __future__ import annotations

import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_stages as st  # noqa: E402 - beside this file
import latch_finder as lf  # noqa: E402 - beside this file

MOVE, ZOOM = 0.08, 0.06  # how far a training picture is moved (of its size) and zoomed
SOFT = 0.05  # label smoothing: a reading is never quite certain
AT_ONCE = 4  # episodes read at a time


def shrink(image: np.ndarray, by: int) -> np.ndarray:
    """The picture at 1/by of its size, each pixel the mean of by x by of it.

    For the videos here and the robot's camera alike, so that both look the same.
    """
    h, w = image.shape[:2]
    if h % by or w % by or by > 16:
        raise SystemExit(f"cannot make {h} x {w} pictures {by} times smaller (--shrink)")
    rows = np.zeros((h // by, w, image.shape[2]), np.uint16)
    for i in range(by):
        rows += image[i::by]
    total = np.zeros((h // by, w // by, image.shape[2]), np.uint16)
    for j in range(by):
        total += rows[:, j::by]
    return ((total + by * by // 2) // (by * by)).astype(np.uint8)


def read_episode(
    path: Path, start_s: float, fps: float, frames: np.ndarray, by: int
) -> tuple[np.ndarray, np.ndarray]:
    """(which of the sorted `frames` the video holds, their pictures), `shrink` applied.

    The video may hold other episodes; this one starts `start_s` into it.
    """
    import latch_approaches as ap  # beside this file; not on the robot

    at, got, images = {int(f): i for i, f in enumerate(frames)}, [], []
    for i, shot in ap.decode(path, start_s, fps, int(frames[0]), int(frames[-1])):
        if i in at:
            got.append(at.pop(i))
            images.append(shrink(shot.to_ndarray(format="rgb24"), by))
    return np.array(got, dtype=int), np.array(images, dtype=np.uint8)


def read_episodes(
    where: dict, fps: float, frames: dict[int, np.ndarray], by: int
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """`read_episode` for each episode of `frames`, in order: (episode, *its result).

    where: {episode: (video file, its start in it, s)}. Read AT_ONCE at a time,
    so that no more than so many episodes' pictures are in memory.
    """
    episodes = list(frames)

    def one(ep: int) -> tuple[int, np.ndarray, np.ndarray]:
        return ep, *read_episode(*where[ep], fps, frames[ep], by)

    with ThreadPoolExecutor(AT_ONCE) as pool:
        for i in range(0, len(episodes), AT_ONCE):
            yield from pool.map(one, episodes[i : i + AT_ONCE])


def _reframe(x: Any) -> Any:
    """Each picture moved and zoomed a little, its edge pixels filling what comes in."""
    import torch
    import torch.nn.functional as F  # noqa: N812 - torch's own name for it

    n = len(x)
    where = torch.zeros(n, 2, 3, device=x.device)
    zoom = torch.empty(n, device=x.device).uniform_(1 - ZOOM, 1 + ZOOM)
    where[:, 0, 0] = where[:, 1, 1] = zoom
    where[:, :, 2].uniform_(-2 * MOVE, 2 * MOVE)  # the picture is 2 wide in these units
    grid = F.affine_grid(where, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


class StageReader(lf.LatchFinder):
    """Fit on some rows of an image array; one share per stage for any picture."""

    def _build(self, weights: str) -> Any:
        """The ResNet-18, its last layer new."""
        from torch import nn
        from torchvision.models import resnet18

        net, state = resnet18(), lf.backbone_weights(weights)
        if state is not None:
            net.load_state_dict(state)
        net.fc = nn.Linear(net.fc.in_features, len(st.NAMES))
        return net.to(self.device)

    def _run(self, x: Any) -> Any:
        """Pictures in 0 to 1 -> one number per stage, before the softmax."""
        import torch

        mean, std = (torch.tensor(c, **self._to).view(1, 3, 1, 1) for c in (lf.MEAN, lf.STD))
        with self._half:
            out = self.net((x - mean) / std)
        return out.float()

    def fit(self, images: np.ndarray, stage: np.ndarray, rows: np.ndarray) -> StageReader:
        """Train on images[rows] and stage[rows] only, from the pretrained weights each time."""
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        count = np.bincount(stage[rows], minlength=len(st.NAMES))
        if len(count) != len(st.NAMES) or not count.all():
            raise SystemExit(f"no pictures of every stage to learn from: {count.tolist()}")
        weight = torch.tensor(len(rows) / (len(count) * count), **self._to)
        self.net = self._build(self.weights).train()
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        steps = self.epochs * math.ceil(len(rows) / self.batch)
        plan = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=steps, pct_start=0.15
        )
        for _ in range(self.epochs):
            order = rng.permutation(rows)
            for i in range(0, len(order), self.batch):
                k = np.sort(order[i : i + self.batch])
                x = lf.vary(_reframe(self._batch(images, k)))
                true = torch.as_tensor(stage[k], dtype=torch.long, device=self.device)
                loss = torch.nn.functional.cross_entropy(
                    self._run(x), true, weight=weight, label_smoothing=SOFT
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                plan.step()
            if not torch.isfinite(loss):
                raise RuntimeError("the training blew up (the loss is no number): lower --lr")
        self.net.eval()
        return self

    def predict(self, images: np.ndarray) -> np.ndarray:
        """[len(images), 3]: how likely each picture is each stage (addon_stages.NAMES)."""
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch):
                rows = np.arange(i, min(i + self.batch, len(images)))
                out.append(self._run(self._batch(images, rows)).double().softmax(-1).cpu())
        return torch.cat(out).numpy()

    def state(self) -> dict[str, Any]:
        """The network's numbers, on the CPU, for torch.save."""
        return {k: v.detach().cpu() for k, v in self.net.state_dict().items()}

    @classmethod
    def restored(cls, state: dict[str, Any], device: str | None = None) -> StageReader:
        """The reader whose `state()` this was; fetches no weights."""
        reader = cls(device=device)
        reader.net = reader._build("none").eval()
        reader.net.load_state_dict(state)
        return reader
