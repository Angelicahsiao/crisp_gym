"""The correction model: the command predicted from measured motion and tactile (ROADMAP F8).

Runs on the GPU PC or any machine with numpy; imported by relabel_command.py
as a sibling module. The small tactile encoder imports torch when it is used,
and only then. Tests: tests/test_command_correction.py.

An impedance controller pushes with f = K × (command − measured). Handheld
data has no command, so a policy trained on it only ever asks for the pose the
fingertips reached, which pushes with K × (how far the surface gave) and no
more (HANDOFF §7, 2026-11-29). This learns f from demonstrations whose command
IS known (robot teleoperation, or the simulation), using only inputs a handheld
device also records:

  * the measured position at the frames in WINDOW around frame t, relative to
    t. Relabelling is offline, so future frames are used too: in free motion
    the command leads the pose by the controller's lag (~141 ms at 400 N/m in
    the simulation, about 2 frames at 15 Hz);
  * both skins at frame t: their summed reading (LinearModel) or the grids
    themselves (TactileEncoder).

Vectors are in the TCP frame of frame t, so the model does not depend on where
in the workspace a demonstration happened. The label is then
measured + R_t f̂ / K, with the measured rotation: rot6d is the first two ROWS
of R_base_tcp (HANDOFF §1.1), so a TCP-frame vector is R^T v.

Measured on 16 simulated episodes at 400 N/m, cross-fitted: the linear model's
label is 1.9 mm off on contact frames (R² 0.96) and 1.1 mm in free motion;
motion alone gives R² −0.2 on contact frames, so the skins are what carry the
push.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Frames around t whose measured position enters the motion features.
WINDOW = (-2, -1, 1, 2, 3, 4)
# Summed skin reading (both fingertips, N) above which a frame is a contact frame.
CONTACT_N = 0.5


def to_tcp(rot: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Base-frame vectors [N, 3] in the TCP frame of each row's rotation [N, 3, 3]: R^T v."""
    return np.einsum("nij,ni->nj", rot, vec)


def from_tcp(rot: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """TCP-frame vectors [N, 3] back in the base frame: R v."""
    return np.einsum("nij,nj->ni", rot, vec)


def motion_window(
    pos: np.ndarray, rot: np.ndarray, episode: np.ndarray, window: tuple = WINDOW
) -> np.ndarray:
    """[N, 3 × len(window)]: pos[t + k] − pos[t] in the TCP frame of t, k clamped to the episode."""
    out = np.zeros((len(pos), 3 * len(window)))
    for e in np.unique(episode):
        rows = np.flatnonzero(episode == e)
        for j, k in enumerate(window):
            other = rows[np.clip(np.arange(len(rows)) + k, 0, len(rows) - 1)]
            out[rows, 3 * j : 3 * j + 3] = to_tcp(rot[rows], pos[other] - pos[rows])
    return out


def contact_force(
    pos: np.ndarray, rot: np.ndarray, command_pos: np.ndarray, stiffness: float
) -> np.ndarray:
    """The target: K × (command − measured) in the TCP frame, newtons."""
    return stiffness * to_tcp(rot, command_pos - pos)


def relabel_positions(
    pos: np.ndarray, rot: np.ndarray, force: np.ndarray, stiffness: float
) -> np.ndarray:
    """The command position a force [N, 3] (TCP frame) asks of a controller of this stiffness."""
    return pos + from_tcp(rot, force / stiffness)


def contact_frames(
    tactile_left: np.ndarray, tactile_right: np.ndarray, threshold: float = CONTACT_N
) -> np.ndarray:
    """True where the two skins together read more than `threshold` newtons."""
    return (tactile_left.sum(1) + tactile_right.sum(1)) > threshold


def build_inputs(
    pos: np.ndarray,
    rot: np.ndarray,
    episode: np.ndarray,
    tactile_left: np.ndarray,
    tactile_right: np.ndarray,
) -> dict[str, np.ndarray]:
    """Every input either model reads, one row per frame."""
    return {
        "motion": motion_window(pos, rot, episode),
        "tactile_sum": np.stack([tactile_left.sum(1), tactile_right.sum(1)], axis=1),
        "tactile_left": np.asarray(tactile_left, dtype=np.float64),
        "tactile_right": np.asarray(tactile_right, dtype=np.float64),
    }


class LinearModel:
    """Ridge regression on the summed skins and the motion window."""

    def __init__(self, ridge: float = 1e-3) -> None:
        """`ridge` is the penalty on the standardised inputs."""
        self.ridge = ridge

    @staticmethod
    def _x(inputs: dict) -> np.ndarray:
        return np.concatenate([inputs["tactile_sum"], inputs["motion"]], axis=1)

    def fit(self, inputs: dict, target: np.ndarray) -> LinearModel:
        """Least squares with a small ridge, on inputs scaled to unit variance."""
        x = self._x(inputs)
        self.mean, self.scale = x.mean(0), x.std(0) + 1e-9
        a = np.c_[(x - self.mean) / self.scale, np.ones(len(x))]
        reg = self.ridge * np.eye(a.shape[1])
        reg[-1, -1] = 0.0  # the intercept is not penalised
        self.weights = np.linalg.solve(a.T @ a + reg, a.T @ target)
        return self

    def predict(self, inputs: dict) -> np.ndarray:
        """[N, 3] forces."""
        x = self._x(inputs)
        return np.c_[(x - self.mean) / self.scale, np.ones(len(x))] @ self.weights


class TactileEncoder:
    """A small convolution shared by both skins, joined with the motion window.

    Each skin's grid (`grid_shape` taxels, row-major as the recorder flattens
    it) goes through two 3×3 convolutions to 16 features; both skins' features
    and the motion window go through a 2-layer network to the 3 forces. About
    10k weights: it trains on a CPU in minutes. `grid_shape=None` assumes no
    layout: each skin's raw taxels go through one dense layer to 16 features
    instead (for skins whose row/column order is not known). `skin_frames` > 1
    reads several frames of each skin, oldest first, one after the other in its
    input row; they enter the convolution as channels (tactile_corrector.py).
    """

    def __init__(
        self,
        grid_shape: tuple | None = (12, 6),
        epochs: int = 40,
        batch: int = 256,
        lr: float = 1e-3,
        seed: int = 0,
        skin_frames: int = 1,
    ) -> None:
        """Training settings; `seed` makes a fit repeatable."""
        self.grid_shape, self.epochs, self.batch, self.lr, self.seed = (
            None if grid_shape is None else tuple(grid_shape),
            epochs,
            batch,
            lr,
            seed,
        )
        self.skin_frames = int(skin_frames)

    def _net(self, motion_dim: int, taxels: int) -> Any:
        import torch.nn as nn

        if self.grid_shape is None:
            skin = nn.Sequential(nn.Linear(taxels, 16), nn.ReLU())
            return self._modules(skin, motion_dim)
        rows, cols = self.grid_shape
        skin = nn.Sequential(
            nn.Conv2d(self.skin_frames, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * ((rows + 1) // 2) * ((cols + 1) // 2), 16),
            nn.ReLU(),
        )
        return self._modules(skin, motion_dim)

    @staticmethod
    def _modules(skin: Any, motion_dim: int) -> Any:
        import torch.nn as nn

        head = nn.Sequential(
            nn.Linear(32 + motion_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU()
        )
        return nn.ModuleDict({"skin": skin, "head": head, "out": nn.Linear(64, 3)})

    def _tensors(self, inputs: dict) -> tuple:
        import torch

        n = len(inputs["motion"])
        shape = (n, self.skin_frames, *self.grid_shape) if self.grid_shape else (n, -1)
        grids = [
            torch.as_tensor(inputs[k] / self.tactile_scale, dtype=torch.float32).reshape(shape)
            for k in ("tactile_left", "tactile_right")
        ]
        motion = (inputs["motion"] - self.motion_mean) / self.motion_scale
        return grids[0], grids[1], torch.as_tensor(motion, dtype=torch.float32)

    def _forward(self, net: Any, left: Any, right: Any, motion: Any) -> Any:
        import torch

        feats = torch.cat([net["skin"](left), net["skin"](right), motion], dim=1)
        return net["out"](net["head"](feats))

    def fit(self, inputs: dict, target: np.ndarray) -> TactileEncoder:
        """Adam on the mean squared error of standardised forces."""
        import torch

        torch.manual_seed(self.seed)
        both = np.concatenate([inputs["tactile_left"], inputs["tactile_right"]])
        self.tactile_scale = float(both.std()) + 1e-9
        self.motion_mean = inputs["motion"].mean(0)
        self.motion_scale = inputs["motion"].std(0) + 1e-9
        self.target_mean, self.target_scale = target.mean(0), target.std(0) + 1e-9
        left, right, motion = self._tensors(inputs)
        y = torch.as_tensor((target - self.target_mean) / self.target_scale, dtype=torch.float32)
        self.net = self._net(motion.shape[1], inputs["tactile_left"].shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        gen = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(y), generator=gen).split(self.batch):
                loss = (
                    (self._forward(self.net, left[idx], right[idx], motion[idx]) - y[idx]) ** 2
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def predict(self, inputs: dict) -> np.ndarray:
        """[N, 3] forces."""
        import torch

        with torch.no_grad():
            out = self._forward(self.net, *self._tensors(inputs)).numpy().astype(np.float64)
        return out * self.target_scale + self.target_mean


def episode_folds(episode: np.ndarray, folds: int = 2) -> np.ndarray:
    """The fold of every frame: episodes in sorted order are dealt out 0, 1, 0, 1, ..."""
    order = {e: i % folds for i, e in enumerate(np.unique(episode))}
    return np.array([order[e] for e in episode])


def cross_fit(
    make_model: Any, inputs: dict, target: np.ndarray, episode: np.ndarray, folds: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Predict every frame with a model fitted on the OTHER folds' episodes.

    Returns (predictions [N, 3], fold of each frame).
    """
    fold = episode_folds(episode, folds)
    pred = np.zeros((len(target), 3))
    for f in range(folds):
        train, test = fold != f, fold == f
        model = make_model().fit({k: v[train] for k, v in inputs.items()}, target[train])
        pred[test] = model.predict({k: v[test] for k, v in inputs.items()})
    return pred, fold


def score(pred: np.ndarray, target: np.ndarray, contact: np.ndarray, stiffness: float) -> dict:
    """Error on contact and on free-motion frames: RMSE in N and in mm of label, and R²."""
    out = {}
    for name, mask in (("contact", contact), ("free", ~contact)):
        p, t = pred[mask], target[mask]
        if not len(t):
            out[name] = {"frames": 0}
            continue
        rmse = float(np.sqrt((np.linalg.norm(p - t, axis=1) ** 2).mean()))
        spread = float(((t - t.mean(0)) ** 2).sum())
        r2 = 1.0 - float(((p - t) ** 2).sum()) / spread if spread > 0 else None  # undefined
        out[name] = {
            "frames": int(mask.sum()),
            "rmse_n": rmse,
            "rmse_mm": rmse / stiffness * 1000.0,
            "r2": r2,
        }
    return out
