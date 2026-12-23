"""Small press / no-press models on the two fingertip skins: p(press) from one frame.

What it is: four models, smallest first, that read one frame's two skins (72 +
72 raw counts, `extra.tactile.left` then `.right`, as the dataset stores them
and the robot reads them) on a log scale and give p(press): the summed counts
against one threshold (the baseline), logistic regression on the taxels, a
small dense network, and a small convolution on each pad's 6 x 12 grid
(press_events.COLUMNS, row by row). Fitting weighs press and no press alike;
the two networks train with each pad of each frame scaled by one random gain
(1/3 to 3), so a pad reading higher or lower in another episode changes
little. A model saves to and loads from JSON with its weights.
Runs on: any machine: the GPU PC to fit, the robot PC to read live (numpy).
Imports: numpy and crisp_gym.util.press_events (numpy only); no torch.
Tested by: tests/test_press_models.py. Used by crisp_gym/scripts/press_encoder.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from crisp_gym.util import press_events as pe

TAXELS = 72
INPUTS = 2 * TAXELS  # left pad, then right pad
GAIN = 3.0  # training scales each pad of a frame by 1/GAIN to GAIN, log-uniform
MODELS = ("sum", "logistic", "dense", "grid")
CHUNK = 8192  # frames per step when predicting


def features(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """[frames, 144]: log1p of the counts, left then right; negatives and non-finite as 0."""
    pads = []
    for side in (left, right):
        v = np.atleast_2d(np.asarray(side, dtype=np.float64))
        if v.shape[-1] != TAXELS:
            raise ValueError(f"a pad has {TAXELS} taxels, got {v.shape[-1]}")
        pads.append(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
    if len(pads[0]) != len(pads[1]):
        raise ValueError("left and right need the same number of frames")
    return np.log1p(np.clip(np.concatenate(pads, axis=1), 0.0, None))


def class_weights(y: np.ndarray) -> np.ndarray:
    """Per-frame weights, mean 1, giving press and no press half the weight each."""
    y = np.asarray(y, dtype=bool)
    n, pos = len(y), int(y.sum())
    if pos == 0 or pos == n:
        raise ValueError("need both press and no-press frames to fit")
    return np.where(y, n / (2 * pos), n / (2 * (n - pos)))


def augment(x: np.ndarray, rng: np.random.Generator, gain: float = GAIN) -> np.ndarray:
    """Each pad of each frame read `gain` times higher to lower: its counts times one factor."""
    if gain <= 1.0:
        return x
    g = np.exp(rng.uniform(-np.log(gain), np.log(gain), size=(len(x), 2, 1)))
    counts = np.expm1(x).reshape(len(x), 2, TAXELS) * g
    return np.log1p(counts).reshape(len(x), INPUTS)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -z))


def _bce(z: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted mean binary cross-entropy from logits."""
    return float(np.mean(w * (np.logaddexp(0.0, z) - y * z)))


class Model:
    """p(press) from features(); `params` holds the weights as numpy arrays."""

    name = ""

    def __init__(
        self,
        *,
        epochs: int = 30,
        seed: int = 0,
        l2: float = 1e-4,
        lr: float = 3e-3,
        batch: int = 256,
        gain: float = GAIN,
    ) -> None:
        """Fitting settings: the networks use all of them, the others only l2 (logistic)."""
        self.epochs, self.seed, self.l2, self.lr = epochs, seed, l2, lr
        self.batch, self.gain = batch, gain
        self.params: dict[str, np.ndarray] = {}

    def hyper(self) -> dict:
        """What load() needs besides the weights."""
        return {}

    def logit(self, x: np.ndarray) -> np.ndarray:
        """log(p / (1 - p)) per frame of features()."""
        raise NotImplementedError

    def prob(self, x: np.ndarray) -> np.ndarray:
        """p(press) per frame; press where it is over 0.5."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        parts = [_sigmoid(self.logit(x[i : i + CHUNK])) for i in range(0, len(x), CHUNK)]
        return np.concatenate(parts) if parts else np.zeros(0)


class SumThreshold(Model):
    """log1p of all 144 counts summed, against the threshold with the best balanced accuracy."""

    name = "sum"
    SHARP = 10.0  # p(press) per log unit from the threshold: 0.27 to 0.73 within 0.1

    @staticmethod
    def level(x: np.ndarray) -> np.ndarray:
        """log1p of the frame's summed counts, from features()."""
        return np.log1p(np.expm1(x).sum(axis=1))

    def fit(self, x: np.ndarray, y: np.ndarray) -> SumThreshold:
        """The threshold between two levels with the best balanced accuracy on (x, y)."""
        y = np.asarray(y, dtype=bool)
        class_weights(y)  # both classes present
        s = self.level(x)
        order = np.argsort(s, kind="stable")
        s, y = s[order], y[order]
        pos_before = np.r_[0, np.cumsum(y)]  # a threshold before sorted frame k calls k on
        neg_before = np.r_[0, np.cumsum(~y)]
        found = (pos_before[-1] - pos_before) / pos_before[-1]
        balanced = 0.5 * (found + neg_before / neg_before[-1])
        fits = np.r_[True, s[1:] > s[:-1], True]  # no threshold between equal levels
        k = int(np.argmax(np.where(fits, balanced, -np.inf)))
        lo = s[k - 1] if k > 0 else s[0] - 1.0
        hi = s[k] if k < len(s) else s[-1] + 1.0
        self.params = {"threshold": np.asarray(0.5 * (lo + hi))}
        return self

    def logit(self, x: np.ndarray) -> np.ndarray:
        """SHARP per log unit above the threshold."""
        return self.SHARP * (self.level(x) - self.params["threshold"])


class Logistic(Model):
    """Logistic regression on the 144 log counts: 145 weights, fitted by Newton's method."""

    name = "logistic"

    def __init__(self, *, l2: float = 1e-3, **kw: Any) -> None:
        """`l2` shrinks the 144 weights, not the bias."""
        super().__init__(l2=l2, **kw)

    def logit(self, x: np.ndarray) -> np.ndarray:
        """Weights times features plus the bias."""
        return x @ self.params["w"] + self.params["b"]

    def fit(self, x: np.ndarray, y: np.ndarray, iterations: int = 100) -> Logistic:
        """Damped Newton steps on the class-weighted cross-entropy until it stops falling."""
        w = class_weights(y)
        y = np.asarray(y, dtype=np.float64)
        n, d = x.shape
        a = np.c_[x, np.ones(n)]
        reg = np.r_[np.full(d, self.l2), 0.0]  # the bias is not shrunk

        def loss(th: np.ndarray) -> float:
            return _bce(a @ th, y, w) + 0.5 * float(np.sum(reg * th**2))

        theta, current = np.zeros(d + 1), loss(np.zeros(d + 1))
        for _ in range(iterations):
            p = _sigmoid(a @ theta)
            grad = a.T @ (w * (p - y)) / n + reg * theta
            hess = (a * (w * p * (1.0 - p))[:, None]).T @ a / n + np.diag(reg + 1e-12)
            step, t = np.linalg.solve(hess, grad), 1.0
            while (trial := loss(theta - t * step)) > current and t > 1e-6:
                t /= 2.0  # damped: never a step that raises the loss
            if trial > current:
                break
            theta, done = theta - t * step, current - trial < 1e-12
            current = trial
            if done:
                break
        self.params = {"w": theta[:d], "b": np.asarray(theta[d])}
        return self


class _Net(Model):
    """A network fitted by Adam on mini-batches, each pad's gain drawn anew per batch."""

    def init_params(self, n_in: int, rng: np.random.Generator) -> dict:
        """Starting weights for `n_in` inputs."""
        raise NotImplementedError

    def loss(self, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        """Weighted mean cross-entropy on (x, y) with frame weights `w`, plus the l2 term."""
        raise NotImplementedError

    def grads(self, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
        """The gradient of loss() for each entry of `params`."""
        raise NotImplementedError

    def fit(self, x: np.ndarray, y: np.ndarray) -> _Net:
        """Adam on shuffled mini-batches for `epochs` passes, from seeded starting weights."""
        rng = np.random.default_rng(self.seed)
        w = class_weights(y)
        y = np.asarray(y, dtype=np.float64)
        self.params = self.init_params(x.shape[1], rng)
        m1 = {k: np.zeros_like(v) for k, v in self.params.items()}
        m2 = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(x))
            for i in range(0, len(x), self.batch):
                b = order[i : i + self.batch]
                g = self.grads(augment(x[b], rng, self.gain), y[b], w[b])
                step += 1
                for k, value in self.params.items():
                    m1[k] = 0.9 * m1[k] + 0.1 * g[k]
                    m2[k] = 0.999 * m2[k] + 0.001 * g[k] ** 2
                    lead = m1[k] / (1.0 - 0.9**step)
                    value -= self.lr * lead / (np.sqrt(m2[k] / (1.0 - 0.999**step)) + 1e-8)
        return self


class Dense(_Net):
    """144 log counts -> `hidden` ReLU units -> p(press): 2,337 weights with 16."""

    name = "dense"

    def __init__(self, *, hidden: int = 16, **kw: Any) -> None:
        """`hidden` ReLU units; `kw`: Model's fitting settings."""
        super().__init__(**kw)
        self.hidden = int(hidden)

    def hyper(self) -> dict:
        """The hidden units."""
        return {"hidden": self.hidden}

    def init_params(self, n_in: int, rng: np.random.Generator) -> dict:
        """He-scaled first layer, zero biases."""
        return {
            "W1": rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, self.hidden)),
            "b1": np.zeros(self.hidden),
            "w2": rng.normal(0.0, np.sqrt(1.0 / self.hidden), self.hidden),
            "b2": np.zeros(()),
        }

    def _forward(self, x: np.ndarray) -> tuple:
        p = self.params
        pre = x @ p["W1"] + p["b1"]
        h = np.maximum(pre, 0.0)
        return pre, h, h @ p["w2"] + p["b2"]

    def logit(self, x: np.ndarray) -> np.ndarray:
        """The output unit before the sigmoid."""
        return self._forward(x)[2]

    def loss(self, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        """Cross-entropy plus l2 on the two weight layers."""
        p = self.params
        shrink = 0.5 * self.l2 * float(np.sum(p["W1"] ** 2) + np.sum(p["w2"] ** 2))
        return _bce(self.logit(x), np.asarray(y, dtype=np.float64), w) + shrink

    def grads(self, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
        """Backpropagation through the ReLU layer."""
        p = self.params
        pre, h, z = self._forward(x)
        dz = w * (_sigmoid(z) - np.asarray(y, dtype=np.float64)) / len(x)
        dpre = np.outer(dz, p["w2"]) * (pre > 0)
        return {
            "W1": x.T @ dpre + self.l2 * p["W1"],
            "b1": dpre.sum(axis=0),
            "w2": h.T @ dz + self.l2 * p["w2"],
            "b2": np.asarray(dz.sum()),
        }


def _neighbours(rows: int, columns: int) -> np.ndarray:
    """[taxels, 9]: each taxel's 3 x 3 neighbourhood as indices into the grid padded by 1."""
    i, j = np.divmod(np.arange(rows * columns), columns)
    di, dj = np.divmod(np.arange(9), 3)
    return (i[:, None] + di) * (columns + 2) + (j[:, None] + dj)


class Grid(_Net):
    """Each pad as its grid: 3 x 3 filters on both pads, ReLU, 2 x 2 mean pool, one weight each.

    The `filters` filters are shared by both pads; 369 weights with 8 filters on 6 x 12.
    """

    name = "grid"

    def __init__(
        self, *, filters: int = 8, columns: int = pe.COLUMNS, lr: float = 1e-2, **kw: Any
    ) -> None:
        """`filters` shared 3 x 3 filters on pads stored in rows of `columns`."""
        super().__init__(lr=lr, **kw)
        self.filters, self.columns = int(filters), int(columns)
        self.rows = TAXELS // self.columns
        if self.rows * self.columns != TAXELS or self.rows % 2 or self.columns % 2:
            raise ValueError(f"{TAXELS} taxels do not pool 2 x 2 in rows of {self.columns}")
        self._index = _neighbours(self.rows, self.columns)

    def hyper(self) -> dict:
        """The filters and the pads' row length."""
        return {"filters": self.filters, "columns": self.columns}

    def patches(self, x: np.ndarray) -> np.ndarray:
        """[frames, pads, taxels, 9]: what each filter output sees, zero beyond the edges."""
        grid = np.asarray(x, dtype=np.float64).reshape(len(x), 2, self.rows, self.columns)
        padded = np.pad(grid, ((0, 0), (0, 0), (1, 1), (1, 1))).reshape(len(x), 2, -1)
        return padded[:, :, self._index]

    def init_params(self, n_in: int, rng: np.random.Generator) -> dict:
        """He-scaled filters, zero biases."""
        pooled = 2 * (self.rows // 2) * (self.columns // 2) * self.filters
        return {
            "K": rng.normal(0.0, np.sqrt(2.0 / 9.0), (9, self.filters)),
            "k0": np.zeros(self.filters),
            "V": rng.normal(0.0, np.sqrt(1.0 / pooled), pooled),
            "c": np.zeros(()),
        }

    def _blocks(self, n: int) -> tuple:  # a pad's taxels as 2 x 2 blocks
        return (n, 2, self.rows // 2, 2, self.columns // 2, 2, self.filters)

    def _forward(self, x: np.ndarray) -> tuple:
        p, pt = self.params, self.patches(x)
        pre = pt @ p["K"] + p["k0"]  # [frames, pads, taxels, filters]
        pooled = np.maximum(pre, 0.0).reshape(self._blocks(len(x))).mean(axis=(3, 5))
        pooled = pooled.reshape(len(x), -1)
        return pt, pre, pooled, pooled @ p["V"] + p["c"]

    def logit(self, x: np.ndarray) -> np.ndarray:
        """The pooled filter outputs times their weights, plus the bias."""
        return self._forward(x)[3]

    def loss(self, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        """Cross-entropy plus l2 on the filters and the output weights."""
        p = self.params
        shrink = 0.5 * self.l2 * float(np.sum(p["K"] ** 2) + np.sum(p["V"] ** 2))
        return _bce(self.logit(x), np.asarray(y, dtype=np.float64), w) + shrink

    def grads(self, x: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
        """Backpropagation through the pool, the ReLU and the shared filters."""
        p, n = self.params, len(x)
        pt, pre, pooled, z = self._forward(x)
        dz = w * (_sigmoid(z) - np.asarray(y, dtype=np.float64)) / n
        shape = list(self._blocks(n))
        shape[3] = shape[5] = 1
        dpool = (np.outer(dz, p["V"]) / 4.0).reshape(shape)
        dpre = np.broadcast_to(dpool, self._blocks(n)).reshape(pre.shape) * (pre > 0)
        return {
            "K": pt.reshape(-1, 9).T @ dpre.reshape(-1, self.filters) + self.l2 * p["K"],
            "k0": dpre.sum(axis=(0, 1, 2)),
            "V": pooled.T @ dz + self.l2 * p["V"],
            "c": np.asarray(dz.sum()),
        }


KINDS = {"sum": SumThreshold, "logistic": Logistic, "dense": Dense, "grid": Grid}


def make(name: str, **kw: Any) -> Model:
    """A new model by name (MODELS); `kw`: epochs, seed, l2, lr, batch, gain, and its own."""
    if name not in KINDS:
        raise ValueError(f"unknown model {name!r}: one of {', '.join(MODELS)}")
    return KINDS[name](**kw)


def weights_count(model: Model) -> int:
    """How many numbers the model's weights hold."""
    return int(sum(np.size(v) for v in model.params.values()))


def save(model: Model, path: Path | str, extra: dict | None = None) -> None:
    """The model as JSON: what it reads, its weights, and `extra` (scores, settings)."""
    doc = {
        **(extra or {}),
        "model": model.name,
        "layout": [TAXELS // pe.COLUMNS, pe.COLUMNS],
        "inputs": "log1p(max(counts, 0)) of extra.tactile.left (72) then .right (72)",
        "output": "p(press); a press where it is over 0.5",
        "weights_count": weights_count(model),
        "hyper": model.hyper(),
        "params": {k: np.asarray(v).tolist() for k, v in model.params.items()},
    }
    Path(path).write_text(json.dumps(doc))


def load(path: Path | str) -> Model:
    """A model save() wrote, ready for prob()."""
    doc = json.loads(Path(path).read_text())
    model = make(doc["model"], **doc.get("hyper", {}))
    model.params = {k: np.asarray(v, dtype=np.float64) for k, v in doc["params"].items()}
    return model
