r"""A tactile corrector that adds the push to a UMI-style policy at run time (ROADMAP F8, online).

What it is: a small model that runs beside a policy trained on MEASURED poses
(the UMI-style label, which never pushes: HANDOFF §7, 0 % clicks) and adds the
push that policy cannot ask for. On every frame it reads the two skins (this
frame and the two before), the measured position of the two frames before, and
the policy's plan: the positions its chunk commands for this frame and the next
three. From them it predicts the force f̂ (TCP frame, N) the command should
hold one frame later, and the command becomes

    the policy's target + R f̂ / K       (K: the controller's stiffness)

crisp_gym/sim/button_rollout.py `--corrector` runs it so in simulation.

It is trained on demonstrations whose command IS known (robot teleoperation, or
the simulation), on causal inputs only: what exists at run time. In training
the plan is the dataset's own label (`action`, the measured pose one frame
later), which the policy was trained to output. The target is

    K R_t^T (command[t+1] − label[t])

because the rollout moves the command to the target over one frame: the
target is where the command should be at the next frame.

`--button` adds the button position the policy reads at t
(`observation.state.button_in_tcp`, TCP frame) to the inputs. `--shift-height-mm
LO HI` fits it also on `--shift-copies` copies of the data whose plan (the
label) and button are moved by one height d per episode, d uniform in [LO, HI]
mm (world z): what a policy that places the button too low or too high plans.
The target of a copy is computed from its moved label, so it drops by the push
that plan already makes, K R^T d. A corrector fitted only on recorded plans
adds its push on top of it (RUN_SHEETS sheet 20); the skins and the past stay
as recorded, which holds for a height shift (the same press, the same contact).

`--force-excess LO HI` fits it also on `--excess-copies` copies of the contact
frames (of every version above) whose skins are scaled, both skins and all
three frames by one gain per row, so that their total at t lands uniform in
[LO, HI] times the largest total of the training data, 1 <= LO <= HI: forces past
anything it was trained on. The target of a copy stays the frame's own, the
push the demonstration made there, so it learns to push less than it feels
when it feels more than the data ever held: it backs off. Only rows whose total
at t is at least EXCESS_MIN_SHARE of the largest are copied; copies at or under
the largest would contradict the recorded frames at the same force.

A corrector.json holding `felt_totals: {"largest_skin_total": L}` reads also the
felt total of both skins at t-2, t-1 and t over L, ending the motion block
(`with_felt_totals`; `Corrector.force` adds them): 1 at the largest total of its
training data, more past it, so one model can notice that it presses harder than
the data ever did. This command line does not fit such models yet.

At run time `Corrector(..., max_push_n=N)` (`button_rollout.py
--push-ceiling-n`) holds the size of f̂ to N, its direction kept; corrector.json
records the largest push of the recorded data, `largest_push_n`.

Why not the offline relabeller (relabel_command.py) run online: it reads the
force of THIS frame, and a command that only matches the force already there
never raises it (ROADMAP F8's trap). This target leads the force: while
pressing, the demonstrator's command runs ahead of the fingertip. The table
this prints scores, beside the corrector, "hold the push": the push of this
frame read without error (from the true command), the best a model that only
reads the force could do.

Runs on the GPU PC or any machine with numpy, pandas, pyarrow and torch.
Imports command_correction.py (the model) and, to read a dataset,
relabel_command.py, both beside this file. Tests:
tests/test_tactile_corrector.py.

    python crisp_gym/scripts/tactile_corrector.py \
        --dataset /workspace/datasets/sim_button_k400/lerobot \
        --heldout /workspace/datasets/sim_button_k400_heldout/lerobot \
        --stiffness 400 --output /workspace/correctors/button_k400

The dataset must hold the UMI label in `action` (as written, not a command
copy from swap_action_offline.py), the command (`extra.target_cartesian`) and
both skins (and, with `--button`, `observation.state.button_in_tcp`). The output
directory holds corrector.json (settings, scalers, scores) and model.pt (the
weights).

    python crisp_gym/scripts/tactile_corrector.py --button --shift-height-mm -10 5 \
        --dataset ... --heldout ... --stiffness 400 --output /workspace/correctors/button_k400_bs

    python crisp_gym/scripts/tactile_corrector.py --button --shift-height-mm -10 5 \
        --force-excess 1.1 4 --dataset ... --heldout ... --stiffness 400 \
        --output /workspace/correctors/button_k400_bse
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import command_correction as cc  # noqa: E402  (beside this file)

# Frames before t whose measured position enters, relative to t.
PAST = (-2, -1)
# The plan: the label (training) or the policy's target (run time) of frames t+h.
PLAN = (0, 1, 2, 3)
# Frames of each skin: t-2, t-1 and t.
SKIN_FRAMES = 3
GRID_SHAPE = (12, 6)
POSE_KEY = "observation.state.cartesian"
COMMAND_KEY = "extra.target_cartesian"
LABEL_KEY = "action"
TACTILE_KEYS = ("extra.tactile.left", "extra.tactile.right")
BUTTON_KEY = "observation.state.button_in_tcp"
SHIFT_COPIES = 4  # --shift-copies
EXCESS_COPIES = 1  # --excess-copies
# --force-excess copies only rows whose skins total at least this share of the largest
EXCESS_MIN_SHARE = 0.25


def shifted(episode: np.ndarray, k: int) -> np.ndarray:
    """For every row, the row of frame t+k, clamped to the row's episode."""
    out = np.arange(len(episode))
    for e in np.unique(episode):
        rows = np.flatnonzero(episode == e)
        out[rows] = rows[np.clip(np.arange(len(rows)) + k, 0, len(rows) - 1)]
    return out


def features(
    pos: np.ndarray,
    rot: np.ndarray,
    past: np.ndarray,
    plan: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    button: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The model's inputs, one row per frame; training and run time both build them here.

    pos [N, 3] and rot [N, 3, 3] are the measured pose at t; past [N, len(PAST), 3]
    and plan [N, len(PLAN), 3] are positions (base frame), made relative to pos
    in the TCP frame of t; left and right [N, SKIN_FRAMES, taxels], oldest first.
    `button` [N, 3], the button position the policy reads at t (TCP frame), ends
    the motion block when given.
    """
    pos, rot = np.asarray(pos, dtype=np.float64), np.asarray(rot, dtype=np.float64)
    blocks = [cc.to_tcp(rot, p - pos) for p in (*np.swapaxes(past, 0, 1), *np.swapaxes(plan, 0, 1))]
    if button is not None:
        blocks.append(np.asarray(button, dtype=np.float64).reshape(len(pos), 3))
    return {
        "motion": np.concatenate(blocks, axis=1),
        "tactile_left": np.asarray(left, dtype=np.float64).reshape(len(pos), -1),
        "tactile_right": np.asarray(right, dtype=np.float64).reshape(len(pos), -1),
    }


def with_felt_totals(inputs: dict[str, np.ndarray], largest: float) -> dict[str, np.ndarray]:
    """The inputs with the felt total of both skins at t-2, t-1 and t over `largest` ending the motion block.

    `largest` is the largest total of the training data (corrector.json's
    `felt_totals.largest_skin_total`): 1 there, more past anything trained on, so
    a model can notice that it presses harder than the data ever did. A new dict;
    the inputs given are left as they were.
    """
    if not largest > 0:
        raise ValueError(f"felt totals over the largest total {largest}: give a positive size")
    n = len(inputs["motion"])
    total = sum(
        np.asarray(inputs[key], dtype=np.float64).reshape(n, SKIN_FRAMES, -1).sum(axis=2)
        for key in ("tactile_left", "tactile_right")
    )
    return {**inputs, "motion": np.concatenate([inputs["motion"], total / largest], axis=1)}


def build_inputs(
    pos: np.ndarray,
    rot: np.ndarray,
    episode: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    label: np.ndarray,
    button: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The inputs of every frame of a dataset: `label` [N, 3] is the label's position.

    `button` [N, 3], when given, is read at t only.
    """
    past = np.stack([pos[shifted(episode, k)] for k in PAST], axis=1)
    plan = np.stack([label[shifted(episode, h)] for h in PLAN], axis=1)
    skins = [
        np.stack([s[shifted(episode, k)] for k in range(1 - SKIN_FRAMES, 1)], axis=1)
        for s in (left, right)
    ]
    return features(pos, rot, past, plan, *skins, button)


def shift_height(
    rot: np.ndarray,
    episode: np.ndarray,
    label: np.ndarray,
    button: np.ndarray | None,
    shift_mm: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
    """The label and the button reading moved by one height d per episode, d uniform in shift_mm.

    d is along the world's z (m in the result); the label moves by d, the button
    reading (TCP frame) by R^T d. A target computed from the moved label drops
    by K R^T d: the push the moved plan already makes.
    """
    lo, hi = shift_mm
    if lo > hi:
        raise ValueError(f"shift range {lo}..{hi} mm: the low end is above the high end")
    episodes, index = np.unique(episode, return_inverse=True)
    dz = rng.uniform(lo, hi, size=len(episodes))[index] / 1e3
    d = np.zeros((len(label), 3))
    d[:, 2] = dz
    moved = None if button is None else np.asarray(button) + cc.to_tcp(np.asarray(rot), d)
    return np.asarray(label) + d, moved


def skin_total(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The total of both skins, frame by frame: in the simulation, the contact force in N."""
    return np.asarray(left, dtype=np.float64).sum(axis=1) + np.asarray(right, dtype=np.float64).sum(
        axis=1
    )


def push_past_range(
    inputs: dict[str, np.ndarray],
    largest: float,
    excess: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Copies of the rows of `inputs` with their skins scaled past the training range.

    The rows copied are those whose skins at t total at least EXCESS_MIN_SHARE
    of `largest` (the largest total of the training data); each gets one gain,
    for both skins and all three frames, that brings its total at t to a level
    uniform in `excess` times `largest`. The motion block is kept. Returns the
    copies and the rows they came from (to take their targets).
    """
    lo, hi = excess
    if lo < 1.0 or lo > hi:
        raise ValueError(
            f"force excess {lo}..{hi}: give LO <= HI, both at or past 1 (the largest total "
            "of the training data)"
        )
    n = len(inputs["motion"])
    now = sum(
        np.asarray(inputs[key]).reshape(n, SKIN_FRAMES, -1)[:, -1].sum(axis=1)
        for key in ("tactile_left", "tactile_right")
    )
    rows = np.flatnonzero(now >= EXCESS_MIN_SHARE * largest)
    gain = rng.uniform(lo, hi, size=len(rows)) * largest / now[rows]
    copy = {key: np.asarray(value)[rows] for key, value in inputs.items()}
    for key in ("tactile_left", "tactile_right"):
        copy[key] = copy[key] * gain[:, None]
    return copy, rows


def training_set(
    f: dict,
    stiffness: float,
    button: bool = False,
    shift_mm: tuple[float, float] | None = None,
    copies: int = 0,
    seed: int = 0,
    excess: tuple[float, float] | None = None,
    excess_copies: int = EXCESS_COPIES,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Inputs and targets of the frames in `f`, then of its shifted and force-excess copies.

    `copies` copies are shifted in height (`shift_height`); then each version
    gets `excess_copies` force-excess copies (`push_past_range`). `f` holds pos,
    rot, episode, left, right, label, command (and button with `button`). The
    first rows are the data as recorded.
    """
    if button and f.get("button") is None:
        raise ValueError("button inputs asked for, but the frames have no button reading")
    if shift_mm is not None and shift_mm[0] > shift_mm[1]:
        raise ValueError(
            f"shift range {shift_mm[0]}..{shift_mm[1]} mm: the low end is above the high end"
        )
    rng = np.random.default_rng(seed)
    reading = f["button"] if button else None
    versions = [(f["label"], reading)]
    if shift_mm is not None:
        versions += [
            shift_height(f["rot"], f["episode"], f["label"], reading, shift_mm, rng)
            for _ in range(copies)
        ]
    parts = [
        build_inputs(f["pos"], f["rot"], f["episode"], f["left"], f["right"], label, b)
        for label, b in versions
    ]
    targets = [
        target_force(f["rot"], f["episode"], f["command"], label, stiffness)
        for label, _ in versions
    ]
    if excess is not None:
        largest = float(skin_total(f["left"], f["right"]).max())
        for part, target in list(zip(parts, targets)):
            for _ in range(excess_copies):
                copy, rows = push_past_range(part, largest, excess, rng)
                parts.append(copy)
                targets.append(target[rows])
    inputs = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    return inputs, np.concatenate(targets)


def target_force(
    rot: np.ndarray, episode: np.ndarray, command: np.ndarray, label: np.ndarray, stiffness: float
) -> np.ndarray:
    """K R_t^T (command[t+1] − label[t]), N; an episode's last frame uses its own command."""
    return stiffness * cc.to_tcp(rot, command[shifted(episode, 1)] - label)


def hold_force(
    pos: np.ndarray, rot: np.ndarray, command: np.ndarray, stiffness: float
) -> np.ndarray:
    """The push of frame t itself, K R_t^T (command[t] − pos[t]): holding it never raises it."""
    return cc.contact_force(pos, rot, command, stiffness)


def make_model(epochs: int = 40, seed: int = 0, grid_shape: tuple | None = GRID_SHAPE) -> Any:
    """The tactile encoder of command_correction.py, reading SKIN_FRAMES frames of each skin."""
    return cc.TactileEncoder(
        grid_shape=grid_shape, epochs=epochs, seed=seed, skin_frames=SKIN_FRAMES
    )


def save(model: Any, out: Path | str, meta: dict) -> None:
    """Write a fitted model to a NEW directory: corrector.json and model.pt."""
    import torch

    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new --output or delete it first")
    out.mkdir(parents=True)
    torch.save(model.net.state_dict(), out / "model.pt")
    first = next(iter(model.net["skin"].parameters()))
    taxels = None if model.grid_shape else int(first.shape[1])
    full = {
        **meta,
        "past": list(PAST),
        "plan": list(PLAN),
        "skin_frames": SKIN_FRAMES,
        "grid_shape": None if model.grid_shape is None else list(model.grid_shape),
        "taxels": taxels,
        "epochs": model.epochs,
        "seed": model.seed,
        "scalers": {
            "tactile_scale": model.tactile_scale,
            "motion_mean": np.asarray(model.motion_mean).tolist(),
            "motion_scale": np.asarray(model.motion_scale).tolist(),
            "target_mean": np.asarray(model.target_mean).tolist(),
            "target_scale": np.asarray(model.target_scale).tolist(),
        },
    }
    (out / "corrector.json").write_text(json.dumps(full, indent=2))


def load_model(path: Path | str) -> tuple[Any, dict]:
    """(model, corrector.json) of a directory `save` wrote."""
    import torch

    path = Path(path)
    meta = json.loads((path / "corrector.json").read_text())
    if (
        tuple(meta["past"]) != PAST
        or tuple(meta["plan"]) != PLAN
        or meta["skin_frames"] != SKIN_FRAMES
    ):
        raise ValueError(f"{path} was saved with other inputs than this tactile_corrector.py reads")
    grid = None if meta["grid_shape"] is None else tuple(meta["grid_shape"])
    model = make_model(epochs=meta["epochs"], seed=meta["seed"], grid_shape=grid)
    s = meta["scalers"]
    model.tactile_scale = float(s["tactile_scale"])
    for key in ("motion_mean", "motion_scale", "target_mean", "target_scale"):
        setattr(model, key, np.asarray(s[key], dtype=np.float64))
    taxels = meta["taxels"] or SKIN_FRAMES * GRID_SHAPE[0] * GRID_SHAPE[1]
    model.net = model._net(len(model.motion_mean), taxels)
    model.net.load_state_dict(torch.load(path / "model.pt", weights_only=True))
    model.net.eval()
    return model, meta


class Corrector:
    """The corrector at run time: call `offset` once per frame, `reset` at every new episode.

    It keeps the past it needs (positions, skins) itself; at an episode's start
    the missing frames repeat the first, as the training inputs do.
    """

    plan_frames = PLAN

    def __init__(self, model: Any, meta: dict, max_push_n: float | None = None) -> None:
        """`model` has predict(inputs) -> [N, 3] forces; `meta` holds at least the stiffness.

        `meta["button"]` says whether it reads the button position;
        `meta["felt_totals"]["largest_skin_total"]`, when there, that it reads the
        felt totals over it (`with_felt_totals`); `max_push_n`, when given, holds
        the size of f̂ to it (its direction kept).
        """
        if max_push_n is not None and max_push_n <= 0:
            raise ValueError(f"push ceiling {max_push_n} N: give a positive size, or none")
        self.model, self.meta, self.max_push_n = model, meta, max_push_n
        self.reads_button = bool(meta.get("button", False))
        felt = meta.get("felt_totals")
        self.felt_largest = None if felt is None else float(felt["largest_skin_total"])
        if self.felt_largest is not None and not self.felt_largest > 0:
            raise ValueError(
                f"felt totals over the largest total {self.felt_largest}: give a positive size"
            )
        self.reset()

    @classmethod
    def load(cls, path: Path | str, max_push_n: float | None = None) -> Corrector:
        """A corrector saved by `save` (this file's command line), with a ceiling if given."""
        return cls(*load_model(path), max_push_n=max_push_n)

    def reset(self) -> None:
        """Forget the past: the next frame starts an episode."""
        self._pos: list[np.ndarray] = []
        self._skins: list[tuple[np.ndarray, np.ndarray]] = []

    def force(
        self,
        pos: np.ndarray,
        rot: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        plan: np.ndarray,
        button: np.ndarray | None = None,
    ) -> np.ndarray:
        """f̂, TCP frame, N, from this frame's measured pose and skins and the policy's plan.

        `plan` [len(PLAN), 3] holds the positions the policy commands for frames
        t+h, h in PLAN (base frame); `button` the button position the policy reads
        (TCP frame), needed if the corrector was fitted with it, ignored if not.
        """
        if self.reads_button and button is None:
            raise ValueError("this corrector was fitted with the button position: pass `button`")
        pos = np.asarray(pos, dtype=np.float64)
        self._pos = [*self._pos, pos][-(1 - min(PAST)) :]
        self._skins = [*self._skins, (np.asarray(left), np.asarray(right))][-SKIN_FRAMES:]

        def at(seq: list, k: int) -> Any:  # frame t+k, clamped to the episode's start
            return seq[max(len(seq) - 1 + k, 0)]

        past = np.stack([at(self._pos, k) for k in PAST])
        skins = [
            np.stack([at(self._skins, k)[side] for k in range(1 - SKIN_FRAMES, 1)])
            for side in (0, 1)
        ]
        reading = np.asarray(button, dtype=np.float64)[None] if self.reads_button else None
        inputs = features(
            pos[None], np.asarray(rot)[None], past[None], np.asarray(plan)[None],
            skins[0][None], skins[1][None], reading,
        )  # fmt: skip
        if self.felt_largest is not None:
            inputs = with_felt_totals(inputs, self.felt_largest)
        force = np.asarray(self.model.predict(inputs), dtype=np.float64)[0]
        size = float(np.linalg.norm(force))
        if self.max_push_n is not None and size > self.max_push_n:
            force = force * (self.max_push_n / size)
        return force

    def offset(
        self,
        pos: np.ndarray,
        rot: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        plan: np.ndarray,
        stiffness: float,
        button: np.ndarray | None = None,
    ) -> np.ndarray:
        """R f̂ / K: what to add to the policy's commanded position (base frame, m)."""
        force = self.force(pos, rot, left, right, plan, button)
        return np.asarray(rot, dtype=np.float64) @ force / stiffness


# ---- training: the command line ----


def _read(root: Path, button: bool = False) -> dict:
    """Pose, skins, command and label (and the button reading) of every frame of a dataset."""
    from migrate_euler_delta_to_rot6d import load_info
    from relabel_command import read_frames

    from crisp_gym.util.rot6d import rot6d_to_mat

    features_ = load_info(root).get("features", {})
    for key in (POSE_KEY, COMMAND_KEY, LABEL_KEY, *TACTILE_KEYS, *([BUTTON_KEY] if button else [])):
        if key not in features_:
            raise KeyError(f"{root} has no '{key}' column")
    marker = root / "meta" / "action_repr.json"
    if marker.exists():
        source = json.loads(marker.read_text()).get("source")
        raise ValueError(
            f"{root}: its action was replaced by {source} (swap_action_offline.py); "
            "the corrector needs the UMI label, the dataset as written"
        )
    extra = (COMMAND_KEY, LABEL_KEY, *([BUTTON_KEY] if button else []))
    f, _, _ = read_frames(root, TACTILE_KEYS, extra)
    return {
        "button": f[BUTTON_KEY][:, :3] if button else None,
        "pos": f["cart"][:, :3],
        "rot": rot6d_to_mat(f["cart"][:, 3:9]),
        "episode": f["episode"],
        "left": f["left"],
        "right": f["right"],
        "command": f[COMMAND_KEY][:, :3],
        "label": f[LABEL_KEY][:, :3],
    }


def _scores(
    model: Any,
    f: dict,
    stiffness: float,
    button: bool,
    shift_mm: tuple | None = None,
    excess: tuple | None = None,
    largest: float | None = None,
) -> dict:
    """The scores of `f`, or of one copy of it (seed 1).

    With `shift_mm`, a copy shifted in height; with `excess`, a force-excess
    copy of its contact rows past `largest`, the training data's largest skin
    total.
    """
    if shift_mm is not None:
        rng = np.random.default_rng(1)
        label, reading = shift_height(
            f["rot"], f["episode"], f["label"], f["button"] if button else None, shift_mm, rng
        )
        f = {**f, "label": label, "button": reading}
    target = target_force(f["rot"], f["episode"], f["command"], f["label"], stiffness)
    contact = cc.contact_frames(f["left"], f["right"])
    inputs = build_inputs(
        f["pos"], f["rot"], f["episode"], f["left"], f["right"], f["label"],
        f["button"] if button else None,
    )  # fmt: skip
    hold = hold_force(f["pos"], f["rot"], f["command"], stiffness)
    if excess is not None:
        if largest is None:
            raise ValueError("scoring past the training range needs its largest skin total")
        inputs, rows = push_past_range(inputs, largest, excess, np.random.default_rng(1))
        target, hold, contact = target[rows], hold[rows], np.ones(len(rows), dtype=bool)
    return {
        "no correction": cc.score(np.zeros_like(target), target, contact, stiffness),
        "hold the push": cc.score(hold, target, contact, stiffness),
        "corrector": cc.score(model.predict(inputs), target, contact, stiffness),
    }


def table(scores: dict, title: str) -> str:
    """The scores of one dataset as text."""
    lines = [
        title,
        f"{'':18s}contact frames               free motion",
        f"{'':18s}RMSE N   in mm      R2      RMSE N   in mm      R2",
    ]
    for name, s in scores.items():
        row = f"{name:18s}"
        for part in ("contact", "free"):
            p = s[part]
            if not p.get("frames"):
                row += f"{'-':>6s}   {'-':>8s}   {'-':>5s}    "
                continue
            r2 = "  -  " if p["r2"] is None else f"{p['r2']:5.2f}"
            row += f"{p['rmse_n']:6.2f}   {p['rmse_mm']:8.1f}   {r2}    "
        lines.append(row.rstrip())
    return "\n".join(lines)


def train(
    dataset: Path | str,
    out: Path | str,
    stiffness: float,
    heldout: Path | str | None = None,
    epochs: int = 40,
    seed: int = 0,
    log: Callable[[str], None] = print,
    button: bool = False,
    shift_mm: tuple[float, float] | None = None,
    copies: int = SHIFT_COPIES,
    score_shift_mm: tuple[float, float] | None = None,
    excess: tuple[float, float] | None = None,
    excess_copies: int = EXCESS_COPIES,
) -> dict:
    """Fit on `dataset`, score on it and on `heldout`, save to `out`; returns corrector.json.

    `button`: read the button position too. `shift_mm`: also fit on `copies`
    copies shifted in height. `score_shift_mm` (default `shift_mm`): also score
    `heldout` with one copy shifted in that range. `excess`: also fit on
    `excess_copies` force-excess copies (`push_past_range`), and score `heldout`
    on one.
    """
    dataset, out = Path(dataset), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new --output or delete it first")
    f = _read(dataset, button)
    log(f"fit on {dataset}: {len(f['pos'])} frames, {len(np.unique(f['episode']))} episodes")
    inputs, target = training_set(
        f, stiffness, button, shift_mm, copies, seed, excess=excess, excess_copies=excess_copies
    )
    if shift_mm is not None:
        log(f"  and on {copies} copies shifted in height by {shift_mm[0]:g}..{shift_mm[1]:g} mm")
    largest = float(skin_total(f["left"], f["right"]).max())
    if excess is not None:
        log(
            f"  and on {excess_copies} force-excess copies of each, skins at "
            f"{excess[0]:g}..{excess[1]:g} x the largest total ({largest:.4g})"
        )
    recorded = target_force(f["rot"], f["episode"], f["command"], f["label"], stiffness)
    model = make_model(epochs=epochs, seed=seed).fit(inputs, target)
    scores = {"train": _scores(model, f, stiffness, button)}
    score_shift_mm = shift_mm if score_shift_mm is None else score_shift_mm
    if heldout is not None:
        held = _read(Path(heldout), button)
        scores["heldout"] = _scores(model, held, stiffness, button)
        if score_shift_mm is not None:
            scores["heldout, shifted in height"] = _scores(
                model, held, stiffness, button, score_shift_mm
            )
        if excess is not None:
            scores["heldout, past the training range"] = _scores(
                model, held, stiffness, button, excess=excess, largest=largest
            )
    meta = {
        "stiffness": float(stiffness),
        "dataset": str(dataset),
        "heldout": None if heldout is None else str(heldout),
        "target": "K R_t^T (command[t+1] - label[t]), TCP frame of t, N",
        "contact_threshold_n": cc.CONTACT_N,
        "button": button,
        "shift": None
        if shift_mm is None
        else {"axis": "z", "range_mm": list(shift_mm), "copies": copies, "seed": seed},
        "score_shift_mm": None if score_shift_mm is None else list(score_shift_mm),
        "largest_push_n": float(np.linalg.norm(recorded, axis=1).max()),
        "largest_skin_total": largest,
        "excess": None
        if excess is None
        else {
            "range": list(excess),
            "of": "the largest total of both skins in the training data",
            "min_share": EXCESS_MIN_SHARE,
            "copies": excess_copies,
            "seed": seed,
        },
        "scores": scores,
    }
    save(model, out, meta)
    return meta


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dataset", required=True, help="dataset root to fit on (command known)")
    p.add_argument("--heldout", help="dataset root to score on (other episodes, same kind)")
    p.add_argument(
        "--stiffness", type=float, required=True, help="controller stiffness of the data, N/m"
    )
    p.add_argument("--output", required=True, help="directory to write (must not exist)")
    p.add_argument("--epochs", type=int, default=40, help="training epochs (default 40)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--button",
        action="store_true",
        help=f"also read the button position the policy reads ({BUTTON_KEY})",
    )
    p.add_argument(
        "--shift-height-mm",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        help="also fit on copies whose plan and button are moved in height by one d per "
        "episode, uniform in [LO, HI] mm (world z, up); the target drops by K R^T d",
    )
    p.add_argument(
        "--shift-copies",
        type=int,
        default=SHIFT_COPIES,
        help=f"shifted copies with --shift-height-mm (default {SHIFT_COPIES})",
    )
    p.add_argument(
        "--score-shift-mm",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        help="also score the held-out data shifted in this range (default: --shift-height-mm)",
    )
    p.add_argument(
        "--force-excess",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        help="also fit on copies of the contact frames whose skins total LO..HI times the "
        "largest total of --dataset (1 <= LO <= HI), the target kept: it learns to push less "
        "than it feels past the training range",
    )
    p.add_argument(
        "--excess-copies",
        type=int,
        default=EXCESS_COPIES,
        help=f"force-excess copies of each version with --force-excess (default {EXCESS_COPIES})",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Fit, score and save; print the scores."""
    args = build_parser().parse_args(argv)
    try:
        meta = train(
            args.dataset, args.output, args.stiffness, args.heldout, args.epochs, args.seed,
            button=args.button,
            shift_mm=None if args.shift_height_mm is None else tuple(args.shift_height_mm),
            copies=args.shift_copies,
            score_shift_mm=None if args.score_shift_mm is None else tuple(args.score_shift_mm),
            excess=None if args.force_excess is None else tuple(args.force_excess),
            excess_copies=args.excess_copies,
        )  # fmt: skip
    except (FileExistsError, KeyError, ValueError) as e:
        print(f"tactile_corrector: {e}", file=sys.stderr)
        return 2
    for part, scores in meta["scores"].items():
        name = meta["dataset"] if part == "train" else meta["heldout"]
        print(table(scores, f"{part} ({name}), against K (command[t+1] - label[t]):"))
    print(f"Done: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
