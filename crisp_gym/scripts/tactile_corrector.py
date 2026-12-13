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
both skins. The output directory holds corrector.json (settings, scalers,
scores) and model.pt (the weights).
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
) -> dict[str, np.ndarray]:
    """The model's inputs, one row per frame; training and run time both build them here.

    pos [N, 3] and rot [N, 3, 3] are the measured pose at t; past [N, len(PAST), 3]
    and plan [N, len(PLAN), 3] are positions (base frame), made relative to pos
    in the TCP frame of t; left and right [N, SKIN_FRAMES, taxels], oldest first.
    """
    pos, rot = np.asarray(pos, dtype=np.float64), np.asarray(rot, dtype=np.float64)
    blocks = [cc.to_tcp(rot, p - pos) for p in (*np.swapaxes(past, 0, 1), *np.swapaxes(plan, 0, 1))]
    return {
        "motion": np.concatenate(blocks, axis=1),
        "tactile_left": np.asarray(left, dtype=np.float64).reshape(len(pos), -1),
        "tactile_right": np.asarray(right, dtype=np.float64).reshape(len(pos), -1),
    }


def build_inputs(
    pos: np.ndarray,
    rot: np.ndarray,
    episode: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    label: np.ndarray,
) -> dict[str, np.ndarray]:
    """The inputs of every frame of a dataset: `label` [N, 3] is the label's position."""
    past = np.stack([pos[shifted(episode, k)] for k in PAST], axis=1)
    plan = np.stack([label[shifted(episode, h)] for h in PLAN], axis=1)
    skins = [
        np.stack([s[shifted(episode, k)] for k in range(1 - SKIN_FRAMES, 1)], axis=1)
        for s in (left, right)
    ]
    return features(pos, rot, past, plan, *skins)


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

    def __init__(self, model: Any, meta: dict) -> None:
        """`model` has predict(inputs) -> [N, 3] forces; `meta` holds at least the stiffness."""
        self.model, self.meta = model, meta
        self.reset()

    @classmethod
    def load(cls, path: Path | str) -> Corrector:
        """A corrector saved by `save` (this file's command line)."""
        return cls(*load_model(path))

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
    ) -> np.ndarray:
        """f̂, TCP frame, N, from this frame's measured pose and skins and the policy's plan.

        `plan` [len(PLAN), 3] holds the positions the policy commands for frames
        t+h, h in PLAN (base frame).
        """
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
        inputs = features(
            pos[None], np.asarray(rot)[None], past[None], np.asarray(plan)[None],
            skins[0][None], skins[1][None],
        )  # fmt: skip
        return np.asarray(self.model.predict(inputs), dtype=np.float64)[0]

    def offset(
        self,
        pos: np.ndarray,
        rot: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        plan: np.ndarray,
        stiffness: float,
    ) -> np.ndarray:
        """R f̂ / K: what to add to the policy's commanded position (base frame, m)."""
        return (
            np.asarray(rot, dtype=np.float64) @ self.force(pos, rot, left, right, plan) / stiffness
        )


# ---- training: the command line ----


def _read(root: Path) -> dict:
    """Pose, skins, command and label of every frame of a dataset."""
    from migrate_euler_delta_to_rot6d import load_info
    from relabel_command import read_frames

    from crisp_gym.util.rot6d import rot6d_to_mat

    features_ = load_info(root).get("features", {})
    for key in (POSE_KEY, COMMAND_KEY, LABEL_KEY, *TACTILE_KEYS):
        if key not in features_:
            raise KeyError(f"{root} has no '{key}' column")
    marker = root / "meta" / "action_repr.json"
    if marker.exists():
        source = json.loads(marker.read_text()).get("source")
        raise ValueError(
            f"{root}: its action was replaced by {source} (swap_action_offline.py); "
            "the corrector needs the UMI label, the dataset as written"
        )
    f, _, _ = read_frames(root, TACTILE_KEYS, (COMMAND_KEY, LABEL_KEY))
    return {
        "pos": f["cart"][:, :3],
        "rot": rot6d_to_mat(f["cart"][:, 3:9]),
        "episode": f["episode"],
        "left": f["left"],
        "right": f["right"],
        "command": f[COMMAND_KEY][:, :3],
        "label": f[LABEL_KEY][:, :3],
    }


def _scores(model: Any, f: dict, stiffness: float) -> dict:
    target = target_force(f["rot"], f["episode"], f["command"], f["label"], stiffness)
    contact = cc.contact_frames(f["left"], f["right"])
    inputs = build_inputs(f["pos"], f["rot"], f["episode"], f["left"], f["right"], f["label"])
    return {
        "no correction": cc.score(np.zeros_like(target), target, contact, stiffness),
        "hold the push": cc.score(
            hold_force(f["pos"], f["rot"], f["command"], stiffness), target, contact, stiffness
        ),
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
) -> dict:
    """Fit on `dataset`, score on it and on `heldout`, save to `out`; returns corrector.json."""
    dataset, out = Path(dataset), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new --output or delete it first")
    f = _read(dataset)
    log(f"fit on {dataset}: {len(f['pos'])} frames, {len(np.unique(f['episode']))} episodes")
    inputs = build_inputs(f["pos"], f["rot"], f["episode"], f["left"], f["right"], f["label"])
    target = target_force(f["rot"], f["episode"], f["command"], f["label"], stiffness)
    model = make_model(epochs=epochs, seed=seed).fit(inputs, target)
    scores = {"train": _scores(model, f, stiffness)}
    if heldout is not None:
        scores["heldout"] = _scores(model, _read(Path(heldout)), stiffness)
    meta = {
        "stiffness": float(stiffness),
        "dataset": str(dataset),
        "heldout": None if heldout is None else str(heldout),
        "target": "K R_t^T (command[t+1] - label[t]), TCP frame of t, N",
        "contact_threshold_n": cc.CONTACT_N,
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
    return p


def main(argv: list[str] | None = None) -> int:
    """Fit, score and save; print the scores."""
    args = build_parser().parse_args(argv)
    try:
        meta = train(
            args.dataset, args.output, args.stiffness, args.heldout, args.epochs, args.seed
        )
    except (FileExistsError, KeyError, ValueError) as e:
        print(f"tactile_corrector: {e}", file=sys.stderr)
        return 2
    for part, scores in meta["scores"].items():
        name = meta["heldout"] if part == "heldout" else meta["dataset"]
        print(table(scores, f"{part} ({name}), against K (command[t+1] - label[t]):"))
    print(f"Done: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
