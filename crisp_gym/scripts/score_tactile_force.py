r"""Do the skins carry the load the arm feels? Held-out scores on FR3 data (ROADMAP F8).

Runs on the GPU PC (numpy, pandas, scipy; torch for the two encoders). Imports
inspect_tactile.py, command_correction.py and, through them,
audit_command_residual.py beside it, and crisp_gym.util.rot6d from the clone.
Read-only. Tests: tests/test_score_tactile_force.py.

RUN_SHEETS sheet 13: on franka_electricbox the SUMMED skin reading tracks the
force the arm feels only weakly (+0.38), and 63 % of the readings carry no load
at all (grip, self-contact). A pull shears an object against the pads and may
shift WHERE they press while the sum barely changes, so the pattern might
still carry the load. This fits, cross-fitted by episode, models that predict
the push at the TCP (from the joint torques, each episode's rest removed:
inspect_tactile.arm_force) out of

    motion      the motion window alone (the arm's lag and dynamics, no skins)
    motion_net  the encoder's network with the skins blanked: the motion alone,
                non-linear; the control for `encoder` (RUN_SHEETS sheet 15)
    linear      + each skin's summed reading (ridge)
    encoder     + the grids, through a small convolution (assumes a row/column layout)
    taxels      + the raw taxels, through a dense layer (assumes no layout)

and scores each on held-out episodes per kind of frame: skin and arm both in
contact, skin only, arm only, neither. If `encoder` or `taxels` clearly beats
`motion_net` (the same network without the skins) on the `both` frames, and
predicts little load on the `skin only` frames, the skins carry the load and a
correction model can use them. The
readings are put on a log scale (log1p) first, unless --no-log: raw counts
span four orders of magnitude.

    python crisp_gym/crisp_gym/scripts/score_tactile_force.py \
        /workspace/datasets/franka_electricbox/lerobot --json scores.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import command_correction as cc  # noqa: E402  (beside this file)
import inspect_tactile as it  # noqa: E402

from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

MODELS = ("motion", "motion_net", "linear", "encoder", "taxels")
BLANK = {"motion": ("tactile_sum",), "motion_net": ("tactile_sum", "tactile_left", "tactile_right")}
KINDS = {"both": "both", "skin_only": "skin only", "arm_only": "arm only", "neither": "neither"}


def _make(name: str, epochs: int, tactile_shape: tuple, seed: int) -> object:
    if name in ("motion", "linear"):
        return cc.LinearModel()
    shape = tuple(tactile_shape) if name in ("encoder", "motion_net") else None
    return cc.TactileEncoder(grid_shape=shape, epochs=epochs, seed=seed)


def inputs_for(name: str, inputs: dict) -> dict:
    """The inputs model `name` sees: the skins zeroed for the motion-only models."""
    x = dict(inputs)
    for key in BLANK.get(name, ()):
        x[key] = np.zeros_like(x[key])
    return x


def _kind_score(pred: np.ndarray, true: np.ndarray) -> dict:
    out = {"frames": int(len(true))}
    if not len(true):
        return out
    spread = float(((true - true.mean(0)) ** 2).sum())
    out.update(
        rmse_n=float(np.sqrt((np.linalg.norm(pred - true, axis=1) ** 2).mean())),
        r2=1.0 - float(((pred - true) ** 2).sum()) / spread
        if len(true) > 2 and spread > 0
        else None,
        mean_true_n=float(np.linalg.norm(true, axis=1).mean()),
        mean_pred_n=float(np.linalg.norm(pred, axis=1).mean()),
    )
    return out


def score_dataset(
    root: Path | str,
    models: tuple = MODELS,
    folds: int = 2,
    epochs: int = 40,
    tactile_shape: tuple = (12, 6),
    log: bool = True,
    seed: int = 0,
) -> dict:
    """Held-out scores of each model, per kind of frame. Raises ValueError without torques."""
    root = Path(root)
    _, cols = it.read(root)
    force = it.arm_force(cols)
    if not force["present"]:
        raise ValueError(f"{root}: {force['why']}")
    left, right = (np.clip(cols[it.SKINS[s]], 0, None) for s in ("left", "right"))
    skin = (left.sum(1) > 0) | (right.sum(1) > 0)
    if log:
        left, right = np.log1p(left), np.log1p(right)
    pose, episode = cols[it.POSE_KEY], cols["episode"]
    inputs = cc.build_inputs(pose[:, :3], rot6d_to_mat(pose[:, 3:9]), episode, left, right)
    keep = force["good"]  # frames near a singularity have a noise-amplified force
    inputs = {k: v[keep] for k, v in inputs.items()}
    target, episode = force["push_tcp"][keep], episode[keep]
    skin, arm = skin[keep], force["arm"][keep]
    kinds = {"both": skin & arm, "skin_only": skin & ~arm, "arm_only": ~skin & arm}
    kinds["neither"] = ~skin & ~arm
    scores = {}
    for name in models:
        x = inputs_for(name, inputs)
        pred, _ = cc.cross_fit(
            lambda name=name: _make(name, epochs, tactile_shape, seed), x, target, episode, folds
        )
        scores[name] = {k: _kind_score(pred[m], target[m]) for k, m in kinds.items()}
    return {
        "name": root.parent.name if root.name == "lerobot" else root.name,
        "frames": int(keep.sum()),
        "left_out_near_singular": int((~keep).sum()),
        "share": {k: float(m.mean()) for k, m in kinds.items()},
        "log_readings": bool(log),
        "folds": int(folds),
        "scores": scores,
    }


def describe(r: dict) -> str:
    """A readable table of one report."""
    share = ", ".join(f"{KINDS[k]} {v:.1%}" for k, v in r["share"].items())
    lines = [
        f"== {r['name']}: {r['frames']} frames ({r['left_out_near_singular']} near a singularity "
        f"left out); {share}",
        f"   held-out episodes ({r['folds']}-fold), the push at the TCP from the joint torques; "
        f"readings {'log1p' if r['log_readings'] else 'raw'}",
        f"   {'':12s}{'both: R2':>10s} {'RMSE N':>8s}   {'skin only: mean |pred| / |true| N':>34s}"
        f"   {'arm only: R2':>13s} {'RMSE N':>8s}   {'neither: RMSE N':>15s}",
    ]

    def r2(d: dict) -> str:
        return "-" if d.get("r2") is None else f"{d['r2']:.2f}"

    def rmse(d: dict) -> str:
        return "-" if not d.get("frames") else f"{d['rmse_n']:.2f}"

    for name, s in r["scores"].items():
        b, so, ao, ne = s["both"], s["skin_only"], s["arm_only"], s["neither"]
        skin_only = f"{so['mean_pred_n']:.2f} / {so['mean_true_n']:.2f}" if so["frames"] else "-"
        lines.append(
            f"   {name:12s}{r2(b):>10s} {rmse(b):>8s}   {skin_only:>34s}"
            f"   {r2(ao):>13s} {rmse(ao):>8s}   {rmse(ne):>15s}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command line: see the module docstring."""
    p = argparse.ArgumentParser(
        description="Held-out scores of models predicting the arm's force (FR3 joint torques) "
        "from the motion and the skins: do the skins carry the load? (ROADMAP F8)"
    )
    p.add_argument("root", help="dataset root with extra.joints, extra.ext_torque and the skins")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40, help="training epochs of the encoders")
    p.add_argument("--tactile-shape", nargs=2, type=int, default=[12, 6], help="rows cols")
    p.add_argument("--no-log", action="store_true", help="use the raw readings, not log1p")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None, help="also write the report to this file")
    args = p.parse_args(argv)
    try:
        report = score_dataset(
            args.root,
            models=tuple(args.models),
            folds=args.folds,
            epochs=args.epochs,
            tactile_shape=tuple(args.tactile_shape),
            log=not args.no_log,
            seed=args.seed,
        )
    except ValueError as e:
        print(f"score_tactile_force: {e}", file=sys.stderr)
        return 2
    print(describe(report))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
