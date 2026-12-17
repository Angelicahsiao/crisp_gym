r"""Write a copy of a dataset with a PREDICTED command column (ROADMAP F8).

Runs on the GPU PC (numpy, pandas, pyarrow; torch only for `--model encoder`
or `best`). Imports command_correction.py and migrate_euler_delta_to_rot6d.py
beside it, and crisp_gym.util.rot6d from the clone. Tests:
tests/test_relabel_command.py.

Handheld data has no command, and a policy trained on its measured poses does
not push (HANDOFF §7, 2026-11-29: 0 % clicks against 72 % with the true
command). This fits the correction model of command_correction.py on a dataset
whose command IS known (extra.target_cartesian), from the inputs a handheld
device also has (the measured motion and both skins), and writes its estimate
of the command into a NEW column of a copy:

    extra.command_relabelled = measured position + R f̂ / K,  measured rotation

`action` and every other column stay as they are, and so does the source
(HANDOFF §1.2). The fit is CROSS-FITTED: episodes are split into folds, and
each fold is labelled by a model fitted on the others, so no episode's label
comes from a model that saw its command. That is what a handheld recording
would get. meta/command_relabel.json records the model, its inputs and its
held-out scores, next to the error of using no correction at all.

With `--fit-on ROBOT_DATASET` the model is fitted on that dataset instead and
labels --input, whose own command (if it has one) is never read: the shape of
the real use, robot teleoperation teaching the model, handheld data labelled.
The scores are then the robot data's held-out episodes; `--true-force-key
extra.contact_force` (simulation only) also scores the labelled data against
its true contact force. On data held differently from the robot (a stiffer
"hand", 2000 N/m, in simulation) the linear model transferred better than the
encoder (R² 0.92 against 0.80), though the encoder was better on held-out robot
episodes: pick `--model linear` there (HANDOFF §7).

Real skins read raw counts spanning four orders of magnitude (RUN_SHEETS
sheets 12–15): `--log-readings` clips them at 0 and puts them on a log scale
(log1p) before either model sees them, as score_tactile_force.py does; the
contact frames of the scores are still the raw readings above the threshold.
`score_tactile_force.py --target command` scores the same fit per kind of frame
against a motion-only baseline (RUN_SHEETS sheet 23).

On simulated data this tests the whole idea before any handheld data exists:
train a policy on the relabelled column and roll it out beside the models
trained on the measured pose and on the true command (RUN_SHEETS sheet 8).

    python crisp_gym/crisp_gym/scripts/relabel_command.py \
        --input /workspace/datasets/sim_button_k400/lerobot \
        --output /workspace/datasets/sim_button_k400_relabelled/lerobot --stiffness 400

    python crisp_gym/crisp_gym/scripts/swap_action_offline.py \
        --input /workspace/datasets/sim_button_k400_relabelled/lerobot \
        --output /workspace/datasets/sim_button_k400_relabelled_cmd/lerobot \
        --source extra.command_relabelled

    python crisp_gym/crisp_gym/scripts/relabel_command.py \
        --fit-on /workspace/datasets/sim_button_k400/lerobot \
        --input /workspace/datasets/sim_button_hand2000/lerobot \
        --output /workspace/datasets/sim_button_hand2000_relabelled/lerobot \
        --stiffness 400 --model linear --true-force-key extra.contact_force
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import command_correction as cc  # noqa: E402  (beside this file)
from migrate_euler_delta_to_rot6d import (  # noqa: E402
    _compute_stats,
    data_parquet_files,
    load_info,
)

from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

RELABEL_KEY = "extra.command_relabelled"
POSE_KEY = "observation.state.cartesian"
COMMAND_KEY = "extra.target_cartesian"
TACTILE_KEYS = ("extra.tactile.left", "extra.tactile.right")
MODELS = ("linear", "encoder", "best")
LABEL_NAMES = ["x", "y", "z"] + [f"rot6d_{i}" for i in range(6)]


def _stack(series: pd.Series) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in series])


def _check(info: dict, keys: tuple, what: str) -> None:
    features = info.get("features", {})
    for key in keys:
        if key not in features:
            raise KeyError(f"{what} has no '{key}' column; it needs {', '.join(keys)}")


def read_frames(
    root: Path, tactile_keys: tuple, extra_keys: tuple = ()
) -> tuple[dict, list[Path], list[int]]:
    """Every frame's pose ("cart"), skins ("left", "right"), episode and `extra_keys`.

    Also returns the files they came from and each file's frame count.
    """
    files = data_parquet_files(root)
    names = ("cart", "left", "right", *extra_keys)
    columns = (POSE_KEY, *tactile_keys, *extra_keys)
    parts: dict[str, list] = {n: [] for n in (*names, "episode")}
    lengths = []
    for pf in files:
        df = pd.read_parquet(pf, columns=[*columns, "episode_index"])
        for name, column in zip(names, columns, strict=True):
            parts[name].append(_stack(df[column]))
        parts["episode"].append(df["episode_index"].to_numpy())
        lengths.append(len(df))
    return {k: np.concatenate(v) for k, v in parts.items()}, files, lengths


def _prepare(f: dict, log_readings: bool = False) -> tuple:
    """(position, rotation, model inputs, contact frames) of frames from read_frames.

    `log_readings`: the models see log1p of the readings clipped at 0; the
    contact frames are always those of the raw readings.
    """
    pos, rot = f["cart"][:, :3], rot6d_to_mat(f["cart"][:, 3:9])
    left, right = f["left"], f["right"]
    if log_readings:
        left, right = np.log1p(np.clip(left, 0, None)), np.log1p(np.clip(right, 0, None))
    inputs = cc.build_inputs(pos, rot, f["episode"], left, right)
    return pos, rot, inputs, cc.contact_frames(f["left"], f["right"])


def _make(name: str, encoder_kwargs: dict) -> object:
    return cc.LinearModel() if name == "linear" else cc.TactileEncoder(**encoder_kwargs)


def _fit_and_score(
    name: str,
    inputs: dict,
    target: np.ndarray,
    episode: np.ndarray,
    contact: np.ndarray,
    stiffness: float,
    folds: int,
    encoder_kwargs: dict,
) -> tuple[np.ndarray, dict]:
    pred, _ = cc.cross_fit(lambda: _make(name, encoder_kwargs), inputs, target, episode, folds)
    return pred, cc.score(pred, target, contact, stiffness)


def relabel_dataset(
    src: Path | str,
    out: Path | str,
    stiffness: float,
    model: str = "best",
    folds: int = 2,
    tactile_keys: tuple = TACTILE_KEYS,
    tactile_shape: tuple = (12, 6),
    epochs: int = 40,
    seed: int = 0,
    fit_on: Path | str | None = None,
    true_force_key: str | None = None,
    log: Callable[[str], None] = print,
    log_readings: bool = False,
) -> dict:
    """Fit, score, write the copy; returns what meta/command_relabel.json holds.

    Without `fit_on` the model is fitted on `src` itself, cross-fitted. With it,
    it is fitted on `fit_on` (command known) and labels `src`, whose command is
    never read. The scores are always on held-out episodes of the data fitted
    on. `true_force_key` (simulation only) also scores the labels of `src`
    against the true contact force on the fingertips.
    """
    src, out, tactile_keys = Path(src), Path(out), tuple(tactile_keys)
    fit_root = src if fit_on is None else Path(fit_on)
    truth = (true_force_key,) if true_force_key else ()
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new --output or delete it first")
    info = load_info(src)
    _check(load_info(fit_root), (POSE_KEY, COMMAND_KEY, *tactile_keys), f"{fit_root}")
    _check(info, (POSE_KEY, *tactile_keys, *truth), f"{src}")

    extra = (COMMAND_KEY, *truth) if fit_on is None else (COMMAND_KEY,)
    a, files, lengths = read_frames(fit_root, tactile_keys, extra)
    pos, rot, inputs, contact = _prepare(a, log_readings)
    target = cc.contact_force(pos, rot, a[COMMAND_KEY][:, :3], stiffness)
    log(f"fit on {fit_root}: {len(target)} frames, {len(np.unique(a['episode']))} episodes")

    names = ["linear", "encoder"] if model == "best" else [model]
    encoder_kwargs = {"grid_shape": tuple(tactile_shape), "epochs": epochs, "seed": seed}
    scores = {"measured": cc.score(np.zeros_like(target), target, contact, stiffness)}
    preds = {}
    for name in names:
        log(f"fitting the {name} model, {folds}-fold cross-fitted ...")
        preds[name], scores[name] = _fit_and_score(
            name, inputs, target, a["episode"], contact, stiffness, folds, encoder_kwargs
        )
    chosen = min(names, key=lambda n: scores[n]["contact"]["rmse_n"])

    b, pred = a, preds[chosen]
    if fit_on is not None:
        b, files, lengths = read_frames(src, tactile_keys, truth)
        log(f"fitting the {chosen} model on all of it, labelling {src} ...")
        model_ = _make(chosen, encoder_kwargs).fit(inputs, target)
        pos, rot, inputs, contact = _prepare(b, log_readings)
        pred = model_.predict(inputs)

    label = np.c_[cc.relabel_positions(pos, rot, pred, stiffness), b["cart"][:, 3:9]]
    meta = {
        "column": RELABEL_KEY,
        "model": chosen,
        "compared": names,
        "stiffness": float(stiffness),
        "folds": int(folds),
        "window": list(cc.WINDOW),
        "contact_threshold_n": cc.CONTACT_N,
        "log_readings": bool(log_readings),
        "inputs": {"pose": POSE_KEY, "tactile": list(tactile_keys), "target": COMMAND_KEY},
        "label": "measured position + R f / stiffness, measured rotation",
        "fit_on": None if fit_on is None else str(fit_root),
        "scores": scores,
        "source": str(src),
    }
    if true_force_key:
        # Contact frames only: in free motion the robot's push is its lag, which a
        # contact force does not hold. In contact the push also carries the arm's
        # own acceleration and damping, ~1 N on the robot data itself.
        true = cc.to_tcp(rot, -b[true_force_key])  # the push that balances the contact
        meta["true_force_key"] = true_force_key
        meta["scores_vs_true_force"] = {
            name: {"contact": cc.score(p_, true, contact, stiffness)["contact"]}
            for name, p_ in (("measured", np.zeros_like(true)), (chosen, pred))
        }
    _write_copy(src, out, files, lengths, label.astype(np.float32), b["episode"], info, meta)
    return meta


def _write_copy(
    src: Path,
    out: Path,
    files: list[Path],
    lengths: list[int],
    label: np.ndarray,
    episode: np.ndarray,
    info: dict,
    meta: dict,
) -> None:
    shutil.copytree(src, out)
    start = 0
    for pf, n in zip(files, lengths, strict=True):
        target = out / pf.relative_to(src)
        df = pd.read_parquet(target)
        df[RELABEL_KEY] = list(label[start : start + n])
        df.to_parquet(target, index=False)
        start += n

    like = COMMAND_KEY if COMMAND_KEY in info["features"] else POSE_KEY  # handheld: no command
    feature = dict(info["features"][like])
    feature["names"] = [f"relabelled_{n}" for n in LABEL_NAMES]
    info["features"][RELABEL_KEY] = feature
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=4))

    stats_path = out / "meta" / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        names = list(stats.get(like, {})) or ["min", "max", "mean", "std", "count"]
        computed = _compute_stats(label, names)
        stats[RELABEL_KEY] = {
            n: np.asarray(v).tolist() for n, v in computed.items() if v is not None
        }
        stats_path.write_text(json.dumps(stats, indent=4))
    _add_episode_stats(out, label, episode, like)
    (out / "meta" / "command_relabel.json").write_text(json.dumps(meta, indent=2))


def _add_episode_stats(out: Path, label: np.ndarray, episode: np.ndarray, like: str) -> None:
    """v3.0: per-episode `stats/<column>/<stat>` cells, shaped like those of column `like`."""
    ref = f"stats/{like}/"
    for ef in sorted((out / "meta" / "episodes").rglob("*.parquet")):
        df = pd.read_parquet(ef)
        names = [c[len(ref) :] for c in df.columns if c.startswith(ref)]
        if not names:
            continue
        cells: dict[str, list] = {n: [] for n in names}
        for i, e in enumerate(df["episode_index"].to_numpy()):
            values = label[episode == e]
            computed = _compute_stats(values, names)
            for n in names:
                like = np.asarray(df[ref + n].iloc[i])
                value = np.full(like.shape, len(values)) if n == "count" else computed[n]
                cells[n].append(np.asarray(value).reshape(like.shape).astype(like.dtype))
        for n in names:
            df[f"stats/{RELABEL_KEY}/{n}"] = cells[n]
        df.to_parquet(ef, index=False)


def _rows(scores: dict) -> list[str]:
    lines = [
        f"{'':26s}contact frames               free motion",
        f"{'':26s}RMSE N   label mm   R2      RMSE N   label mm   R2",
    ]
    for name, s in scores.items():
        row = f"{name + (' (no correction)' if name == 'measured' else ''):26s}"
        for part in ("contact", "free"):
            p = s.get(part, {})
            if not p.get("frames"):
                row += f"{'-':>6s}   {'-':>8s}   {'-':>5s}    "
                continue
            r2 = "  -  " if p.get("r2") is None else f"{p['r2']:5.2f}"
            row += f"{p['rmse_n']:6.2f}   {p['rmse_mm']:8.1f}   {r2}    "
        lines.append(row.rstrip())
    return lines


def _table(meta: dict) -> str:
    fitted = meta["fit_on"] or meta["source"]
    lines = [f"held-out episodes of {fitted} (against its command):", *_rows(meta["scores"])]
    if "scores_vs_true_force" in meta:
        lines += [
            f"{meta['source']}, labelled, against its true contact force "
            f"({meta['true_force_key']}; contact frames only):",
            *_rows(meta["scores_vs_true_force"]),
        ]
    lines.append(f"-> {meta['column']} written from the {meta['model']} model")
    return "\n".join(lines)


def main() -> int:
    """Command line: see the module docstring."""
    p = argparse.ArgumentParser(
        description="Write a copy of a LeRobot dataset with extra.command_relabelled: the "
        "command predicted from measured motion and tactile, cross-fitted (ROADMAP F8)."
    )
    p.add_argument(
        "--input",
        required=True,
        help="dataset root to label (its command is known unless --fit-on)",
    )
    p.add_argument("--output", required=True, help="root of the copy (must not exist)")
    p.add_argument(
        "--stiffness", type=float, required=True, help="controller stiffness of the data, N/m"
    )
    p.add_argument("--model", choices=MODELS, default="best", help="best: the lower contact error")
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--tactile-keys", nargs=2, default=list(TACTILE_KEYS))
    p.add_argument("--tactile-shape", nargs=2, type=int, default=[12, 6], help="rows cols")
    p.add_argument("--epochs", type=int, default=40, help="training epochs of the encoder")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--log-readings",
        action="store_true",
        help="real skins: clip the readings at 0 and put them on a log scale (log1p) first",
    )
    p.add_argument(
        "--fit-on",
        default=None,
        help="fit on THIS dataset (command known) and label --input, whose command is never read",
    )
    p.add_argument(
        "--true-force-key",
        default=None,
        help="simulation only: score the labels of --input against this true contact force column",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    try:
        meta = relabel_dataset(
            args.input,
            args.output,
            args.stiffness,
            model=args.model,
            folds=args.folds,
            tactile_keys=tuple(args.tactile_keys),
            tactile_shape=tuple(args.tactile_shape),
            epochs=args.epochs,
            seed=args.seed,
            fit_on=args.fit_on,
            true_force_key=args.true_force_key,
            log_readings=args.log_readings,
        )
    except (FileExistsError, KeyError, ValueError) as e:
        print(f"relabel_command: {e}", file=sys.stderr)
        return 2
    print(_table(meta))
    print(f"Done: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
