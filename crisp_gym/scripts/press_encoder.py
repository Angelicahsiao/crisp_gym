"""Can a small model tell from the skins alone when the fingertips press? Scored on unseen episodes.

What it is: reads a Franka LeRobot dataset with joint torques (franka_electricbox)
and labels every frame from the arm alone: a press is a frame inside one of
the arm's presses as latch_presses.py finds them (the gripper closed, the arm
feeling contact, the push along the fingertips over `--push-n` and reaching
`--press-n`); every other frame is no press. Then fits the small models of
crisp_gym/util/press_models.py, which read only the frame's two skins as
stored (72 + 72 counts, on a log scale): the summed counts against a
threshold, logistic regression, a dense network, a convolution on each 6 x 12
pad. Each is scored on episodes it never saw: in `--folds` groups of episodes
(each episode scored once, by a model fitted on the others), and fitted on
the episodes before `--test-from`, scored on the rest. One pooled table per
split, nothing per episode: press frames found, false alarms where the skins
read but nobody pushes and where they read nothing, balanced accuracy,
presses with no frame found. `--save` refits one model on every episode and
writes it with its scores, for the robot to read live (numpy only).
Runs on: the original GPU PC, or any machine with the dataset; about 5 minutes
for 50,000 frames, most of it the grid model. No torch.
Imports: numpy, pandas; inspect_tactile and latch_presses (beside this
file); crisp_gym.util.press_events and press_models.
Tested by: tests/test_press_encoder.py (the models: tests/test_press_models.py).

    python crisp_gym/crisp_gym/scripts/press_encoder.py \
        /workspace/datasets/franka_electricbox/lerobot \
        --json press_encoder_report.json --save press_encoder.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import inspect_tactile as it  # noqa: E402 - beside this file
import latch_presses as lp  # noqa: E402 - beside this file

from crisp_gym.util import press_events as pe  # noqa: E402
from crisp_gym.util import press_models as pm  # noqa: E402

LATER_AT = 0.7  # the later episodes start this far into the sorted episodes


def touched(
    left: np.ndarray, right: np.ndarray, fps: float, args: argparse.Namespace
) -> np.ndarray:
    """An episode's frames whose Both (reading - zero, both pads) is over the contact threshold.

    The threshold: max(--min-counts, --noise-k x Both's noise over the first --zero-s).
    """
    first = max(1, int(round(args.zero_s * fps)))
    both = np.zeros(len(left))
    for pad in (left, right):
        pad = np.nan_to_num(pad)
        zero, _ = pe.zero_and_noise(pad[:first])
        both += (pad - zero).sum(axis=1)
    return both > max(args.min_counts, args.noise_k * float(both[:first].std()))


def labels(cols: dict, fps: float, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, list]:
    """Per frame press (inside an arm press) and touch (the skins read); the presses' rows.

    The presses are [start, end) row ranges into `cols`.
    """
    force = it.arm_force(cols)
    if not force["present"]:
        raise SystemExit(f"the labels need the arm's push: {force['why']}")
    n = len(cols["episode"])
    gripper = cols.get(it.GRIPPER_KEY)
    closed = None if gripper is None else it._closed(gripper[:, 0])
    felt = (np.ones(n, bool) if closed is None else closed) & force["arm"] & force["good"]
    push = force["push_tcp"][:, 2]
    left, right = cols[it.SKINS["left"]], cols[it.SKINS["right"]]
    press, touch, spans = np.zeros(n, bool), np.zeros(n, bool), []
    for ep in np.unique(cols["episode"]).tolist():
        rows = np.flatnonzero(cols["episode"] == ep)
        found = pe.arm_presses(
            felt[rows],
            push[rows],
            fps,
            low_n=args.push_n,
            high_n=args.press_n,
            merge_s=args.merge_s,
            min_s=args.min_s,
        )
        for s, e in found:
            press[rows[s:e]] = True
            spans.append((int(rows[s]), int(rows[e - 1]) + 1))
        touch[rows] = touched(left[rows], right[rows], fps, args)
    return press, touch, spans


def fold_of(episodes: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Each frame's fold: whole episodes, shuffled with `seed`, dealt round the folds."""
    eps = np.unique(episodes)
    fold = np.empty(len(eps), dtype=int)
    fold[np.random.default_rng(seed).permutation(len(eps))] = np.arange(len(eps)) % folds
    return fold[np.searchsorted(eps, episodes)]


def later_of(episodes: np.ndarray, test_from: int | None) -> tuple[np.ndarray, int]:
    """1 on the frames of episodes from `test_from` (default: the one 70 % in), else 0."""
    eps = np.unique(episodes)
    if test_from is None:
        test_from = int(eps[int(LATER_AT * len(eps))])
    later = (episodes >= test_from).astype(int)
    if later.all() or not later.any():
        raise SystemExit(f"--test-from {test_from} leaves no earlier or no later episode")
    return later, int(test_from)


def held_out(
    x: np.ndarray,
    y: np.ndarray,
    group: np.ndarray,
    scored: Iterable[int],
    factory: Callable[[], pm.Model],
) -> tuple[np.ndarray, pm.Model | None]:
    """p(press) on each group in `scored`, from a model fitted on every other group.

    NaN on the frames not scored; also returns the last model fitted.
    """
    p, model = np.full(len(x), np.nan), None
    for g in scored:
        test = group == g
        model = factory().fit(x[~test], y[~test])
        p[test] = model.prob(x[test])
    return p, model


def _rate(called: np.ndarray, mask: np.ndarray) -> float | None:
    return float(called[mask].mean()) if mask.any() else None


def score(p: np.ndarray, press: np.ndarray, touch: np.ndarray, spans: list) -> dict:
    """Pooled over the frames scored (p not NaN): found, false alarms, balanced, missed.

    found: press frames called a press; alarm_touch / alarm_none: frames with no
    press called one where the skins read / read nothing; balanced accuracy; and
    the presses with no frame called.
    """
    press, touch = np.asarray(press, bool), np.asarray(touch, bool)
    scored = ~np.isnan(p)
    called = scored & (np.nan_to_num(p) > 0.5)
    kinds = {"press": press, "touch": ~press & touch, "none": ~press & ~touch}
    out = {f"{k}_frames": int((m & scored).sum()) for k, m in kinds.items()}
    out["found"] = _rate(called, press & scored)
    out["alarm_touch"] = _rate(called, kinds["touch"] & scored)
    out["alarm_none"] = _rate(called, kinds["none"] & scored)
    alarm = _rate(called, ~press & scored)
    both = out["found"] is not None and alarm is not None
    out["balanced"] = 0.5 * (out["found"] + 1.0 - alarm) if both else None
    inside = [(s, e) for s, e in spans if scored[s]]
    out["presses"] = len(inside)
    out["missed"] = sum(1 for s, e in inside if not called[s:e].any())
    return out


def _factory(name: str, args: argparse.Namespace) -> Callable[[], pm.Model]:
    def make() -> pm.Model:
        return pm.make(name, epochs=args.epochs, seed=args.seed, gain=args.gain)

    return make


def _splits(episodes: np.ndarray, args: argparse.Namespace) -> dict:
    folds = min(args.folds, len(np.unique(episodes)))
    if folds < 2:
        raise SystemExit("need at least 2 episodes to score on unseen ones")
    later, test_from = later_of(episodes, args.test_from)
    eps = np.unique(episodes)
    return {
        "folds": {"group": fold_of(episodes, folds, args.seed), "scored": range(folds)},
        "later": {"group": later, "scored": [1], "test_from": test_from},
        "info": {
            "folds": folds,
            "train_episodes": int((eps < test_from).sum()),
            "test_episodes": int((eps >= test_from).sum()),
        },
    }


def _label_summary(press: np.ndarray, touch: np.ndarray, spans: list, cols: dict, bad: int) -> dict:
    n = len(press)
    return {
        "presses": len(spans),
        "episodes_with_press": len({int(cols["episode"][s]) for s, _ in spans}),
        "press": int(press.sum()),
        "touch_no_press": int((~press & touch).sum()),
        "no_touch": int((~press & ~touch).sum()),
        "press_unread": int((press & ~touch).sum()),
        "frames": n,
        "nonfinite_frames": bad,
    }


def run(root: Path, args: argparse.Namespace) -> dict:
    """Every model's pooled scores on both splits, and the best over the folds."""
    info, cols = lp.read_frames(root, args.episodes)
    fps = float(info.get("fps") or 15)
    press, touch, spans = labels(cols, fps, args)
    left, right = cols[it.SKINS["left"]], cols[it.SKINS["right"]]
    bad = int((~np.isfinite(left).all(1) | ~np.isfinite(right).all(1)).sum())
    x = pm.features(left, right)
    episodes = cols["episode"]
    splits = _splits(episodes, args)
    result = {
        "dataset": str(root),
        "fps": fps,
        "episodes": int(len(np.unique(episodes))),
        "labels": _label_summary(press, touch, spans, cols, bad),
        "folds": {"folds": splits["info"]["folds"], "rows": {}},
        "later": {k: v for k, v in splits["info"].items() if k != "folds"},
    }
    result["later"].update(test_from=splits["later"]["test_from"], rows={})
    for name in args.models:
        for split in ("folds", "later"):
            print(f"fitting {name} on the {split} split", file=sys.stderr, flush=True)
            sp = splits[split]
            p, model = held_out(x, press, sp["group"], sp["scored"], _factory(name, args))
            row = {"weights": pm.weights_count(model), **score(p, press, touch, spans)}
            result[split]["rows"][name] = row
    rows = result["folds"]["rows"]
    result["best"] = max(rows, key=lambda m: rows[m]["balanced"] or 0.0)
    paths = ("dataset", "json", "save")
    result["settings"] = {k: v for k, v in vars(args).items() if k not in paths}
    if args.save:
        name = args.keep or result["best"]
        model = _factory(name, args)().fit(x, press)
        args.save.parent.mkdir(parents=True, exist_ok=True)
        scores = {split: result[split]["rows"].get(name) for split in ("folds", "later")}
        extra = {"dataset": str(root), "scores": scores, "labels": result["labels"]}
        pm.save(model, args.save, extra={**extra, "settings": result["settings"]})
        result["saved"] = {"model": name, "path": str(args.save)}
    return result


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.1f} %"


def _table(rows: dict) -> list[str]:
    head = (
        f"  {'model':9s}{'weights':>8s}{'found':>9s}{'alarm: touch':>14s}{'alarm: none':>13s}"
        f"{'balanced':>10s}  presses missed"
    )
    lines = [head]
    for name, r in rows.items():
        bal = "-" if r["balanced"] is None else f"{r['balanced']:.2f}"
        lines.append(
            f"  {name:9s}{r['weights']:8,d}{_pct(r['found']):>9s}{_pct(r['alarm_touch']):>14s}"
            f"{_pct(r['alarm_none']):>13s}{bal:>10s}  {r['missed']} of {r['presses']}"
        )
    return lines


def describe(result: dict, args: argparse.Namespace) -> str:
    """The printed report: the labels, one pooled table per split, the best model."""
    lab, n = result["labels"], result["labels"]["frames"]
    share = {k: lab[k] / n if n else 0.0 for k in ("press", "touch_no_press", "no_touch")}
    unread = lab["press_unread"] / lab["press"] if lab["press"] else 0.0
    lines = [
        f"press encoder: {result['dataset']}",
        f"  {result['episodes']} episodes, {n:,} frames at {result['fps']:g} fps; labels from the"
        f" arm alone: {lab['presses']} presses in {lab['episodes_with_press']} episodes",
        f"  (the gripper closed, the arm in contact, the push along the fingertips over"
        f" {args.push_n:g} N reaching {args.press_n:g} N)",
        f"  frames: press {_pct(share['press'])}, the skins read but no press"
        f" {_pct(share['touch_no_press'])}, the skins read nothing {_pct(share['no_touch'])}",
        f"  the skins read nothing on {_pct(unread)} of the press frames: no skins-only model"
        " finds those",
    ]
    if lab["nonfinite_frames"]:
        lines.append(f"  {lab['nonfinite_frames']} frames with a non-finite taxel, read as 0")
    lines += [
        "",
        f"held-out episodes, {result['folds']['folds']} folds: each episode scored by"
        " a model fitted on the others",
    ]
    lines += _table(result["folds"]["rows"])
    later = result["later"]
    lines += [
        "",
        f"later episodes: fitted on the {later['train_episodes']} before episode"
        f" {later['test_from']}, scored on the {later['test_episodes']} from it",
    ]
    lines += _table(later["rows"])
    best = result["best"]
    b_fold, b_later = result["folds"]["rows"][best], later["rows"][best]
    lines += [
        "",
        f"best over the folds: {best} (balanced {b_fold['balanced']:.2f};"
        f" {b_later['balanced']:.2f} on the later episodes)"
        if b_fold["balanced"] is not None and b_later["balanced"] is not None
        else f"best over the folds: {best}",
        "found: press frames called a press (p > 0.5). alarm: touch / none: frames with no",
        "press, the skins reading / reading nothing, called a press. balanced: (found + 1 -",
        "the alarm rate over all frames with no press) / 2. presses missed: arm presses with",
        "no frame called.",
    ]
    if "saved" in result:
        s = result["saved"]
        lines.append(
            f"wrote {s['model']}, fitted on all {result['episodes']} episodes, to {s['path']}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """The command line; the contact and press settings default as latch_presses.py's."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("dataset", type=Path, help="LeRobot dataset folder, Franka with joint torques")
    p.add_argument("--episodes", type=int, nargs="+", help="only these episodes")
    p.add_argument("--models", nargs="+", choices=pm.MODELS, default=list(pm.MODELS))
    p.add_argument("--folds", type=int, default=5, help="groups of episodes (5)")
    p.add_argument("--test-from", type=int, help="later episodes: from this one (70 %% in)")
    p.add_argument("--epochs", type=int, default=30, help="the networks' passes (30)")
    p.add_argument("--gain", type=float, default=pm.GAIN, help="pads x 1/gain..gain (3; 1: off)")
    p.add_argument("--seed", type=int, default=0, help="folds and fitting (0)")
    p.add_argument("--zero-s", type=float, default=1.0, help="untouched start, s (default 1.0)")
    p.add_argument("--min-counts", type=float, default=100.0, help="touch: Both above (100)")
    p.add_argument("--noise-k", type=float, default=5.0, help="and above k x its noise (5)")
    p.add_argument("--merge-s", type=float, default=0.3, help="closer presses are one (0.3)")
    p.add_argument("--min-s", type=float, default=0.1, help="shorter presses dropped (0.1)")
    p.add_argument("--push-n", type=float, default=2.0, help="arm press: push along TCP z (2)")
    p.add_argument("--press-n", type=float, default=5.0, help="that reaches this, N (5)")
    p.add_argument("--json", type=Path, help="write every number here")
    p.add_argument("--save", type=Path, help="refit one model on every episode, write it here")
    p.add_argument("--keep", choices=pm.MODELS, help="the model --save writes (the best)")
    return p


def main(argv: list[str] | None = None) -> int:
    """Print the report; write every number to --json and the refitted model to --save."""
    args = build_parser().parse_args(argv)
    if args.keep and args.keep not in args.models:
        raise SystemExit(f"--keep {args.keep} is not among --models")
    result = run(args.dataset, args)
    print(describe(result, args))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
