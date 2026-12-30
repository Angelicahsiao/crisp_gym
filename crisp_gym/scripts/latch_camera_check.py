"""Can the wrist camera tell where the latch is? A small image model, scored on unseen episodes.

What it is: a READ-ONLY check on a Franka LeRobot dataset with raw skins
(franka_electricbox; ROADMAP F8, RUN_SHEETS sheet 34). In simulation the
tactile model on top of the planner is handed the latch position, 3 numbers in
the TCP frame; on the robot they have to come from the wrist camera. This
trains the image model of latch_finder.py on the recordings' approaches
(latch_approaches.py: which pictures, and how their answer is known) and says
by how many mm it misses. Nothing moves, and nothing is saved but `--json`.
Runs on: the original GPU PC (the dataset with its videos, a GPU, torch,
torchvision, PyAV); no ROS, crisp_py or lerobot.
Imports: numpy; beside this file latch_approaches.py, press_encoder.py (the
splits), inspect_tactile.py and latch_finder.py (torch only once it trains, so
--help works without it).
Tested by: tests/test_latch_camera_check.py, with a numpy model in the image
model's place (that one: tests/test_latch_finder.py).

Scored is one reading per episode, what the tactile model would be given: the
median of the last 5 estimates before `--hold-mm` from the touch, held from
there, as in simulation. Every reading is by a model that never saw the
episode: in `--folds` groups of episodes, and by one fitted on the episodes
before `--test-from`. Two guesses that need no camera stand beside it: the
usual spot (the median touch of the episodes fitted on), wrong by how far the
box was moved; and straight ahead (on the fingertips' line), wrong by how far
to the side the arm still is. The operator steers at the latch, so near it
straight ahead is a good guess: only a camera better than both sees the latch.

For the same reason a model learns to lean on where the arm is heading, and
the touch, which is where the arm went, does not show it. `lean` does, in the
episodes whose first try came down beside the latch: how much of the way there
the reading went. On made-up pictures, with an arm 5 mm beside the latch, it
was 0.4 held from 8 mm and 0.2 held from 30 mm; so the report also gives the
readings held from farther out.

The answer has a scatter of its own: the operator did not always touch the
same point of the latch, and a miss of the touch counts that as the camera's.
So each episode is also read by two models that share no episode. The scatter
is in neither: what the two differ by, over root 2, is the least the camera
can be off. Only the least, for they make mistakes alike: on the made-up
pictures it said 0.6 mm where the readings were 1.7 mm off the latch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import inspect_tactile as it  # noqa: E402 - beside this file
import latch_approaches as ap  # noqa: E402 - beside this file
import latch_finder  # noqa: E402 - beside this file
import press_encoder as pr  # noqa: E402 - beside this file

LAST = ap.FEWEST  # estimates in a reading, as in simulation
WITHIN_MM = (2, 4)
FARTHER_MM = (15.0, 30.0, 60.0)  # where else the reading could be held from
BESIDE_MM = 3.0  # a first try this far to the side of the latch was beside it
WHO = {"camera": "the camera", "usual": "the usual spot", "ahead": "straight ahead"}
# A latch position 2 mm off (sigma) on each axis for a whole run cost nothing in simulation
# (95.0 against 96.0 % released; Notion, back-off results log, 2026-12-27). In this report's terms:
HARMLESS = ("harmless in sim", "", "2.4 (4.3)", "1.4 (3.3)", "39 %", "86 %")


def reading(
    p: np.ndarray, R: np.ndarray, est: np.ndarray, dist: np.ndarray, hold_mm: float
) -> np.ndarray | None:
    """The latch as the tactile model would be given it, base frame, mm.

    The median of the last estimates made `hold_mm` or more from the latch;
    None if there is none.
    """
    rows = np.flatnonzero(dist >= hold_mm)[-LAST:]
    if not len(rows):
        return None
    return np.median(p[rows] + np.einsum("nij,nj->ni", R[rows], est[rows]), axis=0)


def _off(e: np.ndarray) -> dict:
    """Errors in the TCP frame [n, 3]: their size across the fingertips and along them."""
    e = np.asarray(e, np.float64).reshape(-1, 3)
    return {
        "sideways": it._spread(np.hypot(e[:, 0], e[:, 1])),
        "along": it._spread(np.abs(e[:, 2])),
    }


def misses(est: np.ndarray, lab: dict, parts: list[dict], hold_mm: float) -> dict[int, np.ndarray]:
    """{episode: its reading less its touch, TCP frame, mm}, for the episodes `est` covers."""
    out = {}
    for part in parts:
        rows = part["rows"]
        if np.isnan(est[rows[0], 0]):
            continue
        R = lab["R"][rows]
        held = reading(lab["p"][rows], R, est[rows], lab["dist"][rows], hold_mm)
        if held is not None:
            out[part["episode"]] = R[-1].T @ (held - part["touch"])
    return out


def lean(miss: dict[int, np.ndarray], lab: dict, parts: list[dict]) -> dict:
    """How much of the way the readings went from the latch to where the first try came down.

    Sideways, over the `episodes` whose first try was beside the latch: 0 sees
    the latch, 1 says where the arm was heading.
    """
    parts = [part for part in parts if part["episode"] in miss]
    way = [lab["R"][part["rows"][-1]].T @ (part["first"] - part["touch"]) for part in parts]
    way = np.array(way).reshape(-1, 3)[:, :2]
    went = np.array([miss[part["episode"]] for part in parts]).reshape(-1, 3)[:, :2]
    beside = np.hypot(way[:, 0], way[:, 1]) >= BESIDE_MM
    if not beside.any():
        return {"episodes": 0, "of_the_way": None}
    share = (went * way)[beside].sum() / (way[beside] ** 2).sum()
    return {"episodes": int(beside.sum()), "of_the_way": float(share)}


def score(est: dict, lab: dict, parts: list[dict], hold_mm: float) -> dict:
    """One split's report: the readings, how they do held from farther out, every episode."""
    out: dict = {"readings": {}, "held_from": {}, "lean": {}, "episodes": []}
    miss: dict[str, dict] = {}
    for who, e in est.items():
        miss[who] = misses(e, lab, parts, hold_mm)
        off = np.array(list(miss[who].values())).reshape(-1, 3)
        side = np.hypot(off[:, 0], off[:, 1])
        within = {str(mm): float((side <= mm).mean()) for mm in WITHIN_MM} if len(off) else {}
        out["readings"][who] = {"episodes": len(off), **_off(off), "within": within}
        out["held_from"][who], out["lean"][who] = {}, {}
        for mm in (hold_mm, *(x for x in FARTHER_MM if x > hold_mm)):
            held = misses(e, lab, parts, mm)
            out["held_from"][who][f"{mm:g}"] = _off(list(held.values()))
            out["lean"][who][f"{mm:g}"] = lean(held, lab, parts)
    for part in parts:
        ep, rows = part["episode"], part["rows"]
        if ep not in miss["camera"]:
            continue
        one = {"episode": ep, "touch_mm": part["touch"].round(1).tolist()}
        one["first_try_mm"] = part["first"].round(1).tolist()
        one |= {f"{who}_off_mm": miss[who][ep].round(2).tolist() for who in est}
        one["frames"] = part["frame"][part["keep"]].tolist()
        one["true_mm"] = lab["y"][rows].round(1).tolist()
        one["camera_mm"] = est["camera"][rows].round(1).tolist()
        out["episodes"].append(one)
    return out


def estimates(
    data: dict, lab: dict, make: Callable[[], Any], fit: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, Any]:
    """The latch in the pictures `test`, mm, TCP frame, else NaN; and the model, fitted on `fit`."""
    start, out = time.monotonic(), np.full(lab["y"].shape, np.nan)
    model = make().fit(data["images"], lab["y"], fit)
    out[test] = model.predict(data["images"], test)
    took = time.monotonic() - start
    ap.say(f"fitted on {len(fit)} pictures and read {len(test)} in {took:.0f} s")
    return out, model


def held_out(
    data: dict, lab: dict, group: np.ndarray, scored: list[int], make: Callable[[], Any]
) -> tuple[dict[str, np.ndarray], dict]:
    """Each picture's estimate by a source fitted on the other groups; NaN where not scored.

    Second: the image models' errors on the pictures they were fitted on. Large
    ones mean the answers or the pictures are at fault, not too few episodes.
    """
    est, seen = {who: np.full(lab["y"].shape, np.nan) for who in WHO}, []
    for g in scored:
        fit, test = np.flatnonzero(group != g), np.flatnonzero(group == g)
        got, model = estimates(data, lab, make, fit, test)
        est["camera"][test] = got[test]
        seen.append(model.predict(data["images"], fit) - lab["y"][fit])
        spot = np.median([p["touch"] for p in data["parts"] if group[p["rows"][0]] != g], axis=0)
        est["usual"][test] = np.einsum("nji,nj->ni", lab["R"][test], spot - lab["p"][test])
        est["ahead"][test] = est["usual"][test] * (0.0, 0.0, 1.0)
    return est, _off(np.concatenate(seen))


def twice(data: dict, lab: dict, make: Callable[[], Any], args: argparse.Namespace) -> dict:
    """Each episode read by two models that share no episode, each fitted on a third of them.

    `miss`: both against the touch. `at_least`: what the two differ by, over
    root 2, the camera's own error but for the mistakes both make alike.
    """
    group = pr.fold_of(data["episode"], 3, args.seed)
    each: dict[int, list] = {}
    for g in range(3):
        fit, test = np.flatnonzero(group == g), np.flatnonzero(group != g)
        est, _ = estimates(data, lab, make, fit, test)
        for ep, miss in misses(est, lab, data["parts"], args.hold_mm).items():
            each.setdefault(ep, []).append(miss)
    both = np.array(list(each.values())).reshape(-1, 2, 3)
    apart = (both[:, 0] - both[:, 1]) / 2**0.5
    return {"episodes": len(both), "miss": _off(both), "at_least": _off(apart)}


def run(args: argparse.Namespace, make: Callable[[], Any]) -> dict:
    """Every split's report, for the image model `make` returns afresh for every fit."""
    data = ap.load(args)
    parts, episode = data["parts"], data["episode"]
    ap.say(f"{len(parts)} episodes, {len(episode)} pictures: {args.folds + 4} models to fit")
    if len(parts) < 3:
        raise SystemExit("need at least 3 episodes to read unseen ones")
    lag = ap.delay(parts)
    lag["used_ms"] = float(args.delay_ms if args.delay_ms is not None else lag["ms"] or 0.0)
    each = [ap.labels(part, lag["used_ms"] / 1e3) for part in parts]
    lab = {k: np.concatenate([x[i] for x in each]) for i, k in enumerate(("p", "R", "y"))}
    lab["dist"] = np.linalg.norm(lab["y"], axis=1)
    folds = min(args.folds, len(parts))
    later, test_from = pr.later_of(episode, args.test_from)
    splits = {
        "folds": (pr.fold_of(episode, folds, args.seed), list(range(folds))),
        "later": (later, [1]),
    }
    result = {
        "dataset": data["dataset"],
        "episodes": len(parts),
        "frames": len(episode),
        "picture": list(data["images"].shape[1:3]),
        "skipped": data["skipped"],
        "delay": lag,
    }
    for name, (group, scored) in splits.items():
        est, fitted = held_out(data, lab, group, scored, make)
        result[name] = score(est, lab, parts, args.hold_mm) | {"fitted": fitted}
    result["folds"]["folds"], result["later"]["test_from"] = folds, test_from
    result["twice"] = twice(data, lab, make, args)
    paths = ("report", "dataset", "json")
    result["settings"] = {k: v for k, v in vars(args).items() if k not in paths}
    return result


def _pair(row: dict) -> str:
    return f"{row['median']:.1f} ({row['p90']:.1f})" if row["n"] else "-"


def _table(split: dict, worst: int) -> list[str]:
    """One split's lines: the readings, the same held from farther out, the worst episodes."""
    row = "  {:16}{:>9}{:>13}{:>13}{:>9}{:>7}"
    lines = ["the reading, error in mm: median (p90)"]
    lines.append(row.format("", "episodes", "sideways", "along", "in 2 mm", "4 mm"))
    for who, name in WHO.items():
        r = split["readings"][who]
        share = [f"{100 * x:.0f} %" for x in r["within"].values()] or ["-", "-"]
        lines.append(
            row.format(name, r["episodes"], _pair(r["sideways"]), _pair(r["along"]), *share)
        )
    lines.append(row.format(*HARMLESS))
    lines.append("the same held from farther out, sideways error in mm: median (p90)")
    row = "  {:16}" + "{:>17}" * len(WHO) + "{:>8}"
    lines.append(row.format("held from", *WHO.values(), "lean"))
    for mm, one in split["lean"]["camera"].items():
        cells = [_pair(split["held_from"][who][mm]["sideways"]) for who in WHO]
        share = "-" if one["of_the_way"] is None else f"{one['of_the_way']:.2f}"
        lines.append(row.format(f"{mm} mm", *cells, share))
    if one["episodes"]:
        lines.append(
            f"  lean: in {one['episodes']} of the episodes the first try came down "
            f"{BESIDE_MM:.0f} mm or more beside the latch;\n  how much of the way there the "
            "camera's reading went (0 sees the latch, 1 follows the arm)"
        )
    else:
        lines.append(f"  lean: no first try came down {BESIDE_MM:.0f} mm or more beside the latch")
    fitted = _pair(split["fitted"]["sideways"])
    lines.append(f"single pictures the model was fitted on, sideways error: {fitted}")
    off = [(float(np.hypot(*e["camera_off_mm"][:2])), e["episode"]) for e in split["episodes"]]
    text = ", ".join(f"{ep} ({mm:.1f} mm)" for mm, ep in sorted(off, reverse=True)[:worst])
    return [*lines, f"worst readings, sideways: episode {text}"] if off else lines


def describe(result: dict, worst: int = 5) -> str:
    """The report as text."""
    h, w = result["picture"]
    out = [
        f"the latch from the wrist camera: {result['episodes']} episodes, {result['frames']} "
        f"pictures ({w} x {h}) before the first try, {result['dataset']}"
    ]
    if result["skipped"]:
        out.append("left out: " + "; ".join(f"{k} {v}" for k, v in result["skipped"].items()))
    lag = result["delay"]
    if lag["ms"] is None:
        out.append(f"no lag of the pictures behind the poses stands out (best {lag['corr']:.2f})")
    else:
        out.append(
            f"the pictures lag the poses by {lag['ms']:.0f} ms (correlation {lag['corr']:.2f}, "
            f"without a lag {lag['corr_at_0']:.2f})"
        )
    out[-1] += f"; used: {lag['used_ms']:.0f} ms"
    folds, later = result["folds"], result["later"]
    out += ["", f"## each episode read by a model that never saw it ({folds['folds']} groups)"]
    out += _table(folds, worst)
    out += ["", f"## fitted on the episodes before {later['test_from']}, read on the rest"]
    out += _table(later, worst)
    two = result["twice"]
    out += ["", "## each episode read by two models that share no episode (a third of them each)"]
    out.append(
        f"{two['episodes']} episodes, sideways in mm, median (p90): they miss the touch by "
        f"{_pair(two['miss']['sideways'])}.\nFrom how far the two are apart, the camera is off by "
        f"at least {_pair(two['at_least']['sideways'])}. The rest is where the\noperator touched "
        "the latch, or mistakes both make alike"
    )
    return "\n".join(out)


def finder(args: argparse.Namespace) -> Callable[[], Any]:
    """Make the image model, afresh for every fit; a missing weights file is named at once."""
    import torch

    latch_finder.backbone_weights(args.weights)
    if not torch.cuda.is_available():
        ap.say("no GPU found: the image model trains on the CPU, which takes hours")
    keys = ("weights", "epochs", "batch", "lr", "seed")
    return lambda: latch_finder.LatchFinder(**{k: getattr(args, k) for k in keys})


def build_parser() -> argparse.ArgumentParser:
    """The command line; the defaults are sheet 34's."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("report", type=Path, help="the JSON latch_presses.py --json wrote")
    p.add_argument("--dataset", type=Path, help="the dataset (default: the one the report names)")
    p.add_argument("--camera", default=ap.lf.KEY, help=f"the video feature (default {ap.lf.KEY})")
    p.add_argument("--max-mm", type=float, default=150.0, help="pictures this near the latch (150)")
    p.add_argument("--every", type=int, default=2, help="every n-th frame (default 2)")
    p.add_argument("--height", type=int, default=320, help="the pictures' height, px (320)")
    p.add_argument("--hold-mm", type=float, default=8.0, help="the reading is held from here (8)")
    p.add_argument("--delay-ms", type=float, help="the pictures' lag (default: measured)")
    p.add_argument("--folds", type=int, default=5, help="groups of episodes (default 5)")
    p.add_argument("--test-from", type=int, help="fit before this episode (default: 70 %% in)")
    p.add_argument(
        "--weights", default="imagenet", help="imagenet (downloaded once), a .pth file, or none"
    )
    p.add_argument("--epochs", type=int, default=20, help="passes over the pictures (default 20)")
    p.add_argument("--batch", type=int, default=64, help="pictures per step (default 64)")
    p.add_argument("--lr", type=float, default=3e-4, help="the learning rate (default 3e-4)")
    p.add_argument("--seed", type=int, default=0, help="for the groups and the fits (default 0)")
    p.add_argument("--json", type=Path, help="write every number here")
    return p


def main(argv: list[str] | None = None) -> int:
    """Print the report, and write every number to --json if given."""
    args = build_parser().parse_args(argv)
    ap.source(args)  # a wrong path or camera is named before torch is loaded
    result = run(args, finder(args))
    print(describe(result))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
