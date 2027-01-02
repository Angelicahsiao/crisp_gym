"""Does the add-on's push network gain from the skins' full rate (ROADMAP F8)?

What it is: an offline comparison (owner, 2027-01-02); RUN_SHEETS sheet 40 runs
it. A LeRobot dataset has one rate for all it holds, so the recordings keep 1
reading of each skin a frame, 15 a second, and the add-on learned from those.
The skins send about 220 a second, and the CSV files beside the dataset
(`tactile_raw/`) hold them all. This fits train_addon.py's push network on the
one and on the other and scores both on episodes they never saw. READ-ONLY; it
saves no model.
Runs on: the original GPU PC, or any machine with numpy, pandas, pyarrow and
torch; CPU only, about 10 minutes for 100 episodes (estimated).
Imports: beside this file train_addon.py (the frames, the marks, what the
network learns, the scores), refit_corrector.py (the network, the intervals),
addon_live.py (the rule), latch_presses.py (the CSV files), press_encoder.py
(the groups of episodes) and tactile_corrector.py; crisp_gym/util/tactile_raw.py
(the windows); torch once it fits.
Tested by: tests/test_compare_skin_rates.py.

Everything is the training's: the episodes, the marks, the frames it learns
from, the motion it reads, the live rule, the stage from the marks (no picture
is read). Only the skins differ, and every version reads them from the same
window of the CSV files, the 3 frames (0.2 s) up to the moment the frame was
recorded, `--readings` to a frame, each the newest received by then:
  one   the last reading of each frame, 3 in all: what the add-on reads now
  mean  the mean of each frame's readings, 3 in all: the same network
  all   every reading, 45 in all: the same network with a wider first layer
Scored against the operators' command as in the training's report, in mm: in a
press up to its hardest push, and in the door's pull; along the fingertips and
across them. Twice: every episode, by fits that never saw it (`--folds` groups,
`--passes` times over), and the episodes from `--test-from` on, by fits of the
earlier ones. The CSV files hold no pose and no command: the push itself cannot
learn from them to go faster than 15 Hz.
A version is worth building if, in one of the four numbers, it is clearly
closer than `one` by WORTH_MM or more on every episode, closer on the later
ones too, and nowhere clearly farther off by as much.

    python crisp_gym/crisp_gym/scripts/compare_skin_rates.py \
        outputs/latch_presses_marked2.json --test-from 70 --json outputs/skin_rates.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_live as lv  # noqa: E402 - beside this file
import latch_presses as lp  # noqa: E402 - beside this file
import press_encoder as pen  # noqa: E402 - beside this file
import refit_corrector as rc  # noqa: E402 - beside this file
import tactile_corrector as tc  # noqa: E402 - beside this file
import train_addon as ta  # noqa: E402 - beside this file

from crisp_gym.util import tactile_raw as tr  # noqa: E402

VERSIONS = ("one", "mean", "all")
MEASURES = (("push", "ahead"), ("push", "sideways"), ("pull", "back"), ("pull", "sideways"))
SQUARES = {"ahead": 2, "back": 2, "sideways": 3}  # where train_addon.tally keeps each, squared
PLACES = {"push": "the push", "pull": "the door's pull"}
WORTH_MM = 1.0  # closer by this much is worth building: 0.4 N at 400 N/m
JOIN_S = 0.03  # the reading a frame holds came in so shortly before the frame was recorded
JOINED = 0.95  # on at least so many of the frames, or the clocks differ


# ---- the frames and their readings ----


def came_in(pad: tuple, end: np.ndarray, own: np.ndarray) -> np.ndarray:
    """On which frames the dataset's reading of a skin is one received in the JOIN_S before `end`.

    Not always the newest by then: on the owner's recordings in 82 % (left) and
    90 % of the frames (sheet 27). pad: the skin's (stamps, counts); own: the
    dataset's reading [n, taxels], on the add-on's log scale.
    """
    stamps, counts = pad
    last = np.searchsorted(stamps, end, side="right") - 1
    first = np.searchsorted(stamps, end - int(1e9 * JOIN_S))
    out = np.zeros(len(end), dtype=bool)
    for back in range(int((last - first).max(initial=-1)) + 1):
        row = last - back
        off = np.abs(np.log1p(np.clip(counts[row], 0, None)) - own).max(axis=1)
        out |= (row >= first) & (off < 1e-4)
    return out


def readings(data: dict, rows: np.ndarray, args: argparse.Namespace) -> dict:
    """Both skins' readings before each frame in `rows`, from the CSV files.

    Returns `skins` {side: [n, 3 x --readings, taxels]}, counts, oldest first;
    `rows`, those that have them; `missing`, the episodes without CSV files;
    `untimed`, how many frames of the others have no time in them;
    `found`, the share of frames whose own reading the files hold (`came_in`);
    `different`, how many of a frame's readings are not the same one again.
    """
    folder, rate = Path(data["dataset"]) / lp.RAW_DIR, args.readings * data["fps"]
    steps = tc.SKIN_FRAMES * args.readings
    skins, used, missing = {side: [] for side in lp.SIDES}, [], []
    found, different, untimed = [], [], 0
    for e in np.unique(data["episode"][rows]).tolist():
        times = lp.load_times(folder, e)
        raw = None if times is None else lp.load_raw(folder, times, e)
        here = rows[data["episode"][rows] == e]
        timed = np.isin(data["frame"][here], [] if raw is None else raw["frame"])
        if not timed.any():
            missing.append(e)
            continue
        here, untimed = here[timed], untimed + int((~timed).sum())
        end = raw["end"][np.searchsorted(raw["frame"], data["frame"][here])]
        same = np.ones(len(here), dtype=bool)
        for side, pad in zip(lp.SIDES, rc.PADS, strict=True):
            x, age = tr.windows(*raw[side], end, length=steps, rate_hz=rate)
            same &= came_in(raw[side], end, data["base"][pad][here][:, -x.shape[2] :])
            came = np.maximum(1e3 * np.arange(1, steps + 1) / rate - age, 0)  # in the window, ms
            different.append((np.diff(came, axis=1, prepend=0) > 0.05).sum(axis=1))
            skins[side].append(x)
        used.append(here)
        found.append(same)
    if not used:
        raise SystemExit(f"{folder}: no CSV files for these episodes")
    return {
        "skins": {side: np.concatenate(x) for side, x in skins.items()},
        "rows": np.concatenate(used),
        "missing": missing,
        "untimed": untimed,
        "found": float(np.concatenate(found).mean()),
        "different": float(np.concatenate(different).mean()) / tc.SKIN_FRAMES,
    }


def load(args: argparse.Namespace) -> dict:
    """train_addon's frames on which the push network is asked, with the readings before each.

    More than train_addon.load: `truth`, what the add-on does there by the
    marks, a push or the door's pull; `masks`, the frames scored; `skins`,
    `found`, `different` and `untimed` of `readings`.
    """
    rc.say("reading the frames, then the CSV files")
    data = ta.load(args)
    truth, pull = ta.true_acts(data), ta.places(data)["pull"]
    got = readings(data, np.flatnonzero(truth != lv.NOTHING), args)
    if got["found"] < JOINED:
        raise SystemExit(
            f"only {100 * got['found']:.0f} % of the frames hold a reading the CSV files received"
            f" in the {1e3 * JOIN_S:.0f} ms before them: the files run on another clock"
        )
    if got["missing"]:
        data["left_out"]["no raw skins"] = got["missing"]
    rows, whole = got["rows"], data
    data = {k: v[rows] if isinstance(v, np.ndarray) else v for k, v in whole.items()}
    data["base"] = {k: v[rows] for k, v in whole["base"].items()}
    data["truth"] = truth[rows]
    data["masks"] = {"push": truth[rows] == lv.PUSH, "pull": pull[rows]}
    if not all(m.any() for m in data["masks"].values()):
        raise SystemExit("the skins never touch in a press, or never with the handle out")
    return {**data, **{k: got[k] for k in ("skins", "found", "different", "untimed")}}


# ---- the versions ----


def reads(name: str, counts: np.ndarray, per: int) -> np.ndarray:
    """What a version reads of one skin: [n, steps x taxels], log scale, oldest first.

    counts: its readings [n, frames x per, taxels].
    """
    n, steps, taxels = counts.shape
    frames = np.clip(counts, 0, None).reshape(n, steps // per, per, taxels)
    if name == "one":
        frames = frames[:, :, -1:]
    elif name == "mean":
        frames = frames.mean(axis=2, keepdims=True)
    return np.log1p(frames).reshape(n, -1)


def network(args: argparse.Namespace) -> Callable[[int, int], Any]:
    """Make the training's push network, afresh for every fit, for so many readings of a skin."""
    make = rc.network(args)

    def of(seed: int, steps: int) -> Any:
        push = make(seed)
        push.skin_frames = steps
        return push

    return of


# ---- the scores ----


def fit_all(
    data: dict, rule: lv.Rule, args: argparse.Namespace, make: Callable[[int, int], Any]
) -> tuple[dict, dict[str, list[int]]]:
    """(per table and row, train_addon's tally of every pass; per version the epochs kept).

    The tables: `every` episode by fits that never saw it, and the `later`
    ones by fits of the earlier. Each pass groups the episodes anew, the same
    for every version.
    """
    truth, plan, n = data["truth"], data["plan"], len(data["truth"])
    true, index = ta.theirs(data, truth, rule), np.unique(data["episode"], return_inverse=True)[1]
    later, args.test_from = pen.later_of(data["episode"], args.test_from)
    last = {"every": np.ones(n, dtype=bool), "later": later == 1}

    def tallied(table: str, act: np.ndarray, said: np.ndarray) -> dict[str, np.ndarray]:
        masks = {at: m & last[table] for at, m in data["masks"].items()}
        t = ta.tally(lv.leads(act, plan, said, rule), true, masks, index)
        return {at: x[np.unique(index[last[table]])] for at, x in t.items()}

    alone = (np.full(n, lv.NOTHING), np.zeros((n, 3)))
    tables = {k: {"nothing": [tallied(k, *alone)] * args.passes} for k in last}
    stops: dict[str, list[int]] = {}
    for name in VERSIONS:
        skins = {
            pad: reads(name, data["skins"][side], args.readings)
            for side, pad in zip(lp.SIDES, rc.PADS, strict=True)
        }
        steps = tc.SKIN_FRAMES * (args.readings if name == "all" else 1)
        mine = {**data, "base": {**data["base"], **skins}}
        kept = stops.setdefault(name, [])
        for seed in range(args.seed, args.seed + args.passes):
            rc.say(f"{labels(args.readings)[name]}: pass {seed - args.seed + 1} of {args.passes}")
            said, stopped = ta.held_out(
                mine, {"truth": truth}, rule, args, lambda s, steps=steps: make(s, steps), seed
            )
            tables["every"].setdefault(name, []).append(tallied("every", truth, said["truth"]))
            push = ta.fitted(mine, truth, rule, make(seed, steps), seed, later == 0)
            asked = np.where(later == 1, truth, lv.NOTHING)
            told = ta.says(push, mine, asked)
            tables["later"].setdefault(name, []).append(tallied("later", truth, told))
            kept += [*stopped, int(push.stopped)]
    return tables, stops


def compare(tables: dict) -> list[dict]:
    """How much closer than `one` the other versions are, number by number, in both tables."""
    out = []
    for name in VERSIONS[1:]:
        for at, way in MEASURES:
            d: dict[str, Any] = {"a": name, "b": "one", "at": at, "way": way}
            for table, rows in tables.items():
                a, b = (np.array([t[at] for t in rows[k]]) for k in (name, "one"))
                columns = [0, 1, SQUARES[way]]  # refit_corrector.closer compares the third
                d[table] = rc.closer(a[..., columns], b[..., columns])
                d[table]["answer"] = rc.answer(d[table])
            out.append(d)
    return out


def judge(compared: list[dict]) -> dict[str, dict]:
    """Which version is worth building: where it gains and where it loses WORTH_MM or more."""
    out = {}
    for name in VERSIONS[1:]:
        mine = [d for d in compared if d["a"] == name]
        gains = [
            [d["at"], d["way"]]
            for d in mine
            if d["every"]["answer"] == "closer"
            and d["every"]["mm"] >= WORTH_MM
            and d["later"]["mm"] > 0
        ]
        losses = [
            [d["at"], d["way"]]
            for d in mine
            if d["every"]["answer"] == "farther off" and d["every"]["mm"] <= -WORTH_MM
        ]
        out[name] = {"gains": gains, "losses": losses, "worth": bool(gains) and not losses}
    return out


def run(args: argparse.Namespace, make: Callable[[int, int], Any]) -> dict:
    """Load, fit and score every version, compare them and judge."""
    data = load(args)
    names = np.unique(data["episode"])
    args.folds = min(args.folds, len(names))
    tables, stops = fit_all(data, ta.rule_of(data, args), args, make)
    compared = compare(tables)
    return {
        "dataset": data["dataset"],
        "episodes": len(names),
        "left_out": data["left_out"],
        "fps": data["fps"],
        "frames": {
            "press": int((data["truth"] == lv.PUSH).sum()),
            "out": int((data["truth"] == lv.PULL).sum()),
        },
        **{k: data[k] for k in ("found", "different", "untimed")},
        "test_from": args.test_from,
        "later_episodes": int((names >= args.test_from).sum()),
        **{
            table: {
                "rows": {
                    name: rc.score({at: np.mean([t[at] for t in x], axis=0) for at in PLACES})
                    for name, x in rows.items()
                },
                "by_episode": {
                    name: {at: np.mean([t[at] for t in x], axis=0).tolist() for at in PLACES}
                    for name, x in rows.items()
                },
            }
            for table, rows in tables.items()
        },
        "compared": compared,
        "worth": judge(compared),
        "epochs_kept": stops,
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }


# ---- the report ----


def labels(per: int) -> dict[str, str]:
    """The rows' names, for so many readings a frame."""
    return {
        "nothing": "GR00T's targets alone",
        "one": "1 reading a frame, the newest",
        "mean": f"the mean of each frame's {per}",
        "all": f"all {per} of each frame",
    }


def _table(title: str, rows: dict, names: dict[str, str]) -> list[str]:
    """One table: every row's four numbers."""
    lines = [title]
    for name, label in names.items():
        line = f"  {label:32s}"
        for i, (at, way) in enumerate(MEASURES):
            value = rows[name][at].get("sideways_mm" if way == "sideways" else "off_mm")
            line += ("-" if value is None else f"{value:.1f}").rjust((9, 10, 14, 10)[i])
        lines.append(line)
    return lines


def _compared(r: dict, name: str) -> list[str]:
    """One version against `one`, number by number."""
    lines = [f"  {labels(r['settings']['readings'])[name]}:"]
    for d in r["compared"]:
        if d["a"] == name:
            x, later = d["every"], d["later"]["mm"]
            lines.append(
                f"    {PLACES[d['at']]}, {d['way']}: {x['answer']} ({x['mm']:+.1f} mm,"
                f" 95 %: {x['low']:+.1f} to {x['high']:+.1f}); the later episodes: {later:+.1f} mm"
            )
    return lines


def _judged(r: dict, name: str) -> str:
    """Whether one version is worth building, and where it gains or loses."""
    w = r["worth"][name]
    gains, losses = (
        ", ".join(f"{PLACES[at]}, {way}" for at, way in w[k]) for k in w if k != "worth"
    )
    text = f"  {labels(r['settings']['readings'])[name]}: "
    text += "worth building" if w["worth"] else "not worth building"
    text += f" ({gains})" if gains else ""
    return text + (f"; it loses as much in: {losses}" if losses else "")


def describe(r: dict) -> str:
    """The printed report: the frames, both tables, the comparisons, the answer."""
    s, f = r["settings"], r["frames"]
    names, per = labels(s["readings"]), s["readings"]
    gone = "; ".join(f"{why}: {', '.join(map(str, eps))}" for why, eps in r["left_out"].items())
    epochs = ", ".join(f"{k} {np.median(v):.0f}" for k, v in r["epochs_kept"].items())
    return "\n".join(
        [
            f"compare skin rates: {r['dataset']}",
            f"  {r['episodes']} episodes" + (f"; left out: {gone}" if gone else ""),
            f"  the push network is asked on {f['press']:,} frames of the presses, up to their hardest",
            f"  push, and on {f['out']:,} with the handle out, always touching",
            f"  CSV files: {r['different']:.1f} of the {per} readings a frame are different ones (mean);"
            f" {100 * r['found']:.1f} % of",
            "  the frames hold a reading these files have from just before"
            + (f"; {r['untimed']} frames more have no time in them" if r["untimed"] else ""),
            "",
            "the command against the operators', mm (1 mm: 0.4 N at 400 N/m), at most"
            f" {s['cap_mm']:g} mm ahead and",
            f"{s['side_mm']:g} mm added sideways or back; the stage from the marks:",
            f"  {'':32s}{'the push':>19s}{'the pull':>24s}",
            f"  {'':32s}{'ahead':>9s}{'sideways':>10s}{'back':>14s}{'sideways':>10s}",
            *_table("every episode, by fits that never saw it:", r["every"]["rows"], names),
            *_table(
                f"episodes from {r['test_from']} on ({r['later_episodes']}), by fits of the earlier"
                " ones:",
                r["later"]["rows"],
                names,
            ),
            "RMS errors; ahead, back: along the fingertips; sideways: across them; the push: up to a",
            "press's hardest push; the pull: the door's pull",
            "",
            "closer to the operators than 1 reading a frame, or not (95 % interval over the episodes;",
            "+ is closer):",
            *_compared(r, "mean"),
            *_compared(r, "all"),
            "",
            f"worth building means: in one of these numbers clearly closer by {WORTH_MM:g} mm or more,",
            "closer on the later episodes too, and no such loss in another:",
            _judged(r, "mean"),
            _judged(r, "all"),
            f"each {s['passes']} x {s['folds']} fits for the first table, {s['passes']} for the second;"
            f" epochs kept (median, of {s['epochs']}): {epochs}",
        ]
    )


# ---- the command line ----


def build_parser() -> argparse.ArgumentParser:
    """The command line: what loads and fits as in train_addon.py, with its defaults."""
    p = rc.build_parser()
    p.description = __doc__.split("\n\n")[0]
    p.add_argument("--readings", type=int, default=15, help="of each skin to a frame (15)")
    p.add_argument("--test-from", type=int, help="later episodes, from here (the last 30 %%)")
    p.add_argument("--side-mm", type=float, default=15.0, help="most added sideways, back (15)")
    p.add_argument("--near-mm", type=float, default=30.0, help="at the latch from here, mm (30)")
    p.add_argument("--settle", type=int, default=3, help="frames after the let-go not used (3)")
    p.add_argument("--camera", default=ta.frames.KEY, help=f"the video feature ({ta.frames.KEY})")
    return p


def main(argv: list[str] | None = None) -> int:
    """Print the report, and write every number to --json if given."""
    args = build_parser().parse_args(argv)
    result = run(args, network(args))
    print(describe(result))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
