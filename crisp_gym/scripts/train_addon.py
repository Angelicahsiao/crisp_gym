"""Train the add-on for GR00T on a Franka recording: it reads the wrist picture and the skins.

What it is: ROADMAP F8 as the owner decided it on 2026-12-31; RUN_SHEETS sheet
36 runs it. GR00T reads no touch and finds the latch itself. The add-on is a
small model on top of it, 15 times a second, that adds to its targets, and it
knows from the wrist picture which stage it is. READ-ONLY for the dataset;
--output saves the add-on. Nothing here runs on the robot.
Runs on: the original GPU PC (torch, torchvision, PyAV; the dataset with its
videos).
Imports: beside this file addon_stages.py (the stages, the live switch, what
each stage allows), addon_picture.py (the model that reads the picture),
refit_corrector.py (the frames, the push network, the scores),
latch_approaches.py and latch_frames.py (the report, the videos),
latch_presses.py, inspect_tactile.py, press_encoder.py, tactile_corrector.py;
crisp_gym/util/rot6d.py; torch once it trains.
Tested by: tests/test_train_addon.py.

Two models, so that the stage can be checked by itself. The stage reader sees
one wrist picture: on the way, at the latch, or handle out. The push network
is the one refit_corrector.py fitted: both skins at t-2..t, the measured
positions at t-2 and t-1, GR00T's targets for t..t+3 (here the arm's true
future, which GR00T only guesses), and two flags more: touching, handle out.
It learns what the operators' command added to GR00T's target, one frame on:
  in front of the latch  nothing touched yet: it may push, never hold back
  pressing               touching, handle in: a push, up to the robot's cap
  the door's pull        touching, handle out: it never pushes
On the way, and with the handle out and nothing touched, it adds nothing.
Sideways and back it adds at most --side-mm.
Scored on episodes neither model saw: the push network learns and is tested on
the stage as readers of other episodes saw it, put through the live switch.
Beside it: GR00T's targets alone; the skins without the picture (sheet 35's);
the true stage, the best a picture could do; and without GR00T's targets.
Standing still: in front of the latch, with the arm and GR00T's targets at
rest, does the add-on push on? A model that learned to push with the speed
would stay there with them, however good its score.

    python crisp_gym/crisp_gym/scripts/train_addon.py \
        outputs/latch_presses_marked.json --json outputs/addon.json --output outputs/addon
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Iterator

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_picture as pic  # noqa: E402 - beside this file
import addon_report as ar  # noqa: E402 - beside this file
import addon_stages as st  # noqa: E402 - beside this file
import inspect_tactile as it  # noqa: E402 - beside this file
import latch_approaches as ap  # noqa: E402 - beside this file
import latch_frames as frames  # noqa: E402 - beside this file
import latch_presses as lp  # noqa: E402 - beside this file
import press_encoder as pen  # noqa: E402 - beside this file
import refit_corrector as rc  # noqa: E402 - beside this file
import tactile_corrector as tc  # noqa: E402 - beside this file

from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

FITTED = ("skins", "picture", "truth", "no_plan")
COMPARED = (  # is the first closer to the operators than the second, and where
    ("picture", "nothing", "front"),
    ("picture", "skins", "press"),
    ("picture", "skins", "pull"),
    ("picture", "truth", "press"),
    ("picture", "no_plan", "press"),
)
FLAGS = ["touching", "handle out"]  # what the push network gets beside the refit's inputs
PUSH_MM = 1.0  # a push added once the handle is out counts from here


# ---- the frames ----


def load(args: argparse.Namespace) -> dict:
    """The refit's frames, in episodes whose stages are known and that have a video.

    More than refit_corrector.load: `asked`, the operators' next command as
    recorded, not held to the cap; `stage`, what the pictures should say
    (addon_stages.label); `at` and `out`, the true stage of every frame;
    `tail`, the touching frames just after the let-go of the press that did
    it; `opened`, those presses; `where`, the videos; `left_out`.
    """
    report, root, info, key = ap.source(args)
    data = rc.load(args)
    cols = lp.read_frames(root, None)[1]
    pos, rot = cols[it.POSE_KEY][:, :3], rot6d_to_mat(cols[it.POSE_KEY][:, 3:9])
    data["pos_mm"] = 1e3 * pos
    nxt = tc.shifted(data["episode"], 1)
    data["asked"] = rc.lead(pos, rot, cols[it.COMMAND_KEY][nxt, :3])
    everyone = [ep["episode"] for ep in report["episodes"]]
    where = frames.videos(root, info, key, everyone)
    opened = [
        ep["episode"]
        for ep in report["episodes"]
        if (ep["attempts"] or {}).get("success_of") is not None
    ]
    seen = [e for e in opened if e in where and where[e][0].exists()]
    left = {
        "no try that worked": sorted(set(everyone) - set(opened)),
        "no video": sorted(set(opened) - set(seen)),
    }
    if len(seen) < 2 * rc.ASIDE:
        raise SystemExit(f"under {2 * rc.ASIDE} episodes with a try that worked and a video")
    keep = np.isin(data["episode"], seen)
    cut = {k: v[keep] for k, v in data.items() if isinstance(v, np.ndarray)}
    data.update(cut, base={k: v[keep] for k, v in data["base"].items()})
    data["fps"], data["where"] = float(info.get("fps") or 15), {e: where[e] for e in seen}
    data["left_out"] = {why: eps for why, eps in left.items() if eps}
    report["episodes"] = [ep for ep in report["episodes"] if ep["episode"] in seen]
    data["stage"], data["opened"] = st.label(report, data, args.near_mm, args.settle)
    past, out, tail = (np.zeros(keep.sum(), dtype=bool) for _ in range(3))
    margin = round(args.margin_s * data["fps"])
    for press in data["opened"]:
        rows = np.flatnonzero(data["episode"] == press["episode"])
        past[rows], out[rows] = rows > press["hardest"], rows > press["let_go"]
        tail[rows] = out[rows] & (rows <= press["let_go"] + margin) & (data["phase"][rows] == 2)
    data["at"], data["out"], data["tail"] = (data["stage"] == st.AT) | (past & ~out), out, tail
    return data


def places(data: dict) -> dict[str, np.ndarray]:
    """The frames of each stage, by the marks: what every score is over."""
    touch, at, out, phase = (data[k] for k in ("touch", "at", "out", "phase"))
    tried = (phase > 0) & (~out | data["tail"])  # a push after the handle came out is no try
    return {
        "way": ~at & ~out & ~touch,
        "front": at & ~touch & ~tried,
        "press": tried,
        "rising": tried & (phase == 1),
        "easing": tried & (phase == 2),
        "free": out & ~touch,
        "pull": out & touch & ~tried,
    }


def operators(data: dict, masks: dict[str, np.ndarray]) -> dict[str, dict]:
    """Per stage how far the operators' command stood from the fingertips, mm, as recorded.

    along (+ is ahead): 10, 50 and 90 %; sideways: 50 and 90 %; plan: GR00T's
    target along, 50 %.
    """
    out = {}
    for place in ar.STAGES:
        lead, plan = data["asked"][masks[place]], data["plan"][masks[place]]
        out[place] = {"frames": len(lead)}
        if len(lead):
            side = np.linalg.norm(lead[:, :2], axis=1)
            out[place]["along"] = np.percentile(lead[:, 2], [10, 50, 90]).tolist()
            out[place]["sideways"] = np.percentile(side, [50, 90]).tolist()
            out[place]["plan"] = float(np.median(plan[:, 2]))
    return out


# ---- the stage from the picture ----


def reader(args: argparse.Namespace) -> Callable[[], Any]:
    """Make the picture's model, afresh for every fit."""
    settings = {"weights": args.weights, "epochs": args.reader_epochs, "batch": args.batch}
    return lambda: pic.StageReader(**settings, lr=args.lr, seed=args.seed)


def read_stages(
    data: dict, args: argparse.Namespace, make: Callable[[], Any]
) -> tuple[np.ndarray, np.ndarray, Any]:
    """(each frame's reading, by a reader that never saw its episode; later; the reader to keep).

    `later`: the readings of the episodes from --test-from on, by a reader of
    the earlier ones only, NaN elsewhere. The one to keep learned from all. A
    frame whose picture the video lacks reads NaN.
    """
    episode = data["episode"]

    def shots(rows: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """The rows that have a picture, with them, an episode at a time."""
        mine = {e: rows[episode[rows] == e] for e in np.unique(episode[rows]).tolist()}
        asked = {e: data["frame"][k] for e, k in mine.items()}
        for e, got, x in pic.read_episodes(data["where"], data["fps"], asked, args.shrink):
            if len(got):
                yield mine[e][got], x

    rc.say(f"reading the pictures to learn from, of {len(data['where'])} episodes")
    rows, images, n = st.pick(data["stage"], episode, data["opened"], args.most), None, 0
    for k, x in shots(rows.copy()):
        if images is None:
            images = np.empty((len(rows), *x.shape[1:]), np.uint8)
        rows[n : n + len(k)], images[n : n + len(k)] = k, x
        n += len(k)
    rows, stage = rows[:n], data["stage"][rows[:n]]
    fold = pen.fold_of(episode, args.folds, args.seed)
    later, args.test_from = pen.later_of(episode, args.test_from)

    def learn(who: str, known: np.ndarray) -> Any:
        rc.say(f"  the stage reader {who}: learning from {known.sum():,} pictures")
        return make().fit(images, stage, np.flatnonzero(known))

    readers = [learn(f"without group {f + 1}", fold[rows] != f) for f in range(args.folds)]
    earlier = learn(f"of the episodes before {args.test_from}", later[rows] == 0)
    keep = learn("to keep", np.ones(n, dtype=bool))
    rc.say("reading the stage from every picture")
    readings, on_later = (np.full((len(episode), len(st.NAMES)), np.nan) for _ in range(2))
    for k, x in shots(np.arange(len(episode))):
        readings[k] = readers[fold[k[0]]].predict(x)
        if later[k[0]]:
            on_later[k] = earlier.predict(x)
    return readings, on_later, keep


# ---- the push ----


def known_to(name: str, data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(touching, at the latch, handle out) on every frame, as the row `name` can know them."""
    if name == "skins":
        never = np.zeros(len(data["touch"]), dtype=bool)
        return data["touch"], never, never
    if name == "truth":
        return data["touch"], data["at"], data["out"]
    return data["touch"], data["saw_at"], data["saw_out"]


def inputs_for(name: str, data: dict, still: bool = False) -> dict[str, np.ndarray]:
    """What the row `name` reads; `still`: with the arm and GR00T's targets at rest."""
    x, motion = dict(data["base"]), data["base"]["motion"]
    if still:
        motion = np.zeros_like(motion)
    if name == "no_plan":
        motion = motion[:, : 3 * len(tc.PAST)]
    if name != "skins":
        touch, _, out = known_to(name, data)
        motion = np.c_[motion, touch, out]
    return {**x, "motion": motion}


def wanted(name: str, data: dict, args: argparse.Namespace) -> np.ndarray:
    """What the operators' command added to GR00T's target, as far as the row `name` may, mm.

    Its push ends at the robot's cap, counted from the fingertips.
    """
    x = st.allowed(data["asked"] - data["plan"], *known_to(name, data), args.side_mm)
    x[:, 2] = np.minimum(x[:, 2], np.maximum(args.cap_mm - data["plan"][:, 2], 0.0))
    return x


def aside_of(episode: np.ndarray, seed: int) -> np.ndarray:
    """One episode in rc.ASIDE, to say when a fit stops."""
    return pen.fold_of(episode, rc.ASIDE, seed) == 0


def held_out(
    name: str, data: dict, args: argparse.Namespace, make: Callable[[int], Any], seed: int
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """(what `name` adds on every frame, mm; the same standing still; the epochs kept).

    Each episode's numbers come from a fit that never saw it.
    """
    episode, know = data["episode"], known_to(name, data)
    x, at_rest = inputs_for(name, data), inputs_for(name, data, still=True)
    want, active = wanted(name, data, args), know[0] | (know[1] & ~know[2])
    fold, stopped = pen.fold_of(episode, args.folds, seed), []
    added, still = np.zeros_like(want), np.zeros_like(want)
    for f in range(args.folds):
        fit, test = active & (fold != f), active & (fold == f)
        model = make(seed).fit(
            {k: v[fit] for k, v in x.items()}, want[fit], aside_of(episode[fit], seed)
        )
        stopped.append(int(model.stopped))
        if test.any():
            added[test] = model.predict({k: v[test] for k, v in x.items()})
            still[test] = model.predict({k: v[test] for k, v in at_rest.items()})
    return *(st.allowed(y, *know, args.side_mm) for y in (added, still)), stopped


def final(data: dict, args: argparse.Namespace, make: Callable[[int], Any]) -> Any:
    """The push network to keep: fitted as the scored ones, on every episode."""
    touch, at, out = known_to("picture", data)
    fit = touch | (at & ~out)
    x = {k: v[fit] for k, v in inputs_for("picture", data).items()}
    want = wanted("picture", data, args)[fit]
    return make(args.seed).fit(x, want, aside_of(data["episode"][fit], args.seed))


# ---- the scores ----


def theirs(data: dict, args: argparse.Namespace) -> np.ndarray:
    """The operators' command as recorded, seen from the fingertips, mm: what every row aims at.

    Within the add-on's size limits, whatever the stage: it may push, hold back
    and pull. So what a stage does not allow shows up as an error.
    """
    yes = np.ones(len(data["touch"]), dtype=bool)
    x = st.allowed(data["asked"] - data["plan"], yes, yes, ~yes, args.side_mm)
    return rc.held(data["plan"] + x, args.cap_mm)


def tally(
    added: np.ndarray, true: np.ndarray, data: dict, masks: dict, index: np.ndarray, cap_mm: float
) -> dict[str, np.ndarray]:
    """Per place [episodes, 4], as refit_corrector.tally: the command against `theirs`."""
    off = rc.held(data["plan"] + added, cap_mm) - true
    cols = np.c_[np.ones(len(off)), off[:, 2], off[:, 2] ** 2, (off[:, :2] ** 2).sum(1)]
    out = {place: np.zeros((index.max() + 1, 4)) for place in masks}
    for place, m in masks.items():
        np.add.at(out[place], index[m], cols[m])
    return out


def at_rest(still: np.ndarray, front: np.ndarray) -> dict:
    """What the add-on adds along the fingertips in front of the latch while all stands still."""
    along = still[front, 2]
    share = float((along >= ar.GOES_MM).mean())
    return {"along": np.percentile(along, [10, 50, 90]).tolist(), "share": share}


def score_rows(
    data: dict, masks: dict, index: np.ndarray, args: argparse.Namespace, make: Callable[[int], Any]
) -> dict:
    """Every row fitted and scored, --passes times over with other groups of episodes."""
    true, passes, stops, pushes, still = theirs(data, args), [], [], [], {}
    after = [k for k in ("free", "pull") if masks[k].any()]
    for p in range(args.passes):
        rc.say(f"the push: pass {p + 1} of {args.passes}, {args.folds} groups of episodes")
        tallies, kept, late = {}, {}, {}
        for name in ar.ROWS:
            added = np.zeros_like(data["plan"])
            if name in FITTED:
                added, rest, kept[name] = held_out(name, data, args, make, args.seed + p)
                still.setdefault(name, at_rest(rest, masks["front"]))
            tallies[name] = tally(added, true, data, masks, index, args.cap_mm)
            late[name] = {k: float((added[masks[k], 2] > PUSH_MM).mean()) for k in after}
        passes.append(tallies)
        stops.append(kept)
        pushes.append(late)

    def every(name: str, at: str) -> np.ndarray:
        return np.array([p[name][at] for p in passes])

    compared = []
    for a, b, at in COMPARED:
        d = rc.closer(every(a, at), every(b, at))
        compared.append({"a": a, "b": b, "at": at, **d, "answer": rc.answer(d)})
    share = {n: {k: float(np.mean([p[n][k] for p in pushes])) for k in after} for n in ar.ROWS}
    return {
        "rows": {n: rc.score({at: every(n, at).mean(0) for at in masks}) for n in ar.ROWS},
        "pushes": {n: {"free": None, "pull": None, **k} for n, k in share.items()},
        "compared": compared,
        "still": still,
        "epochs_kept": {n: [epoch for s in stops for epoch in s[n]] for n in FITTED},
    }


def run(
    args: argparse.Namespace, make: Callable[[int], Any], make_reader: Callable[[], Any]
) -> dict:
    """Load, read the stages, fit and score every row; save the add-on if asked."""
    data = load(args)
    names, index = np.unique(data["episode"], return_inverse=True)
    args.folds = min(args.folds, len(names))
    masks = places(data)
    if not masks["front"].any() or not (masks["press"] & data["touch"]).any():
        raise SystemExit("no frame in front of the latch, or no press that the skins felt")
    readings, later, eyes = read_stages(data, args, make_reader)
    data["saw_at"], data["saw_out"] = st.follow(readings, data["episode"])
    scores = score_rows(data, masks, index, args, make)
    if args.output:
        save(args.output, final(data, args, make), eyes, data, args)
    counts = {"all": len(index), "touching": int(data["touch"].sum())}
    counts["other"] = int((~np.any([masks[k] for k in ar.STAGES], axis=0)).sum())
    judged = (
        st.judge(p, data["stage"], data["opened"], data, data["fps"]) for p in (readings, later)
    )
    return {
        "dataset": data["dataset"],
        "episodes": len(names),
        "left_out": data["left_out"],
        "fps": data["fps"],
        "frames": counts,
        "operators": operators(data, masks),
        **dict(zip(("readings", "readings_later"), judged, strict=True)),
        **scores,
        "seen": {str(e): np.round(readings[data["episode"] == e], 3).tolist() for e in names},
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }


# ---- the add-on on disk ----


def save(out: Path, push: Any, eyes: Any, data: dict, args: argparse.Namespace) -> None:
    """Both models and all the robot needs to run them as here, in a new directory."""
    import torch

    same = ("cap_mm", "side_mm", "camera", "shrink", "zero_s", "min_counts", "noise_k", "near_mm")
    meta = {
        "what": "add-on for GR00T: mm to add to its target, TCP frame (train_addon.py)",
        "dataset": data["dataset"],
        "episodes": len(np.unique(data["episode"])),
        "fps": data["fps"],
        "flags": FLAGS,
        "stages": list(st.NAMES),
        "switch": {"sure": st.SURE, "frames": st.SURE_FRAMES},
        **{k: getattr(args, k) for k in same},
    }
    tc.save(push, out, meta)
    torch.save(eyes.state(), out / "stage_reader.pt")


def restore(path: Path, device: str | None = None) -> tuple[Any, Any, dict]:
    """(the push network, the stage reader, the settings) that `save` wrote."""
    import torch

    push, meta = tc.load_model(path)
    state = torch.load(path / "stage_reader.pt", map_location="cpu", weights_only=True)
    return push, pic.StageReader.restored(state, device), meta


# ---- the command line ----


def build_parser() -> argparse.ArgumentParser:
    """The command line: refit_corrector.py's and the picture's; the defaults are sheet 36's."""
    p = rc.build_parser()
    p.description = __doc__.split("\n\n")[0]
    p.add_argument("--output", type=Path, help="save the add-on in this new directory")
    p.add_argument("--side-mm", type=float, default=15.0, help="most added sideways, back (15)")
    p.add_argument("--near-mm", type=float, default=30.0, help="at the latch from here, mm (30)")
    p.add_argument("--settle", type=int, default=3, help="frames after the let-go not used (3)")
    p.add_argument("--camera", default=frames.KEY, help=f"the video feature ({frames.KEY})")
    p.add_argument("--shrink", type=int, default=2, help="pictures this many times smaller (2)")
    p.add_argument("--most", type=int, default=40, help="pictures per stage and episode (40)")
    p.add_argument("--test-from", type=int, help="later episodes, from here (the last 30 %%)")
    p.add_argument("--reader-epochs", type=int, default=6, help="the stage reader's (6)")
    p.add_argument("--batch", type=int, default=64, help="pictures at a time (64)")
    p.add_argument("--lr", type=float, default=3e-4, help="the stage reader's rate (3e-4)")
    p.add_argument("--weights", default="imagenet", help="imagenet, a .pth file, or none")
    return p


def main(argv: list[str] | None = None) -> int:
    """Print the report; write every number to --json and the add-on to --output if given."""
    args = build_parser().parse_args(argv)
    if args.output and args.output.exists():
        raise SystemExit(f"{args.output} exists; choose a new --output or delete it first")
    result = run(args, rc.network(args), reader(args))
    print(ar.describe(result))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result))
        print(f"\nwrote {args.json}" + (f" and {args.output}" if args.output else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
