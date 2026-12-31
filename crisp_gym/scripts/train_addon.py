"""Train the add-on for GR00T on a Franka recording: it reads the wrist picture and the skins.

What it is: ROADMAP F8 as the owner decided it on 2026-12-31; RUN_SHEETS sheet
37 runs it. GR00T reads no touch and finds the latch itself. The add-on is a
small model on top of it, 15 times a second; it knows from the wrist picture
which stage it is, and addon_live.py says what it does in each. READ-ONLY for
the dataset; --output saves the add-on. Nothing here runs on the robot.
Runs on: the original GPU PC (torch, torchvision, PyAV; the dataset with its
videos).
Imports: beside this file addon_live.py (what the add-on does), addon_stages.py
(the stages, the live switch), addon_replay.py (the rule over the recordings),
addon_picture.py (the model that reads the picture), addon_report.py,
refit_corrector.py (the frames, the push network, the scores),
latch_approaches.py and latch_frames.py (the report, the videos),
latch_presses.py, inspect_tactile.py, press_encoder.py, tactile_corrector.py;
crisp_gym/util/rot6d.py; torch once it trains.
Tested by: tests/test_train_addon.py.

Two models, so that the stage can be checked by itself. The stage reader sees
one wrist picture: on the way, at the latch, or handle out. The push network
is the one refit_corrector.py fitted: both skins at t-2..t, the measured
positions at t-2 and t-1, GR00T's targets for t..t+3 (here the arm's true
future, which GR00T only guesses), and whether the handle is out. It learns
from the operators, on touching frames, with the stage from the marks:
  pressing         up to a try's hardest push: how far ahead of the fingertips
                   the command went in that try, the same on all its frames,
                   held to the robot's cap; it does not see how far along
                   GR00T's targets stand, and does not follow them
  the door's pull  and letting go of the latch once the handle is out: what the
                   command added to GR00T's target, sideways and back
Between a try's hardest push and its let-go nobody knows whether the handle is
in or out: nothing is learned there. In front of the latch the network has no
part: there the slow forward move of addon_live.py goes on.
Scored on episodes neither model saw, with the stage as readers of other
episodes saw it, put through the live rule. Beside it: GR00T's targets alone; a
push to the cap in every press, which needs no network; and the true stage,
the best a picture could do.

    python crisp_gym/crisp_gym/scripts/train_addon.py \
        outputs/latch_presses_marked2.json --json outputs/addon2.json --output outputs/addon2
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Iterator

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_live as lv  # noqa: E402 - beside this file
import addon_picture as pic  # noqa: E402 - beside this file
import addon_replay as rp  # noqa: E402 - beside this file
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

COMPARED = (  # is the first closer to the operators than the second, and where
    ("picture", "nothing", "push"),
    ("picture", "plain", "push"),
    ("picture", "truth", "push"),
    ("picture", "nothing", "pull"),
)
PUSH_MM = 1.0  # a push added once the handle is out counts from here
SHORT_MM = 2.0  # a press this far under the operators' falls short: 0.8 N at 400 N/m


# ---- the frames ----


def load(args: argparse.Namespace) -> dict:
    """The refit's frames, in episodes whose stages are known and that have a video.

    More than refit_corrector.load: `asked`, the operators' next command as
    recorded, not held to the cap; `stage`, what the pictures should say
    (addon_stages.label); `at` and `out`, the true stage of every frame;
    `tail`, the touching frames just after the let-go of the press that did
    it; `opened`, those presses; `try`, each try up to its hardest push, and
    `pushed`, how far ahead the command went in it, held to the cap; `pos_mm`
    and `rot`, the TCP; `where`, the videos; `left_out`.
    """
    report, root, info, key = ap.source(args)
    data = rc.load(args)
    cols = lp.read_frames(root, None)[1]
    pos, rot = cols[it.POSE_KEY][:, :3], rot6d_to_mat(cols[it.POSE_KEY][:, 3:9])
    data["pos_mm"], data["rot"] = 1e3 * pos, rot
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
    begun, out, tail = (np.zeros(keep.sum(), dtype=bool) for _ in range(3))
    margin = round(args.margin_s * data["fps"])
    for press in data["opened"]:
        rows = np.flatnonzero(data["episode"] == press["episode"])
        begun[rows], out[rows] = rows > press["start"], rows > press["let_go"]
        tail[rows] = out[rows] & (rows <= press["let_go"] + margin) & (data["phase"][rows] == 2)
    data["at"], data["out"], data["tail"] = (data["stage"] == st.AT) | (begun & ~out), out, tail
    data["try"] = st.rising(report, data, margin)
    data["pushed"] = np.clip(st.farthest(data["try"], data["asked"][:, 2]), 0.0, args.cap_mm)
    return data


def places(data: dict) -> dict[str, np.ndarray]:
    """The frames of each stage, by the marks."""
    touch, at, out, phase = (data[k] for k in ("touch", "at", "out", "phase"))
    tried = (phase > 0) & (~out | data["tail"])  # a push after the handle came out is no try
    return {
        "way": ~at & ~out & ~touch,
        "front": at & ~touch & ~tried,
        "press": tried,
        "free": out & ~touch,
        "pull": out & touch & ~tried,
    }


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


def rule_of(data: dict, args: argparse.Namespace) -> lv.Rule:
    """The live rule with this run's settings."""
    return lv.Rule(fps=data["fps"], cap_mm=args.cap_mm, side_mm=args.side_mm)


def true_acts(data: dict) -> np.ndarray:
    """What the add-on should do with the skins on each frame, by the marks: what it learns from."""
    push, pull = (data["try"] >= 0) & data["touch"], data["out"] & data["touch"]
    return np.where(push, lv.PUSH, np.where(pull, lv.PULL, lv.NOTHING))


def wanted(data: dict, act: np.ndarray, rule: lv.Rule) -> np.ndarray:
    """What the push network should say where the add-on does `act`: [n, 3], mm, TCP frame.

    In a push: sideways what the operators' command added to GR00T's target;
    along the fingertips how far ahead of them it went in that try. In the
    door's pull: what it added sideways and back.
    """
    x = lv.over_plan(data["asked"] - data["plan"], act, rule.side_mm)
    push = act == lv.PUSH
    x[push, 2] = data["pushed"][push]
    return x


def inputs_for(data: dict, act: np.ndarray) -> dict[str, np.ndarray]:
    """What the push network reads where the add-on does `act`."""
    return {**data["base"], "motion": lv.reads(data["base"]["motion"], act == lv.PULL)}


def says(push: Any, data: dict, act: np.ndarray) -> np.ndarray:
    """What the push network says on the frames where the add-on asks it, mm; 0 elsewhere."""
    out, ask = np.zeros((len(act), 3)), np.isin(act, (lv.PUSH, lv.PULL))
    if ask.any():
        out[ask] = push.predict({k: v[ask] for k, v in inputs_for(data, act).items()})
    return out


def aside_of(episode: np.ndarray, seed: int) -> np.ndarray:
    """One episode in rc.ASIDE, to say when a fit stops."""
    return pen.fold_of(episode, rc.ASIDE, seed) == 0


def fitted(
    data: dict, truth: np.ndarray, rule: lv.Rule, push: Any, seed: int, known: np.ndarray
) -> Any:
    """The push network, fitted on the frames to learn from in the `known` episodes."""
    fit = known & (truth != lv.NOTHING)
    x = {k: v[fit] for k, v in inputs_for(data, truth).items()}
    return push.fit(x, wanted(data, truth, rule)[fit], aside_of(data["episode"][fit], seed))


def held_out(
    data: dict,
    act: dict[str, np.ndarray],
    rule: lv.Rule,
    args: argparse.Namespace,
    make: Callable[[int], Any],
    seed: int,
) -> tuple[dict[str, np.ndarray], list[int]]:
    """(for each way to know the stage what the push network says, mm; the epochs kept).

    Each episode's numbers come from a fit that never saw it.
    """
    fold, stopped = pen.fold_of(data["episode"], args.folds, seed), []
    said = {name: np.zeros_like(data["plan"]) for name in act}
    for f in range(args.folds):
        push = fitted(data, act["truth"], rule, make(seed), seed, fold != f)
        stopped.append(int(push.stopped))
        for name, a in act.items():
            said[name] += says(push, data, np.where(fold == f, a, lv.NOTHING))
    return said, stopped


def final(
    data: dict,
    truth: np.ndarray,
    rule: lv.Rule,
    args: argparse.Namespace,
    make: Callable[[int], Any],
) -> Any:
    """The push network to keep: fitted as the scored ones, on every episode."""
    return fitted(data, truth, rule, make(args.seed), args.seed, np.ones(len(truth), dtype=bool))


# ---- the scores ----


def theirs(data: dict, truth: np.ndarray, rule: lv.Rule) -> np.ndarray:
    """The operators' command seen from the fingertips, mm: what every row aims at.

    Within the add-on's limits; in a try as far ahead as it went in it. In the
    door's pull also where it stood ahead of GR00T's target: the add-on never
    pushes there, so that shows up as an error.
    """
    aim = lv.leads(truth, data["plan"], wanted(data, truth, rule), rule)
    ahead = np.maximum((data["asked"] - data["plan"])[:, 2], 0.0)
    aim[:, 2] += np.where(truth == lv.PULL, ahead, 0.0)
    return rc.held(aim, rule.cap_mm)


def tally(got: np.ndarray, true: np.ndarray, masks: dict, index: np.ndarray) -> dict:
    """Per place [episodes, 4], as refit_corrector.tally: the command against `theirs`."""
    off = got - true
    cols = np.c_[np.ones(len(off)), off[:, 2], off[:, 2] ** 2, (off[:, :2] ** 2).sum(1)]
    out = {place: np.zeros((index.max() + 1, 4)) for place in masks}
    for place, m in masks.items():
        np.add.at(out[place], index[m], cols[m])
    return out


def reached(got: np.ndarray, data: dict, push: np.ndarray) -> list[dict]:
    """How far ahead the command got in each press that opened the latch, mm: theirs, and this."""
    out = []
    for press in data["opened"]:
        mine = push & (data["try"] == data["try"][press["start"]])
        if mine.any():
            far = {"theirs": data["pushed"][press["start"]], "this": got[mine, 2].max()}
            out.append({"episode": press["episode"], **{k: float(v) for k, v in far.items()}})
    return out


def score_rows(
    data: dict,
    act: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    rule: lv.Rule,
    args: argparse.Namespace,
    make: Callable[[int], Any],
) -> dict:
    """Every row scored on `push` and `pull`, --passes times over with other groups of episodes."""
    plan, true = data["plan"], theirs(data, act["truth"], rule)
    index = np.unique(data["episode"], return_inverse=True)[1]
    cap = np.broadcast_to([0.0, 0.0, rule.cap_mm], plan.shape)
    alone = lv.leads(np.full(len(plan), lv.NOTHING), plan, cap, rule)
    plain = lv.leads(act["picture"], plan, cap, rule)
    after = [k for k in ("free", "pull") if masks[k].any()]
    passes, stops, pushes, far = [], [], [], []
    for p in range(args.passes):
        rc.say(f"the push: pass {p + 1} of {args.passes}, {args.folds} groups of episodes")
        said, stopped = held_out(data, act, rule, args, make, args.seed + p)
        got = {name: lv.leads(act[name], plan, x, rule) for name, x in said.items()}
        got = {"nothing": alone, "plain": plain, **got}
        passes.append({n: tally(x, true, masks, index) for n, x in got.items()})
        far.append({n: reached(x, data, masks["push"]) for n, x in got.items()})
        ahead = {n: (x - alone)[:, 2] > PUSH_MM for n, x in got.items()}
        pushes.append({n: {k: float(x[masks[k]].mean()) for k in after} for n, x in ahead.items()})
        stops += stopped

    def every(name: str, at: str) -> np.ndarray:
        return np.array([p[name][at] for p in passes])

    def short(name: str) -> int:
        """In how many presses it falls short, over the passes."""
        few = [sum(x["this"] < x["theirs"] - SHORT_MM for x in f[name]) for f in far]
        return round(float(np.mean(few)))

    compared = []
    for a, b, at in COMPARED:
        d = rc.closer(every(a, at), every(b, at))
        compared.append({"a": a, "b": b, "at": at, **d, "answer": rc.answer(d)})
    share = {n: {k: float(np.mean([p[n][k] for p in pushes])) for k in after} for n in ar.ROWS}
    return {
        "rows": {
            n: rc.score({at: every(n, at).mean(0) for at in ("push", "pull")}) for n in ar.ROWS
        },
        "short": {n: short(n) for n in ar.ROWS},
        "reached": far[0]["picture"],
        "pushes": {n: {"free": None, "pull": None, **k} for n, k in share.items()},
        "compared": compared,
        "epochs_kept": stops,
    }


def run(
    args: argparse.Namespace, make: Callable[[int], Any], make_reader: Callable[[], Any]
) -> dict:
    """Load, read the stages, fit and score every row; save the add-on if asked."""
    data = load(args)
    names = np.unique(data["episode"])
    args.folds = min(args.folds, len(names))
    rule, truth, masks = rule_of(data, args), true_acts(data), places(data)
    for a, what in ((lv.PUSH, "in a press"), (lv.PULL, "with the handle out")):
        if not (truth == a).any():
            raise SystemExit(f"the skins never touch {what}, so the add-on cannot learn it")
    readings, later, eyes = read_stages(data, args, make_reader)
    judged = [
        st.judge(p, data["stage"], data["opened"], data, data["fps"]) for p in (readings, later)
    ]
    act = {"picture": rp.acts(readings, data, rule), "truth": truth}
    # once the picture shows the handle out the push is over; not if it said so before the press
    seen = (act["picture"] == lv.PULL) & ~np.isin(data["episode"], judged[0]["early"])
    masks["push"] = (truth == lv.PUSH) & ~seen
    scores = score_rows(data, act, masks, rule, args, make)
    if args.output:
        save(args.output, final(data, truth, rule, args, make), eyes, data, rule, args)
    counts = {"all": len(truth), "touching": int(data["touch"].sum())}
    counts["other"] = int((~np.any([masks[k] for k in ar.STAGES], axis=0)).sum())
    return {
        "dataset": data["dataset"],
        "episodes": len(names),
        "left_out": data["left_out"],
        "fps": data["fps"],
        "frames": counts,
        "operators": rp.stood(data, {k: masks[k] for k in ar.STAGES}),
        **dict(zip(("readings", "readings_later"), judged, strict=True)),
        "replay": rp.told(act["picture"], readings, data, rule),
        **scores,
        "seen": {str(e): np.round(readings[data["episode"] == e], 3).tolist() for e in names},
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }


# ---- the add-on on disk ----


def save(
    out: Path, push: Any, eyes: Any, data: dict, rule: lv.Rule, args: argparse.Namespace
) -> None:
    """Both models and all the robot needs to run them as here, in a new directory."""
    import torch

    same = ("camera", "shrink", "zero_s", "min_counts", "noise_k", "near_mm")
    meta = {
        "what": "add-on for GR00T (train_addon.py): what addon_live.Live asks it, mm, TCP frame",
        "dataset": data["dataset"],
        "episodes": len(np.unique(data["episode"])),
        "rule": asdict(rule),
        "stages": list(st.NAMES),
        "switch": {"sure": st.SURE, "frames": st.SURE_FRAMES},
        **{k: getattr(args, k) for k in same},
    }
    tc.save(push, out, meta)
    torch.save(eyes.state(), out / "stage_reader.pt")


def restore(path: Path, device: str | None = None) -> tuple[Any, Any, lv.Rule, dict]:
    """(the push network, the stage reader, the live rule, the settings) that `save` wrote."""
    import torch

    push, meta = tc.load_model(path)
    if "rule" not in meta:
        raise SystemExit(
            f"{path} is an add-on from before the live rule: its push goes on top of GR00T's"
            " target and lets go with it (RUN_SHEETS sheet 36); train it again (sheet 37)"
        )
    state = torch.load(path / "stage_reader.pt", map_location="cpu", weights_only=True)
    return push, pic.StageReader.restored(state, device), lv.Rule(**meta["rule"]), meta


# ---- the command line ----


def build_parser() -> argparse.ArgumentParser:
    """The command line: refit_corrector.py's and the picture's; the defaults are sheet 37's."""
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
