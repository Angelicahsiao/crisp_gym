"""Refit the tactile corrector on a Franka recording: do real skins help it press (ROADMAP F8)?

What it is: F8's step 3, offline; RUN_SHEETS sheet 35 runs it. The corrector
(the "add-on") is the small tactile model on top of a planner that reads no
touch (GR00T); it adds a push to the planner's targets (tactile_corrector.py,
so far fitted in simulation only). This fits the same network on recordings
and scores it on episodes it never saw, beside two simple rules. READ-ONLY; it
writes no model: that comes with the code that runs it on the robot (step 4).
Runs on: the original GPU PC, or any machine with numpy, pandas, pyarrow and
torch; CPU only, 10 to 15 minutes for 50,000 frames.
Imports: beside this file tactile_corrector.py and command_correction.py (the
inputs and the network), press_encoder.py (when the pads touch, the groups of
episodes), latch_presses.py and inspect_tactile.py (reading the dataset);
crisp_gym/util/rot6d.py; torch once it fits.
Tested by: tests/test_refit_corrector.py.

Reads, at frame t: both skins at t-2..t (6 x 12 counts, log scale), the
measured position at t-2 and t-1, and the planner's targets for t..t+3. GR00T
is trained to output the measured pose one frame later, so here those are the
measured positions at t+1..t+4: the arm's true future, which GR00T only
guesses ("no plan" shows how much rests on it). Never the command, nor how far
it leads the arm now: a model could copy that, look good here, and on the
robot never raise its push.
Learns: where the operators' command stood one frame later, over the planner's
target, held as the robot's push cap would (`max_push_lead_m`, `--cap-mm`): at
most the cap ahead of the measured fingertips; sideways and back as recorded.
In mm of lead: 1 mm is 0.4 N at 400 N/m. Without a touch it adds nothing, as
the simulated one, so it learns from the touching frames only.
Rows, each the command it would give, after the cap, against the operators':
nothing added, the planner alone; two rules, push at the cap while touching,
and the same unless the planner's targets back off by over 1 mm within 4
frames; "no skins", the same network without them, fitted on every frame, as
it cannot know when it touches; "touching or not", all it knows of the skins;
the skins; "+ moved", also how far the fingertips have moved since the touch
began (no latch position is given); "no plan".
Where: at the latch, the tries latch_presses.py found (its JSON), each with
its touching frames at most `--margin-s` before and after the arm's push.
There a command more than the cap behind the fingertips counts as the cap: the
arm no longer pushes, how fast it leaves is the planner's. And in the other
touches (the door's pull, handling). `--folds` groups of episodes, each scored
by a model fitted on the others, `--passes` times over. A difference is clear
when its 95 % interval over the episodes leaves out zero and all passes agree.

    python crisp_gym/crisp_gym/scripts/refit_corrector.py \
        outputs/latch_presses_marked.json --json outputs/refit_corrector.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import command_correction as cc  # noqa: E402 - beside this file
import inspect_tactile as it  # noqa: E402 - beside this file
import latch_presses as lp  # noqa: E402 - beside this file
import press_encoder as pen  # noqa: E402 - beside this file
import tactile_corrector as tc  # noqa: E402 - beside this file

from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

ROWS = {
    "nothing": "nothing added",
    "cap": "push at the cap",
    "cap_on": "cap unless plan backs off",
    "blind": "no skins",
    "flag": "touching or not",
    "skins": "the skins",
    "moved": "the skins + moved",
    "no_plan": "the skins, no plan",
}
FITTED = ("blind", "flag", "skins", "moved", "no_plan")
PLACES = {"tries": "at the latch", "other": "in the other touches"}
COMPARED = (  # is the first closer to the operators than the second, and where
    ("skins", "blind", "tries"),
    ("skins", "flag", "tries"),
    ("skins", "cap", "tries"),
    ("skins", "cap", "other"),
    ("skins", "cap_on", "tries"),
    ("skins", "cap_on", "other"),
    ("moved", "skins", "tries"),
    ("skins", "no_plan", "tries"),
)
PADS = ("tactile_left", "tactile_right")
SMALL_MM = 5.0  # an error counts by its square up to here, by its size beyond (Huber)
BACK_MM = 1.0  # the plan backs off: this far back along the fingertips at its last frame
ASIDE = 5  # one in so many of the fitted episodes says when to stop
PATIENCE = 20  # epochs without a better one before a fit stops
DRAWS = 2000  # resamples of the episodes for an interval
say = partial(print, file=sys.stderr, flush=True)  # progress; the report alone goes to stdout


# ---- the frames ----


def lead(pos: np.ndarray, rot: np.ndarray, target: np.ndarray) -> np.ndarray:
    """How far `target` stands ahead of the measured TCP, in its frame, mm (z: the fingertips)."""
    return 1e3 * cc.to_tcp(rot, target - pos)


def held(leads: np.ndarray, cap_mm: float) -> np.ndarray:
    """The leads as the robot's push cap passes them: at most cap_mm along the fingertips."""
    return np.c_[leads[:, :2], np.minimum(leads[:, 2], cap_mm)]


def since_touch(
    pos: np.ndarray, rot: np.ndarray, touch: np.ndarray, episode: np.ndarray, gap: int
) -> np.ndarray:
    """How far the TCP has moved since the current touch began (its frame, m); 0 without a touch.

    A touch that comes back within `gap` frames goes on; an episode starts anew.
    """
    out, start, last = np.zeros((len(pos), 3)), 0, None
    for i in np.flatnonzero(touch):
        if last is None or episode[i] != episode[last] or i - last - 1 > gap:
            start = i
        out[i], last = rot[i].T @ (pos[i] - pos[start]), i
    return out


def phases(report: dict, data: dict, margin: int) -> tuple[np.ndarray, int]:
    """(1 up to a try's hardest push, 2 after it, 0 outside the tries, per frame; how many tries).

    A try: the arm's press as latch_presses.py found it, and the touching
    frames at most `margin` before and after it.
    """
    phase, cores = np.zeros(len(data["episode"]), dtype=int), []
    for ep in report["episodes"]:
        rows = np.flatnonzero(data["episode"] == ep["episode"])
        if not len(rows):
            raise SystemExit(f"the report is of another dataset: no episode {ep['episode']} here")
        for i in (ep["attempts"] or {"tries": []})["tries"]:
            s, k, e = np.searchsorted(data["frame"][rows], ep["arm_presses"][i]["frames"])
            before, after = rows[max(0, s - margin) : s], rows[e + 1 : e + 1 + margin]
            phase[before[data["touch"][before]]] = 1
            phase[after[data["touch"][after]]] = 2
            cores.append((rows[s : k + 1], rows[k + 1 : e + 1]))
    for up, down in cores:  # last: a neighbour's margin never cuts into a try
        phase[up], phase[down] = 1, 2
    return phase, len(cores)


def load(args: argparse.Namespace) -> dict:
    """Every frame: what the add-on may read, what the operators did next, touches and tries.

    Leads are in the TCP frame of the frame itself, mm. `plan`: the planner's
    target; `want`: the operators' command one frame later, held to the cap.
    """
    report = json.loads(args.report.read_text())
    root = args.dataset or Path(report["dataset"])
    info, cols = lp.read_frames(root, None)
    if it.COMMAND_KEY not in cols or not np.abs(cols[it.COMMAND_KEY]).any():
        raise SystemExit(f"{root}: no command in it ({it.COMMAND_KEY}), so nothing to learn from")
    fps, episode = float(info.get("fps") or 15), cols["episode"]
    pos, rot = cols[it.POSE_KEY][:, :3], rot6d_to_mat(cols[it.POSE_KEY][:, 3:9])
    left, right = (np.nan_to_num(cols[it.SKINS[side]]) for side in lp.SIDES)
    touch = np.zeros(len(pos), dtype=bool)
    for e in np.unique(episode):
        rows = episode == e
        touch[rows] = pen.touched(left[rows], right[rows], fps, args)
    pads = (np.log1p(np.clip(pad, 0, None)) for pad in (left, right))
    nxt = tc.shifted(episode, 1)
    base = tc.build_inputs(pos, rot, episode, *pads, pos[nxt])
    data = {
        "dataset": str(root),
        "episode": episode,
        "frame": cols["frame"],
        "touch": touch,
        "base": base,
        "moved": since_touch(pos, rot, touch, episode, round(args.merge_s * fps)),
        "plan": lead(pos, rot, pos[nxt]),
        "ahead": 1e3 * base["motion"][:, -1],  # its last target along the fingertips
        "want": held(lead(pos, rot, cols[it.COMMAND_KEY][nxt, :3]), args.cap_mm),
        "cap_mm": args.cap_mm,
    }
    data["phase"], data["tries"] = phases(report, data, round(args.margin_s * fps))
    return data


# ---- the add-on and the rules ----


class Addon(cc.TactileEncoder):
    """The corrector's network, kept at the epoch that pushed best on the episodes set aside."""

    stopped = 0  # the epoch kept

    def fit(self, inputs: dict, target: np.ndarray, aside: np.ndarray) -> Addon:
        """Adam on Huber's loss over the rows not set aside; judged on their push, along z.

        Huber's: at the door the command runs tens of mm behind the fingertips
        (sheet 23), and squared errors there would drown the press.
        """
        import torch

        torch.manual_seed(self.seed)
        if inputs["tactile_left"].shape[1] == 1:  # blank pads: the same network, no convolution
            self.grid_shape = None
        fit = ~aside
        self.tactile_scale = float(np.concatenate([inputs[k][fit] for k in PADS]).std()) + 1e-9
        self.motion_mean = inputs["motion"][fit].mean(0)
        self.motion_scale = inputs["motion"][fit].std(0) + 1e-9
        self.target_mean, self.target_scale = target[fit].mean(0), target[fit].std(0) + 1e-9
        tensors = self._tensors(inputs)
        y = torch.as_tensor((target - self.target_mean) / self.target_scale, dtype=torch.float32)
        huber = partial(torch.nn.functional.huber_loss, reduction="none", delta=SMALL_MM)
        mm = torch.as_tensor(self.target_scale, dtype=torch.float32)
        self.net = self._net(tensors[2].shape[1], inputs["tactile_left"].shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        gen = torch.Generator().manual_seed(self.seed)
        rows, check = (torch.as_tensor(np.flatnonzero(mask)) for mask in (fit, aside))

        def off(idx: torch.Tensor) -> torch.Tensor:
            return huber(self._forward(self.net, *(x[idx] for x in tensors)) * mm, y[idx] * mm)

        best, kept = np.inf, None
        for epoch in range(1, self.epochs + 1):
            for idx in torch.randperm(len(rows), generator=gen).split(self.batch):
                opt.zero_grad()
                off(rows[idx]).mean().backward()
                opt.step()
            with torch.no_grad():
                now = float(off(check)[:, 2].mean())
            if now < best:
                best, self.stopped, kept = now, epoch, copy.deepcopy(self.net.state_dict())
            elif epoch - self.stopped >= PATIENCE:
                break
        self.net.load_state_dict(kept)
        return self


def network(args: argparse.Namespace) -> Callable[[int], Any]:
    """Make the add-on's network, afresh for every fit; at most 4 CPU threads."""
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    settings = {"grid_shape": tuple(args.tactile_shape), "epochs": args.epochs}
    return lambda seed: Addon(**settings, seed=seed, skin_frames=tc.SKIN_FRAMES)


def inputs_for(name: str, data: dict) -> dict:
    """What the fitted model `name` reads: the skins blank for the two without them."""
    x = dict(data["base"])
    if name in ("blind", "flag"):
        x.update({k: np.zeros((len(x[k]), 1)) for k in PADS})
    if name == "moved":
        x["motion"] = np.c_[x["motion"], data["moved"]]
    if name == "no_plan":
        x["motion"] = x["motion"][:, : 3 * len(tc.PAST)]
    return x


def rules(data: dict, cap_mm: float) -> dict[str, np.ndarray]:
    """The command's lead with nothing added, and with each simple rule."""
    going = data["touch"] & (data["ahead"] >= -BACK_MM)
    out = {name: data["plan"].copy() for name in ("nothing", "cap", "cap_on")}
    out["cap"][data["touch"], 2] = out["cap_on"][going, 2] = cap_mm
    return {name: held(x, cap_mm) for name, x in out.items()}


def held_out(
    data: dict, make: Callable[[int], Any], args: argparse.Namespace, seed: int
) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """(per row of the report the command's lead on every frame, mm; per model the epochs kept).

    Each fitted model's lead on an episode comes from a fit that never saw it.
    """
    out, stopped = rules(data, args.cap_mm), {}
    episode, touch, tried = data["episode"], data["touch"], data["touch"] & (data["phase"] > 0)
    push = data["want"] - data["plan"]  # what the add-on has to add
    fold = pen.fold_of(episode, args.folds, seed)
    for name in FITTED:
        say(f"  fitting: {ROWS[name]}")
        x, added = inputs_for(name, data), np.zeros_like(push)
        learn = np.ones(len(push), dtype=bool) if name == "blind" else touch
        for f in range(args.folds):
            test, aside = learn & (fold == f), np.zeros(len(push), dtype=bool)
            aside[fold != f] = pen.fold_of(episode[fold != f], ASIDE, seed) == 0
            fit = learn & (fold != f) & (tried | ~aside)  # every model is judged at the latch
            model = make(seed).fit({k: v[fit] for k, v in x.items()}, push[fit], aside[fit])
            added[test] = model.predict({k: v[test] for k, v in x.items()})
            stopped.setdefault(name, []).append(int(model.stopped))
        out[name] = held(data["plan"] + added, args.cap_mm)
    return out, stopped


# ---- the scores ----


def tally(got: np.ndarray, data: dict, index: np.ndarray, episodes: int) -> dict[str, np.ndarray]:
    """Per place [episodes, 4]: frames, the error along the fingertips and its square, sideways^2.

    At the latch the command is taken to stand at most the cap behind them.
    """
    want, phase = data["want"], data["phase"]
    masks = {"tries": phase > 0, "rising": phase == 1, "easing": phase == 2}
    masks["other"] = data["touch"] & (phase == 0)
    floor = np.where(phase > 0, -data["cap_mm"], -np.inf)
    z = np.maximum(got[:, 2], floor) - np.maximum(want[:, 2], floor)
    cols = np.c_[np.ones(len(z)), z, z**2, ((got - want)[:, :2] ** 2).sum(1)]
    out = {place: np.zeros((episodes, 4)) for place in masks}
    for place, m in masks.items():
        np.add.at(out[place], index[m], cols[m])
    return out


def score(t: dict[str, np.ndarray]) -> dict:
    """Pooled over the episodes: RMS error along the fingertips, its mean, RMS sideways; mm."""
    out = {}
    for place, per_episode in t.items():
        n, total, squares, side = per_episode.sum(0)
        out[place] = {"frames": round(float(n))}
        if n:
            out[place].update(off_mm=float(np.sqrt(squares / n)), mean_mm=float(total / n))
            out[place]["sideways_mm"] = float(np.sqrt(side / n))
    return out


def closer(a: np.ndarray, b: np.ndarray, draws: int = DRAWS) -> dict:
    """How much closer a is than b (RMS error along the fingertips, mm), with a 95 % interval.

    a, b: one place of `tally`, per pass. The interval resamples the episodes,
    the same for both: tries in one episode are not independent. It says
    nothing of the fits' own scatter; `by_pass` does.
    """

    def off(t: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.sqrt((w @ t[:, 2]) / np.maximum(w @ t[:, 0], 1e-9))

    n = a.shape[1]
    w = np.random.default_rng(0).multinomial(n, np.full(n, 1.0 / n), size=draws)
    low, high = np.percentile(off(b.mean(0), w) - off(a.mean(0), w), [2.5, 97.5])
    ones = np.ones(n)
    return {
        "mm": float(off(b.mean(0), ones) - off(a.mean(0), ones)),
        "low": float(low),
        "high": float(high),
        "by_pass": [float(off(y, ones) - off(x, ones)) for x, y in zip(a, b, strict=True)],
    }


def answer(d: dict) -> str:
    """What a comparison says: closer, farther off, or no clear difference."""
    if d["low"] > 0 and min(d["by_pass"]) > 0:
        return "closer"
    return "farther off" if d["high"] < 0 and max(d["by_pass"]) < 0 else "no clear difference"


def beyond_cap(added: np.ndarray) -> dict:
    """The most the add-on adds where the robot's cap does not hold it, mm: sideways and back."""
    ways = {"sideways": np.linalg.norm(added[:, :2], axis=1), "back": np.maximum(-added[:, 2], 0)}
    return {k: {"p99": np.percentile(v, 99), "largest": float(v.max())} for k, v in ways.items()}


def run(args: argparse.Namespace, make: Callable[[int], Any]) -> dict:
    """Load, fit and score every row, the comparisons, and the counts."""
    data = load(args)
    touch, phase = data["touch"], data["phase"]
    names, index = np.unique(data["episode"], return_inverse=True)
    if not (touch & (phase > 0)).any() or len(names) < 2 * ASIDE:
        raise SystemExit("under 10 episodes, or no try at the latch that the skins felt")
    args.folds = min(args.folds, len(names))
    passes, stops, most = [], [], None
    for p in range(args.passes):
        say(f"pass {p + 1} of {args.passes}, {args.folds} groups of episodes")
        leads, stopped = held_out(data, make, args, args.seed + p)
        most = most or beyond_cap((leads["skins"] - data["plan"])[touch])
        stops.append(stopped)
        passes.append({n: tally(got, data, index, len(names)) for n, got in leads.items()})

    def every(name: str, at: str) -> np.ndarray:
        return np.array([p[name][at] for p in passes])

    compared = []
    for a, b, at in COMPARED:
        d = closer(every(a, at), every(b, at))
        compared.append({"a": a, "b": b, "at": at, **d, "answer": answer(d)})
    paths, at_latch = ("report", "dataset", "json"), phase > 0
    frames = {"all": len(touch), "touching": int(touch.sum()), "tries": int(at_latch.sum())}
    frames["tries_untouched"] = int((at_latch & ~touch).sum())
    return {
        "dataset": data["dataset"],
        "episodes": len(names),
        "tries": data["tries"],
        "frames": frames,
        "at_cap": float((data["want"][at_latch, 2] > args.cap_mm - 1e-6).mean()),
        "epochs_kept": {n: [epoch for s in stops for epoch in s[n]] for n in FITTED},
        "rows": {n: score({at: every(n, at).mean(0) for at in passes[0][n]}) for n in ROWS},
        "compared": compared,
        "beyond_cap": most,
        "tries_by_episode": {n: every(n, "tries").mean(0).tolist() for n in ROWS},
        "settings": {k: v for k, v in vars(args).items() if k not in paths},
    }


# ---- the report ----


def _difference(d: dict) -> str:
    """One comparison as a line."""
    a, b = (f'"{ROWS[d[k]]}"' for k in ("a", "b"))
    span = f"95 %: {d['low']:+.1f} to {d['high']:+.1f}"
    if d["answer"] == "no clear difference":
        split = ", the passes disagree" if min(d["by_pass"]) < 0 < max(d["by_pass"]) else ""
        said = f"no clear difference ({d['mm']:+.1f} mm closer, {span}{split})"
    else:
        said = f"{abs(d['mm']):.1f} mm {d['answer']} ({span})"
    return f"  {a} against {b}, {PLACES[d['at']]}: {said}"


def describe(r: dict) -> str:
    """The printed report: the frames, the table, the comparisons."""
    f, s = r["frames"], r["settings"]
    lines = [
        f"refit corrector: {r['dataset']}",
        f"  {r['episodes']} episodes, {f['all']:,} frames; the skins touch on {f['touching']:,}"
        f" ({100 * f['touching'] / f['all']:.1f} %)",
        f"  {r['tries']} tries at the latch, {f['tries']:,} frames from touch to let-go; the skins"
        f' read nothing on {f["tries_untouched"]:,} of them, where only "no skins" adds anything',
        f"  the operators' command, held to {s['cap_mm']:g} mm ahead of the fingertips, stands at"
        f" that cap on {100 * r['at_cap']:.0f} % of those frames",
        "",
        "the command against the operators' (held to the cap), mm, on episodes not fitted on"
        " (1 mm: 0.4 N at 400 N/m):",
        f"  {'':26s}{'tries':>8s}{'rising':>8s}{'easing':>8s}{'sideways':>10s}"
        f"{'other touches':>16s}{'sideways':>10s}",
    ]

    columns = (("tries", "off_mm", 8), ("rising", "mean_mm", 8), ("easing", "mean_mm", 8))
    columns += (("tries", "sideways_mm", 10), ("other", "off_mm", 16), ("other", "sideways_mm", 10))
    for name, label in ROWS.items():
        line = f"  {label:26s}"
        for place, key, width in columns:
            value, sign = r["rows"][name][place].get(key), "+" if key == "mean_mm" else ""
            line += "-".rjust(width) if value is None else f"{value:{sign}{width}.1f}"
        lines.append(line)
    side, back = r["beyond_cap"]["sideways"], r["beyond_cap"]["back"]
    epochs = ", ".join(f"{ROWS[n]} {np.median(kept):.0f}" for n, kept in r["epochs_kept"].items())
    lines += [
        "tries, other touches: RMS error along the fingertips; sideways: RMS across them; rising,",
        "easing: the mean error up to a try's hardest push and after it (minus: pushes too little)",
        "",
        "closer to the operators or not (95 % interval over the episodes; + is closer):",
        *(_difference(d) for d in r["compared"]),
        "",
        "what the skins' version adds where the cap does not hold it, mm (99 % of the touching"
        f" frames under, largest): sideways {side['p99']:.0f}, {side['largest']:.0f}; back"
        f" {back['p99']:.0f}, {back['largest']:.0f}",
        f"{s['passes']} x {s['folds']} fits each; epochs kept (median, of {s['epochs']}): {epochs}",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """The command line; the defaults are sheet 35's."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("report", type=Path, help="the JSON latch_presses.py --json wrote")
    p.add_argument("--dataset", type=Path, help="the dataset (default: the one the report names)")
    p.add_argument("--cap-mm", type=float, default=15.0, help="the robot's push cap, mm (15)")
    p.add_argument("--margin-s", type=float, default=0.5, help="touch round a try, s (0.5)")
    p.add_argument("--merge-s", type=float, default=0.3, help="closer touches are one, s (0.3)")
    p.add_argument("--zero-s", type=float, default=1.0, help="untouched start, s (1.0)")
    p.add_argument("--min-counts", type=float, default=100.0, help="touch: Both above (100)")
    p.add_argument("--noise-k", type=float, default=5.0, help="and above k x its noise (5)")
    p.add_argument("--tactile-shape", nargs=2, type=int, default=[6, 12], help="rows cols (6 12)")
    p.add_argument("--folds", type=int, default=5, help="groups of episodes (5)")
    p.add_argument("--passes", type=int, default=3, help="times over, with other groups (3)")
    p.add_argument("--epochs", type=int, default=200, help="at most, per fit (200)")
    p.add_argument("--seed", type=int, default=0, help="for the groups and the fits (0)")
    p.add_argument("--json", type=Path, help="write every number here")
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
