"""How the operators backed off at the latch, from the owner's marks (ROADMAP F8, F3).

What it is: a READ-ONLY report on a teleoperated Franka recording with joint
torques (`franka_electricbox`), run after RUN_SHEETS sheet 27's marks; sheet
30 runs it. It says how the operators pulled back after a try that failed and
eased off after one that worked, and scores a simple back-off rule on that.
Runs on: the original GPU PC, or any machine with numpy, pandas and pyarrow;
no ROS, crisp_py or lerobot. Reads the dataset and
`tactile_raw/episode_<N>_frames.csv` (the frames' times), not the skins.
Imports: latch_presses.py, latch_attempts.py, latch_summary.py and
inspect_tactile.py beside it; crisp_gym/util/rot6d.py.
Tested by: tests/test_latch_backoff.py.

The tries are latch_attempts.py's, found with sheet 27's settings. Each is
labelled from the owner's marks (`--success`, the CSV latch_frames.py
writes): the one that worked, those that failed before it, those after it.
An unmarked episode with one try counts that try as the one that worked
(every episode opened the box); other unmarked episodes are left out. Per
try, along the fingertips (the TCP's z at the try's start), with the push the
joint torques give:

  * the longest stretch over `--limit-n` (the simulation's bar: no setup
    over 18 N for more than `--limit-s`, 0.5 s), as frames / fps;
  * the time from its hardest push to its end (its last frame over
    `--push-n`);
  * how far the TCP went back after its hardest push before the next try,
    and the time from its end to that try's start.

Then a back-off rule, "pull back once the push reaches F newtons while the
TCP has moved under D mm since the try began", is scored over `--forces` x
`--travels`: on the failed tries it should fire; on those that worked it
should not, since it would stop a press that was going to work. F and D are
chosen on all episodes, and, for each episode left out, on the others. This
is offline, on the operators' own pushes: a policy that backs off changes
what follows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import inspect_tactile as it  # noqa: E402 - beside this file
import latch_attempts as la  # noqa: E402 - beside this file
import latch_presses as lp  # noqa: E402 - beside this file
import latch_summary as summary  # noqa: E402 - beside this file

from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

LABELS = ("worked", "failed", "after")
USED = ("marks", "one try")
FORCES_N = (4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 25.0, 30.0)
TRAVELS_MM = (0.5, 1.0, 2.0, 3.0, 5.0)
SPREADS = {
    "largest_push_z": "largest push, N",
    "travel_mm": "travel from its start to its hardest push, mm",
    "over_s": "longest stretch over the limit, s",
    "ease_s": "from its hardest push to its end, s",
    "pullback_mm": "pulled back before the next try, mm",
    "next_try_s": "from its end to the next try's start, s",
}


def find_tries(
    arms: list[dict],
    pulls_s: list[float],
    prior: list | None,
    args: argparse.Namespace,
    marks: dict[int, int | None],
    ep: int,
) -> dict:
    """latch_attempts.attempts without the skins: no press has a snap ("snap" picks none)."""
    la.link_skins(arms, [], args.merge_s)
    return la.attempts(arms, pulls_s, prior, args, marks, ep)


def label_tries(att: dict, arms: list[dict]) -> tuple[str, dict[int, str]]:
    """How the episode's try that worked is known, and each try's label (arms index -> label).

    "marks": the owner's mark (marked as none worked: every try failed); "one
    try": an unmarked episode's only try. Left out, with no labels: "no try",
    "more tries, no mark", "the mark is no try now" (latch_attempts.match_mark).
    """
    tries, mark = att["tries"], att["mark"]
    if mark is not None:
        if mark["frame"] is not None and att["success_of"] is None:
            return "the mark is no try now", {}
        by, w = "marks", att["success_of"]
    elif len(tries) == 1:
        by, w = "one try", tries[0]
    else:
        return ("more tries, no mark" if tries else "no try"), {}
    out = {}
    for i in tries:
        if w is None or arms[i]["start_s"] < arms[w]["start_s"]:
            out[i] = "failed"
        else:
            out[i] = "worked" if i == w else "after"
    return by, out


def longest_run(mask: np.ndarray) -> int:
    """The most consecutive True values in mask."""
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def fire_times(
    push: np.ndarray,
    travel: np.ndarray,
    t_s: np.ndarray,
    forces: list[float],
    travels: list[float],
) -> np.ndarray:
    """[force, travel] -> when the rule first fires, in t_s's seconds; NaN where it never does.

    It fires on the first frame whose push reaches the force while the travel
    is at most the travel; a NaN push (the Jacobian near singular) never fires.
    """
    out = np.full((len(forces), len(travels)), np.nan)
    push = np.nan_to_num(push, nan=-np.inf)
    for i, f in enumerate(forces):
        for j, d in enumerate(travels):
            hit = np.flatnonzero((push >= f) & (travel <= d))
            if len(hit):
                out[i, j] = t_s[hit[0]]
    return out


def try_numbers(
    fr: dict, arms: list[dict], i: int, nxt: int | None, args: argparse.Namespace, fps: float
) -> dict:
    """One try's back-off numbers along the fingertips (the TCP's z at its start).

    fr: the episode's frames as latch_presses.py reads them; i, nxt: this try
    and the next one, indices into arms. "fire_s": fire_times, seconds from
    the hardest push (negative: before it).
    """
    x = arms[i]
    s, k, e = np.searchsorted(fr["frame"], x["frames"]).tolist()
    z = rot6d_to_mat(fr["pose"][s : s + 1, 3:9])[0][:, 2]
    along = fr["pose"][:, :3] @ z * 1e3  # mm along the fingertips
    push = np.where(fr["good"], fr["push"][:, 2], np.nan)
    over = np.nan_to_num(push[s : e + 1], nan=-np.inf) > args.limit_n
    t_s = (fr["t"][s : e + 1] - fr["t"][k]) / 1e9
    out = {
        "frames": x["frames"],
        "start_s": x["start_s"],
        "largest_push_z": x["largest_push_z"],
        "travel_mm": x["travel_mm"],
        "over_s": longest_run(over) / fps,
        "ease_s": x["end_s"] - x["hardest_s"],
        "pullback_mm": None,
        "next_try_s": None,
        "fire_s": fire_times(
            push[s : e + 1], along[s : e + 1] - along[s], t_s, args.forces, args.travels
        ),
    }
    if nxt is not None:
        stop = int(np.searchsorted(fr["frame"], arms[nxt]["frames"][0]))
        out["pullback_mm"] = float(max(0.0, np.max(along[k] - along[k : stop + 1])))
        out["next_try_s"] = arms[nxt]["start_s"] - x["end_s"]
    return out


def episode_backoff(
    ep: int, fr: dict, arms: list[dict], att: dict, args: argparse.Namespace, fps: float
) -> dict:
    """One episode: how its try that worked is known, and each labelled try with its numbers."""
    by, labels = label_tries(att, arms)
    order, tries = att["tries"], []
    for n, i in enumerate(order):
        if i in labels:
            nxt = order[n + 1] if n + 1 < len(order) else None
            numbers = try_numbers(fr, arms, i, nxt, args, fps)
            tries.append({"episode": ep, "try": n, "label": labels[i], **numbers})
    return {"episode": ep, "labelled_by": by, "tries": tries}


def counts(tries: list[dict], shape: tuple[int, int]) -> dict:
    """Per (force, travel): the failed and the worked tries the rule fires on; and how many."""
    out = {"hits": np.zeros(shape, int), "alarms": np.zeros(shape, int), "failed": 0, "worked": 0}
    for t in tries:
        key = {"failed": ("hits", "failed"), "worked": ("alarms", "worked")}.get(t["label"])
        if key:
            out[key[0]] = out[key[0]] + ~np.isnan(t["fire_s"])
            out[key[1]] += 1
    return out


def best(c: dict) -> tuple[int, int] | None:
    """The (force, travel) indices scoring highest; None without both kinds of tries.

    The score is the share of failed tries the rule fires on less the share of
    worked ones it stops; ties go to the lower force, then the lower travel.
    """
    if not c["failed"] or not c["worked"]:
        return None
    score = c["hits"] / c["failed"] - c["alarms"] / c["worked"]
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    return int(i), int(j)


def the_rule(tries: list[dict], forces: list[float], travels: list[float]) -> dict | None:
    """The rule chosen on all the tries, its score, and when it fires on the failed ones."""
    c = counts(tries, (len(forces), len(travels)))
    ij = best(c)
    if ij is None:
        return None
    caught = [t for t in tries if t["label"] == "failed" and not np.isnan(t["fire_s"][ij])]
    return {
        "force_n": forces[ij[0]],
        "travel_mm": travels[ij[1]],
        "grid_index": list(ij),
        "hits": int(c["hits"][ij]),
        "failed": c["failed"],
        "alarms": int(c["alarms"][ij]),
        "worked": c["worked"],
        "score": float(c["hits"][ij] / c["failed"] - c["alarms"][ij] / c["worked"]),
        "before_hardest_s": it._spread(np.array([-t["fire_s"][ij] for t in caught])),
        "their_hardest_n": it._spread(np.array([t["largest_push_z"] for t in caught])),
    }


def leave_one_out(tries: list[dict], forces: list[float], travels: list[float]) -> dict:
    """Each episode's tries scored with the rule chosen on the other episodes' tries, pooled."""
    shape = (len(forces), len(travels))
    by_episode: dict[int, list[dict]] = {}
    for t in tries:
        by_episode.setdefault(t["episode"], []).append(t)
    total = counts(tries, shape)
    out = {"hits": 0, "failed": 0, "alarms": 0, "worked": 0, "choices": {}, "score": None}
    for mine in by_episode.values():
        own = counts(mine, shape)
        ij = best({k: total[k] - own[k] for k in total})
        if ij is None:
            continue
        for fired, n in (("hits", "failed"), ("alarms", "worked")):
            out[fired] += int(own[fired][ij])
            out[n] += own[n]
        name = f"{forces[ij[0]]:g} N, {travels[ij[1]]:g} mm"
        out["choices"][name] = out["choices"].get(name, 0) + 1
    if out["failed"] and out["worked"]:
        out["score"] = out["hits"] / out["failed"] - out["alarms"] / out["worked"]
    return out


def summarize(episodes: list[dict], args: argparse.Namespace) -> dict:
    """The labels, each label's numbers over its tries, and the rule: on all, one episode out."""
    tries = [t for e in episodes for t in e["tries"]]
    by: dict[str, list[int]] = {}
    for e in episodes:
        by.setdefault(e["labelled_by"], []).append(e["episode"])
    groups = {}
    for label in LABELS:
        mine = [t for t in tries if t["label"] == label]
        groups[label] = {
            "n": len(mine),
            "over_limit": sum(t["over_s"] > args.limit_s for t in mine),
        }
        for key in SPREADS:
            v = np.array([t[key] for t in mine if t[key] is not None], dtype=float)
            groups[label][key] = it._spread(v)
    return {
        "labelled_by": by,
        "tries": groups,
        "rule": the_rule(tries, args.forces, args.travels),
        "leave_one_out": leave_one_out(tries, args.forces, args.travels),
    }


def _for_json(episodes: list[dict], rule: dict | None) -> None:
    """Each try's table of fire times replaced by when the chosen rule fires on it (None: never)."""
    for e in episodes:
        for t in e["tries"]:
            fire = t.pop("fire_s")
            v = np.nan if rule is None else fire[tuple(rule["grid_index"])]
            t["rule_fires_s"] = None if np.isnan(v) else float(v)


def _spread_text(s: dict, digits: int) -> str:
    if not s.get("n"):
        return "-"
    return f"{s['median']:.{digits}f} ({s['p10']:.{digits}f} to {s['p90']:.{digits}f}), n {s['n']}"


def describe_rule(rule: dict | None, loo: dict) -> list[str]:
    """The back-off rule's lines: chosen on all episodes, and each episode left out."""
    lines = [
        '  the back-off rule "pull back once the push reaches F N while the TCP has moved',
        '  under D mm since the try began"; its score: the share of failed tries it fires on',
        "  less the share of worked ones (1: perfect; 0: no better than always or never):",
    ]
    if rule is None:
        return [*lines, "    not scored: it needs tries that worked and tries that failed"]
    b, h = rule["before_hardest_s"], rule["their_hardest_n"]
    caught = ""
    if b.get("n"):
        caught = (
            f", a median {b['median']:.2f} s before the operator's hardest push"
            f" (theirs {h['median']:.1f} N)"
        )
    ranked = sorted(loo["choices"].items(), key=lambda kv: -kv[1])
    held = "-" if loo["score"] is None else f"{loo['score']:+.2f}"
    return [
        *lines,
        f"    chosen on all episodes: F {rule['force_n']:g} N, D {rule['travel_mm']:g} mm, "
        f"score {rule['score']:+.2f}: fires on {rule['hits']} of {rule['failed']} failed "
        f"tries{caught}; on {rule['alarms']} of {rule['worked']} that worked",
        f"    each episode left out, F and D chosen on the others: score {held}: fires on "
        f"{loo['hits']} of {loo['failed']} failed tries, on {loo['alarms']} of {loo['worked']} "
        f"that worked; chosen: {', '.join(f'{k} in {n}' for k, n in ranked) or '-'}",
        "    offline, on the operators' own pushes: a policy that backs off changes what follows",
    ]


def describe(result: dict, args: argparse.Namespace) -> list[str]:
    """The report over all episodes as printed lines."""
    s = result["summary"]
    by, g = s["labelled_by"], s["tries"]
    left_out = "; ".join(f"{k} {v}" for k, v in by.items() if k not in USED)
    lines = [
        f"back-off at the latch: {len(result['episodes'])} episodes with frame times",
        f"  labelled: {len(by.get('marks', []))} by your marks, {len(by.get('one try', []))} with "
        "one try (taken as the one that worked: every episode opened the box)",
    ]
    if left_out:
        lines.append(f"  left out: {left_out}")
    if result["missing"]:
        lines.append(f"  no frame times: {result['missing']}")
    lines += [
        "  tries: " + ", ".join(f"{k} {g[k]['n']}" for k in LABELS),
        f"  over {args.limit_n:g} N for more than {args.limit_s:g} s (the simulation's bar): "
        + ", ".join(f"{k} {g[k]['over_limit']} of {g[k]['n']}" for k in LABELS),
        "  median (p10 to p90): the tries that worked; failed; after the one that worked",
    ]
    for key, label in SPREADS.items():
        digits = 2 if key.endswith("_s") else 1
        lines.append(f"    {label}: " + "; ".join(_spread_text(g[k][key], digits) for k in LABELS))
    return lines + describe_rule(s["rule"], s["leave_one_out"])


def describe_episode(e: dict) -> list[str]:
    """One episode's labelled tries, one line each."""
    by = {"marks": "by your marks", "one try": "one try"}.get(e["labelled_by"])
    lines = [f"episode {e['episode']} ({by or 'left out: ' + e['labelled_by']}):"]
    for t in e["tries"]:
        back = "-" if t["pullback_mm"] is None else f"{t['pullback_mm']:.1f} mm"
        nxt = "-" if t["next_try_s"] is None else f"{t['next_try_s']:.2f} s"
        fires = "never" if t.get("rule_fires_s") is None else f"at {t['rule_fires_s']:+.2f} s"
        lines.append(
            f"  try {t['try']} {t['label']}: frames {t['frames'][0]}-{t['frames'][2]}, hardest "
            f"push {t['largest_push_z']:.1f} N at frame {t['frames'][1]}, travel "
            f"{t['travel_mm']:.1f} mm, over the limit {t['over_s']:.2f} s, to its end "
            f"{t['ease_s']:.2f} s, pulled back {back}, next try after {nxt}; the rule fires "
            f"{fires} from the hardest push"
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    """The command line; the tries are found with sheet 27's settings (latch_presses.py)."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("dataset", type=Path, help="LeRobot dataset folder with tactile_raw/ in it")
    p.add_argument("--success", nargs="+", required=True, help="CSVs with your marks (sheet 27)")
    p.add_argument("--episodes", type=int, nargs="+", help="only these episodes")
    p.add_argument("--push-n", type=float, default=2.0, help="arm press: push along TCP z (2)")
    p.add_argument("--press-n", type=float, default=5.0, help="that reaches this, N (5)")
    p.add_argument("--merge-s", type=float, default=0.3, help="closer presses are one (0.3)")
    p.add_argument("--min-s", type=float, default=0.1, help="shorter presses dropped (0.1)")
    p.add_argument("--near-mm", type=float, default=40.0, help="a try: from the latch (40)")
    p.add_argument("--block-gap-s", type=float, default=600.0, help="pause opening a block (600)")
    p.add_argument("--limit-n", type=float, default=18.0, help="the simulation's bar, N (18)")
    p.add_argument("--limit-s", type=float, default=0.5, help="held longer than this, s (0.5)")
    p.add_argument("--forces", type=float, nargs="+", default=list(FORCES_N), help="the rule's F")
    p.add_argument("--travels", type=float, nargs="+", default=list(TRAVELS_MM), help="its D, mm")
    p.add_argument("--show", type=int, nargs="+", default=[], help="episodes to print in full")
    p.add_argument("--json", type=Path, help="write every number here")
    p.set_defaults(rule="last_before_pull")  # latch_attempts needs one; its picks go unused here
    return p


def load_arm(root: Path, args: argparse.Namespace) -> tuple[float, dict, list[int]]:
    """(fps, {episode: its frames with the push, read as latch_presses.py does}, missing)."""
    info, cols = lp.read_frames(root, args.episodes)
    force = it.arm_force(cols)
    if not force["present"]:
        raise SystemExit(
            f"{root}: the back-off needs the push from the joint torques: {force['why']}"
        )
    gripper = cols.get(it.GRIPPER_KEY)
    sig = {"closed": None if gripper is None else it._closed(gripper[:, 0]), "force": force}
    frames, missing = {}, []
    for ep in np.unique(cols["episode"]).tolist():
        times = lp.load_times(root / lp.RAW_DIR, ep)
        rows = np.flatnonzero(cols["episode"] == ep)
        fr = None if times is None else lp.episode_frames(cols, sig, rows, times)
        if fr is None:
            missing.append(ep)
        else:
            frames[ep] = fr
    return float(info.get("fps") or 15), frames, missing


def run(root: Path, args: argparse.Namespace) -> dict:
    """Every episode's labelled tries with their numbers, and the summary over them."""
    args.forces, args.travels = sorted(set(args.forces)), sorted(set(args.travels))
    fps, frames, missing = load_arm(root, args)
    marks = la.read_marks(args.success)
    arms = {ep: la.arm_presses(fr, fps, args) for ep, fr in frames.items()}
    spans = [(ep, int(fr["t"][0]), int(fr["end"][-1])) for ep, fr in frames.items()]
    block_of = summary.blocks(spans, args.block_gap_s)
    priors = la.latch_priors(arms, block_of)
    episodes = []
    for ep, fr in frames.items():
        att = find_tries(arms[ep], la.pulls(fr, fps, args), priors[block_of[ep]], args, marks, ep)
        episodes.append(episode_backoff(ep, fr, arms[ep], att, args, fps))
    result = {"summary": summarize(episodes, args), "episodes": episodes}
    _for_json(episodes, result["summary"]["rule"])
    settings = {k: v for k, v in vars(args).items() if k not in ("dataset", "json", "show")}
    result.update(dataset=str(root), fps=fps, missing=missing, settings=settings)
    return result


def main(argv: list[str] | None = None) -> int:
    """Print the report, and write every number to --json if given."""
    args = build_parser().parse_args(argv)
    result = run(args.dataset, args)
    lines = describe(result, args)
    for e in result["episodes"]:
        if e["episode"] in args.show:
            lines += describe_episode(e)
    print("\n".join(lines))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
