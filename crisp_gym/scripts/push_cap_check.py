"""What a cap on the push would have touched in a Franka recording (ROADMAP F3).

What it is: a READ-ONLY report on a teleoperated Franka recording with joint
torques (`franka_electricbox`), run after RUN_SHEETS sheet 27's marks; sheet
31 runs it. The deploy env's push cap (`max_push_lead_m`, crisp_gym/util/
safety.py) holds how far the command may run ahead of the measured fingertips;
this says which lead gives which push on this arm, and how often the
operators' commands went past each lead.
Runs on: the original GPU PC, or any machine with numpy, pandas and pyarrow;
no ROS, crisp_py or lerobot. Reads the dataset and
`tactile_raw/episode_<N>_frames.csv` (the frames' times), not the skins.
Imports: latch_backoff.py, latch_presses.py, latch_attempts.py,
latch_summary.py and inspect_tactile.py beside it.
Tested by: tests/test_push_cap_check.py.

Per frame, the lead is command - measured along the measured TCP's z (where the
fingertips point), as the cap measures it; the push is the force along it from
the joint torques, each episode's rest removed (inspect_tactile.arm_force).
The tries are sheet 30's: latch_attempts.py's, found with sheet 27's
settings, labelled from the owner's marks (`--success`); an unmarked episode
with one try counts that try as the one that worked.

  * the push against the lead on the tries' frames: a line through them (N/m,
    and N at no lead), how far the push sits from it, the lead it gives for
    each of `--forces`, and the push per band of lead (`--band-mm`), which
    shows where the line does not hold;
  * per cap lead L (`--leads`, mm): the push the line gives there; the frames
    with no contact (the joint torques feel none) whose lead was over L, where
    a cap would have slowed the arm on its way; the frames with contact
    outside the tries (handling, the door) over L; the tries that worked
    whose lead went over L before their hardest push, which a cap would have
    held lower; the failed tries that did.

Offline, on the operators' own commands: with a cap the arm moves differently,
and what follows changes. The level the cap gives on the robot is measured
with a scale (ROADMAP F3).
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
import latch_backoff as lb  # noqa: E402 - beside this file
import latch_presses as lp  # noqa: E402 - beside this file
import latch_summary as summary  # noqa: E402 - beside this file

LEADS_MM = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0)
FORCES_N = (15.0, 18.0, 20.0, 25.0)
HOW = {"marks": "by your marks", "one try": "with one try"}


def episode_numbers(ep: int, fr: dict, arms: list[dict], att: dict) -> dict:
    """One episode: each try's lead, and the frames' leads split by where they are.

    fr: the episode's frames as latch_presses.py reads them, with the command;
    arms, att: its arm presses and tries (latch_backoff.find_tries). A try
    without a label (an episode with more tries and no mark) keeps its numbers
    with label None. The frames: the tries' (start to end), other contact (the
    joint torques feel some), no contact.
    """
    lead = la.lead_tcp_mm(fr)[:, 2]
    push = np.where(fr["good"], fr["push"][:, 2], np.nan)
    by, labels = lb.label_tries(att, arms)
    at_latch = np.zeros(len(lead), dtype=bool)
    tries = []
    for n, i in enumerate(att["tries"]):
        s, k, e = np.searchsorted(fr["frame"], arms[i]["frames"]).tolist()
        at_latch[s : e + 1] = True
        tries.append(
            {
                "episode": ep,
                "try": n,
                "label": labels.get(i),
                "frames": arms[i]["frames"],
                "largest_lead_mm": float(lead[s : k + 1].max()),  # on the way to its hardest push
                "lead_at_hardest_mm": float(lead[k]),
                "largest_push_z": arms[i]["largest_push_z"],
            }
        )
    contact = np.asarray(fr["arm"], dtype=bool)
    return {
        "episode": ep,
        "labelled_by": by,
        "tries": tries,
        "latch_lead": lead[at_latch],
        "latch_push": push[at_latch],
        "free_lead": lead[~contact & ~at_latch],
        "other_lead": lead[contact & ~at_latch],
    }


def line(lead_mm: np.ndarray, push_n: np.ndarray) -> dict:
    """A straight line through push against lead: N/m, N at no lead, the push's distance from it."""
    ok = np.isfinite(lead_mm) & np.isfinite(push_n)
    lead, push = lead_mm[ok], push_n[ok]
    out = {
        "frames": int(ok.sum()),
        "n_per_m": None,
        "at_zero_n": None,
        "spearman": summary._rank_corr(lead, push),
        "off_line": {"n": 0},
    }
    if len(lead) >= 3 and lead.std() > 0:
        slope, at_zero = np.polyfit(lead, push, 1)
        out["n_per_m"], out["at_zero_n"] = float(slope * 1e3), float(at_zero)
        out["off_line"] = it._spread(push - (slope * lead + at_zero))
    return out


def lead_for(fit: dict, force_n: float) -> float | None:
    """The lead, mm, at which the line gives force_n; None without a rising line."""
    k, at_zero = fit.get("n_per_m"), fit.get("at_zero_n")
    if k is None or at_zero is None or k <= 0:
        return None
    return (force_n - at_zero) / k * 1e3


def bands(lead_mm: np.ndarray, push_n: np.ndarray, width_mm: float, top_mm: float) -> list:
    """The push per band of lead from 0 to top_mm, then top_mm and more; leads behind in none."""
    ok = np.isfinite(lead_mm) & np.isfinite(push_n)
    lead, push = lead_mm[ok], push_n[ok]
    out = []
    for start in np.arange(0.0, top_mm, width_mm):
        inside = (lead >= start) & (lead < start + width_mm)
        to = float(start + width_mm)
        out.append({"from_mm": float(start), "to_mm": to, "push": it._spread(push[inside])})
    out.append({"from_mm": float(top_mm), "to_mm": None, "push": it._spread(push[lead >= top_mm])})
    return out


def caps(episodes: list[dict], leads_mm: list[float], fit: dict) -> list[dict]:
    """Per cap lead: the line's push there, and the frames and tries whose lead went over it."""

    def joined(key: str) -> np.ndarray:
        return np.concatenate([e[key] for e in episodes]) if episodes else np.zeros(0)

    free, other = joined("free_lead"), joined("other_lead")
    tries = [t for e in episodes for t in e["tries"]]
    k, at_zero = fit.get("n_per_m"), fit.get("at_zero_n")
    rows = []
    for cap in leads_mm:
        row = {
            "lead_mm": float(cap),
            "push_n": None if k is None else k * cap / 1e3 + at_zero,
            "no_contact": {"over": int((free > cap).sum()), "of": int(len(free))},
            "other_contact": {"over": int((other > cap).sum()), "of": int(len(other))},
        }
        for label in ("worked", "failed"):
            mine = [t["largest_lead_mm"] for t in tries if t["label"] == label]
            row[label] = {"over": sum(v > cap for v in mine), "of": len(mine)}
        rows.append(row)
    return rows


def summarize(episodes: list[dict], args: argparse.Namespace) -> dict:
    """The labels, the line, the bands, the caps and every try's numbers."""

    def joined(key: str) -> np.ndarray:
        return np.concatenate([e[key] for e in episodes]) if episodes else np.zeros(0)

    lead, push = joined("latch_lead"), joined("latch_push")
    fit = line(lead, push)
    tries = [t for e in episodes for t in e["tries"]]
    by: dict[str, list[int]] = {}
    for e in episodes:
        by.setdefault(e["labelled_by"], []).append(e["episode"])
    counts = {"tries": len(tries), **{x: sum(t["label"] == x for t in tries) for x in lb.LABELS}}
    return {
        "episodes": len(episodes),
        "labelled_by": by,
        "counts": counts,
        "line": fit,
        "forces": [{"n": f, "lead_mm": lead_for(fit, f)} for f in args.forces],
        "bands": bands(lead, push, args.band_mm, max(args.leads)),
        "caps": caps(episodes, args.leads, fit),
        "tries": tries,
    }


def _share(part: dict) -> str:
    pct = f" ({100.0 * part['over'] / part['of']:.1f} %)" if part["of"] else ""
    return f"{part['over']} of {part['of']} frames{pct}"


def describe(result: dict) -> list[str]:
    """The report as printed."""
    c, fit = result["counts"], result["line"]
    used = [f"{len(v)} {HOW[k]}" for k, v in result["labelled_by"].items() if k in HOW]
    left = [f"{k} {v}" for k, v in result["labelled_by"].items() if k not in HOW]
    missing = result["missing"]
    lines = [
        f"push cap check: {result['episodes']} episodes with frame times"
        + (f" (none for {missing})" if missing else ""),
        f"  tries at the latch: {c['tries']}; labelled: worked {c['worked']}, failed "
        f"{c['failed']}, after {c['after']} (episodes: {', '.join(used) or 'none'})",
    ]
    if left:
        lines.append(f"  not labelled: {'; '.join(left)}")
    lines.append(
        f"the push along the fingertips against the command's lead there, on the tries' "
        f"{fit['frames']} frames with a good Jacobian:"
    )
    if fit["n_per_m"] is None:
        lines.append("  no line: under 3 frames with a push, or one lead only")
    else:
        off = fit["off_line"]
        rho = "-" if fit["spearman"] is None else f"{fit['spearman']:+.2f}"
        lines.append(
            f"  a line through them: {fit['n_per_m']:.0f} N/m and {fit['at_zero_n']:+.1f} N at "
            f"no lead (Spearman {rho}); the push sits {off['p10']:+.1f} to {off['p90']:+.1f} N "
            "from it (p10 to p90)"
        )
        for f in result["forces"]:
            if f["lead_mm"] is not None:
                lines.append(f"  the lead the line gives for {f['n']:g} N: {f['lead_mm']:.0f} mm")
    lines.append("  the push per band of lead, N: median (p10 to p90), frames")
    for b in result["bands"]:
        if b["to_mm"] is None:
            span = f"{b['from_mm']:g} mm and more"
        else:
            span = f"{b['from_mm']:g} to {b['to_mm']:g} mm"
        lines.append(f"    {span}: {lb._spread_text(b['push'], 1)}")
    lines.append(
        "what a cap would have touched (the cap: how far the command may run ahead of the "
        "fingertips):"
    )
    for r in result["caps"]:
        push = "-" if r["push_n"] is None else f"{r['push_n']:.1f} N"
        lines.append(
            f"  cap {r['lead_mm']:g} mm, the line's push {push}: no contact "
            f"{_share(r['no_contact'])}; other contact {_share(r['other_contact'])}; tries over "
            f"it before their hardest push: worked: {r['worked']['over']} of {r['worked']['of']}, "
            f"failed: {r['failed']['over']} of {r['failed']['of']}"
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
    p.add_argument("--leads", type=float, nargs="+", default=list(LEADS_MM), help="caps, mm")
    p.add_argument("--forces", type=float, nargs="+", default=list(FORCES_N), help="N to mm")
    p.add_argument("--band-mm", type=float, default=10.0, help="the lead bands' width, mm (10)")
    p.add_argument("--json", type=Path, help="write every number here")
    p.set_defaults(rule="last_before_pull")  # latch_attempts needs one; its picks go unused here
    return p


def load_arm(root: Path, args: argparse.Namespace) -> tuple[float, dict, list[int]]:
    """(fps, {episode: its frames with the push and the command}, episodes without times)."""
    info, cols = lp.read_frames(root, args.episodes)
    force = it.arm_force(cols)
    if not force["present"]:
        raise SystemExit(f"{root}: the check needs the push from the joint torques: {force['why']}")
    if it.COMMAND_KEY not in cols:
        raise SystemExit(f"{root}: the check needs the command ({it.COMMAND_KEY}) for the lead")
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
    """Every episode's tries and frames, summarized; the settings and the episodes left out."""
    args.leads, args.forces = sorted(set(args.leads)), sorted(set(args.forces))
    fps, frames, missing = load_arm(root, args)
    marks = la.read_marks(args.success)
    arms = {ep: la.arm_presses(fr, fps, args) for ep, fr in frames.items()}
    spans = [(ep, int(fr["t"][0]), int(fr["end"][-1])) for ep, fr in frames.items()]
    block_of = summary.blocks(spans, args.block_gap_s)
    priors = la.latch_priors(arms, block_of)
    episodes = []
    for ep, fr in frames.items():
        att = lb.find_tries(
            arms[ep], la.pulls(fr, fps, args), priors[block_of[ep]], args, marks, ep
        )
        episodes.append(episode_numbers(ep, fr, arms[ep], att))
    result = summarize(episodes, args)
    settings = {k: v for k, v in vars(args).items() if k not in ("dataset", "json")}
    result.update(dataset=str(root), fps=fps, missing=missing, settings=settings)
    return result


def main(argv: list[str] | None = None) -> int:
    """Print the report, and write every number to --json if given."""
    args = build_parser().parse_args(argv)
    result = run(args.dataset, args)
    print("\n".join(describe(result)))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
