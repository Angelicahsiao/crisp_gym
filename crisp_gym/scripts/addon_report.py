"""The report of train_addon.py: the add-on's stages and pushes in words and tables.

What it is: the printed side of train_addon.py (beside it; ROADMAP F8; no
command line). It turns the numbers `run` returns, the same as in its --json,
into the text RUN_SHEETS sheet 37 explains.
Runs on: any machine.
Imports: numpy; addon_replay.py and addon_stages.py, beside this file.
Tested by: tests/test_train_addon.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_replay as rp  # noqa: E402 - beside this file
import addon_stages as st  # noqa: E402 - beside this file

ROWS = {
    "nothing": "GR00T's targets alone",
    "plain": "+ every push to the cap",
    "picture": "+ the add-on",
    "truth": "+ the add-on, true stage",
}
STAGES = {
    "way": "on the way",
    "front": "in front of the latch",
    "press": "pressing",
    "free": "handle out, no touch",
    "pull": "the door's pull",
}
COLUMNS = (  # (heading, the stage, the number)
    ("push", "push", "off_mm"),
    ("its mean", "push", "mean_mm"),
    ("sideways", "push", "sideways_mm"),
    ("pull", "pull", "off_mm"),
)


def _operators(r: dict) -> list[str]:
    """Where the operators' command stood, stage by stage."""
    lines = [
        "where the operators' command stood, seen from the fingertips, mm (1 mm: 0.4 N at 400 N/m):",
        f"  {'':24s}{'frames':>8s}{'ahead (10 to 90 %)':>26s}{'sideways (90 %)':>18s}"
        f"{'GR00T ahead':>14s}",
    ]
    for place, label in STAGES.items():
        did = r["operators"][place]
        line = f"  {label:24s}{did['frames']:8,d}"
        if did["frames"]:
            (low, mid, high), side = did["along"], did["sideways"]
            line += f"{mid:+.1f} ({low:+.1f} to {high:+.1f})".rjust(26)
            line += f"{side[0]:.1f} ({side[1]:.1f})".rjust(18) + f"{did['plan']:+14.1f}"
        lines.append(line)
    lines.append(
        "  medians; ahead: along the fingertips; GR00T: its target, here the arm's next pose;"
    )
    other = r["frames"]["other"]
    lines.append(f"  {other:,} frames more touch something before the handle is out, in no try")
    return lines


def _stages(r: dict) -> list[str]:
    """How well the picture tells the stage."""
    first = r["settings"]["test_from"]
    return [
        "the stage from the wrist picture, on episodes its reader never saw:",
        *st.describe(r["readings"]),
        f"the same from a reader of the episodes before {first} only, on those from {first} on:",
        *st.describe(r["readings_later"]),
    ]


def _replay(r: dict) -> list[str]:
    """What the live rule would have done with these pictures and skins."""
    return [
        "the add-on run over the recordings, the arm going on as the operators moved it (median,",
        "10 to 90 %):",
        *rp.describe(r["replay"]),
    ]


def _table(r: dict) -> list[str]:
    """The rows against the operators' command, in the presses and in the door's pull."""
    s = r["settings"]
    heads = (*(h for h, _, _ in COLUMNS), "falls short", "still pushes")
    lines = [
        "the command against the operators', mm, on episodes not fitted on"
        f" (at most {s['cap_mm']:g} mm ahead,",
        f"at most {s['side_mm']:g} mm added sideways and back):",
        f"  {'':28s}" + "".join(f"{h:>{len(h) + 3}s}" for h in heads),
    ]
    for name, label in ROWS.items():
        line = f"  {label:28s}"
        for head, place, key in COLUMNS:
            value, sign = r["rows"][name][place].get(key), "+" if key == "mean_mm" else ""
            shown = "-" if value is None else f"{value:{sign}.1f}"
            line += shown.rjust(len(head) + 3)
        share = r["pushes"][name]["pull"]
        shown = "-" if share is None else f"{100 * share:.0f} %"
        line += str(r["short"][name]).rjust(len(heads[-2]) + 3)
        lines.append(line + shown.rjust(len(heads[-1]) + 3))
    return [
        *lines,
        "push: RMS against how far ahead their command went in that press, up to its hardest push;",
        "its mean: the mean error (minus: pushes too little); sideways: RMS across the fingertips;",
        "pull: RMS along them in the door's pull; falls short: in how many of the"
        f" {len(r['reached'])} presses that",
        "opened the latch it stays 2 mm or more behind theirs; still pushes: on how many of the",
        "pull's frames it adds a push",
    ]


def _compared(r: dict) -> list[str]:
    """Which row is closer to the operators, and how sure that is."""
    lines = ["closer to the operators or not (95 % interval over the episodes; + is closer):"]
    for d in r["compared"]:
        a, b = (f'"{ROWS[d[k]]}"' for k in ("a", "b"))
        lines.append(f"  the {d['at']}: {a} against {b}:")
        lines.append(
            f"    {d['answer']} ({d['mm']:+.1f} mm, 95 %: {d['low']:+.1f} to {d['high']:+.1f})"
        )
    return lines


def describe(r: dict) -> str:
    """The printed report."""
    gone = "; ".join(f"{why}: {', '.join(map(str, eps))}" for why, eps in r["left_out"].items())
    s, kept = r["settings"], np.median(r["epochs_kept"])
    blocks = [
        [
            f"train addon: {r['dataset']}",
            f"  {r['episodes']} episodes, {r['frames']['all']:,} frames at {r['fps']:g} a second"
            + (f"; left out: {gone}" if gone else ""),
        ],
        _operators(r),
        _stages(r),
        _replay(r),
        _table(r),
        _compared(r),
        [
            f"{s['passes']} x {s['folds']} fits of the push; epochs kept (median, of"
            f" {s['epochs']}): {kept:.0f}"
        ],
    ]
    return "\n\n".join("\n".join(block) for block in blocks)
