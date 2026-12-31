"""The report of train_addon.py: the add-on's stages and pushes in words and tables.

What it is: the printed side of train_addon.py (beside it; ROADMAP F8; no
command line). It turns the numbers `run` returns, the same as in its --json,
into the text RUN_SHEETS sheet 36 explains.
Runs on: any machine.
Imports: numpy; addon_stages.py, beside this file.
Tested by: tests/test_train_addon.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_stages as st  # noqa: E402 - beside this file

ROWS = {
    "nothing": "GR00T's targets alone",
    "skins": "+ the skins",
    "picture": "+ the skins and the picture",
    "truth": "+ the skins and the true stage",
    "no_plan": "the picture's, targets hidden",
}
STAGES = {
    "way": "on the way",
    "front": "in front of the latch",
    "press": "pressing",
    "free": "handle out, no touch",
    "pull": "the door's pull",
}
GOES_MM = 5.0  # 2 N at 400 N/m: standing still, a push of this much counts as going on
COLUMNS = (  # (heading, the stage, the number)
    ("in front", "front", "mean_mm"),
    ("rising", "rising", "mean_mm"),
    ("easing", "easing", "mean_mm"),
    ("press", "press", "off_mm"),
    ("sideways", "press", "sideways_mm"),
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


def _table(r: dict) -> list[str]:
    """The rows against the operators' command, stage by stage."""
    s = r["settings"]
    heads = (*(h for h, _, _ in COLUMNS), "still pushes")
    lines = [
        "the command against the operators', mm, on episodes not fitted on"
        f" (at most {s['cap_mm']:g} mm ahead,",
        f"at most {s['side_mm']:g} mm added sideways and back):",
        f"  {'':32s}" + "".join(f"{h:>{len(h) + 3}s}" for h in heads),
    ]
    for name, label in ROWS.items():
        line = f"  {label:32s}"
        for head, place, key in COLUMNS:
            value, sign = r["rows"][name][place].get(key), "+" if key == "mean_mm" else ""
            shown = "-" if value is None else f"{value:{sign}.1f}"
            line += shown.rjust(len(head) + 3)
        share = r["pushes"][name]["pull"]
        shown = "-" if share is None else f"{100 * share:.0f} %"
        lines.append(line + shown.rjust(len(heads[-1]) + 3))
    return [
        *lines,
        "in front, rising, easing: the mean error (minus: pushes too little); press, pull: RMS",
        "along the fingertips; sideways: RMS across them, in the press; still pushes: on how",
        "many of the pull's frames it adds a push",
    ]


def _compared(r: dict) -> list[str]:
    """Which row is closer to the operators, and how sure that is."""
    lines = ["closer to the operators or not (95 % interval over the episodes; + is closer):"]
    for d in r["compared"]:
        a, b = (f'"{ROWS[d[k]]}"' for k in ("a", "b"))
        lines.append(f"  {STAGES[d['at']]}: {a} against {b}:")
        lines.append(
            f"    {d['answer']} ({d['mm']:+.1f} mm, 95 %: {d['low']:+.1f} to {d['high']:+.1f})"
        )
    return lines


def _still(r: dict) -> list[str]:
    """What it adds in front of the latch while nothing moves."""
    lines = [
        "standing still in front of the latch, the arm and GR00T's targets at rest, it adds along",
        f"the fingertips (median, 10 to 90 %), and {GOES_MM:g} mm or more on so many frames:",
    ]
    for name in ("picture", "no_plan"):
        low, mid, high = r["still"][name]["along"]
        share = 100 * r["still"][name]["share"]
        lines.append(f"  {ROWS[name]:32s}{mid:+.1f} mm ({low:+.1f} to {high:+.1f}){share:8.0f} %")
    return lines


def describe(r: dict) -> str:
    """The printed report."""
    gone = "; ".join(f"{why}: {', '.join(map(str, eps))}" for why, eps in r["left_out"].items())
    s = r["settings"]
    kept = ", ".join(f"{np.median(k):.0f}" for k in r["epochs_kept"].values())
    blocks = [
        [
            f"train addon: {r['dataset']}",
            f"  {r['episodes']} episodes, {r['frames']['all']:,} frames at {r['fps']:g} a second"
            + (f"; left out: {gone}" if gone else ""),
        ],
        _operators(r),
        _stages(r),
        _table(r),
        _compared(r),
        _still(r),
        [
            f"{s['passes']} x {s['folds']} fits of the push for each of the table's last"
            f" {len(r['epochs_kept'])} rows; epochs kept (median, of {s['epochs']}): {kept}"
        ],
    ]
    return "\n\n".join("\n".join(block) for block in blocks)
