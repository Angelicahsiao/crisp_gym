#!/usr/bin/env python3
"""What the add-on did on the robot: a row per frame, and a report to read or paste back.

What it is: the record of ROADMAP F8 step 4. policy/addon_policy.py writes one
CSV per episode into a new folder while the robot runs; this command reads the
newest run under a folder, or the run you name, and prints per episode how
fast the loop went, when the picture showed the latch and the handle out, and
every slow forward move and every push: how far ahead of the fingertips the
command went, how hard the arm pushed, and how it ended. A row also holds what
the add-on read (the stage, the skins' total over their zero, GR00T's target)
and where the arm was; the pictures and the skins are in the episode the
deploy script records, frame for frame.
Runs on: the robot PC, or wherever the folder is copied.
Imports: numpy; beside this file addon_live.py (what an act means),
push_cap_readings.py (the push from the joint torques) and rest_offset_live.py
(a new folder per run).
Tested by: tests/test_addon_log.py.

    python crisp_gym/scripts/addon_log.py outputs/addon_runs
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_live as lv  # noqa: E402 - beside this file
import push_cap_readings as pr  # noqa: E402 - beside this file
from rest_offset_live import new_folder  # noqa: E402 - beside this file

from crisp_gym.util.rot6d import mat_to_rot6d  # noqa: E402

logger = logging.getLogger(__name__)

ACTS = {
    lv.NOTHING: "nothing",
    lv.FORWARD: "forward",
    lv.PUSH: "push",
    lv.WAIT: "wait",
    lv.PULL: "pull",
}
DRIVES = {  # who the arm follows, and how the report says it
    "add-on": "the add-on drives",
    "watch": "the add-on watches, GR00T drives alone",
    "off": "the add-on has failed, GR00T drives alone",
    "blind": "the camera or a skin has stopped, GR00T drives alone",
}
WORDS = ("drives", "act")  # the columns that are no numbers
SEEN = ("way", "latch", "handle_out")  # the picture's reading, a share each
LEADS = ("plan", "said", "lead", "sent")  # mm, seen from the fingertips (z: ahead of them)
AXES = ("x", "y", "z")
COLUMNS = (
    *("t_s", "ms", "drives", "act", *SEEN, "out", "rests", "touch", "felt", "needs"),
    *(f"{what}_{axis}" for what in LEADS for axis in AXES),
    *("x_m", "y_m", "z_m", "r1", "r2", "r3", "r4", "r5", "r6", "push_n"),
)
RATE_OFF = 0.2  # a loop this much faster or slower than in training is told
REST_FRAMES = (
    10  # the joint torques' level: an episode's first frames, as inspect_tactile.arm_force
)


# ---- writing ----


class Force:
    """The arm's push along the fingertips, N, from the joint torques; + is forward.

    As the recordings were read (inspect_tactile.arm_force): less the torques'
    level over the episode's first frames, with nothing touching.
    """

    def __init__(self) -> None:
        """Start with no level."""
        self.reset()

    def reset(self) -> None:
        """A new episode: a new level."""
        self._first: list[np.ndarray] = []
        self._rest: np.ndarray | None = None

    def step(
        self, q: np.ndarray, tau: np.ndarray, pos: np.ndarray, rot: np.ndarray
    ) -> float | None:
        """This frame's push; None until the level is known, and where the arm cannot tell."""
        if self._rest is None:
            self._first.append(np.asarray(tau, dtype=float))
            if len(self._first) < REST_FRAMES:
                return None
            self._rest = np.median(self._first, axis=0)
        push, good = pr.push_along_fingertips(q, tau, self._rest, pos, rot)
        return push if good else None


def _cell(value: Any) -> str:
    """A number, blank for none."""
    return "" if value is None else f"{float(value):.6g}"


def _row(told: Mapping[str, Any] | None, now: dict[str, Any]) -> list[str]:
    """One frame's cells: what addon_run.Run.step told (None: it was not asked), and the rest."""
    row = dict.fromkeys(COLUMNS, "")
    pos, rot = now["pos"], now["rot"]
    row["drives"], row["push_n"] = now["drives"], _cell(now["push_n"])
    row["t_s"], row["ms"] = f"{now['t']:.4f}", f"{now['ms']:.1f}"
    row |= {f"{axis}_m": f"{v:.6f}" for axis, v in zip(AXES, pos, strict=True)}
    row |= {f"r{i}": f"{v:.6f}" for i, v in enumerate(mat_to_rot6d(rot), 1)}
    leads = {"sent": 1e3 * rot.T @ (now["sent"] - pos)}
    if told is not None:
        row["act"] = ACTS[told["act"]]
        row |= {k: _cell(v) for k, v in zip(SEEN, told["stage"], strict=True)}
        row |= {k: _cell(told[k]) for k in ("out", "rests", "touch", "felt", "needs")}
        leads |= {k: told[k] for k in LEADS[:3]}
    for what, mm in leads.items():
        row |= {f"{what}_{axis}": f"{v:.3f}" for axis, v in zip(AXES, mm, strict=True)}
    return [row[k] for k in COLUMNS]


class Log:
    """A new folder per run, a CSV per episode; a row is on disk as soon as it is written."""

    def __init__(self, base: Path | str, about: Mapping[str, Any]) -> None:
        """base: the folder of all runs; about: the run's settings, kept in run.json."""
        self.folder = new_folder(str(base))
        (self.folder / "run.json").write_text(json.dumps(about, indent=1))
        self.number, self.file = 0, None
        self.episode()

    def episode(self) -> None:
        """A new episode; its file is made with its first frame."""
        self.close()
        self._fresh, self._broken = True, False

    def frame(
        self,
        told: Mapping[str, Any] | None,
        *,
        drives: str,
        t: float,
        ms: float,
        pos: np.ndarray,
        rot: np.ndarray,
        sent: np.ndarray,
        push_n: float | None = None,
    ) -> None:
        """Write a frame: `told` by addon_run.Run.step (None: not asked), and what was sent.

        t: a clock, s; ms: the add-on's share of the frame; pos, rot and sent:
        the TCP and the command, m, base frame. Without a disk to write to the
        log ends and the robot goes on.
        """
        if self._broken:
            return
        now = {"drives": drives, "ms": ms, "pos": pos, "rot": rot, "sent": sent, "push_n": push_n}
        try:
            if self._fresh:
                self.number, self._began, self._fresh = self.number + 1, t, False
                path = self.folder / f"episode_{self.number:03d}.csv"
                self.file = open(path, "x", buffering=1, encoding="utf-8")  # noqa: SIM115
                self.file.write(",".join(COLUMNS) + "\n")
            self.file.write(",".join(_row(told, {**now, "t": t - self._began})) + "\n")
        except OSError as e:
            self._broken = True
            logger.warning("The add-on's log of this episode ends here: %s", e)

    def close(self) -> None:
        """Close the episode's file."""
        if self.file is not None:
            self.file.close()
            self.file = None


# ---- reading ----


def read(path: Path) -> dict[str, np.ndarray]:
    """An episode's columns; a blank number is NaN."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        k: np.array([r[k] if k in WORDS else float(r[k] or "nan") for r in rows]) for k in COLUMNS
    }


def _spans(mask: np.ndarray) -> Iterator[tuple[int, int]]:
    """[start, end) of every run of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    yield from zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True)


def _then(rows: dict, end: int, otherwise: str) -> str:
    """How a push or a move ended: from the frame after it."""
    if end == len(rows["t_s"]):
        return "the episode ended"
    if rows["drives"][end] == "off":
        return "the add-on failed"
    if rows["out"][end] == 1:
        return "the handle was out"
    return "it gave up" if rows["rests"][end] == 1 else otherwise


def _most(x: np.ndarray) -> float | None:
    """The largest, None if there is none."""
    return None if np.isnan(x).all() else float(np.nanmax(x))


def _pushes(rows: dict) -> list[dict]:
    """Every push, the moments it waited in between included."""
    out, t = [], rows["t_s"]
    for s, e in _spans(np.isin(rows["act"], ("push", "wait"))):
        out.append(
            {
                "after_s": t[s],
                "lasted_s": _lasted(t, s, e),
                "asked_mm": _most(rows["lead_z"][s:e]),
                "sent_mm": _most(rows["sent_z"][s:e]),
                "hardest_n": _most(rows["push_n"][s:e]),
                "then": _then(rows, e, "the touch was gone"),
            }
        )
    return out


def _moves(rows: dict) -> list[dict]:
    """Every slow forward move."""
    out, t = [], rows["t_s"]
    pos = 1e3 * np.c_[rows["x_m"], rows["y_m"], rows["z_m"]]
    for s, e in _spans(rows["act"] == "forward"):
        touched = e < len(t) and rows["touch"][e] == 1
        then = "a touch" if touched else _then(rows, e, "the picture no longer showed the latch")
        on = float(np.linalg.norm(pos[e - 1] - pos[s]))
        out.append({"after_s": t[s], "lasted_s": _lasted(t, s, e), "on_mm": on, "then": then})
    return out


def _lasted(t: np.ndarray, s: int, e: int) -> float:
    """From a span's first frame to the one after its last."""
    return float(t[e] - t[s]) if e < len(t) else float(t[-1] - t[s] + np.median(np.diff(t, 1)))


def numbers(rows: dict) -> dict:
    """An episode's numbers."""
    t, way = rows["t_s"], rows["way"]
    at = (rows["latch"] > way) & (rows["latch"] > rows["handle_out"])
    out, touch = rows["out"] == 1, rows["touch"] == 1
    gaps, drives = np.diff(t), rows["drives"]
    return {
        "frames": len(t),
        "long_s": float(t[-1]),
        "rate": float(len(gaps) / t[-1]) if len(gaps) else None,
        "gap_s": float(gaps.max()) if len(gaps) else None,
        "ms": np.percentile(rows["ms"], [50, 90]).tolist(),
        "watched": bool((drives == "watch").any()),
        "off": int((drives == "off").sum()),
        "blind": int((drives == "blind").sum()),
        "latch_s": float(t[at][0]) if at.any() else None,
        "out_s": float(t[out][0]) if out.any() else None,
        "touched": int(touch.sum()),
        "touched_on_the_way": int(
            (touch & (way > rows["latch"]) & (way > rows["handle_out"])).sum()
        ),
        "moves": _moves(rows),
        "pushes": _pushes(rows),
        "pull_s": sum(_lasted(t, s, e) for s, e in _spans(rows["act"] == "pull")),
        "hardest_n": _most(rows["push_n"]),
    }


def _after(s: float | None) -> str:
    return "never" if s is None else f"after {s:.1f} s"


def _push_line(p: dict, watched: bool) -> str:
    ahead = f"{p['sent_mm']:.1f} mm ahead"
    if watched:
        ahead = f"{p['asked_mm']:.1f} mm ahead asked, {p['sent_mm']:.1f} sent"
    force = "" if p["hardest_n"] is None else f", {p['hardest_n']:.1f} N"
    return f"  push after {p['after_s']:.1f} s: {p['lasted_s']:.1f} s, {ahead}{force}, then {p['then']}"


def describe(number: int, r: dict, fps: float) -> list[str]:
    """The report's lines on one episode; fps: the frames a second the add-on learned from."""
    who = DRIVES["watch" if r["watched"] else "add-on"]
    lines = [f"episode {number} ({who}): {r['long_s']:.1f} s, {r['frames']} frames"]
    if r["rate"] is not None:
        lines[0] += f", {r['rate']:.1f} a second, the longest gap {r['gap_s']:.2f} s"
        if abs(r["rate"] / fps - 1) > RATE_OFF:
            lines.append(f"  not its rate: it learned from {fps:g} a second (--fps)")
    lines += [
        f"  the add-on took {r['ms'][0]:.0f} ms a frame (median), {r['ms'][1]:.0f} ms in the"
        " slowest of 10",
        f"  the latch in the picture {_after(r['latch_s'])}, the handle out {_after(r['out_s'])}",
        f"  touched in {r['touched']} frames, {r['touched_on_the_way']} of them on the way",
    ]
    for why, word in (
        ("the add-on failed, see what the deploy script printed", "off"),
        ("the camera or a skin sent nothing new", "blind"),
    ):
        if r[word]:
            lines.append(f"  nothing added in {r[word]} frames: {why}")
    for m in r["moves"]:
        lines.append(
            f"  slow move after {m['after_s']:.1f} s: {m['lasted_s']:.1f} s, {m['on_mm']:.0f} mm on,"
            f" then {m['then']}"
        )
    lines += [_push_line(p, r["watched"]) for p in r["pushes"]]
    if r["pull_s"]:
        lines.append(f"  the door's pull: {r['pull_s']:.1f} s")
    if r["hardest_n"] is not None:
        lines.append(f"  the hardest push {r['hardest_n']:.1f} N")
    return lines


def report(folder: Path) -> list[str]:
    """The whole run: every episode, then all together."""
    about = json.loads((folder / "run.json").read_text())
    files = sorted(folder.glob("episode_*.csv"))
    every = [numbers(read(path)) for path in files]
    lines = [
        f"a run of {len(every)} episodes, the add-on {about['addon']}, its cap"
        f" {about['rule']['cap_mm']:g} mm",
        f"on top of {about['planner']}; the rows are in {folder}",
    ]
    for number, r in enumerate(every, 1):
        lines += ["", *describe(number, r, about["rule"]["fps"])]
    pushes = [p for r in every for p in r["pushes"]]
    opened = sum(p["then"] == "the handle was out" for p in pushes)
    lines += [
        "",
        f"the handle seen out in {sum(r['out_s'] is not None for r in every)} of {len(every)}"
        f" episodes; {len(pushes)} pushes, {opened} of them until the handle was out",
    ]
    hard = [(r["hardest_n"], n) for n, r in enumerate(every, 1) if r["hardest_n"] is not None]
    if hard:
        most, number = max(hard)
        lines.append(f"the hardest push {most:.1f} N, in episode {number}")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Print the report of a run."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "folder", type=Path, help="a run's folder, or the folder of all runs: then the newest"
    )
    folder = parser.parse_args(argv).folder
    runs = [*folder.glob("run.json")] or sorted(folder.glob("*/run.json"))
    if not runs:
        raise SystemExit(f"no run of the add-on in {folder}")
    print("\n".join(report(runs[-1].parent)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
