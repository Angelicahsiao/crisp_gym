"""The live rule run over the recordings: what it would have done, and what they say of its limits.

What it is: a part of train_addon.py (beside it; ROADMAP F8; no command line).
addon_live.Live sees every recorded frame as it would on the robot, the arm
going on as the operators moved it. So it tells when the add-on would act, not
what would come of it. Three questions the recordings can answer:
  would the slow forward move start where it should? It is told where the
    fingertips stood then, seen from where the press that worked began; one
    that starts beside it would press beside the latch, as the misses did
  are 2 s enough for a push? How long the operators took to their hardest
  is the 15 mm cap enough? How far the operators' command had gone before the
    picture saw the handle out: at most 15 mm there, and the cap is enough
Runs on: any machine.
Imports: numpy; beside this file addon_live.py and addon_stages.py.
Tested by: tests/test_addon_replay.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_live as lv  # noqa: E402 - beside this file
import addon_stages as st  # noqa: E402 - beside this file

LAG_S = 0.16  # the pictures run behind the poses by so much (sheet 34)
BESIDE_MM = 10.0  # a start this far beside is worth a look: the misses were 13 mm beside (median)


def stood(data: dict, masks: dict[str, np.ndarray]) -> dict[str, dict]:
    """Per stage how far the operators' command stood from the fingertips, mm, as recorded.

    along (+ is ahead): 10, 50 and 90 %; sideways: 50 and 90 %; plan: GR00T's
    target along, 50 %.
    """
    out = {}
    for place, m in masks.items():
        lead, plan = data["asked"][m], data["plan"][m]
        out[place] = {"frames": len(lead)}
        if len(lead):
            side = np.linalg.norm(lead[:, :2], axis=1)
            out[place]["along"] = np.percentile(lead[:, 2], [10, 50, 90]).tolist()
            out[place]["sideways"] = np.percentile(side, [50, 90]).tolist()
            out[place]["plan"] = float(np.median(plan[:, 2]))
    return out


def acts(prob: np.ndarray, data: dict, rule: lv.Rule) -> np.ndarray:
    """What the live rule does on every frame, each episode followed from its start.

    data: per row `episode`, `touch`, `pos_mm` and `rot` (the TCP), `plan`
    (GR00T's target seen from the fingertips, mm).
    """
    out, live = np.zeros(len(prob), dtype=int), lv.Live(rule)
    pos, rot, episode = data["pos_mm"], data["rot"], data["episode"]
    for i, p in enumerate(prob):
        if i == 0 or episode[i] != episode[i - 1]:
            live.reset()
            command = pos[i]  # nothing sent yet: as if it stood at the fingertips
        out[i] = live.act(p, bool(data["touch"][i]), pos[i])
        last = rot[i].T @ (command - pos[i])
        command = pos[i] + rot[i] @ live.command(out[i], data["plan"][i], np.zeros(3), last)
    return out


def _moves(act: np.ndarray, data: dict) -> list[dict]:
    """Every start of the slow forward move, seen from where the press that worked began, mm."""
    begins = np.flatnonzero((act == lv.FORWARD) & (np.r_[lv.NOTHING, act[:-1]] != lv.FORWARD))
    out = []
    for press in data["opened"]:
        start = press["start"]
        for i in begins[data["episode"][begins] == press["episode"]].tolist():
            off = data["rot"][start].T @ (data["pos_mm"][start] - data["pos_mm"][i])
            when = "before" if i < start else "pressing" if i <= press["let_go"] else "after"
            far = {"in_front_mm": float(off[2]), "beside_mm": float(np.hypot(*off[:2]))}
            out.append({"episode": press["episode"], "when": when, **far})
    return out


def _press(press: dict, act: np.ndarray, seen: int | None, data: dict, fps: float) -> dict:
    """One press that opened the latch: when the push would have begun, how far the command went.

    `ahead_mm`: the farthest up to its hardest push; `ahead_seen_mm`: before
    the picture saw the handle out (None: it said so before the press).
    """
    frame, ahead = data["frame"], data["asked"][:, 2]
    rows = np.flatnonzero(data["try"] == data["try"][press["start"]])
    felt = rows[data["touch"][rows]]
    one = {"episode": press["episode"], "felt": bool(len(felt)), "wait_s": None}
    if len(felt):
        pushing = np.arange(felt[0], press["let_go"] + 1)
        pushing = pushing[act[pushing] == lv.PUSH]
        one["to_hardest_s"] = float((frame[press["hardest"]] - frame[felt[0]]) / fps)
        if len(pushing):
            one["wait_s"] = float((frame[pushing[0]] - frame[felt[0]]) / fps)
    out_by = press["let_go"] if seen is None else min(seen - int(LAG_S * fps), press["let_go"])
    one["ahead_mm"] = float(ahead[rows].max())
    until = ahead[rows[0] : out_by + 1]
    one["ahead_seen_mm"] = float(until.max()) if len(until) else None
    return one


def told(act: np.ndarray, prob: np.ndarray, data: dict, rule: lv.Rule) -> dict:
    """The numbers of the report, per press and per start of the slow forward move."""
    seen, fps = st.seen_out(prob, data, data["opened"]), rule.fps
    presses = [_press(p, act, seen.get(p["episode"]), data, fps) for p in data["opened"]]
    limits = {"cap_mm": rule.cap_mm, "press_s": rule.press_s}
    return {"presses": presses, "moves": _moves(act, data), **limits}


def _row(what: str, x: list[float]) -> str:
    """One line of the table: the median, and where 10 and 90 % lie."""
    if not x:
        return f"  {what:58s}{'-':>6s}"
    low, mid, high = np.percentile(x, [10, 50, 90])
    return f"  {what:58s}{mid:6.1f}  ({low:.1f} to {high:.1f})"


def _named(some: list[dict]) -> str:
    """The episodes of these presses or starts, in brackets."""
    return st.listed(sorted({x["episode"] for x in some}))


def describe(r: dict) -> list[str]:
    """The lines of the report on `told`."""
    presses, cap = r["presses"], r["cap_mm"]
    began = [p for p in presses if p["wait_s"] is not None]
    unfelt = [p for p in presses if not p["felt"]]
    missed = [p for p in presses if p["felt"] and p["wait_s"] is None]
    took = [p for p in presses if p["felt"]]
    slow = [p for p in took if p["to_hardest_s"] > r["press_s"]]
    before, during, after = (
        [m for m in r["moves"] if m["when"] == when] for when in ("before", "pressing", "after")
    )
    beside = [m for m in before if m["beside_mm"] > BESIDE_MM]
    ahead = [p["ahead_mm"] for p in presses]
    until = [p["ahead_seen_mm"] for p in presses if p["ahead_seen_mm"] is not None]
    return [
        _row("its push begins, s after the touch", [p["wait_s"] for p in began]),
        _row("the operators' hardest push, s after the touch", [p["to_hardest_s"] for p in took]),
        _row("its slow forward move begins, mm in front", [m["in_front_mm"] for m in before]),
        _row("  and mm beside where the press began", [m["beside_mm"] for m in before]),
        _row("the operators' command, farthest ahead in the press, mm", ahead),
        _row("  and until the picture saw the handle out", until),
        f"  its push begins in {len(began)} of the {len(presses)} presses that opened the latch;"
        f" not in {len(missed)}{_named(missed)};",
        f"    the skins did not feel {len(unfelt)}{_named(unfelt)}",
        f"  the hardest push came later than the push's {r['press_s']:g} s in"
        f" {len(slow)}{_named(slow)}",
        f"  the slow move starts {len(before)} times before that press, in"
        f" {len({m['episode'] for m in before})} episodes;",
        f"    over {BESIDE_MM:g} mm beside: {len(beside)}{_named(beside)}",
        f"    during the press: {len(during)}{_named(during)};"
        f" after the let-go: {len(after)}{_named(after)}",
        f"  the operators' command stayed within {cap:g} mm ahead in"
        f" {sum(x <= cap for x in ahead)} of {len(ahead)} presses,",
        f"    until the picture saw the handle out in {sum(x <= cap for x in until)} of {len(until)}",
    ]
