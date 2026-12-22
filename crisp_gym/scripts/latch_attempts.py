"""The tries at the latch in a teleoperated recording, and the one that worked.

What it is: the arm's side of latch_presses.py, which imports it (no command
line). With teleop the operator often presses the latch more than once before
the handle pops out (owner, 2026-12-22), so the first press need not be the
one that worked. This lists the arm's presses with their dataset frames; a
press pushing hardest within `--near-mm` of the latch is a try. The door's
pull is the first pull back along the fingertips after the first try (the
gripper stays closed all episode, so it marks nothing). The try that worked
is the owner's mark where an episode has one (the CSV latch_frames.py writes,
read with `--success`), else the `--rule`'s pick. Every rule is scored
against the marks, and the tries that worked are set against those that
failed before them.
Runs on: the original GPU PC, inside latch_presses.py.
Imports: numpy; inspect_tactile.py beside it; crisp_gym/util/press_events.py
and rot6d.py (latch_presses.py puts the repository on the path first).
Tested by: tests/test_latch_attempts.py; the rules by tests/test_press_events.py;
the report by tests/test_latch_presses.py.
"""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

import inspect_tactile as it  # beside this file
import numpy as np

from crisp_gym.util import press_events as pe
from crisp_gym.util.rot6d import rot6d_to_mat

if TYPE_CHECKING:
    import argparse
    from pathlib import Path

SIDES = ("left", "right")
MATCH_FRAMES = 15  # a mark finds the try within this many frames of it (1 s at 15 fps)
YES, NO = {"1", "y", "yes", "x", "true"}, {"", "0", "n", "no", "false"}
COMPARED = {
    "largest_push_z": "largest push along the fingertips, N",
    "travel_mm": "travel along them from its start to its hardest push, mm",
    "from_latch_mm": "hardest push from the latch position, mm",
    "lead_z_mm_at_hardest": "command lead along them at the hardest push, mm",
    "snap_pct": "the skins' snap, %",
    "left_row": "left pad's centroid at the click, row",
    "left_col": "left pad's centroid at the click, column",
    "right_row": "right pad's centroid at the click, row",
    "right_col": "right pad's centroid at the click, column",
}


def lead_tcp_mm(fr: dict) -> np.ndarray | None:
    """Command - measured position per frame in the TCP frame, mm (z: where the fingertips point)."""
    if fr.get("cmd") is None:
        return None
    R = rot6d_to_mat(fr["pose"][:, 3:9])  # columns: the TCP axes in the base frame
    return np.einsum("nji,nj->ni", R, (fr["cmd"][:, :3] - fr["pose"][:, :3]) * 1e3)  # R^T gap


def _felt(fr: dict) -> np.ndarray:
    """Frames with the gripper closed and the arm feeling contact, its Jacobian good."""
    closed = np.ones(len(fr["t"]), dtype=bool) if fr["closed"] is None else fr["closed"]
    return closed & fr["arm"] & fr["good"]


def _stretches(fr: dict, push: np.ndarray, fps: float, args: argparse.Namespace) -> list:
    return pe.arm_presses(
        _felt(fr),
        push,
        fps,
        low_n=args.push_n,
        high_n=args.press_n,
        merge_s=args.merge_s,
        min_s=args.min_s,
    )


def arm_presses(fr: dict, fps: float, args: argparse.Namespace) -> list[dict]:
    """The arm's presses along the fingertips with the gripper closed, and each one's numbers.

    "frames": the dataset's frame_index at the start, the hardest push and the end.
    """
    if fr["push"] is None:
        return []
    felt, push = _felt(fr), fr["push"][:, 2]
    t_s, pos = (fr["t"] - fr["t"][0]) / 1e9, fr["pose"][:, :3] * 1e3
    R, lead = rot6d_to_mat(fr["pose"][:, 3:9]), lead_tcp_mm(fr)
    out = []
    for s, e in _stretches(fr, push, fps, args):
        k = s + int(np.argmax(np.where(felt[s:e], push[s:e], -np.inf)))
        out.append(
            {
                "frames": [int(fr["frame"][i]) for i in (s, k, e - 1)],
                "start_s": float(t_s[s]),
                "end_s": float(t_s[e - 1]),
                "hardest_s": float(t_s[k]),
                "largest_push_z": float(push[k]),
                "tcp_mm_at_start": pos[s].tolist(),
                "tcp_mm_at_hardest": pos[k].tolist(),
                "travel_mm": float((pos[k] - pos[s]) @ R[s][:, 2]),  # start to hardest, TCP z
                "lead_z_mm_at_hardest": None if lead is None else float(lead[k, 2]),
            }
        )
    return out


def pulls(fr: dict, fps: float, args: argparse.Namespace) -> list[float]:
    """Start, s, of each pull back along the fingertips: a press with the push's sign turned."""
    if fr["push"] is None:
        return []
    t_s = (fr["t"] - fr["t"][0]) / 1e9
    return [float(t_s[s]) for s, _ in _stretches(fr, -fr["push"][:, 2], fps, args)]


def first_after(times: list[float], t: float | None) -> float | None:
    """The first of the sorted `times` after t; None if t is None or none is."""
    return None if t is None else next((x for x in times if x > t), None)


def latch_priors(arms: dict[int, list[dict]], block_of: dict[int, int]) -> dict[int, list | None]:
    """Per block: the median TCP, mm, where each episode's first arm press pushed hardest."""
    out = {}
    for b in sorted(set(block_of.values())):
        pts = [
            arms[ep][0]["tcp_mm_at_hardest"] for ep in block_of if block_of[ep] == b and arms[ep]
        ]
        out[b] = np.median(np.array(pts), axis=0).tolist() if pts else None
    return out


def mark_tries(arms: list[dict], prior: list | None, near_mm: float) -> list[int]:
    """Indices of the presses pushing hardest within near_mm of the latch (all, without a prior).

    Each press gets "from_latch_mm" and "try": its number among the tries, or None.
    """
    tries = []
    for i, x in enumerate(arms):
        far = None if prior is None else np.linalg.norm(np.subtract(x["tcp_mm_at_hardest"], prior))
        x["from_latch_mm"] = None if far is None else float(far)
        x["try"] = len(tries) if far is None or far <= near_mm else None
        if x["try"] is not None:
            tries.append(i)
    return tries


def link_skins(arms: list[dict], cands: list[dict], margin: float) -> None:
    """Each press's skins contact (the largest peak overlapping it), its snap and centroids."""
    spans = [(c["touch_s"], c["release_s"], c["peak"]) for c in cands]
    for x in arms:
        k = pe.link(x["start_s"], x["end_s"], spans, margin)
        x["skins_of"] = k
        for key in ("snap_pct", "snapped", "centroid"):
            x[key] = None if k is None else cands[k][key]


def read_marks(paths: list[str | Path]) -> dict[int, int | None]:
    """{episode: the hardest frame of the try marked as the one that worked; None: none did}.

    Every episode in the files was looked at. A mark in `success` is 1, y, yes,
    x or true; blank, 0, n, no or false is none; anything else is an error.
    """
    marks: dict[int, int | None] = {}
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                ep, value = int(row["episode"]), (row.get("success") or "").strip().lower()
                if value not in YES | NO:
                    raise ValueError(f"{path}: episode {ep}: success is 1 or blank, not {value!r}")
                frame = int(row["hardest_frame"]) if value in YES else None
                if frame is not None and marks.get(ep) not in (None, frame):
                    raise ValueError(f"{path}: episode {ep} has two tries marked")
                if frame is not None or ep not in marks:
                    marks[ep] = frame
    return marks


def match_mark(arms: list[dict], tries: list[int], frame: int) -> int | None:
    """The try (an index into arms) nearest a marked frame, within MATCH_FRAMES of its frames."""
    best, gap = None, MATCH_FRAMES + 1
    for i in tries:
        start, _, end = arms[i]["frames"]
        d = max(start - frame, frame - end, 0)
        if d < gap:
            best, gap = i, d
    return best


def choose(
    arms: list[dict],
    tries: list[int],
    pull_s: float | None,
    rule: str,
    marks: dict[int, int | None],
    ep: int,
) -> dict:
    """Every rule's pick, and the try that worked: the owner's mark if any, else the rule's."""
    tried = [arms[i] for i in tries]
    picks = {}
    for r in pe.RULES:
        k = pe.pick_try(tried, pull_s, r)
        picks[r] = None if k is None else tries[k]
    out = {"rule_picks": picks, "success_by": rule, "success_of": picks[rule], "mark": None}
    if ep in marks:
        frame = marks[ep]
        of = None if frame is None else match_mark(arms, tries, frame)
        out.update(success_by="marks", success_of=of, mark={"frame": frame, "of": of})
    return out


def attempts(
    arms: list[dict],
    pulls_s: list[float],
    prior: list | None,
    args: argparse.Namespace,
    marks: dict[int, int | None],
    ep: int,
) -> dict:
    """One episode's tries, the door's pull and the try that worked (see `choose`)."""
    tries = mark_tries(arms, prior, args.near_mm)
    pull_s = first_after(pulls_s, arms[tries[0]]["start_s"] if tries else None)
    return {"tries": tries, "pull_s": pull_s, **choose(arms, tries, pull_s, args.rule, marks, ep)}


def _numbers(x: dict) -> dict:
    """A try's numbers for the comparison (COMPARED)."""
    out = {k: x.get(k) for k in COMPARED if k in x}
    for side in SIDES:
        c = (x.get("centroid") or {}).get(side)
        out[f"{side}_row"], out[f"{side}_col"] = (None, None) if c is None else c
    return out


def worked_vs_failed(marked: list[dict]) -> dict:
    """Spreads over the marked tries that worked and over those that failed before them.

    An episode marked as none worked gives only failed tries; one whose mark
    is no try now gives none.
    """
    groups: dict[str, list[dict]] = {"worked": [], "failed": []}
    for r in marked:
        a, arms = r["attempts"], r["arm_presses"]
        w = a["success_of"]
        if w is None and a["mark"]["frame"] is not None:
            continue
        for i in a["tries"]:
            if i == w:
                groups["worked"].append(arms[i])
            elif w is None or arms[i]["start_s"] < arms[w]["start_s"]:
                groups["failed"].append(arms[i])
    out = {}
    for name, tries in groups.items():
        nums = [_numbers(x) for x in tries]
        out[name] = {
            "n": len(tries),
            "skins_saw": sum(x.get("skins_of") is not None for x in tries),
            "snapped": sum(bool(x.get("snapped")) for x in tries),
        }
        for k in COMPARED:
            v = np.array([n[k] for n in nums if n.get(k) is not None], dtype=float)
            out[name][k] = it._spread(v)
    return out


def summarize(reports: list[dict]) -> dict:
    """The tries over all episodes, every rule against the marks, the worked against the failed."""
    att = [r for r in reports if r.get("attempts")]
    if not att:
        return {"episodes": 0}
    a_of = [r["attempts"] for r in att]
    lags = [
        a["pull_s"] - r["arm_presses"][a["tries"][0]]["start_s"]
        for r, a in zip(att, a_of, strict=True)
        if a["pull_s"] is not None
    ]
    marked = [r for r, a in zip(att, a_of, strict=True) if a["mark"] is not None]
    matched = [r["attempts"] for r in marked if r["attempts"]["success_of"] is not None]
    return {
        "episodes": len(att),
        "tries_per_episode": np.bincount(
            [min(len(a["tries"]), 3) for a in a_of], minlength=4
        ).tolist(),  # none, one, two, three or more
        "pull_found": len(lags),
        "pull_after_first_try_s": it._spread(np.array(lags, dtype=float)),
        "not_the_first_try": [
            r["episode"]
            for r, a in zip(att, a_of, strict=True)
            if a["success_of"] is not None and a["success_of"] != a["tries"][0]
        ],
        "by_marks": len(marked),
        "marked_none_worked": [
            r["episode"] for r in marked if r["attempts"]["mark"]["frame"] is None
        ],
        "mark_is_no_try": [
            [r["episode"], r["attempts"]["mark"]["frame"]]
            for r in marked
            if r["attempts"]["mark"]["frame"] is not None and r["attempts"]["success_of"] is None
        ],
        "rules_scored_on": len(matched),
        "rules_agree": {
            rule: sum(a["rule_picks"][rule] == a["success_of"] for a in matched)
            for rule in pe.RULES
        },
        "worked_vs_failed": worked_vs_failed(marked),
    }


def _num(v: float | None, digits: int = 1) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def _range(s: dict) -> str:
    if not s.get("n"):
        return "-"
    return f"{_num(s['median'])} ({_num(s['p10'])} to {_num(s['p90'])}), n {s['n']}"


def describe(t: dict, s: dict) -> list[str]:
    """The tries over all episodes as printed lines; s: the run's settings."""
    if not t.get("episodes"):
        return []
    none, one, two, more = t["tries_per_episode"]
    lag = t["pull_after_first_try_s"]
    lines = [
        f"tries at the latch (arm presses pushing hardest within {s['near_mm']:g} mm of it) per "
        f"episode: none {none}, one {one}, two {two}, three or more {more}",
        f"  the door's pull (back along the fingertips over {s['push_n']:g} N, reaching "
        f"{s['press_n']:g} N, after the first try) in {t['pull_found']} of {t['episodes']}: "
        f"median {_num(lag.get('median'), 2)} s after the first try started",
        f"  the try that worked: your mark in {t['by_marks']} episodes, the rule "
        f"{s['rule']} in the others; not the first try in {len(t['not_the_first_try'])}",
    ]
    if not t["by_marks"]:
        return lines + [
            "  no marks yet: latch_frames.py draws each try and writes the CSV to mark (--success)"
        ]
    agree = ", ".join(f"{r} {n}" for r, n in t["rules_agree"].items())
    lines.append(
        f"  each rule against your marks ({t['rules_scored_on']} episodes with a marked try): "
        + agree
    )
    if t["marked_none_worked"]:
        lines.append(f"  marked as none worked: {t['marked_none_worked']}")
    for ep, frame in t["mark_is_no_try"]:
        lines.append(f"  episode {ep}: the mark at frame {frame} is no try now")
    w, f = t["worked_vs_failed"]["worked"], t["worked_vs_failed"]["failed"]
    lines += [
        "  the tries that worked against those that failed before them, median (p10 to p90):",
        f"    the skins saw them: worked {w['skins_saw']} of {w['n']}, failed {f['skins_saw']} "
        f"of {f['n']}; snapped: worked {w['snapped']}, failed {f['snapped']}",
    ]
    for k, label in COMPARED.items():
        lines.append(f"    {label}: worked {_range(w[k])}; failed {_range(f[k])}")
    return lines


def describe_episode(e: dict) -> list[str]:
    """One episode's arm presses, which are tries, and which try worked, by what."""
    a = e.get("attempts")
    lines = []
    if a is not None:
        by = "your mark" if a["success_by"] == "marks" else f"the rule {a['success_by']}"
        pull = "none" if a["pull_s"] is None else f"{a['pull_s']:.2f} s"
        lines.append(
            f"  tries {len(a['tries'])}; the door's pull at {pull}; the one that worked by {by}"
        )
    for k, x in enumerate(e["arm_presses"]):
        tag = "" if x.get("try") is None else f" (try {x['try']})"
        mark = "  <- the latch press" if k == e["arm_press_of"] else ""
        if mark and e["skins_saw"] is False:
            mark += "; the skins missed it"
        snap = "" if x.get("skins_of") is None else f", skins: snap {_num(x['snap_pct'])} %"
        lines.append(
            f"  arm press {k}{tag}: frames {x['frames'][0]}-{x['frames'][2]}, "
            f"{x['start_s']:.2f}-{x['end_s']:.2f} s, hardest push {x['largest_push_z']:.1f} N "
            f"at frame {x['frames'][1]}, {_num(x['from_latch_mm'], 0)} mm from the latch"
            f"{snap}{mark}"
        )
    return lines
