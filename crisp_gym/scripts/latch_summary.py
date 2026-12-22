"""Pooling and printing for latch_presses.py: the latch press over all episodes.

What it is: the part of the latch-press report that pools the per-episode
reports (how often the arm found the latch press and the skins saw it, spreads
of each press number, the latch position per block of episodes, the skins
against the push, the push against the command lead, the join, taxels never
lit or reading untouched) and prints them. A module latch_presses.py imports, not a script.
Runs on: the original GPU PC, with latch_presses.py.
Imports: numpy, pandas; inspect_tactile.py beside it; crisp_gym/util/tactile_raw.py
(latch_presses.py puts the repository on the path first).
Tested by: tests/test_latch_presses.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import inspect_tactile as it  # beside this file
import numpy as np
import pandas as pd

from crisp_gym.util import tactile_raw as tr

if TYPE_CHECKING:
    import argparse

SIDES = ("left", "right")
FIRM_N = 5.0  # counts per newton only where the push is above this
MAD_SCALE = 1.4826  # x the median absolute deviation = the standard deviation of a normal
LABELS = {
    "touch_to_click_s": "touch to click, s",
    "press_s": "touch to release, s",
    "both_at_click": "Both at the click, counts",
    "left_at_click": "  left pad",
    "right_at_click": "  right pad",
    "peak": "Both's peak in the press",
    "snap_pct": "snap, % of Both (under 5: none)",
    "lit_left_at_click": "lit taxels at the click, left",
    "lit_right_at_click": "  right",
    "centroid_left_row": "centroid at the click, left row",
    "centroid_left_col": "  left column",
    "centroid_right_row": "  right row",
    "centroid_right_col": "  right column",
    "gap_tcp_z_mm_at_click": "command lead, TCP z, at the click, mm",
    "largest_gap_tcp_z_mm": "largest command lead, TCP z, mm",
    "push_tcp_z_at_click": "push along TCP z at the click, N",
    "largest_push_tcp_z": "largest push along TCP z, N",
    "travel_mm": "travel along TCP z, touch to click, mm",
}


def _third(v: list | None) -> float | None:
    return None if v is None else v[2]


def press_values(p: dict) -> dict:
    """The numbers of one press pooled over episodes; None where not measured."""
    cl, cr = p["left"]["centroid"], p["right"]["centroid"]
    return {
        "touch_to_click_s": p["click_s"] - p["touch_s"],
        "press_s": p["release_s"] - p["touch_s"],
        "both_at_click": p["both_at_click"],
        "left_at_click": p["left"]["sum_at_click"],
        "right_at_click": p["right"]["sum_at_click"],
        "peak": p["peak"],
        "snap_pct": p["snap_pct"],
        "lit_left_at_click": p["left"]["lit_at_click"],
        "lit_right_at_click": p["right"]["lit_at_click"],
        "centroid_left_row": None if cl is None else cl[0],
        "centroid_left_col": None if cl is None else cl[1],
        "centroid_right_row": None if cr is None else cr[0],
        "centroid_right_col": None if cr is None else cr[1],
        "gap_tcp_z_mm_at_click": _third(p.get("gap_tcp_mm_at_click")),
        "largest_gap_tcp_z_mm": p.get("largest_gap_tcp_z_mm"),
        "push_tcp_z_at_click": _third(p.get("push_tcp_at_click")),
        "largest_push_tcp_z": p.get("largest_push_tcp_z"),
        "travel_mm": p["travel_mm"],
    }


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman's rho, without scipy."""
    if len(a) < 3:
        return None
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def blocks(spans: list[tuple[int, int, int]], gap_s: float) -> dict[int, int]:
    """Episode -> block (from 1): a new block where the clock goes back or pauses over gap_s."""
    out, block, prev_end = {}, 0, None
    for ep, start, end in spans:
        if prev_end is None or start < prev_end or start - prev_end > gap_s * 1e9:
            block += 1
        out[ep] = block
        prev_end = end
    return out


def latch_position(reports: list[dict], block_of: dict[int, int], far_mm: float) -> dict:
    """The TCP at each press's touch: median and spread per block and over all, and the far ones.

    The spread is MAD_SCALE x the median distance from the median, per axis:
    the standard deviation of a normal spread, which a few far touches (the
    gripper pressing elsewhere first) barely move.
    """

    def stats(group: list[dict]) -> dict:
        pts = [(r["episode"], r["press"]["tcp_mm_at_touch"]) for r in group if r["press"]]
        entry = {"episodes": [r["episode"] for r in group], "presses": len(pts)}
        if pts:
            xyz = np.array([p for _, p in pts])
            median = np.median(xyz, axis=0)
            entry["median_mm"] = median.tolist()
            entry["spread_mm"] = (MAD_SCALE * np.median(np.abs(xyz - median), axis=0)).tolist()
            entry["far"] = [e for e, p in pts if np.linalg.norm(np.asarray(p) - median) > far_mm]
        return entry

    numbers = sorted(set(block_of.values()))
    groups = [[r for r in reports if block_of[r["episode"]] == b] for b in numbers]
    return {
        "blocks": [{"block": b, **stats(g)} for b, g in zip(numbers, groups, strict=True)],
        "all": stats(reports),
    }


def skins_and_join(reports: list[dict], extras: list[dict]) -> tuple[dict, dict]:
    """Per pad: the stream, the zero, taxels never lit or reading untouched; and the join."""
    skins, joined = {}, {}
    for s in SIDES:
        zeros = np.array([x["zero"][s] for x in extras])
        ever = np.any([x["ever_lit"][s] for x in extras], axis=0)
        untouched = np.flatnonzero((zeros >= 1.0).mean(0) > 0.5)
        skins[s] = {
            "rate": tr.interval_stats(np.concatenate([x["dt_ms"][s] for x in extras])),
            "zero_sum": it._spread(np.array([r["zero_sum"][s] for r in reports])),
            "noise_sum": it._spread(np.array([r["noise_sum"][s] for r in reports])),
            "never_lit": np.flatnonzero(~ever).tolist(),
            "reads_untouched": untouched.tolist(),
            "untouched_zero_median": np.median(zeros[:, untouched], axis=0).tolist(),
        }
        n = sum(r["join"][s]["frames"] for r in reports)
        hit = sum(r["join"][s]["matched"] for r in reports)
        latest = sum(r["join"][s]["latest"] for r in reports)
        joined[s] = {
            "frames": n,
            "matched": hit / n if n else None,
            "latest": latest / hit if hit else None,
            "age_ms": it._spread(np.concatenate([x["age_ms"][s] for x in extras])),
        }
    return skins, joined


def push_vs_lead(extras: list[dict]) -> dict:
    """The push along TCP z against the command lead there, on frames where the arm feels contact.

    Under impedance control the arm pushes where its command is ahead: a positive
    rank and a line near the stiffness. Negative means the torque column has the
    other sign convention, and every push here is flipped.
    """
    pairs = [x["lead_push"] for x in extras if x.get("lead_push") is not None]
    lead, push = (np.concatenate([p[i] for p in pairs]) if pairs else np.zeros(0) for i in (0, 1))
    out = {"frames": int(len(lead)), "spearman": _rank_corr(lead, push), "n_per_m": None}
    if len(lead) >= 3 and lead.std() > 0:
        out["n_per_m"] = float(np.polyfit(lead, push, 1)[0] * 1e3)
    return out


def arm_found(reports: list[dict]) -> dict:
    """How often the arm found the latch press, and how often the skins saw it then."""
    arm = [r for r in reports if r["arm_press"]]
    lag = [r["arm_press"]["start_minus_touch_s"] for r in arm if r["skins_saw"]]
    return {
        "picked_by": "arm" if any(r["picked_by"] == "arm" for r in reports) else "skins",
        "by_arm": len(arm),
        "skins_saw": sum(bool(r["skins_saw"]) for r in arm),
        "skins_missed": [r["episode"] for r in arm if not r["skins_saw"]],
        "no_arm_press": [r["episode"] for r in reports if r["arm_press"] is None],
        "arm_largest_push_z": it._spread(np.array([r["arm_press"]["largest_push_z"] for r in arm])),
        "arm_start_minus_touch_s": it._spread(np.array(lag, dtype=float)),
    }


def summarize(
    reports: list[dict],
    extras: list[dict],
    args: argparse.Namespace,
    block_of: dict[int, int] | None = None,
) -> dict:
    """Everything over all episodes; each report gets its block (`blocks` unless given)."""
    if not reports:
        raise SystemExit("no episode has its raw skins and frame times: nothing to report")
    if block_of is None:
        block_of = blocks(
            [(r["episode"], r["start_ns"], r["end_ns"]) for r in reports], args.block_gap_s
        )
    for r in reports:
        r["block"] = block_of[r["episode"]]
    presses = [r["press"] for r in reports if r["press"]]
    values = [press_values(p) for p in presses]
    pooled = {
        k: it._spread(np.array([v[k] for v in values if v[k] is not None], dtype=float))
        for k in LABELS
    }
    pairs = [x["pairs"] for x in extras if x["pairs"] is not None]
    vs_push = {"frames": 0}
    if pairs:
        both, push = (np.concatenate([p[i] for p in pairs]) for i in (0, 1))
        firm = push > FIRM_N
        vs_push = {
            "frames": int(len(both)),
            "spearman": _rank_corr(both, push),
            "counts_per_newton": it._spread(both[firm] / push[firm]),
        }
    skins, joined = skins_and_join(reports, extras)
    return {
        "episodes": reports,
        "skins": skins,
        "join": joined,
        "presses": {
            "found": len(presses),
            "of": len(reports),
            "first_contact": sum(r["press_of"] == 0 for r in reports),
            "contacts": it._spread(np.array([len(r["contacts"]) for r in reports], dtype=float)),
            "snapped": sum(p["snapped"] for p in presses),
            "direction": it._direction(
                np.array([p["tcp_z_base_at_touch"] for p in presses]).reshape(-1, 3)
            ),
            **arm_found(reports),
            **pooled,
        },
        "latch_position": latch_position(reports, block_of, args.far_mm),
        "skins_vs_push": vs_push,
        "push_vs_lead": push_vs_lead(extras),
    }


def _num(v: float | None, digits: int = 1) -> str:
    return "-" if v is None else f"{v:,.{digits}f}"


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.1f} %"


def _xyz(v: list | None, digits: int = 1) -> str:
    return "-" if v is None else " ".join(_num(x, digits) for x in v)


def _centroid(c: list | None) -> str:
    return "-" if c is None else f"(row {c[0]:.1f}, column {c[1]:.1f})"


def _describe_skins(r: dict) -> list[str]:
    missing = f"; no raw skins for {r['missing']}" if r["missing"] else ""
    lines = [
        f"latch presses in {r['dataset']} ({r['fps']} fps), {len(r['episodes'])} episodes{missing}"
    ]
    lines.append("the join (a frame's skins = a raw row received before the frame was gathered):")
    for s in SIDES:
        j = r["join"][s]
        lines.append(
            f"  {s}: {_pct(j['matched'])} of {j['frames']:,} frames, the latest row "
            f"{_pct(j['latest'])}; age median {_num(j['age_ms'].get('median'))} ms, "
            f"largest {_num(j['age_ms'].get('max'))} ms"
        )
    if any((r["join"][s]["matched"] or 0) < 0.95 for s in SIDES):
        lines.append("  UNDER 95 %: the clocks may differ; the arm at the click is then unreliable")
    zero_s = r["settings"]["zero_s"]
    for s in SIDES:
        k, rate = r["skins"][s], r["skins"][s]["rate"]
        lines.append(
            f"{s} skin: {_num(rate.get('mean_rate_hz'))} Hz, interval median "
            f"{_num(rate.get('dt_ms_median'))} ms, longest {_num(rate.get('dt_ms_max'))} ms, "
            f"{_pct(rate.get('gap_time_fraction'))} of the time in gaps; untouched (first "
            f"{zero_s} s) zero sum median {_num(k['zero_sum'].get('median'))}, largest "
            f"{_num(k['zero_sum'].get('max'))}, noise of the sum median "
            f"{_num(k['noise_sum'].get('median'))}"
        )
        lines.append(f"  never lit in any episode ({len(k['never_lit'])}): {k['never_lit']}")
        lines.append(f"  reading untouched in over half the episodes: {k['reads_untouched']}")
    lines.append(f"the push from the joint torques: {r['force']}")
    c = r["push_vs_lead"]
    if c["frames"]:
        lines.append(
            f"  against the command lead along TCP z where the arm feels contact: Spearman "
            f"{_num(c['spearman'], 2)} over {c['frames']} frames, a line through them "
            f"{_num(c['n_per_m'], 0)} N/m (positive: the arm pushes where its command leads)"
        )
        if (c["spearman"] or 0.0) < 0:
            lines.append(
                "  NEGATIVE: the torque column has the other sign convention, so every push "
                "here is flipped"
            )
    return lines


def _describe_found(r: dict) -> list[str]:
    """How the latch press was found, and in how many episodes."""
    p, s = r["presses"], r["settings"]
    if p["picked_by"] == "skins":
        none = [e["episode"] for e in r["episodes"] if e["press"] is None]
        return [
            f"latch press found in {p['found']} of {p['of']} episodes (no joint torques: the "
            f"skins' first contact with the gripper closed)" + (f"; none in {none}" if none else "")
        ]
    missed = f"; not in {p['skins_missed']}" if p["skins_missed"] else ""
    lines = [
        f"latch press found by the arm in {p['by_arm']} of {p['of']} episodes (its first push "
        f"along the fingertips with the gripper closed and the arm feeling it, over "
        f"{s['push_n']:g} N and reaching {s['press_n']:g} N, pushing hardest within "
        f"{s['near_mm']:g} mm of the latch position from the arm); the skins saw it in "
        f"{p['skins_saw']} of {p['by_arm']}{missed}",
    ]
    if p["no_arm_press"]:
        lines.append(f"  no arm press near the latch in {p['no_arm_press']}")
    prior = r.get("latch_prior_mm", {})
    lines.append(
        "  the latch position from the arm (the median, per block, of where each episode's "
        "first arm press pushed hardest), mm: "
        + "; ".join(f"block {b} x y z {_xyz(v)}" for b, v in prior.items())
    )
    a, lag = p["arm_largest_push_z"], p["arm_start_minus_touch_s"]
    if a.get("n"):
        lines.append(
            f"  the arm press's largest push along TCP z, N: p10 {_num(a['p10'])}, median "
            f"{_num(a['median'])}, p90 {_num(a['p90'])}; its start minus the skins' touch, s: "
            f"median {_num(lag.get('median'), 2)} (p10 {_num(lag.get('p10'), 2)}, p90 "
            f"{_num(lag.get('p90'), 2)})"
        )
    for e in r["episodes"]:
        if e["skins_saw"] is False:
            x = e["arm_press"]
            lines.append(
                f"  the skins missed it in episode {e['episode']}: {x['start_s']:.2f}-"
                f"{x['end_s']:.2f} s, largest push {x['largest_push_z']:.1f} N, Both at most "
                f"{_num(x['both_max'], 0)}"
            )
    return lines


def _describe_presses(r: dict) -> list[str]:
    p = r["presses"]
    lines = [
        *_describe_found(r),
        f"contacts per episode median {_num(p['contacts'].get('median'), 0)}, largest "
        f"{_num(p['contacts'].get('max'), 0)}; the press was the first contact in "
        f"{p['first_contact']}; snaps of 5 % or more in {p['snapped']}",
        f"{'':42s}{'p10':>10s}{'median':>10s}{'p90':>10s}{'n':>6s}",
    ]
    for key, label in LABELS.items():
        s = p[key]
        if s.get("n"):
            q = (_num(s["p10"]), _num(s["median"]), _num(s["p90"]))
            lines.append(f"{label:42s}{q[0]:>10s}{q[1]:>10s}{q[2]:>10s}{s['n']:>6d}")
    d = p["direction"]
    if d.get("n"):
        lines.append(
            f"the fingertips (TCP z) at the touch point along base x y z "
            f"{_xyz(d['direction'], 2)} (consistency {d['consistency']:.2f}, 1 = all alike)"
        )
    lines.append(
        "latch position, the TCP at the skins' touch, base frame, mm (median; spread "
        f"{MAD_SCALE} x the median distance from it, which the far touches barely move):"
    )
    for b in r["latch_position"]["blocks"] + [{"block": None, **r["latch_position"]["all"]}]:
        eps = b["episodes"]
        where = f"episode {eps[0]}" if len(eps) == 1 else f"episodes {eps[0]}-{eps[-1]}"
        where = "all episodes" if b["block"] is None else f"block {b['block']}, {where}"
        far = b.get("far")
        far = f"; farther than {r['settings']['far_mm']} mm from the median: {far}" if far else ""
        lines.append(
            f"  {where}, presses {b['presses']}: x y z {_xyz(b.get('median_mm'))}, "
            f"spread {_xyz(b.get('spread_mm'))}{far}"
        )
    v = r["skins_vs_push"]
    if v["frames"]:
        c = v["counts_per_newton"]
        lines.append(
            f"the skins against the push on the press frames: Spearman "
            f"{_num(v['spearman'], 2)} over {v['frames']} frames; counts per N where the push "
            f"is over {FIRM_N:.0f} N: median {_num(c.get('median'))} (p10 {_num(c.get('p10'))}, "
            f"p90 {_num(c.get('p90'))}, n {c['n']})"
        )
    return lines


def _describe_table(episodes: list[dict]) -> list[str]:
    lines = [
        "  ep blk  arm s  arm N press  touch s  click s  snap %  Both@click    left  right lit L/R"
        "  push z N  lead z mm  travel mm  TCP at touch x y z, mm"
    ]
    for e in episodes:
        p, a = e["press"], e["arm_press"]
        arm = "     -      -" if a is None else f"{a['start_s']:7.2f}{a['largest_push_z']:7.1f}"
        head = f"{e['episode']:4d} {e['block']:3d}{arm}"
        if p is None:
            why = "the skins missed it; TCP at the arm's start " if a else ""
            where = _xyz(a["tcp_mm_at_start"]) if a else f"({len(e['contacts'])} contacts)"
            lines.append(f"{head}     -   {why}{where}")
            continue
        lines.append(
            f"{head} {e['press_of']:5d} {p['touch_s']:8.2f} "
            f"{p['click_s']:8.2f} {p['snap_pct']:7.1f} {p['both_at_click']:11.0f} "
            f"{p['left']['sum_at_click']:7.0f} {p['right']['sum_at_click']:6.0f} "
            f"{p['left']['lit_at_click']:3d}/{p['right']['lit_at_click']:<3d}"
            f"{_num(_third(p.get('push_tcp_at_click'))):>10s}"
            f"{_num(_third(p.get('gap_tcp_mm_at_click'))):>11s}"
            f"{_num(p['travel_mm']):>11s}  {_xyz(p['tcp_mm_at_touch'])}"
        )
    return lines


def _describe_arm(e: dict) -> list[str]:
    lines = []
    for k, x in enumerate(e["arm_presses"]):
        mark = "  <- the latch press" if k == e["arm_press_of"] else ""
        if mark and e["skins_saw"] is False:
            mark += "; the skins missed it"
        lines.append(
            f"  arm press {k}: {x['start_s']:.2f}-{x['end_s']:.2f} s, hardest push "
            f"{x['largest_push_z']:.1f} N at {x['hardest_s']:.2f} s, "
            f"{_num(x['from_latch_mm'], 0)} mm from the latch position{mark}"
        )
    return lines


def _describe_episode(e: dict) -> list[str]:
    n = len(e["contacts"])
    lines = [f"episode {e['episode']}, block {e['block']}: {n} contact{'' if n == 1 else 's'}"]
    lines += _describe_arm(e)
    for k, c in enumerate(e["contacts"]):
        grip = {True: "closed", False: "open", None: "unknown"}[c["closed_at_touch"]]
        arm = {True: "the arm feels it", False: "the arm does not", None: "no torques"}
        mark = "  <- the latch press" if k == e["press_of"] else ""
        lines.append(
            f"  contact {k}: {c['touch_s']:.2f}-{c['release_s']:.2f} s, peak {c['peak']:,.0f}, "
            f"gripper {grip}, {arm[c['arm_feels']]}{mark}"
        )
    p, a = e["press"], e["arm_press"]
    if p is None and a is not None:
        return lines + [
            f"  the arm alone: travel {_num(a['travel_mm'])} mm from its start to its hardest "
            f"push, command lead there {_num(a['lead_z_mm_at_hardest'])} mm, TCP at its start "
            f"{_xyz(a['tcp_mm_at_start'])} mm; Both at most {_num(a['both_max'], 0)}"
        ]
    if p is None:
        return lines + ["  no latch press"]
    lines.append(
        f"  click at {p['click_s']:.2f} s, snap {p['snap_pct']:.1f} %; Both {p['both_at_click']:,.0f}"
        f"; centroid left {_centroid(p['left']['centroid'])}, "
        f"right {_centroid(p['right']['centroid'])}"
    )
    lines.append(
        f"  at the click: command lead, TCP frame, {_xyz(p.get('gap_tcp_mm_at_click'))} mm; "
        f"push {_xyz(p.get('push_tcp_at_click'))} N; travel {_num(p['travel_mm'])} mm"
    )
    lines.append("  S every 1/15 s from 0.5 s before the touch to 0.5 s after the release:")
    for s in SIDES:
        lines.append(
            f"  {s}: " + ",".join("" if v is None else str(round(v)) for v in p[s]["trace"])
        )
    lines.append("  the pads at the click, reading - zero, 8 rows of 9 (row-major as stored):")
    for s in SIDES:
        grid = np.asarray(p[s]["grid_at_click"]).reshape(-1, 9)
        lines.append(f"  {s}:")
        lines += ["    " + " ".join(f"{v:6.0f}" for v in row) for row in grid]
    return lines


def describe(result: dict, show: list[int], per_episode: bool) -> str:
    """The printed report: the skins and the join, the presses, then optional detail."""
    lines = [*_describe_skins(result), "", *_describe_presses(result)]
    if per_episode:
        lines += ["", *_describe_table(result["episodes"])]
    by_episode = {e["episode"]: e for e in result["episodes"]}
    for ep in show:
        detail = _describe_episode(by_episode[ep]) if ep in by_episode else [f"episode {ep}: none"]
        lines += ["", *detail]
    return "\n".join(lines)
