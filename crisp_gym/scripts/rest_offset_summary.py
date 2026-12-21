"""What a rest_offset_live.py run shows: the first seconds, the rests, the pulls.

It sits beside rest_offset_live.py (RUN_SHEETS sheet 24) and sums up the
readings rest_offset_readings.py takes; nothing here needs ROS. Positions are
command − measured in the base frame, mm: an arm moved along +x reads lower
in x.

* The first seconds after the controller took over: the gap at fixed marks,
  and how far the TCP slid while the command stayed where it was set.
* The rests, per axis. Friction holds the arm anywhere in a band around where
  the steady force alone would hold it, so every rest with the hands off lies
  in that band, and the lowest and the highest rest bound it from inside: the
  steady part is their midpoint, the band at least half the distance between
  them. A slow return from a push along +x stops on the band's + edge (the
  lower value), one from −x on the − edge; a fast return overshoots into the
  band, so the extremes mark the edges, not the means. The start is a rest
  too: a command set at the arm's pose lets the steady force slide the arm to
  the edge it meets first, as a return from a push the other way would.
* The pulls: pulled slowly outward along d with force P, the arm stops where
  P = K·s + F0, s being its displacement along d from the command. Friction
  F_f opposes the motion and the steady force F_st pushes along +axis, so
  F0 = F_f − F_st pulling along +axis and F_f + F_st along −axis: a line per
  direction gives the stiffness, both ways the steady force and the friction.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import rest_offset_readings as rr  # beside this file

AXES = rr.AXES
MARKS_S = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)  # the first seconds are shown at these times
SLID_MM = 1.0  # a start slid this far by the steady force rests on an edge of the band
PER_LINE = 6  # rests printed per line


def _by_axis(values) -> dict:  # noqa: ANN001
    return {ax: float(v) for ax, v in zip(AXES, values, strict=True)}


def watch(
    read_state: Callable,
    now: Callable,
    sleep: Callable,
    seconds: float,
    period_s: float,
    keep: Callable | None = None,
) -> list[rr.Sample]:
    """Sample the arm for `seconds` (at least once); `keep` gets each sample as it is taken."""
    samples: list[rr.Sample] = []
    start = now()
    while True:
        samples.append(rr.Sample.of(now(), read_state()))
        if keep is not None:
            keep(samples[-1])
        if samples[-1].t - start >= seconds:
            return samples
        sleep(period_s)


def watch_summary(samples: list[rr.Sample], marks: tuple = MARKS_S) -> dict:
    """The gap at each mark after the first sample, and how far the TCP and the command moved."""
    t0, duration = samples[0].t, samples[-1].t - samples[0].t
    times = [m for m in marks if m <= duration + 1e-9]
    if duration > times[-1] + 0.05:
        times.append(duration)
    rows = []
    for mark in times:
        nearest = min(samples, key=lambda s: abs(s.t - t0 - mark))
        rows.append({"t_s": float(mark), "gap_mm": _by_axis(nearest.gap_mm)})
    moved = (samples[-1].measured - samples[0].measured) * 1000.0
    command_moved = np.linalg.norm(samples[-1].command - samples[0].command) * 1000.0
    return {
        "marks": rows,
        "tcp_moved_mm": _by_axis(moved),
        "command_moved_mm": float(command_moved),
    }


def describe_watch(w: dict) -> str:
    """The first seconds after the controller took over."""
    lines = [
        "   after the controller took over, command − measured, base frame, mm:",
        "        t s        x        y        z",
    ]
    for row in w["marks"]:
        g = row["gap_mm"]
        lines.append(f"     {row['t_s']:6.2f}  {g['x']:7.2f}  {g['y']:7.2f}  {g['z']:7.2f}")
    m = w["tcp_moved_mm"]
    lines.append(
        f"   the TCP moved {m['x']:+.2f} / {m['y']:+.2f} / {m['z']:+.2f} mm (x / y / z); "
        f"the command moved {w['command_moved_mm']:.2f} mm"
    )
    tau = w.get("at_rest", {}).get("ext_torque_nm")
    if tau is not None:
        lines.append(
            "   external joint torques then, hands off, Nm: " + " ".join(f"{v:+.2f}" for v in tau)
        )
    return "\n".join(lines)


def _found_rests(readings: list[dict], start: dict | None) -> list[dict]:
    """The rests with the hands off: the start, then the nudges (unclear ones too), in order.

    `sides`, per axis: +1 when the arm came back from the + side of it (as after
    a push along +axis), −1 from the − side, 0 when not known. The start is on
    the side opposite to where the steady force slid the arm.
    """
    found = []
    if start is not None:
        moved = start["tcp_moved_mm"]
        sides = {
            ax: -1 if moved[ax] >= SLID_MM else 1 if moved[ax] <= -SLID_MM else 0 for ax in AXES
        }
        found.append(
            {"reading": 0, "label": "start", "gap": start["at_rest"]["gap_mm"], "sides": sides}
        )
    for number, r in enumerate(readings, 1):
        if r["kind"] not in ("nudge", "unclear"):
            continue  # a note or a pull: a hand, a cable or the scale on the arm
        named = r["kind"] == "nudge"
        sides = {ax: r["sign"] if named and r["axis"] == ax else 0 for ax in AXES}
        found.append({"reading": number, "label": r["label"], "gap": r["gap_mm"], "sides": sides})
    return found


def rest_summary(readings: list[dict], start: dict | None = None) -> dict:
    """Per axis with two rests or more: every rest, and the band its lowest and highest bound.

    `start`: the first seconds' summary with its `at_rest` reading (None: not
    counted). Each rest is {reading (0: the start), label, gap_mm, side}.
    `edges_named`: the lowest came back from the + side and the highest from
    the − side, as the band's two edges would.
    """
    found = _found_rests(readings, start)
    out = {}
    for axis in AXES:
        rests = [
            {
                "reading": f["reading"],
                "label": f["label"],
                "gap_mm": f["gap"][axis],
                "side": f["sides"][axis],
            }
            for f in found
        ]
        if len(rests) < 2:
            continue
        low = min(rests, key=lambda r: r["gap_mm"])
        high = max(rests, key=lambda r: r["gap_mm"])
        out[axis] = {
            "rests": rests,
            "low": low,
            "high": high,
            "steady_mm": (low["gap_mm"] + high["gap_mm"]) / 2,
            "band_mm": (high["gap_mm"] - low["gap_mm"]) / 2,
            "edges_named": low["side"] == 1 and high["side"] == -1,
        }
    return out


def pull_summary(readings: list[dict]) -> dict:
    """The stiffness per pull direction; the steady force and the friction per axis pulled both ways."""
    points: dict[str, list] = {}
    for r in readings:
        if r["kind"] != "pull":
            continue
        key = ("+" if r["sign"] > 0 else "-") + r["axis"]
        along_mm = -r["sign"] * r["gap_mm"][r["axis"]]
        points.setdefault(key, []).append((r["newtons"], along_mm))
    directions = {}
    for key, pts in points.items():
        force = np.array([p[0] for p in pts])
        along_m = np.array([p[1] for p in pts]) / 1000.0
        if np.unique(force).size < 2:
            continue
        fit = {"readings": len(pts), "stiffness_n_m": None, "at_zero_n": None}
        if np.ptp(along_m) >= 1e-4:  # it moved at least 0.1 mm between the forces
            stiffness, at_zero = np.polyfit(along_m, force, 1)
            fit.update(stiffness_n_m=float(stiffness), at_zero_n=float(at_zero))
        directions[key] = fit
    axes = {}
    for axis in AXES:
        plus, minus = directions.get("+" + axis), directions.get("-" + axis)
        if plus is None or minus is None or None in (plus["at_zero_n"], minus["at_zero_n"]):
            continue
        axes[axis] = {
            "steady_force_n": (minus["at_zero_n"] - plus["at_zero_n"]) / 2,  # along +axis
            "friction_n": (minus["at_zero_n"] + plus["at_zero_n"]) / 2,
            "stiffness_n_m": (plus["stiffness_n_m"] + minus["stiffness_n_m"]) / 2,
        }
    return {"directions": directions, "axes": axes}


def _tag(rest: dict) -> str:
    return "start" if rest["reading"] == 0 else f"{rest['reading']} {rest['label']}"


def describe_rests(rests: dict) -> list[str]:
    """Each axis's rests, lowest first with the reading and where it came back from; the band."""
    lines = []
    if rests:
        lines.append(
            "   rests with the hands off, lowest first, mm (reading and where it came back from):"
        )
    for axis, a in rests.items():
        ordered = sorted(a["rests"], key=lambda r: r["gap_mm"])
        tags = [f"{r['gap_mm']:.2f} ({_tag(r)})" for r in ordered]
        for i in range(0, len(tags), PER_LINE):
            lead = f"     {axis}   " if i == 0 else "         "
            lines.append(lead + "  ".join(tags[i : i + PER_LINE]))
        if a["edges_named"]:
            seen = f"the lowest came back from +{axis}, the highest from -{axis}"
        else:
            seen = f"not both edges seen: push along +{axis} and -{axis}, let it come back slowly"
        lines.append(
            f"         steady {a['steady_mm']:+.2f}, band at least ±{a['band_mm']:.2f} ({seen})"
        )
    return lines


def describe_summary(report: dict) -> str:
    """The rests and the pulls, summed up."""
    rests, pulls = report["rests"], report["pulls"]
    lines = [f"== {len(report['readings'])} reading(s)"]
    moved = [r for r in report["readings"] if r.get("auto") and r["kind"] in ("nudge", "unclear")]
    if moved:
        unclear = sum(r["kind"] == "unclear" for r in moved)
        lines.append(f"   {len(moved)} nudge(s) read from the motion, {unclear} unclear")
    lines += describe_rests(rests)
    if pulls["directions"]:
        lines.append("   pulled with the scale (force against displacement along the pull):")
    for key, f in pulls["directions"].items():
        if f["stiffness_n_m"] is None:
            lines.append(f"     {key}   {f['readings']} readings   did not move between the forces")
            continue
        lines.append(
            f"     {key}   {f['readings']} readings   {f['stiffness_n_m']:6.0f} N/m"
            f"   {f['at_zero_n']:+.2f} N at zero displacement"
        )
    for axis, a in pulls["axes"].items():
        lines.append(
            f"     {axis} both ways: steady force along +{axis} {a['steady_force_n']:+.2f} N,"
            f" friction {a['friction_n']:.2f} N, {a['stiffness_n_m']:.0f} N/m"
        )
        if axis in rests:
            force = -rests[axis]["steady_mm"] / 1000.0 * a["stiffness_n_m"]
            lines.append(f"     {axis}: the rests' steady part at that stiffness: {force:+.2f} N")
    if not rests and not pulls["directions"]:
        lines.append(
            "   fewer than two rests and no direction pulled at two forces: nothing to sum up"
        )
    return "\n".join(lines)
