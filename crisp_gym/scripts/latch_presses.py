"""The latch press in every episode of a Franka recording with raw skins (ROADMAP F11, F8).

What it is: a READ-ONLY report on a LeRobot dataset recorded on the FR3 with
the skins' raw streams in `tactile_raw/` beside it (`franka_electricbox`,
opening an electrical box). The target of the press is the latch, the red
part under the white handle (owner, 2026-12-22). The recordings stand in for
the robot sessions of RUN_SHEETS sheets 25 (Part C) and 26; sheet 27 runs it.
Runs on: the original GPU PC, or any machine with numpy, pandas and pyarrow;
no ROS, crisp_py or lerobot.
Imports: inspect_tactile.py beside it (the push at the TCP from the joint
torques, through audit_command_residual.py), and crisp_gym/util/tactile_raw.py,
press_events.py and rot6d.py.
Tested by: tests/test_latch_presses.py; the press rules by tests/test_press_events.py.

One clock: `episode_<N>_frames.csv` gives each frame the recording PC's
monotonic time when it was gathered, the skins' rows their
`receive_monotonic_ns`. Per episode:

  * the join: each frame's `extra.tactile.<side>` should be a raw row received
    before the frame was gathered (the dataset keeps no stamp);
  * the skins untouched over the first `--zero-s`: each taxel's zero and noise;
  * contacts: Both above `--min-counts` and `--noise-k` x its noise, on a grid
    at `--rate-hz`;
  * the latch press, from the arm first: its presses are the frames with the
    gripper closed and the arm feeling contact (any joint 2 Nm from its rest)
    pushing along the fingertips over `--push-n`, merged and dropped as
    contacts are, that reach `--press-n`. The latch position from the arm is
    the median, per block, of where each episode's first press pushed hardest;
    the latch press is the first press pushing hardest within `--near-mm` of
    it. The skins saw it if a contact overlaps it, give or take `--merge-s`:
    the one with the largest peak is measured below. Without joint torques:
    the first contact with the gripper closed at its touch;
  * the press with sheet 26's definitions (press_events.py): touch, click,
    snap, release; each pad at the click (sum, lit taxels, centroid, the
    8 x 9 grid); the command lead (command - measured) at the click in the
    TCP frame (z: where the fingertips point) and the base frame, and its
    largest TCP z in the press; the push at the TCP from the joint torques,
    each episode's rest removed; the travel along TCP z from touch to click;
    the TCP at the touch: where the latch is.

Over all episodes: the presses the arm found and the skins saw, the same
numbers as spreads, the latch position per block of episodes recorded without
a pause over `--block-gap-s`, the skins against the push on the press frames,
and the push against the command lead (a check of the torques' sign). `--json` keeps every number, with each press's
8 x 9 grids and its trace.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import inspect_tactile as it  # noqa: E402 - beside this file
import latch_summary as summary  # noqa: E402 - beside this file

from crisp_gym.util import press_events as pe  # noqa: E402
from crisp_gym.util import tactile_raw as tr  # noqa: E402
from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

RAW_DIR = "tactile_raw"
SIDES = ("left", "right")
FRAME_KEYS = (it.POSE_KEY, it.COMMAND_KEY, it.GRIPPER_KEY, it.JOINTS_KEY, it.EXT_TORQUE_KEY)
TRACE_PERIOD_S, TRACE_MARGIN_S = 1 / 15, 0.5
FIRM_N = 5.0  # counts per newton only where the push is above this


def read_frames(root: Path, episodes: list[int] | None) -> tuple[dict, dict]:
    """(info.json, the columns read, as arrays sorted by episode and frame)."""
    info = json.loads((root / "meta" / "info.json").read_text())
    features = info.get("features", {})
    needed = (it.POSE_KEY, *it.SKINS.values())
    if any(k not in features for k in needed):
        raise KeyError(f"{root}: needs the features {needed}")
    wanted = [k for k in (*FRAME_KEYS, *it.SKINS.values()) if k in features]
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'}")
    columns = [*wanted, "episode_index", "frame_index"]
    df = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    if episodes:
        df = df[df["episode_index"].isin(episodes)]
    df = df.sort_values(["episode_index", "frame_index"], kind="stable").reset_index(drop=True)
    cols = {k: np.stack([np.asarray(v, np.float64).reshape(-1) for v in df[k]]) for k in wanted}
    cols["episode"] = df["episode_index"].to_numpy()
    cols["frame"] = df["frame_index"].to_numpy()
    return info, cols


def load_times(raw_dir: Path, episode: int) -> dict | None:
    """One episode's frame times on the recording PC's monotonic clock; None if missing."""
    path = tr.frames_csv_path(raw_dir, episode)
    if not path.exists():
        return None
    frame, start, end = tr.load_frames_csv(path)
    return {"frame": frame, "start": start, "end": end} if len(frame) > 1 else None


def load_raw(raw_dir: Path, times: dict, episode: int) -> dict | None:
    """Both pads on the receive clock beside the frame times; None if a file is missing."""
    paths = [tr.csv_path(raw_dir, episode, s) for s in SIDES]
    if not all(p.exists() for p in paths):
        return None
    raw = dict(times)
    for side, path in zip(SIDES, paths, strict=True):
        raw[side] = tr.load_csv(path, stamp_column=tr.RECEIVE_COLUMN)
    return raw if all(len(raw[s][0]) for s in SIDES) else None


def episode_frames(cols: dict, sig: dict, rows: np.ndarray, raw: dict) -> dict | None:
    """The frames of one episode that its frames CSV has, with their monotonic times."""
    frame = cols["frame"][rows]
    pos = np.clip(np.searchsorted(raw["frame"], frame), 0, len(raw["frame"]) - 1)
    keep = raw["frame"][pos] == frame
    rows, pos = rows[keep], pos[keep]
    if len(rows) < 2:
        return None
    force = sig["force"]
    fr = {
        "t": raw["start"][pos],
        "end": raw["end"][pos],
        "dropped": int((~keep).sum()),
        "pose": cols[it.POSE_KEY][rows],
        "cmd": cols[it.COMMAND_KEY][rows] if it.COMMAND_KEY in cols else None,
        "closed": None if sig["closed"] is None else sig["closed"][rows],
    }
    for key in ("push", "arm", "good"):
        fr[key] = None if force is None else force["push_tcp" if key == "push" else key][rows]
    for side in SIDES:
        fr[side] = cols[it.SKINS[side]][rows]
    return fr


def join(fr: dict, raw: dict) -> dict:
    """Per pad: the raw row each frame's skins equal, received before the frame was gathered."""
    out = {}
    for side in SIDES:
        stamps, taxels = raw[side]
        idx = tr.match_by_value(stamps, taxels, fr[side], fr["end"])
        hit = idx >= 0
        latest = np.searchsorted(stamps, fr["end"], side="right") - 1
        out[side] = {
            "frames": int(len(idx)),
            "matched": int(hit.sum()),
            "latest": int((idx[hit] == latest[hit]).sum()),
            "age_ms": (fr["end"][hit] - stamps[idx[hit]]) / 1e6,
        }
    return out


def skins_on_grid(fr: dict, raw: dict, args: argparse.Namespace) -> dict:
    """Both pads held on one grid from the first frame to the last: zero, noise, sums."""
    t0, t1 = int(fr["t"][0]), int(fr["end"][-1])
    n = int((t1 - t0) * args.rate_hz / 1e9) + 1
    grid = t0 + np.round(np.arange(n) * 1e9 / args.rate_hz).astype(np.int64)
    zero_end = t0 + int(args.zero_s * 1e9)
    g = {"grid": grid, "t_s": (grid - t0) / 1e9}
    for side in SIDES:
        stamps, taxels = raw[side]
        values = tr.windows(stamps, taxels, grid, length=1, rate_hz=args.rate_hz)[0][:, 0, :]
        quiet = (stamps >= t0) & (stamps < zero_end)
        zero, noise = pe.zero_and_noise(taxels[quiet] if quiet.any() else taxels[:1])
        delta = values - zero
        g[side] = {"values": values, "zero": zero, "noise": noise, "sum": delta.sum(1)}
        g[side]["ever_lit"] = pe.lit(delta, noise).any(0)
    g["both"] = g["left"]["sum"] + g["right"]["sum"]
    quiet = grid < zero_end
    g["noise_both"] = float(g["both"][quiet].std()) if quiet.any() else 0.0
    return g


def _nearest(times: np.ndarray, t: int) -> int:
    """Index of the value in sorted int64 `times` nearest to t."""
    i = int(np.clip(np.searchsorted(times, t), 1, max(1, len(times) - 1)))
    if len(times) == 1:
        return 0
    return i - 1 if abs(int(times[i - 1]) - t) <= abs(int(times[i]) - t) else i


def contacts(g: dict, fr: dict, args: argparse.Namespace) -> tuple[list, list[dict]]:
    """The contacts of an episode on the grid, and for each its timing, peak, gripper and arm."""
    threshold = max(args.min_counts, args.noise_k * g["noise_both"])
    spans = pe.stretches(
        g["both"] > threshold, args.rate_hz, merge_s=args.merge_s, min_s=args.min_s
    )
    out = []
    for s, e in spans:
        t_touch, t_release = int(g["grid"][s]), int(g["grid"][e - 1])
        k = _nearest(fr["t"], t_touch)
        inside = (fr["t"] >= t_touch) & (fr["t"] <= t_release)
        inside[k] = True
        out.append(
            {
                "touch_s": float(g["t_s"][s]),
                "release_s": float(g["t_s"][e - 1]),
                "peak": float(g["both"][s:e].max()),
                "closed_at_touch": None if fr["closed"] is None else bool(fr["closed"][k]),
                "arm_feels": None if fr["arm"] is None else bool(fr["arm"][inside].any()),
            }
        )
    return spans, out


def lead_tcp_mm(fr: dict) -> np.ndarray | None:
    """Command - measured position per frame in the TCP frame, mm (z: where the fingertips point)."""
    if fr.get("cmd") is None:
        return None
    R = rot6d_to_mat(fr["pose"][:, 3:9])  # columns: the TCP axes in the base frame
    return np.einsum("nji,nj->ni", R, (fr["cmd"][:, :3] - fr["pose"][:, :3]) * 1e3)  # R^T gap


def arm_presses(fr: dict, fps: float, args: argparse.Namespace) -> list[dict]:
    """The arm's presses along the fingertips with the gripper closed, and each one's numbers."""
    if fr["push"] is None:
        return []
    closed = np.ones(len(fr["t"]), dtype=bool) if fr["closed"] is None else fr["closed"]
    felt, push = closed & fr["arm"] & fr["good"], fr["push"][:, 2]
    spans = pe.arm_presses(
        felt,
        push,
        fps,
        low_n=args.push_n,
        high_n=args.press_n,
        merge_s=args.merge_s,
        min_s=args.min_s,
    )
    t_s, pos = (fr["t"] - fr["t"][0]) / 1e9, fr["pose"][:, :3] * 1e3
    R, lead = rot6d_to_mat(fr["pose"][:, 3:9]), lead_tcp_mm(fr)
    out = []
    for s, e in spans:
        k = s + int(np.argmax(np.where(felt[s:e], push[s:e], -np.inf)))
        out.append(
            {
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


def latch_priors(arms: dict[int, list[dict]], block_of: dict[int, int]) -> dict[int, list | None]:
    """Per block: the median TCP, mm, where each episode's first arm press pushed hardest."""
    out = {}
    for b in sorted(set(block_of.values())):
        pts = [
            arms[ep][0]["tcp_mm_at_hardest"] for ep in block_of if block_of[ep] == b and arms[ep]
        ]
        out[b] = np.median(np.array(pts), axis=0).tolist() if pts else None
    return out


def pick(
    fr: dict, arms: list[dict], cands: list[dict], prior: list | None, args: argparse.Namespace
) -> tuple[int | None, int | None]:
    """(the arm press, the skins' contact) that is the latch press.

    With joint torques: the first arm press whose hardest push is within
    `--near-mm` of the latch position from the arm, and the skins' contact with
    the largest peak within `--merge-s` of it (None: the skins missed it).
    Without: no arm press, and the skins' first contact with the gripper closed.
    """
    if fr["push"] is None:
        return None, pe.pick_press(cands)
    a = pe.first_near([x["tcp_mm_at_hardest"] for x in arms], prior, args.near_mm)
    if a is None:
        return None, None
    spans = [(c["touch_s"], c["release_s"], c["peak"]) for c in cands]
    return a, pe.link(arms[a]["start_s"], arms[a]["end_s"], spans, args.merge_s)


def arm_detail(g: dict, arm: dict, touch_s: float | None) -> dict:
    """The picked arm press, with the most the skins read in it and its start against their touch."""
    inside = (g["t_s"] >= arm["start_s"]) & (g["t_s"] <= arm["end_s"])
    return {
        **arm,
        "both_max": float(g["both"][inside].max()) if inside.any() else None,
        "start_minus_touch_s": None if touch_s is None else arm["start_s"] - touch_s,
    }


def arm_at(fr: dict, t_touch: int, t_click: int, t_release: int) -> dict:
    """The arm in a press: TCP at the touch, travel to the click, command lead and push there."""
    t, pos = fr["t"], fr["pose"][:, :3]
    k, k_touch = _nearest(t, t_click), _nearest(t, t_touch)
    rel = (t - t[0]) / 1e9

    def at(when: int) -> np.ndarray:
        return np.array([np.interp((when - t[0]) / 1e9, rel, pos[:, a]) for a in range(3)])

    R = rot6d_to_mat(fr["pose"][:, 3:9])  # columns: the TCP axes in the base frame
    p_touch, p_click = at(t_touch), at(t_click)
    out = {
        "tcp_mm_at_touch": (p_touch * 1e3).tolist(),
        "travel_mm": float((p_click - p_touch) @ R[k_touch][:, 2] * 1e3),
        "tcp_z_base_at_touch": R[k_touch][:, 2].tolist(),  # where the fingertips point
    }
    inside = (t >= t_touch) & (t <= t_release)
    inside[k] = True
    gap_tcp = lead_tcp_mm(fr)
    if gap_tcp is not None:
        out["gap_base_mm_at_click"] = ((fr["cmd"][k, :3] - pos[k]) * 1e3).tolist()
        out["gap_tcp_mm_at_click"] = gap_tcp[k].tolist()
        out["largest_gap_tcp_z_mm"] = float(gap_tcp[inside, 2].max())
    if fr.get("push") is not None:
        good = fr["good"]
        out["push_tcp_at_click"] = fr["push"][k].tolist() if good[k] else None
        firm = inside & good
        out["largest_push_tcp_z"] = float(fr["push"][firm, 2].max()) if firm.any() else None
    return out


def measure(g: dict, fr: dict, s: int, e: int, args: argparse.Namespace) -> dict:
    """One press with sheet 26's definitions: timing, snap, the pads at the click, the arm."""
    sn = pe.snap(g["both"], s, e, args.rate_hz)
    c, t_s = sn["click_i"], g["t_s"]
    out = {
        "touch_s": float(t_s[s]),
        "click_s": float(t_s[c]),
        "release_s": float(t_s[e - 1]),
        "peak": sn["peak"],
        "snap_pct": sn["snap_pct"],
        "snapped": sn["snap_i"] is not None,
        "both_at_click": float(g["both"][c]),
    }
    lo, hi = t_s[s] - TRACE_MARGIN_S, t_s[e - 1] + TRACE_MARGIN_S
    for side in SIDES:
        pad = g[side]
        delta = pad["values"][c] - pad["zero"]
        out[side] = {
            "sum_at_click": float(delta.sum()),
            "lit_at_click": int(pe.lit(delta, pad["noise"]).sum()),
            "centroid": pe.centroid(delta),
            "grid_at_click": np.round(delta, 1).tolist(),
            "trace": pe.trace(t_s, pad["sum"], lo, hi, TRACE_PERIOD_S),
        }
    out.update(arm_at(fr, int(g["grid"][s]), int(g["grid"][c]), int(g["grid"][e - 1])))
    return out


def episode_report(
    ep: int, fr: dict, raw: dict, arms: list[dict], prior: list | None, args: argparse.Namespace
) -> tuple[dict, dict]:
    """One episode's report (JSON-ready) and the arrays pooled over episodes."""
    joined = join(fr, raw)
    g = skins_on_grid(fr, raw, args)
    spans, cands = contacts(g, fr, args)
    for x in arms:
        far = None if prior is None else np.linalg.norm(np.subtract(x["tcp_mm_at_hardest"], prior))
        x["from_latch_mm"] = None if far is None else float(far)
    a, k = pick(fr, arms, cands, prior, args)
    touch_s = None if k is None else cands[k]["touch_s"]
    quiet = g["t_s"] < args.zero_s
    report = {
        "episode": ep,
        "frames": int(len(fr["t"])),
        "frames_without_time": fr["dropped"],
        "start_ns": int(fr["t"][0]),
        "end_ns": int(fr["end"][-1]),
        "join": {s: {n: v for n, v in joined[s].items() if n != "age_ms"} for s in SIDES},
        "zero_sum": {s: float(g[s]["zero"].sum()) for s in SIDES},
        "noise_sum": {s: float(g[s]["sum"][quiet].std()) if quiet.any() else 0.0 for s in SIDES},
        "contacts": cands,
        "picked_by": "skins" if fr["push"] is None else "arm",
        "arm_presses": arms,
        "arm_press_of": a,
        "arm_press": None if a is None else arm_detail(g, arms[a], touch_s),
        "skins_saw": None if a is None else k is not None,
        "press_of": k,
        "press": None if k is None else measure(g, fr, *spans[k], args),
    }
    pairs = None
    if k is not None and fr["push"] is not None:
        s, e = spans[k]
        inside = (fr["t"] >= g["grid"][s]) & (fr["t"] <= g["grid"][e - 1]) & fr["good"]
        gi = np.searchsorted(g["grid"], fr["t"][inside], side="right") - 1
        pairs = (g["both"][np.clip(gi, 0, len(g["grid"]) - 1)], fr["push"][inside, 2])
    lead = lead_tcp_mm(fr)
    felt = None if fr["push"] is None or lead is None else fr["arm"] & fr["good"]
    extras = {
        "lead_push": None if felt is None else (lead[felt, 2], fr["push"][felt, 2]),
        "age_ms": {s: joined[s]["age_ms"] for s in SIDES},
        "dt_ms": {s: np.diff(raw[s][0]) / 1e6 for s in SIDES},
        "ever_lit": {s: g[s]["ever_lit"] for s in SIDES},
        "zero": {s: g[s]["zero"] for s in SIDES},
        "pairs": pairs,
    }
    return report, extras


def build_parser() -> argparse.ArgumentParser:
    """The command line; every threshold has the default sheet 27 uses."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("dataset", type=Path, help="LeRobot dataset folder with tactile_raw/ in it")
    p.add_argument("--episodes", type=int, nargs="+", help="only these episodes")
    p.add_argument("--zero-s", type=float, default=1.0, help="untouched start, s (default 1.0)")
    p.add_argument("--rate-hz", type=float, default=200.0, help="the common grid (default 200)")
    p.add_argument("--min-counts", type=float, default=100.0, help="contact: Both above (100)")
    p.add_argument("--noise-k", type=float, default=5.0, help="and above k x its noise (5)")
    p.add_argument("--merge-s", type=float, default=0.3, help="closer contacts are one (0.3)")
    p.add_argument("--min-s", type=float, default=0.1, help="shorter contacts dropped (0.1)")
    p.add_argument("--block-gap-s", type=float, default=600.0, help="pause opening a block (600)")
    p.add_argument("--far-mm", type=float, default=15.0, help="touch this far from its block (15)")
    p.add_argument("--push-n", type=float, default=2.0, help="arm press: push along TCP z (2)")
    p.add_argument("--press-n", type=float, default=5.0, help="that reaches this, N (5)")
    p.add_argument("--near-mm", type=float, default=40.0, help="from the latch position (40)")
    p.add_argument("--show", type=int, nargs="+", default=[], help="episodes to print in full")
    p.add_argument("--per-episode", action="store_true", help="one line per episode")
    p.add_argument("--json", type=Path, help="write every number here")
    return p


def run(root: Path, args: argparse.Namespace) -> dict:
    """Every episode's report, and the summary over all of them."""
    info, cols = read_frames(root, args.episodes)
    gripper = cols.get(it.GRIPPER_KEY)
    force = it.arm_force(cols)
    sig = {
        "closed": None if gripper is None else it._closed(gripper[:, 0]),
        "force": force if force["present"] else None,
    }
    frames, missing = {}, []  # first the arm in every episode: the latch position from it
    for ep in np.unique(cols["episode"]).tolist():
        times = load_times(root / RAW_DIR, ep)
        rows = np.flatnonzero(cols["episode"] == ep)
        fr = None if times is None else episode_frames(cols, sig, rows, times)
        if fr is None:
            missing.append(ep)
        else:
            frames[ep] = (times, fr)
    arms = {
        ep: arm_presses(fr, float(info.get("fps") or 15), args) for ep, (_, fr) in frames.items()
    }
    spans = [(ep, int(fr["t"][0]), int(fr["end"][-1])) for ep, (_, fr) in frames.items()]
    block_of = summary.blocks(spans, args.block_gap_s)
    priors = latch_priors(arms, block_of)
    reports, extras = [], []
    for ep, (times, fr) in frames.items():
        raw = load_raw(root / RAW_DIR, times, ep)
        if raw is None:
            missing.append(ep)
            continue
        report, extra = episode_report(ep, fr, raw, arms[ep], priors[block_of[ep]], args)
        reports.append(report)
        extras.append(extra)
    result = summary.summarize(reports, extras, args, block_of)
    result["latch_prior_mm"] = {str(b): v for b, v in priors.items()}
    missing.sort()
    settings = {k: v for k, v in vars(args).items() if k not in ("dataset", "json", "show")}
    result.update(dataset=str(root), fps=info.get("fps"), missing=missing, settings=settings)
    result["force"] = "present" if force["present"] else force["why"]
    return result


def main(argv: list[str] | None = None) -> int:
    """Print the report, and write every number to --json if given."""
    args = build_parser().parse_args(argv)
    result = run(args.dataset, args)
    print(summary.describe(result, args.show, args.per_episode))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
