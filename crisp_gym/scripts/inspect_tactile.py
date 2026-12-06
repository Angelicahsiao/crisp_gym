r"""What the skins and the motion of a dataset look like, robot or handheld (read-only).

Runs on the GPU PC or any machine with numpy, pandas and scipy; imports
crisp_gym.util.rot6d from the clone. Tests: tests/test_inspect_tactile.py.

Before the correction model of ROADMAP F8 is fitted on real data (robot
teleoperation teaches it, handheld data is labelled), the two kinds of
recording have to be comparable. This reads the 72-taxel columns
`extra.tactile.left` / `.right` (never their `.source_stamp_ns` / `.sync_*`
bookkeeping), the measured pose and, where there is one, the command, and
reports per dataset:

  * per skin: the share of frames it reads (> 0), and ON THOSE FRAMES ONLY its
    summed reading and the number of taxels lit; dead taxels (never read);
    the share of its readings taken with the gripper closed (within 5 % of
    the dataset's own smallest gripper value): self-contact, ROADMAP F9;
  * contacts (either skin): onsets and their duration;
  * motion: the TCP speed, and the direction of approach in the TCP frame,
    averaged over the 5 frames before each contact onset, with its
    consistency (1: always the same direction, 0: no common direction). If
    robot and handheld data approach along different TCP axes, their TCP
    frames do not mean the same and the motion features will not carry over;
  * the command (robot data): its gap to the pose on contact and free frames,
    its direction in the TCP frame on contact frames, and the rank
    correlation of the summed reading with the gap on contact frames.

Percentiles over ALL frames say mostly how often a skin touches, not how hard;
everything about reading strength here is on contact frames only.

    python crisp_gym/crisp_gym/scripts/inspect_tactile.py \
        /workspace/datasets/franka_electricbox/lerobot \
        /workspace/datasets/umi_electricbox/lerobot --json report.json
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

from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

POSE_KEY = "observation.state.cartesian"
GRIPPER_KEY = "observation.state.gripper"
COMMAND_KEY = "extra.target_cartesian"
SKINS = {"left": "extra.tactile.left", "right": "extra.tactile.right"}
APPROACH_FRAMES = 5
CLOSED_FRACTION = 0.05


def _stack(series: pd.Series) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in series])


def _spread(values: np.ndarray) -> dict:
    if not len(values):
        return {"n": 0}
    q = np.percentile(values, [10, 50, 90])
    return {
        "n": int(len(values)),
        "p10": float(q[0]),
        "median": float(q[1]),
        "p90": float(q[2]),
        "max": float(values.max()),
    }


def _direction(vectors: np.ndarray) -> dict:
    """Mean unit vector and its length (1: all alike, 0: no common direction)."""
    norms = np.linalg.norm(vectors, axis=1)
    units = vectors[norms > 1e-9] / norms[norms > 1e-9, None]
    if not len(units):
        return {"n": 0}
    mean = units.mean(0)
    length = float(np.linalg.norm(mean))
    return {
        "n": int(len(units)),
        "direction": (mean / length).tolist() if length > 0 else [0.0, 0.0, 0.0],
        "consistency": length,
    }


def read(root: Path) -> tuple[dict, dict]:
    """(info.json, the columns this report reads, stacked over every data file)."""
    info = json.loads((root / "meta" / "info.json").read_text())
    features = info.get("features", {})
    wanted = [k for k in (POSE_KEY, GRIPPER_KEY, COMMAND_KEY, *SKINS.values()) if k in features]
    frames = [
        pd.read_parquet(pf, columns=[*wanted, "episode_index"])
        for pf in sorted((root / "data").rglob("*.parquet"))
    ]
    df = pd.concat(frames, ignore_index=True)
    cols = {k: _stack(df[k]) for k in wanted}
    cols["episode"] = df["episode_index"].to_numpy()
    return info, cols


def _segments(active: np.ndarray, episode: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of each run of active frames, never across an episode boundary."""
    starts = active & ~np.r_[False, active[:-1] & (episode[1:] == episode[:-1])]
    out = []
    for s in np.flatnonzero(starts):
        e = s
        while e + 1 < len(active) and active[e + 1] and episode[e + 1] == episode[s]:
            e += 1
        out.append((int(s), int(e) + 1))
    return out


def _velocity(pos: np.ndarray, episode: np.ndarray, fps: float) -> np.ndarray:
    vel = np.zeros_like(pos)
    for e in np.unique(episode):
        rows = np.flatnonzero(episode == e)
        if len(rows) > 1:
            vel[rows] = np.gradient(pos[rows], axis=0) * fps
    return vel


def _skin(taxels: np.ndarray, gripper: np.ndarray | None) -> dict:
    total = taxels.sum(1)
    on = total > 0
    out = {
        "contact_share": float(on.mean()),
        "sum_on_contact": _spread(total[on]),
        "taxels_on_contact": _spread((taxels[on] > 0).sum(1)),
        "dead_taxels": int((~(taxels > 0).any(0)).sum()),
        "share_of_contact_with_gripper_closed": None,
    }
    if gripper is not None and on.any() and np.ptp(gripper) > 0:
        closed = gripper <= gripper.min() + CLOSED_FRACTION * np.ptp(gripper)
        out["share_of_contact_with_gripper_closed"] = float(closed[on].mean())
    return out


def _command(cols: dict, rot: np.ndarray, contact: np.ndarray) -> dict:
    if COMMAND_KEY not in cols or not np.abs(cols[COMMAND_KEY]).max():
        return {"present": False}
    from scipy.stats import spearmanr

    gap = cols[COMMAND_KEY][:, :3] - cols[POSE_KEY][:, :3]
    gap_tcp = np.einsum("nij,ni->nj", rot, gap)
    size = np.linalg.norm(gap, axis=1) * 1000.0
    reading = sum(cols[k].sum(1) for k in SKINS.values() if k in cols)
    rho = spearmanr(reading[contact], size[contact]).statistic if contact.sum() > 2 else None
    return {
        "present": True,
        "gap_mm_contact": _spread(size[contact]),
        "gap_mm_free": _spread(size[~contact]),
        "gap_direction_tcp_contact": _direction(gap_tcp[contact]),
        "spearman_reading_vs_gap": None if rho is None or np.isnan(rho) else float(rho),
    }


def inspect(root: Path | str) -> dict:
    """The report of one dataset root (the folder holding meta/ and data/)."""
    root = Path(root)
    info, cols = read(root)
    fps = float(info.get("fps", 15))
    episode = cols["episode"]
    gripper = cols[GRIPPER_KEY][:, 0] if GRIPPER_KEY in cols else None
    skins = {s: _skin(cols[k], gripper) for s, k in SKINS.items() if k in cols}
    contact = np.zeros(len(episode), dtype=bool)
    for k in SKINS.values():
        if k in cols:
            contact |= cols[k].sum(1) > 0
    segments = _segments(contact, episode)
    pos, rot = cols[POSE_KEY][:, :3], rot6d_to_mat(cols[POSE_KEY][:, 3:9])
    vel = _velocity(pos, episode, fps)
    approach = [
        rot[s].T @ vel[s - APPROACH_FRAMES : s].mean(0)
        for s, _ in segments
        if s >= APPROACH_FRAMES and (episode[s - APPROACH_FRAMES : s] == episode[s]).all()
    ]
    speed = np.linalg.norm(vel, axis=1) * 1000.0
    return {
        "name": root.parent.name if root.name == "lerobot" else root.name,
        "episodes": int(len(np.unique(episode))),
        "frames": int(len(episode)),
        "fps": fps,
        "skins": skins,
        "contacts": {
            "onsets": len(segments),
            "per_episode": len(segments) / max(1, len(np.unique(episode))),
            "duration_s": _spread(np.array([(e - s) / fps for s, e in segments])),
        },
        "motion": {
            "speed_mm_s": _spread(speed),
            "speed_mm_s_on_contact": _spread(speed[contact]),
            "approach_tcp": _direction(np.array(approach).reshape(-1, 3)),
        },
        "command": _command(cols, rot, contact),
    }


def _fmt(s: dict, unit: str = "") -> str:
    if not s or not s.get("n"):
        return "-"
    return f"median {s['median']:.3g}{unit} (10-90%: {s['p10']:.3g}-{s['p90']:.3g}, max {s['max']:.3g})"


def _dir(d: dict) -> str:
    if not d.get("n"):
        return "-"
    x, y, z = d["direction"]
    return f"({x:+.2f}, {y:+.2f}, {z:+.2f}), consistency {d['consistency']:.2f}, n {d['n']}"


def describe(r: dict) -> str:
    """A readable block for one report."""
    lines = [f"== {r['name']}: {r['episodes']} episodes, {r['frames']} frames, {r['fps']:g} fps"]
    for side, s in r["skins"].items():
        closed = s["share_of_contact_with_gripper_closed"]
        lines += [
            f"   {side} skin: reads on {s['contact_share']:.1%} of frames; {s['dead_taxels']} dead taxels",
            f"      summed reading on contact frames: {_fmt(s['sum_on_contact'])}",
            f"      taxels lit on contact frames: {_fmt(s['taxels_on_contact'])}",
            "      share of its readings with the gripper closed: "
            + ("-" if closed is None else f"{closed:.1%}"),
        ]
    c, m = r["contacts"], r["motion"]
    lines += [
        f"   contacts: {c['onsets']} ({c['per_episode']:.1f} per episode), lasting {_fmt(c['duration_s'], ' s')}",
        f"   TCP speed: {_fmt(m['speed_mm_s'], ' mm/s')}; on contact frames {_fmt(m['speed_mm_s_on_contact'], ' mm/s')}",
        f"   approach before contact, TCP frame: {_dir(m['approach_tcp'])}",
    ]
    cmd = r["command"]
    if not cmd["present"]:
        lines.append("   command: none (no column, or all zero)")
    else:
        rho = cmd["spearman_reading_vs_gap"]
        lines += [
            f"   command gap on contact frames: {_fmt(cmd['gap_mm_contact'], ' mm')}",
            f"   command gap on free frames:    {_fmt(cmd['gap_mm_free'], ' mm')}",
            f"   gap direction on contact, TCP frame: {_dir(cmd['gap_direction_tcp_contact'])}",
            "   rank correlation, summed reading vs gap (contact frames): "
            + ("-" if rho is None else f"{rho:+.2f}"),
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command line: see the module docstring."""
    p = argparse.ArgumentParser(
        description="Read-only report of the skins and the motion of LeRobot datasets "
        "(robot or handheld), to compare them before ROADMAP F8 on real data."
    )
    p.add_argument("roots", nargs="+", help="dataset roots (folders with meta/ and data/)")
    p.add_argument("--json", default=None, help="also write the reports to this file")
    args = p.parse_args(argv)
    reports = []
    for root in args.roots:
        reports.append(inspect(root))
        print(describe(reports[-1]))
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
