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
    correlation of the summed reading with the gap on contact frames;
  * the force the arm feels (FR3 data with `extra.joints` and
    `extra.ext_torque`): the external force at the TCP from the joint torques,
    each episode's resting torque removed (the audit's step C and its contact
    flag, imported from audit_command_residual.py beside this file). Do skin
    and arm agree on WHEN there is contact, does a skin reading the arm does
    not feel come with the gripper closed (self-contact), and does the reading
    rise with the force on frames both feel?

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
JOINTS_KEY = "extra.joints"
EXT_TORQUE_KEY = "extra.ext_torque"
SKINS = {"left": "extra.tactile.left", "right": "extra.tactile.right"}
APPROACH_FRAMES = 5
CLOSED_FRACTION = 0.05
# the audit's defaults: the resting level of each joint is the median of an
# episode's first 10 frames, contact is any joint 2 Nm away from it, frames
# with a Jacobian sigma_min below 0.03 are near a singularity
BASELINE_FRAMES, TORQUE_NM, MIN_SIGMA = 10, 2.0, 0.03
MAX_TOOL_OFFSET_STD_M = 0.005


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
    keys = (POSE_KEY, GRIPPER_KEY, COMMAND_KEY, JOINTS_KEY, EXT_TORQUE_KEY, *SKINS.values())
    wanted = [k for k in keys if k in features]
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


def _closed(gripper: np.ndarray | None) -> np.ndarray | None:
    """Frames whose gripper value is within 5 % of the dataset's own smallest one."""
    if gripper is None or not np.ptp(gripper) > 0:
        return None
    return gripper <= gripper.min() + CLOSED_FRACTION * np.ptp(gripper)


def _rho(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3:
        return None
    from scipy.stats import spearmanr

    rho = spearmanr(a, b).statistic
    return None if np.isnan(rho) else float(rho)


def _skin(taxels: np.ndarray, closed: np.ndarray | None) -> dict:
    total = taxels.sum(1)
    on = total > 0
    return {
        "contact_share": float(on.mean()),
        "sum_on_contact": _spread(total[on]),
        "taxels_on_contact": _spread((taxels[on] > 0).sum(1)),
        "dead_taxels": int((~(taxels > 0).any(0)).sum()),
        "share_of_contact_with_gripper_closed": None
        if closed is None or not on.any()
        else float(closed[on].mean()),
    }


def arm_force(cols: dict) -> dict:
    """The external force at the TCP from the FR3 joint torques, each episode's rest removed.

    Returns {"present": False, "why": ...}, or {"present": True,
    "push_tcp": [N, 3] the force the fingertips exert on the world, in the
    TCP frame, "arm": [N] the audit's torque contact flag, "good": [N] away
    from singularities, "tool_offset_std_m"}. `extra.ext_torque` holds the
    torque the ROBOT exerts, so J^T w = tau gives that push directly: on
    `franka_electricbox` the push along the fingertips rises with the command
    lead in every latch press (2026-12-22; it was read as the force on the
    robot before, which turned every push into a pull).
    """
    if JOINTS_KEY not in cols or EXT_TORQUE_KEY not in cols:
        return {"present": False, "why": "no extra.joints / extra.ext_torque"}
    q, tau, episode = cols[JOINTS_KEY], cols[EXT_TORQUE_KEY], cols["episode"]
    if q.shape[1] != 7 or tau.shape[1] != 7:
        return {"present": False, "why": f"FR3 kinematics need 7 joints, got {q.shape[1]}"}
    import audit_command_residual as audit  # beside this file

    T = audit.pose9d_to_mat(cols[POSE_KEY])
    offset_std = audit.tool_offset_check(q, T)["tool_offset_std_m"]
    if offset_std > MAX_TOOL_OFFSET_STD_M:
        return {
            "present": False,
            "why": f"TCP not rigid on the FR3 flange ({offset_std * 1e3:.1f} mm)",
        }
    arm, _, levels = audit.torque_contact(tau, episode, BASELINE_FRAMES, TORQUE_NM)
    resting = np.empty_like(tau)
    for level, ep in zip(levels, np.unique(episode), strict=True):
        resting[episode == ep] = level
    wrench, sigma = audit.tcp_wrench_from_joint_torque(q, tau - resting, T)
    return {
        "present": True,
        "push_tcp": wrench[:, :3],  # by the robot, see above
        "arm": arm,
        "good": sigma > MIN_SIGMA,
        "tool_offset_std_m": float(offset_std),
    }


def _force(cols: dict, reading: np.ndarray, skin: np.ndarray, closed: np.ndarray | None) -> dict:
    """The skins against the external force at the TCP from the FR3 joint torques."""
    f = arm_force(cols)
    if not f["present"]:
        return f
    arm, good, offset_std = f["arm"], f["good"], f["tool_offset_std_m"]
    force, push_z = np.linalg.norm(f["push_tcp"], axis=1), f["push_tcp"][:, 2]
    both = skin & arm & good
    skin_only = skin & ~arm
    by_gripper = {"open": None, "closed": None}
    if closed is not None:
        for name, mask in (("open", both & ~closed), ("closed", both & closed)):
            by_gripper[name] = _rho(reading[mask], force[mask])
    return {
        "present": True,
        "tool_offset_std_mm": float(offset_std * 1e3),
        "arm_contact_share": float(arm.mean()),
        "agreement": {
            "both": float((skin & arm).mean()),
            "arm_only": float((~skin & arm).mean()),
            "skin_only": float(skin_only.mean()),
        },
        "skin_only_with_gripper_closed": None
        if closed is None or not skin_only.any()
        else float(closed[skin_only].mean()),
        "force_n_contact": _spread(force[both]),
        "force_n_free": _spread(force[~skin & ~arm & good]),
        "spearman_reading_vs_force": _rho(reading[both], force[both]),
        "spearman_reading_vs_push_z": _rho(reading[both], push_z[both]),
        "spearman_by_gripper": by_gripper,
    }


def _command(cols: dict, rot: np.ndarray, contact: np.ndarray) -> dict:
    if COMMAND_KEY not in cols or not np.abs(cols[COMMAND_KEY]).max():
        return {"present": False}
    gap = cols[COMMAND_KEY][:, :3] - cols[POSE_KEY][:, :3]
    gap_tcp = np.einsum("nij,ni->nj", rot, gap)
    size = np.linalg.norm(gap, axis=1) * 1000.0
    reading = sum(cols[k].sum(1) for k in SKINS.values() if k in cols)
    rho = _rho(reading[contact], size[contact])
    return {
        "present": True,
        "gap_mm_contact": _spread(size[contact]),
        "gap_mm_free": _spread(size[~contact]),
        "gap_direction_tcp_contact": _direction(gap_tcp[contact]),
        "spearman_reading_vs_gap": rho,
    }


def inspect(root: Path | str) -> dict:
    """The report of one dataset root (the folder holding meta/ and data/)."""
    root = Path(root)
    info, cols = read(root)
    fps = float(info.get("fps", 15))
    episode = cols["episode"]
    closed = _closed(cols[GRIPPER_KEY][:, 0] if GRIPPER_KEY in cols else None)
    skins = {s: _skin(cols[k], closed) for s, k in SKINS.items() if k in cols}
    reading = sum((cols[k].sum(1) for k in SKINS.values() if k in cols), np.zeros(len(episode)))
    contact = np.zeros(len(episode), dtype=bool)  # either skin reads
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
        "force": _force(cols, reading, contact, closed),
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
    lines += _describe_force(r["force"])
    return "\n".join(lines)


def _describe_force(f: dict) -> list[str]:
    if not f["present"]:
        return [f"   force from the joint torques: none ({f['why']})"]
    a, by = f["agreement"], f["spearman_by_gripper"]

    def rho(x: float | None) -> str:
        return "-" if x is None else f"{x:+.2f}"

    closed = f["skin_only_with_gripper_closed"]
    return [
        f"   force from the joint torques (FR3; TCP rigid on the flange within "
        f"{f['tool_offset_std_mm']:.2f} mm): the arm feels contact on {f['arm_contact_share']:.1%} of frames",
        f"      skin and arm both: {a['both']:.1%} of frames; arm only: {a['arm_only']:.1%}; "
        f"skin only: {a['skin_only']:.1%}",
        "      skin-only readings with the gripper closed: "
        + ("-" if closed is None else f"{closed:.1%}"),
        f"      force where both feel contact: {_fmt(f['force_n_contact'], ' N')}",
        f"      force where neither does: {_fmt(f['force_n_free'], ' N')}",
        f"      rank correlation of the reading, where both feel contact: with the force "
        f"{rho(f['spearman_reading_vs_force'])}, with the push along TCP z "
        f"{rho(f['spearman_reading_vs_push_z'])}",
        f"         gripper open {rho(by['open'])}, gripper closed {rho(by['closed'])}",
    ]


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
