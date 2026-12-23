#!/usr/bin/env python3
"""Where do the episodes of a dataset start, and is a given start inside that range?

A policy trained on demos that all start from a narrow set of poses meets an
unfamiliar view and state when the robot starts elsewhere. This script maps
each episode's first pose (observation.state at its first frame) so the
starts where the robot fails can be checked against the starts it was trained
on.

    python crisp_gym/scripts/check_start_poses.py \\
        --root /workspace/datasets/franka_electricbox/lerobot \\
        --compare rollouts=/workspace/datasets/franka_electricbox_rollouts/lerobot \\
        --mark fail1=0.452,0.105,0.312 fail2=0.38,-0.05,0.29 \\
        --out /workspace/datasets/franka_electricbox/start_poses.png

--compare NAME=ROOT   another dataset recorded on the SAME robot and base frame
                      (e.g. rollouts); its episode starts are drawn and checked
--mark NAME=x,y,z     a start position in metres in the base frame (e.g. a TCP
                      position read off the robot where it failed); position
                      only, so only the position checks apply

PRINTED
    the spread of the training starts: per axis min / max / std in mm, and the
    orientation spread as rotations about the mean start's own (tool) axes in
    degrees; the typical gap between neighbouring starts (median distance to
    the nearest other start)
    per compared start or mark: the distance to the nearest training start
    (mm, and degrees for a full pose) and the axes on which it lies outside the
    training range ("outside: y +24 mm" = 24 mm beyond the largest y; within
    1 mm or 0.5 deg of the range counts as inside)

WRITTEN
    --out PNG: top view (x-y) and side view (x-z) of the start positions with
    the outline of the training starts, and the start orientations relative
    to the mean: tilt (about tool x and y) and spin (about tool z) against
    tilt. Training starts carry their episode numbers.
    --csv (default: next to --out): one row per start.

Poses are read from observation.state dims 0-8: x, y, z in metres, then rot6d
(first two rows of the rotation matrix, crisp_gym's convention), as on disk
(absolute, base frame). Needs pandas/pyarrow, numpy, scipy, matplotlib; not
lerobot.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger("check_start_poses")

STATE = "observation.state"
POS_TOL = 0.001  # m: closer than this to the training range counts as inside
ROT_TOL = 0.5  # deg


@dataclass
class Starts:
    """The first pose of each episode of one dataset (or a set of marks)."""

    name: str
    labels: list[str]
    pos: np.ndarray  # [N, 3] metres
    rot: np.ndarray | None  # [N, 3, 3], None for position-only marks


def rot6d_to_mat(d6) -> np.ndarray:
    """[..., 6] rot6d (first two ROWS, row-major) -> [..., 3, 3]; crisp_gym/util/rot6d.py's math."""
    d6 = np.asarray(d6, dtype=np.float64)
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.stack((b1, b2, np.cross(b1, b2, axis=-1)), axis=-2)


def read_starts(root: Path, name: str, start_frame: int = 0) -> Starts:
    """Each episode's pose at its first frame (or at --start-frame)."""
    import pandas as pd

    files = sorted((root / "data").glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"no data/*/*.parquet under {root}: --root is a LeRobot dataset folder")
    info_path = root / "meta" / "info.json"
    if info_path.exists():
        names = ((json.loads(info_path.read_text()).get("features") or {}).get(STATE) or {}).get("names")
        if isinstance(names, list) and len(names) >= 9:
            head = [str(n).lower() for n in names[:9]]
            if head[:3] != ["x", "y", "z"] or not all("rot" in n or "r6" in n for n in head[3:9]):
                logger.warning("%s: observation.state names start %s; this script reads dims 0-8 as "
                               "x, y, z, rot6d", name, names[:9])
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", STATE]) for f in files],
                   ignore_index=True)
    labels, poses = [], []
    for ep, rows in df.groupby("episode_index", sort=True):
        rows = rows.sort_values("frame_index")
        at = rows[rows["frame_index"] >= rows["frame_index"].min() + start_frame].head(1)
        if at.empty:
            logger.warning("%s: episode %d is shorter than --start-frame %d; skipped", name, ep, start_frame)
            continue
        state = np.asarray(at[STATE].iloc[0], dtype=np.float64)
        if state.size < 9:
            raise SystemExit(f"{name}: observation.state has {state.size} dims; need x, y, z + rot6d (9)")
        labels.append(str(int(ep)))
        poses.append(state[:9])
    if not poses:
        raise SystemExit(f"{name}: no episodes")
    poses = np.stack(poses)
    return Starts(name, labels, poses[:, :3], rot6d_to_mat(poses[:, 3:9]))


def parse_marks(specs) -> Starts | None:
    labels, pos = [], []
    for spec in specs or []:
        if "=" not in spec:
            raise SystemExit(f"--mark {spec!r} is not NAME=x,y,z")
        name, rest = (v.strip() for v in spec.split("=", 1))
        try:
            xyz = [float(v) for v in rest.split(",")]
        except ValueError:
            raise SystemExit(f"--mark {spec!r}: {rest!r} is not three numbers") from None
        if len(xyz) != 3:
            raise SystemExit(f"--mark {spec!r}: give x,y,z in metres")
        labels.append(name)
        pos.append(xyz)
    return Starts("marks", labels, np.asarray(pos, np.float64), None) if labels else None


def parse_compare(specs) -> list[tuple[str, Path]]:
    out = []
    for spec in specs or []:
        if "=" not in spec:
            raise SystemExit(f"--compare {spec!r} is not NAME=ROOT")
        name, root = (v.strip() for v in spec.split("=", 1))
        out.append((name, Path(root)))
    return out


# ── the numbers ──────────────────────────────────────────────────────────────


def mean_rotation(rot: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(rot).mean().as_matrix()


def relative_rotvec_deg(rot: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """[N, 3] rotation from the reference to each start, about the reference's own axes, in degrees."""
    from scipy.spatial.transform import Rotation

    return np.degrees(Rotation.from_matrix(np.einsum("ji,njk->nik", ref, rot)).as_rotvec())


def rotation_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between rotations a [N,3,3] and b [M,3,3] -> [N, M] degrees."""
    tr = np.einsum("nji,mji->nm", a, b)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def spread(train: Starts) -> dict:
    """Per-axis range of the training starts and the gap between neighbouring starts."""
    ref = mean_rotation(train.rot)
    rv = relative_rotvec_deg(train.rot, ref)
    d = np.linalg.norm(train.pos[:, None] - train.pos[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return {
        "n": len(train.labels),
        "pos_min": train.pos.min(0), "pos_max": train.pos.max(0),
        "pos_mean": train.pos.mean(0), "pos_std": train.pos.std(0),
        "ref_rot": ref, "rot_min": rv.min(0), "rot_max": rv.max(0), "rot_std": rv.std(0),
        "rotvec": rv,
        "nn_gap": float(np.median(d.min(1))) if len(train.labels) > 1 else float("nan"),
    }


def coverage(train: Starts, s: dict, other: Starts) -> list[dict]:
    """Per start of ``other``: nearest training start and the axes outside the training range."""
    rows = []
    dpos = np.linalg.norm(other.pos[:, None] - train.pos[None], axis=-1)  # [M, N]
    drot = rotation_angle_deg(other.rot, train.rot) if other.rot is not None else None
    rv = relative_rotvec_deg(other.rot, s["ref_rot"]) if other.rot is not None else None
    for i, label in enumerate(other.labels):
        j = int(np.argmin(dpos[i]))
        outside = []
        for k, axis in enumerate("xyz"):
            v = other.pos[i, k]
            if v < s["pos_min"][k] - POS_TOL:
                outside.append(f"{axis} {1000 * (v - s['pos_min'][k]):+.0f} mm")
            elif v > s["pos_max"][k] + POS_TOL:
                outside.append(f"{axis} {1000 * (v - s['pos_max'][k]):+.0f} mm")
        if rv is not None:
            for k, axis in enumerate(("tilt x", "tilt y", "spin z")):
                if rv[i, k] < s["rot_min"][k] - ROT_TOL:
                    outside.append(f"{axis} {rv[i, k] - s['rot_min'][k]:+.1f} deg")
                elif rv[i, k] > s["rot_max"][k] + ROT_TOL:
                    outside.append(f"{axis} {rv[i, k] - s['rot_max'][k]:+.1f} deg")
        rows.append({
            "set": other.name, "start": label,
            "x": other.pos[i, 0], "y": other.pos[i, 1], "z": other.pos[i, 2],
            "nearest_episode": train.labels[j], "nearest_mm": 1000 * float(dpos[i, j]),
            "nearest_rot_deg": float(drot[i].min()) if drot is not None else None,
            "rot_deg": rv[i] if rv is not None else None,
            "outside": outside,
        })
    return rows


def report(train: Starts, s: dict, rows: list[dict]) -> str:
    mm = lambda v: " ".join(f"{1000 * x:+8.1f}" for x in v)  # noqa: E731
    deg = lambda v: " ".join(f"{x:+8.1f}" for x in v)  # noqa: E731
    lines = [
        f"{train.name}: {s['n']} episode starts",
        "                        x        y        z   (mm)",
        f"  min - mean       {mm(s['pos_min'] - s['pos_mean'])}",
        f"  max - mean       {mm(s['pos_max'] - s['pos_mean'])}",
        f"  std              {' '.join(f'{1000 * x:8.1f}' for x in s['pos_std'])}",
        f"  mean position    {' '.join(f'{v:8.4f}' for v in s['pos_mean'])}  (m)",
        "                   tilt x   tilt y   spin z   (deg, about the mean start's tool axes)",
        f"  min              {deg(s['rot_min'])}",
        f"  max              {deg(s['rot_max'])}",
        f"  std              {' '.join(f'{x:8.1f}' for x in s['rot_std'])}",
        f"  neighbouring starts are typically {1000 * s['nn_gap']:.0f} mm apart (median distance to the nearest other start)",
    ]
    if rows:
        lines.append("")
        lines.append("compared starts:")
        for r in rows:
            rot = f", {r['nearest_rot_deg']:.1f} deg" if r["nearest_rot_deg"] is not None else ""
            where = "inside the training range" if not r["outside"] else "OUTSIDE: " + ", ".join(r["outside"])
            lines.append(f"  {r['set']} {r['start']}: nearest training start = episode {r['nearest_episode']} "
                         f"({r['nearest_mm']:.0f} mm{rot}); {where}")
    return "\n".join(lines)


# ── the picture ──────────────────────────────────────────────────────────────

COLORS = ["tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink", "tab:olive"]


def _hull(ax, pts):
    if len(pts) < 3:
        return
    try:
        from scipy.spatial import ConvexHull

        h = ConvexHull(pts)
    except Exception:  # noqa: BLE001  (all starts on a line)
        return
    loop = np.append(h.vertices, h.vertices[0])
    ax.plot(pts[loop, 0], pts[loop, 1], "--", color="tab:blue", lw=1, alpha=0.6, label="training range")


def plot(train: Starts, s: dict, others: list[Starts], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    views = [(axes[0, 0], 0, 1, "top view", "x (m)", "y (m)"), (axes[0, 1], 0, 2, "side view", "x (m)", "z (m)")]
    for ax, a, b, title, xl, yl in views:
        pts = train.pos[:, [a, b]]
        _hull(ax, pts)
        ax.scatter(pts[:, 0], pts[:, 1], s=14, color="tab:blue", label=f"{train.name} ({len(pts)})")
        for lab, p in zip(train.labels, pts):
            ax.annotate(lab, p, fontsize=6, color="tab:blue", alpha=0.7, xytext=(2, 2), textcoords="offset points")
        for c, o in zip(COLORS, others):
            q = o.pos[:, [a, b]]
            marker = "*" if o.rot is None else "^"
            ax.scatter(q[:, 0], q[:, 1], s=60 if o.rot is None else 30, marker=marker, color=c,
                       label=f"{o.name} ({len(q)})")
            for lab, p in zip(o.labels, q):
                ax.annotate(lab, p, fontsize=7, color=c, xytext=(3, -8), textcoords="offset points")
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
    ax0 = axes[0, 0]
    ax0.legend(fontsize=8, loc="best")

    rv = s["rotvec"]
    tilt = np.hypot(rv[:, 0], rv[:, 1])
    ax = axes[1, 0]
    ax.scatter(rv[:, 0], rv[:, 1], s=14, color="tab:blue")
    for lab, p in zip(train.labels, rv[:, :2]):
        ax.annotate(lab, p, fontsize=6, color="tab:blue", alpha=0.7, xytext=(2, 2), textcoords="offset points")
    ax.set_title("tilt from the mean start (deg)")
    ax.set_xlabel("about tool x")
    ax.set_ylabel("about tool y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax2 = axes[1, 1]
    ax2.scatter(tilt, rv[:, 2], s=14, color="tab:blue")
    for lab, p in zip(train.labels, np.stack([tilt, rv[:, 2]], 1)):
        ax2.annotate(lab, p, fontsize=6, color="tab:blue", alpha=0.7, xytext=(2, 2), textcoords="offset points")
    for c, o in zip(COLORS, others):
        if o.rot is None:
            continue
        q = relative_rotvec_deg(o.rot, s["ref_rot"])
        ax.scatter(q[:, 0], q[:, 1], s=30, marker="^", color=c)
        ax2.scatter(np.hypot(q[:, 0], q[:, 1]), q[:, 2], s=30, marker="^", color=c)
    ax2.set_title("spin against tilt (deg)")
    ax2.set_xlabel("tilt from the mean start")
    ax2.set_ylabel("spin about tool z")
    ax2.grid(alpha=0.3)
    fig.suptitle(f"episode start poses: {train.name}"
                 + (" vs " + ", ".join(o.name for o in others) if others else ""))
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def write_csv(path: Path, sets: list[Starts], ref_rot: np.ndarray) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "start", "x_m", "y_m", "z_m", "tilt_x_deg", "tilt_y_deg", "spin_z_deg"])
        for st in sets:
            rv = relative_rotvec_deg(st.rot, ref_rot) if st.rot is not None else None
            for i, lab in enumerate(st.labels):
                rot = [f"{v:.2f}" for v in rv[i]] if rv is not None else ["", "", ""]
                w.writerow([st.name, lab, *(f"{v:.5f}" for v in st.pos[i]), *rot])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See the module docstring for what is printed and written.")
    p.add_argument("--root", required=True, help="the training dataset (LeRobot folder)")
    p.add_argument("--name", default=None, help="its label in the output (default: the folder name)")
    p.add_argument("--compare", nargs="*", default=[], metavar="NAME=ROOT",
                   help="other datasets on the same robot and base frame (e.g. rollouts)")
    p.add_argument("--mark", nargs="*", default=[], metavar="NAME=x,y,z",
                   help="start positions in metres, base frame (e.g. where the robot failed)")
    p.add_argument("--start-frame", type=int, default=0, help="read the pose this many frames into each episode")
    p.add_argument("--out", default="start_poses.png", help="the plot (PNG)")
    p.add_argument("--csv", default=None, help="one row per start (default: next to --out)")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), force=True, format="%(levelname)s %(name)s: %(message)s")
    root = Path(args.root)
    train = read_starts(root, args.name or (root.name if root.name != "lerobot" else root.parent.name),
                        args.start_frame)
    others = [read_starts(r, n, args.start_frame) for n, r in parse_compare(args.compare)]
    marks = parse_marks(args.mark)
    if marks is not None:
        others.append(marks)
    s = spread(train)
    rows = [r for o in others for r in coverage(train, s, o)]
    print(report(train, s, rows))
    out = Path(args.out)
    plot(train, s, others, out)
    csv_path = Path(args.csv) if args.csv else out.with_suffix(".csv")
    write_csv(csv_path, [train, *others], s["ref_rot"])
    print(f"\nplot: {out}\ntable: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
