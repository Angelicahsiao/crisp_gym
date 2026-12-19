r"""Read-only: where does the arm sit against its command when both are still?

Runs on the GPU PC (numpy, pandas). Imports inspect_tactile.py and
audit_command_residual.py beside this file, and crisp_gym.util.rot6d from the
clone. Tests: tests/test_rest_offset.py.

Why (RUN_SHEETS sheet 23, Part C). In the simulation (Notion, "Back-off
experiments — results log", 2026-12-17) a steady error of 2 N between the push
the arm is told and the push it makes, 5 mm at 400 N/m, broke the button press
under the measured-pose planner, with or without the tactile corrector: 2 N
less and the fingers never reached the button, 2 N more and the press stayed
over the force limit too long. The arm has to hold its command in free space
to within about 0.4 N, 1 mm at 400 N/m. The 2026-11-16 audit of
franka_electricbox (HANDOFF §7, step I) found constant parts of about −7 mm
(x) and +3 mm (z), but over every free frame, the lag included.

This keeps only the frames at rest: the measured TCP and the command both
moving slower than --still-mm-s and turning slower than --still-deg-s, frame
to frame, for at least --settle-s in a row, and out of contact for as long
(no joint more than 2 Nm from its resting level, the audit's flag, where the
joint torques are recorded; neither skin reading, where the skins are). There,
command − measured is what the controller leaves when nothing moves: a gravity
or payload model error, friction, a frame offset. Per robot base axis, in mm
and in N at --stiffness: the median over the rest frames, their p10 / p90, and
the median of each episode (a constant error has the same sign in every
episode; friction scatters around zero). Rests before the command first moves
(more than 2 mm from where its episode starts it) are reported apart: a teleop
that holds the command at the measured pose until it starts shows 0 there.

    python crisp_gym/crisp_gym/scripts/rest_offset.py \
        /workspace/datasets/franka_electricbox/lerobot --json rest_offset.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import audit_command_residual as audit  # noqa: E402  (beside this file)
import inspect_tactile as it  # noqa: E402

from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

AXES = ("x", "y", "z")
MOVED_MM = 2.0  # the command has started once it is this far from its episode's first value


def _command(cols: dict) -> np.ndarray:
    """The recorded command [N, 9]; ValueError when there is none to compare with."""
    if it.COMMAND_KEY not in cols:
        raise ValueError(f"no '{it.COMMAND_KEY}' column: the offset needs the recorded command")
    command = cols[it.COMMAND_KEY]
    blank = np.linalg.norm(command[:, 3:9], axis=1) < 1e-9
    if blank.all():
        raise ValueError(f"'{it.COMMAND_KEY}' is all zero: a placeholder, as in handheld data")
    if blank.any():
        eps = sorted({int(e) for e in cols["episode"][blank]})
        raise ValueError(
            f"{len(eps)} episode(s) carry a placeholder command (all zero), e.g. {eps[:10]}: "
            "robot and handheld episodes are mixed"
        )
    return command


def _steps(pose: np.ndarray, episode: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Speed (mm/s) and turn rate (deg/s) of each frame's step from the one before.

    Infinite on an episode's first frame, which has no step to judge.
    """
    speed, turn = np.full(len(pose), np.inf), np.full(len(pose), np.inf)
    same = episode[1:] == episode[:-1]
    rot = rot6d_to_mat(pose[:, 3:9])
    moved = np.linalg.norm(pose[1:, :3] - pose[:-1, :3], axis=1) * 1000.0 * fps
    turned = np.linalg.norm(audit.mat_to_rotvec(np.swapaxes(rot[:-1], -1, -2) @ rot[1:]), axis=1)
    speed[1:] = np.where(same, moved, np.inf)
    turn[1:] = np.where(same, np.degrees(turned) * fps, np.inf)
    return speed, turn


def _run_length(flag: np.ndarray, episode: np.ndarray) -> np.ndarray:
    """How many frames in a row, up to and including each one, `flag` has held."""
    run = np.zeros(len(flag), dtype=int)
    for i in np.flatnonzero(flag):
        run[i] = run[i - 1] + 1 if i and episode[i] == episode[i - 1] else 1
    return run


def rest_mask(
    cols: dict, fps: float, still_mm_s: float, still_deg_s: float, settle_s: float
) -> tuple[np.ndarray, list[str], int]:
    """(frames at rest out of contact, what told contact apart, frames needed in a row)."""
    episode = cols["episode"]
    quiet = np.ones(len(episode), dtype=bool)
    for pose in (cols[it.POSE_KEY], _command(cols)):
        speed, turn = _steps(pose, episode, fps)
        quiet &= (speed < still_mm_s) & (turn < still_deg_s)
    sources = []
    if it.EXT_TORQUE_KEY in cols:
        arm, _, _ = audit.torque_contact(
            cols[it.EXT_TORQUE_KEY], episode, it.BASELINE_FRAMES, it.TORQUE_NM
        )
        quiet &= ~arm
        sources.append("joint torques")
    skins = [np.clip(cols[k], 0, None).sum(1) > 0 for k in it.SKINS.values() if k in cols]
    if skins:
        quiet &= ~np.any(skins, axis=0)
        sources.append("skins")
    needed = max(1, int(np.ceil(settle_s * fps - 1e-6)))
    return _run_length(quiet, episode) >= needed, sources, needed


def _moved(position: np.ndarray, episode: np.ndarray) -> np.ndarray:
    """Frames at or after the first one more than MOVED_MM from the episode's first value."""
    out = np.zeros(len(position), dtype=bool)
    for e in np.unique(episode):
        rows = np.flatnonzero(episode == e)
        far = np.linalg.norm(position[rows] - position[rows[0]], axis=1) > MOVED_MM / 1000.0
        out[rows] = np.maximum.accumulate(far)
    return out


def _spread(values: np.ndarray) -> dict:
    p10, median, p90 = np.percentile(values, [10, 50, 90])
    return {"median": float(median), "p10": float(p10), "p90": float(p90)}


def _summary(gap_mm: np.ndarray, mask: np.ndarray, episode: np.ndarray, stiffness: float) -> dict:
    """The offset on the masked frames: per axis, its size, and per episode."""
    out = {
        "frames": int(mask.sum()),
        "share": float(mask.mean()),
        "episodes": int(len(np.unique(episode[mask]))),
    }
    if not mask.any():
        return out
    gap, eps = gap_mm[mask], episode[mask]
    offset = {ax: _spread(gap[:, i]) for i, ax in enumerate(AXES)}
    offset["norm"] = _spread(np.linalg.norm(gap, axis=1))
    per_episode = np.array([np.median(gap[eps == e], axis=0) for e in np.unique(eps)])
    out["offset_mm"] = offset
    out["force_n_at_stiffness"] = {k: v["median"] * stiffness / 1000.0 for k, v in offset.items()}
    out["episode_medians_mm"] = {
        ax: {**_spread(per_episode[:, i]), "positive_share": float((per_episode[:, i] > 0).mean())}
        for i, ax in enumerate(AXES)
    }
    return out


def rest_offset(
    root: Path | str,
    still_mm_s: float = 5.0,
    still_deg_s: float = 5.0,
    settle_s: float = 0.5,
    stiffness: float = 400.0,
) -> dict:
    """The report of one dataset root. ValueError without a recorded command."""
    root = Path(root)
    info, cols = it.read(root)
    fps = float(info.get("fps", 15))
    episode = cols["episode"]
    rest, sources, needed = rest_mask(cols, fps, still_mm_s, still_deg_s, settle_s)
    command = cols[it.COMMAND_KEY][:, :3]
    gap_mm = (command - cols[it.POSE_KEY][:, :3]) * 1000.0
    started = _moved(command, episode)
    return {
        "name": root.parent.name if root.name == "lerobot" else root.name,
        "frames": int(len(episode)),
        "episodes": int(len(np.unique(episode))),
        "fps": fps,
        "contact_from": sources,
        "still_mm_s": float(still_mm_s),
        "still_deg_s": float(still_deg_s),
        "settle_s": float(settle_s),
        "settle_frames": needed,
        "stiffness_n_m": float(stiffness),
        "at_rest": _summary(gap_mm, rest & started, episode, stiffness),
        "at_start": _summary(gap_mm, rest & ~started, episode, stiffness),
    }


def describe(r: dict) -> str:
    """A readable table of one report."""
    contact = " and ".join(r["contact_from"]) or "NOT checked (no joint torques, no skins)"
    lines = [
        f"== {r['name']}: {r['frames']} frames, {r['episodes']} episodes at {r['fps']:g} Hz",
        f"   at rest: the TCP and the command under {r['still_mm_s']:g} mm/s and "
        f"{r['still_deg_s']:g} deg/s for {r['settle_s']:g} s ({r['settle_frames']} frames), "
        f"out of contact (from {contact})",
    ]
    titles = {
        "at_rest": "at rest after the command first moved",
        "at_start": "at rest before the command first moved (episode start)",
    }
    for key, title in titles.items():
        s = r[key]
        lines.append(
            f"   {title}: {s['frames']} frames ({s['share']:.1%}), {s['episodes']} episodes"
        )
        if not s["frames"]:
            continue
        lines.append(
            f"     {'command - measured, base frame':32s}{'median mm':>10s}{'p10 / p90 mm':>17s}"
            f"{'N at ' + format(r['stiffness_n_m'], 'g') + ' N/m':>16s}"
        )
        for ax in (*AXES, "norm"):
            o = s["offset_mm"][ax]
            lines.append(
                f"     {'|offset|' if ax == 'norm' else ax:32s}{o['median']:10.2f}"
                f"{o['p10']:9.2f} / {o['p90']:<6.2f}{s['force_n_at_stiffness'][ax]:15.2f}"
            )
        em = s["episode_medians_mm"]
        lines.append(
            "     each episode's median: "
            + ", ".join(
                f"{ax} {em[ax]['median']:.2f} mm ({em[ax]['positive_share']:.0%} above 0)"
                for ax in AXES
            )
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command line: see the module docstring."""
    p = argparse.ArgumentParser(
        description="Command minus measured position in the robot base frame, on frames where "
        "the TCP and the command have both been still, out of contact: what the controller "
        "leaves at rest (RUN_SHEETS sheet 23, Part C)."
    )
    p.add_argument("root", help="dataset root with the recorded command (extra.target_cartesian)")
    p.add_argument("--still-mm-s", type=float, default=5.0, help="slower than this, mm/s")
    p.add_argument("--still-deg-s", type=float, default=5.0, help="turning slower, deg/s")
    p.add_argument("--settle-s", type=float, default=0.5, help="for at least this long, s")
    p.add_argument("--stiffness", type=float, default=400.0, help="N/m, for the newtons column")
    p.add_argument("--json", default=None, help="also write the report to this file")
    args = p.parse_args(argv)
    try:
        report = rest_offset(
            args.root,
            still_mm_s=args.still_mm_s,
            still_deg_s=args.still_deg_s,
            settle_s=args.settle_s,
            stiffness=args.stiffness,
        )
    except ValueError as e:
        print(f"rest_offset: {e}", file=sys.stderr)
        return 2
    print(describe(report))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
