#!/usr/bin/env python3
"""Bring the wrist camera to where a demonstration was, with RoboTracker and the keyboard.

A policy trained from one start region works best when it starts where the
demonstrations did, relative to the object. This tool shows, live, where a
demonstration frame's points (button, door, ...) are in the robot's wrist
camera right now, next to where they were in that frame, and lets you jog the
arm with the keyboard until they match. RoboTracker finds the points: each
update is one two-image clip [demonstration frame, live frame], the same
matching prefill_track_points.py does.

The arm moves only on your key presses: each press moves the Cartesian
impedance controller's target one step in the gripper's own (TCP) frame.

    export  (workstation, where the dataset and its tracks are)
        One demonstration frame and its tracked points -> a small target file,
        so the robot PC needs neither the dataset nor lerobot's video decoding.

        python crisp_gym/scripts/align_to_demo.py export \\
            --root /workspace/datasets/franka_electricbox/lerobot \\
            --tracks /workspace/datasets/franka_electricbox/tracks \\
            --episode 0 --frame 0 --out /workspace/team/anglica/align/franka_ep0_start.npz

        --frame 0 is the episode's start (route 1: align, then let the policy
        run the whole task); a frame just before the press is route 2. A PNG
        of the frame with its points is written next to the file to check.

    run  (robot PC, GPU; the arm under the impedance controller)

        python crisp_gym/scripts/align_to_demo.py run \\
            --target franka_ep0_start.npz \\
            --env-config dric_oakcam_franka_deploy_groot_notactile \\
            --robotrack-repo ~/robotrack

        The arm stays where you leave it when you quit. To start a policy
        episode from the aligned pose instead, use deploy_policy_align.py
        (deploy_policy.py homes before every episode, undoing an alignment).

        --terminal (or ALIGN_TERMINAL=1): no window, for a session over ssh.
        The keys are read from the terminal (no Enter needed) and every
        second it prints the error per point and where the points must move
        in the image; after a jog key also how that key moved the points
        (e.g. "after 'd': points moved left 12 px"), so you learn which key
        moves them which way. With --log-dir the view is still saved as
        view.mp4.

RECORDING (both optional, also in deploy_policy_align.py as --align-log-dir and
--align-record-repo-id)
    --log-dir DIR          an analysis log per session, DIR/<time>[_episode_N]/:
                           log.jsonl (the session, every tracker update with
                           its points, errors and the measured and commanded
                           pose, every key, episodes, the end), frames/*.jpg
                           (the matched camera frames) and view.mp4 (the window)
    --record-repo-id REPO  the alignment phase as LeRobot episodes, through
                           crisp_gym's own dataset writer (the rollouts' features
                           and encoding; appended if REPO exists). The action is
                           the recording contract's: pose and gripper at t+1.
                           An episode runs from the start (and from each Enter or
                           homing) and is kept only when Enter confirms it;
                           quitting or homing drops it. The log keeps everything.

KEYS (in the window, or in the terminal with --terminal)
    w / s   forward / back   along TCP +z / -z (the approach axis)
    a / d   along TCP -y / +y
    r / f   along TCP +x / -x
    j / l   turn about TCP +x / -x
    i / k   turn about TCP +y / -y
    u / o   turn about TCP +z / -z
    1-4     step size: 1 mm 0.5 deg | 2 mm 1 deg | 5 mm 2 deg | 10 mm 5 deg
    t       set the target to where the arm is now (after a contact, say)
    h, y    home (press h, then y to confirm)
    Enter   standalone: log the pose and the error | deploy: start the episode
    q, Esc  quit | deploy: start the episode without further alignment

SAFETY: every press is one step; presses closer together than
--min-step-interval are ignored; the target may not run ahead of the measured
pose by more than --max-lead-mm / --max-lead-deg (it waits for the arm), nor
leave --max-offset-mm / --max-rot-deg around where the session started; the
env's safety box clips it too. Wrong matches happen (occlusion, plain
surfaces): read the points, not just the numbers. Keep the emergency stop at
hand.
"""

from __future__ import annotations

import argparse
import logging
import os
import select
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

logger = logging.getLogger("align_to_demo")

TRACK_SIZE = (384, 512)  # robotrack eval_alltracker.IMAGE_SIZE (H, W), as in track_points.py
VISIBLE = 0.6  # the tracker's visibility threshold used everywhere in this pipeline
COLOURS = [  # BGR, as in check_policy_openloop.py's sheets
    (40, 160, 255), (255, 170, 40), (90, 210, 90), (230, 90, 230),
    (40, 230, 240), (240, 240, 60), (90, 90, 255), (200, 200, 200),
]
STEP_PRESETS = [(0.001, 0.5), (0.002, 1.0), (0.005, 2.0), (0.010, 5.0)]  # (m, deg)

# key -> ("move", axis, sign) or ("turn", axis, sign); axes of the TCP frame
JOG_KEYS = {
    "w": ("move", 2, +1), "s": ("move", 2, -1),
    "a": ("move", 1, -1), "d": ("move", 1, +1),
    "r": ("move", 0, +1), "f": ("move", 0, -1),
    "j": ("turn", 0, +1), "l": ("turn", 0, -1),
    "i": ("turn", 1, +1), "k": ("turn", 1, -1),
    "u": ("turn", 2, +1), "o": ("turn", 2, -1),
}


def scale_xy(xy, from_hw, to_hw) -> np.ndarray:
    """Pixel coordinates between image sizes (pixel centres on whole numbers), as track_points.scale_xy."""
    xy = np.asarray(xy, dtype=np.float64)
    fy = (to_hw[0] - 1) / max(from_hw[0] - 1, 1)
    fx = (to_hw[1] - 1) / max(from_hw[1] - 1, 1)
    return (xy * np.array([fx, fy])).astype(np.float32)


def resize(image: np.ndarray, hw) -> np.ndarray:
    import cv2

    if image.shape[:2] == tuple(hw):
        return image
    return cv2.resize(image, (int(hw[1]), int(hw[0])), interpolation=cv2.INTER_LINEAR)


# ── the target: one demonstration frame and its points ───────────────────────


@dataclass
class AlignTarget:
    image: np.ndarray            # [H, W, 3] uint8 RGB, the demonstration frame
    points: list                 # point names, in the model's order
    xy: np.ndarray               # [N, 2] camera pixels in that frame
    visible: np.ndarray          # [N] bool: the tracker saw the point there
    source: dict = field(default_factory=dict)

    @property
    def hw(self):
        return tuple(int(v) for v in self.image.shape[:2])

    def save(self, path) -> None:
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, image=self.image, points=np.asarray(self.points), xy=self.xy,
                            visible=self.visible, source=np.asarray(json.dumps(self.source)))

    @classmethod
    def load(cls, path) -> "AlignTarget":
        import json

        with np.load(path) as d:
            return cls(image=d["image"], points=[str(p) for p in d["points"]],
                       xy=d["xy"].astype(np.float64), visible=d["visible"].astype(bool),
                       source=json.loads(str(d["source"])))


def target_from_tracks(image: np.ndarray, tracks_npz, frame: int, points=None, source=None) -> AlignTarget:
    """The target of ``frame`` of an episode, from its track_points.py file.

    Positions are the tracker's at that frame, rescaled to ``image`` if the
    tracks were made at another size. ``points`` keeps a subset, in order.
    """
    with np.load(tracks_npz) as d:
        tracks = d["tracks"].astype(np.float64)
        visible = d["visible"].astype(bool)
        names = [str(p) for p in d["points"]]
        track_hw = tuple(int(v) for v in d["image_size"])
    if not 0 <= frame < len(tracks):
        raise SystemExit(f"frame {frame} is outside the episode's {len(tracks)} tracked frames")
    keep = list(range(len(names))) if not points else [names.index(p) for p in points]
    xy = scale_xy(tracks[frame, keep], track_hw, image.shape[:2]).astype(np.float64)
    vis = visible[frame, keep] & np.isfinite(xy).all(axis=1)
    if not vis.any():
        raise SystemExit(f"no point is visible at frame {frame}: choose another frame")
    return AlignTarget(image=image, points=[names[i] for i in keep], xy=np.nan_to_num(xy),
                       visible=vis, source=source or {})


# ── how far off are we ───────────────────────────────────────────────────────


def similarity_fit(src: np.ndarray, dst: np.ndarray):
    """2-D similarity dst ~ s R src + t (Umeyama). Returns (scale, angle_deg, shift [2]).

    ``shift`` is how far the points' centre must move. Image y points DOWN, so
    a positive angle turns the points clockwise on screen.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - mu_s, dst - mu_d
    var = (a ** 2).sum() / len(a)
    if len(a) < 2 or var < 1e-9:
        return 1.0, 0.0, mu_d - mu_s
    cov = b.T @ a / len(a)
    u, sv, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    rot = u @ np.diag([1.0, d]) @ vt
    scale = float((sv * np.array([1.0, d])).sum() / var)
    angle = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
    return scale, angle, mu_d - mu_s


def alignment_summary(live_xy, live_vis, target: AlignTarget) -> dict:
    """Per-point pixel error where both the live frame and the target see the point, and the fit."""
    live_xy, live_vis = np.asarray(live_xy, float), np.asarray(live_vis, bool)
    both = live_vis & target.visible
    err = np.where(both, np.linalg.norm(live_xy - target.xy, axis=1), np.nan)
    out = {"errors": err, "seen": int(both.sum()),
           "mean": float(np.nanmean(err)) if both.any() else float("nan"),
           "scale": float("nan"), "angle": float("nan"), "shift": np.array([np.nan, np.nan])}
    if both.any():
        out["scale"], out["angle"], out["shift"] = similarity_fit(live_xy[both], target.xy[both])
    return out


def guidance(summary: dict) -> str:
    """What the points still have to do, in words (image directions, not robot axes)."""
    if summary["seen"] == 0:
        return "no point seen in both images"
    dx, dy = summary["shift"]
    parts = [f"{'right' if dx > 0 else 'left'} {abs(dx):.0f} px",
             f"{'down' if dy > 0 else 'up'} {abs(dy):.0f} px"]
    if summary["seen"] >= 2:
        s, a = summary["scale"], summary["angle"]
        parts.append(f"size x{s:.2f} ({'closer' if s > 1 else 'farther'})")
        parts.append(f"turn {abs(a):.1f} deg {'clockwise' if a > 0 else 'counter-clockwise'}")
    return "points must move: " + ", ".join(parts)


# ── the keyboard jog ──────────────────────────────────────────────────────────


def angle_between(r1: Rotation, r2: Rotation) -> float:
    return float(np.degrees((r1.inv() * r2).magnitude()))


class Jogger:
    """The commanded target, moved one bounded step per key, in the TCP frame.

    Steps are applied to the TARGET, not the measured pose, so an arm that sags
    or lags does not make the steps add up wrongly; --max-lead keeps the two
    from drifting apart.
    """

    def __init__(self, position, rotation: Rotation, *, preset=2, min_interval=0.12,
                 max_lead_m=0.03, max_lead_deg=10.0, max_offset_m=0.30, max_rot_deg=45.0,
                 clock=time.monotonic):
        self.min_interval, self.clock = float(min_interval), clock
        self.max_lead_m, self.max_lead_deg = float(max_lead_m), float(max_lead_deg)
        self.max_offset_m, self.max_rot_deg = float(max_offset_m), float(max_rot_deg)
        self.preset = int(preset)
        self.restart(position, rotation)

    def restart(self, position, rotation: Rotation) -> None:
        """A new session origin (start, or after homing): the target is the arm's pose."""
        self.start_pos = np.asarray(position, float).copy()
        self.start_rot = Rotation.from_quat(rotation.as_quat())
        self.sync(position, rotation)
        self._last = -1e9

    def sync(self, position, rotation: Rotation) -> None:
        self.pos = np.asarray(position, float).copy()
        self.rot = Rotation.from_quat(rotation.as_quat())

    @property
    def step(self):
        return STEP_PRESETS[self.preset]

    def offset(self):
        return float(np.linalg.norm(self.pos - self.start_pos)), angle_between(self.start_rot, self.rot)

    def press(self, key: str, measured_pos, measured_rot: Rotation):
        """One key. Returns (new target or None, message)."""
        if len(key) == 1 and key in "1234":
            self.preset = int(key) - 1
            m, d = self.step
            return None, f"step {m * 1000:.0f} mm / {d:g} deg"
        if key not in JOG_KEYS:
            return None, ""
        now = self.clock()
        if now - self._last < self.min_interval:
            return None, ""
        kind, axis, sign = JOG_KEYS[key]
        meters, degrees = self.step
        unit = np.zeros(3)
        unit[axis] = sign
        if kind == "move":
            pos, rot = self.pos + self.rot.apply(unit * meters), self.rot
        else:
            pos, rot = self.pos, self.rot * Rotation.from_rotvec(unit * np.radians(degrees))
        if np.linalg.norm(pos - self.start_pos) > self.max_offset_m:
            return None, f"refused: more than {self.max_offset_m * 1000:.0f} mm from the start"
        if angle_between(self.start_rot, rot) > self.max_rot_deg:
            return None, f"refused: more than {self.max_rot_deg:g} deg from the start"
        if np.linalg.norm(pos - np.asarray(measured_pos, float)) > self.max_lead_m:
            return None, "refused: the arm has not caught up (contact?) - wait, or t to re-sync"
        if angle_between(measured_rot, rot) > self.max_lead_deg:
            return None, "refused: the arm's rotation has not caught up - wait, or t to re-sync"
        self.pos, self.rot, self._last = pos, rot, now
        return (pos, rot), ""


# ── RoboTracker in the background ─────────────────────────────────────────────


class TrackerWorker(threading.Thread):
    """Matches the target frame's points in the newest live frame, over and over.

    Newest frame wins: a frame submitted while the tracker is busy replaces
    the waiting one, so the result is never more than one tracker run old.
    ``track_fn(frames [2, h, w, 3], query_xy [n, 2], query_frames [n])`` is
    robotrack's track() with the model bound (track_points.load_tracker).
    """

    def __init__(self, target: AlignTarget, track_fn, min_visibility: float = VISIBLE):
        super().__init__(daemon=True)
        self.target, self.track_fn, self.min_visibility = target, track_fn, float(min_visibility)
        self._idx = np.flatnonzero(target.visible)
        self._ref = resize(target.image, TRACK_SIZE)
        self._q = scale_xy(target.xy[self._idx], target.hw, TRACK_SIZE)
        self._qf = np.zeros(len(self._idx), np.int64)
        self._cond = threading.Condition()
        self._frame, self._seq, self._done_seq = None, 0, 0
        self._result, self._stop = None, False

    def submit(self, frame_rgb: np.ndarray) -> None:
        with self._cond:
            self._frame, self._seq = frame_rgb, self._seq + 1
            self._cond.notify()

    @property
    def submitted(self) -> int:
        """The number of the newest submitted frame (a result's ``seq`` is its frame's)."""
        with self._cond:
            return self._seq

    def latest(self):
        with self._cond:
            return self._result

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()

    def track_once(self, frame_rgb: np.ndarray) -> dict:
        n = len(self.target.points)
        xy, vis = np.full((n, 2), np.nan), np.zeros(n, bool)
        t0 = time.monotonic()
        pos, v = self.track_fn(np.stack([self._ref, resize(frame_rgb, TRACK_SIZE)]), self._q, self._qf)
        ms = (time.monotonic() - t0) * 1000.0
        xy[self._idx] = scale_xy(np.asarray(pos, np.float64)[1], TRACK_SIZE, frame_rgb.shape[:2])
        vis[self._idx] = np.asarray(v, np.float64)[1] >= self.min_visibility
        return {"xy": xy, "visible": vis, "ms": ms, "error": None, "frame": frame_rgb}

    def run(self) -> None:
        while True:
            with self._cond:
                while not self._stop and self._seq == self._done_seq:
                    self._cond.wait(timeout=0.5)
                if self._stop:
                    return
                frame, seq = self._frame, self._seq
            try:
                result = self.track_once(frame)
            except Exception as e:  # shown in the window; the loop keeps going
                result = {"xy": None, "visible": None, "ms": float("nan"), "error": repr(e)}
            result["seq"] = seq
            with self._cond:
                self._result, self._done_seq = result, seq


# ── the window ────────────────────────────────────────────────────────────────


def draw_view(live_rgb: np.ndarray, target: AlignTarget, result: dict | None, summary: dict | None,
              status: list, width: int = 640) -> np.ndarray:
    """BGR window: live frame (targets hollow, tracked points filled) | the demo frame, and a status bar."""
    import cv2

    def panel(rgb, title):
        img = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2BGR)
        s = width / img.shape[1]
        img = cv2.resize(img, (width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_LINEAR)
        cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return img, s

    live, s_live = panel(live_rgb, "live: o = where the point should be, * = where it is")
    ref, s_ref = panel(target.image, "demo frame")
    to_live = np.array([(live.shape[1] - 1) / max(live_rgb.shape[1] - 1, 1),
                        (live.shape[0] - 1) / max(live_rgb.shape[0] - 1, 1)])
    t_xy = scale_xy(target.xy, target.hw, live_rgb.shape[:2]) * to_live
    to_ref = np.array([(ref.shape[1] - 1) / max(target.hw[1] - 1, 1), (ref.shape[0] - 1) / max(target.hw[0] - 1, 1)])
    have = result is not None and result.get("xy") is not None
    for i, name in enumerate(target.points):
        c = COLOURS[i % len(COLOURS)]
        if not target.visible[i]:
            continue
        tp = tuple(int(round(v)) for v in t_xy[i])
        cv2.circle(live, tp, 9, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(live, tp, 9, c, 2, cv2.LINE_AA)
        rp = tuple(int(round(v)) for v in target.xy[i] * to_ref)
        cv2.circle(ref, rp, 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(ref, rp, 5, c, -1, cv2.LINE_AA)
        cv2.putText(ref, name, (rp[0] + 8, rp[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        if have and result["visible"][i]:
            lp = tuple(int(round(v)) for v in result["xy"][i] * to_live)
            cv2.line(live, lp, tp, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(live, lp, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(live, lp, 5, c, -1, cv2.LINE_AA)
    h = max(live.shape[0], ref.shape[0])
    top = np.zeros((h, live.shape[1] + ref.shape[1], 3), np.uint8)
    top[:live.shape[0], :live.shape[1]] = live
    top[:ref.shape[0], live.shape[1]:] = ref
    lines = list(status)
    if summary is not None:
        per = "  ".join(f"{n} {e:.0f}" if np.isfinite(e) else f"{n} -" for n, e in zip(target.points, summary["errors"]))
        lines.insert(0, f"error: mean {summary['mean']:.1f} px  ({per})   {guidance(summary)}")
    bar = np.full((20 * len(lines) + 10, top.shape[1], 3), 30, np.uint8)
    for k, text in enumerate(lines):
        cv2.putText(bar, text, (8, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (230, 230, 230), 1, cv2.LINE_AA)
    return np.concatenate([top, bar], axis=0)


# ── recording: an analysis log, and LeRobot episodes ──────────────────────────


def _jsonable(value):
    """numpy -> lists, NaN -> None, recursively, for one JSON line."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def pose_record(position, rotation: Rotation) -> dict:
    return {"position": np.asarray(position, float).round(6).tolist(),
            "quat_xyzw": rotation.as_quat().round(6).tolist()}


class AlignLog:
    """One alignment session on disk: log.jsonl, the matched frames, and the window as view.mp4.

    log.jsonl has one JSON object per line, each with ``type`` and ``t``
    (seconds since the session started):
      session  the target, the points, the settings, the start pose
      track    every new tracker result: points, visibility, errors, the fit,
               the measured and commanded pose, and its frame (frames/*.jpg)
      key      every key press: accepted or not, the message, the new target
      episode  a LeRobot episode saved or discarded (with --record-repo-id)
      end      why the session ended, the final pose and error
    """

    def __init__(self, root, label: str | None = None, view_fps: float = 30.0, clock=time.monotonic):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = Path(root) / (f"{stamp}_{label}" if label else stamp)
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self._file = open(self.dir / "log.jsonl", "a")
        self._clock, self._t0 = clock, clock()
        self._view_fps, self._video, self._video_hw = float(view_fps), None, None

    def row(self, type_: str, **data) -> None:
        data = {"type": type_, "t": round(self._clock() - self._t0, 4), **data}
        import json

        self._file.write(json.dumps(_jsonable(data)) + "\n")
        self._file.flush()

    def frame(self, seq: int, rgb: np.ndarray) -> str:
        import cv2

        name = f"frames/{int(seq):06d}.jpg"
        cv2.imwrite(str(self.dir / name), cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        return name

    def view(self, bgr: np.ndarray) -> None:
        import cv2

        if self._video is None:
            self._video_hw = bgr.shape[:2]
            self._video = cv2.VideoWriter(str(self.dir / "view.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self._view_fps, (bgr.shape[1], bgr.shape[0]))
        if bgr.shape[:2] != self._video_hw:
            bgr = cv2.resize(bgr, (self._video_hw[1], self._video_hw[0]))
        self._video.write(bgr)

    def close(self) -> None:
        self._file.close()
        if self._video is not None:
            self._video.release()


class AlignEpisodeRecorder:
    """The alignment phase as LeRobot episodes, through crisp_gym's dataset writer.

    A sampler thread reads ``env.get_obs()`` at ``fps`` and hands frames to the
    same writer process deploy_policy.py records rollouts with (same features,
    same video encoding). The action follows the recording contract of the
    training data, action[t] = pose and gripper at t+1, so each sample is sent
    one tick late, paired with the next one's pose. Only episodes ended with
    ``end(save=True)`` are kept.

    ``put(msg)`` and ``get_obs()`` are injectable for tests; by default they
    are a writer process created by ``open()`` and ``env.get_obs``.
    """

    CART, GRIP = "observation.state.cartesian", "observation.state.gripper"

    def __init__(self, put, get_obs, task: str, fps: float, close=None, min_frames: int = 2):
        self._put, self._get_obs, self.task = put, get_obs, task
        self.fps, self.min_frames, self._close = float(fps), int(min_frames), close
        self._thread, self._stop, self.frames = None, threading.Event(), 0

    @classmethod
    def open(cls, env, repo_id: str, task: str, fps: float, robot_type: str = "Franka"):
        """A writer for ``repo_id`` with the env's features (as deploy_policy.py's rollouts)."""
        from crisp_gym.util.lerobot_features import get_features

        return cls.open_writer(get_features(env), repo_id, task, fps, env.get_obs, robot_type=robot_type)

    @classmethod
    def open_writer(cls, features: dict, repo_id: str, task: str, fps: float, get_obs,
                    robot_type: str = "Franka", **manager_kwargs):
        """crisp_gym's dataset writer process for ``repo_id`` (under HF_LEROBOT_HOME; appends if it exists)."""
        from crisp_gym.record.recording_manager import HF_LEROBOT_HOME, RecordingManager

        class _Manager(RecordingManager):
            def get_instructions(self) -> str:
                return "Alignment episodes: written by align_to_demo.py (Enter saves one)."

        resume = (Path(HF_LEROBOT_HOME) / repo_id).exists()
        manager = _Manager(features=features, repo_id=repo_id, robot_type=robot_type,
                           num_episodes=1_000_000, fps=int(round(fps)), resume=resume,
                           push_to_hub=False, use_sound=False, **manager_kwargs)
        manager.wait_until_ready()
        logger.info("[align] alignment episodes go to %s (%s)", manager.dataset_directory,
                    "appending" if resume else "new")
        return cls(put=lambda msg: manager._put_blocking(msg), get_obs=get_obs, task=task, fps=fps,
                   close=lambda: manager.__exit__(None, None, None))

    def _action(self, obs) -> np.ndarray:
        return np.concatenate([np.asarray(obs[self.CART], np.float32).reshape(-1),
                               np.asarray(obs[self.GRIP], np.float32).reshape(-1)])

    def _sample(self) -> None:
        period, prev = 1.0 / self.fps, None
        deadline = time.monotonic()
        while not self._stop.is_set():
            obs = self._get_obs()
            if prev is not None:
                self._put({"type": "FRAME", "data": (prev, self._action(obs), self.task)})
                self.frames += 1
            prev = obs
            deadline += period
            delay = deadline - time.monotonic()
            if delay < -period:  # fell a period behind: resync instead of bursting
                deadline = time.monotonic()
            elif delay > 0:
                self._stop.wait(delay)

    def begin(self) -> None:
        if self._thread is not None:
            self.end(save=False)
        self._stop.clear()
        self.frames = 0
        self._thread = threading.Thread(target=self._sample, daemon=True, name="align_sampler")
        self._thread.start()

    @property
    def active(self) -> bool:
        return self._thread is not None

    def end(self, save: bool) -> tuple[bool, int]:
        """Stop sampling; save the episode (if asked and long enough) or drop it. Returns (saved, frames)."""
        if self._thread is None:
            return False, 0
        self._stop.set()
        self._thread.join()
        self._thread = None
        saved = save and self.frames >= self.min_frames
        if saved:
            self._put({"type": "SAVE_EPISODE"})
        elif self.frames:
            self._put({"type": "DELETE_EPISODE"})
        return saved, self.frames

    def close(self) -> None:
        self.end(save=False)
        if self._close is not None:
            self._close()


# ── the terminal (--terminal: no window) ──────────────────────────────────────


def decode_key(data: bytes) -> str | None:
    """One read from the terminal -> the key name the session uses.

    Enter -> "enter"; a lone Esc -> "esc"; an escape SEQUENCE (arrow and
    function keys start with Esc too) -> None, so it never quits or jogs.
    """
    if not data:
        return None
    if data[:1] == b"\x1b":
        return "esc" if len(data) == 1 else None
    ch = data[:1].decode("latin-1")
    return "enter" if ch in ("\r", "\n") else ch.lower()


class TerminalKeys:
    """Single key presses from the terminal, no Enter needed (cbreak mode).

    ``open`` switches the terminal to cbreak (keys arrive one by one, not
    echoed; Ctrl-C still interrupts), ``close`` drops keys typed after the
    session and restores the terminal as it was.
    """

    def __init__(self, tick_ms: int = 30, fd: int | None = None):
        self.tick = max(int(tick_ms), 1) / 1000.0
        self.fd = sys.stdin.fileno() if fd is None else int(fd)
        self._saved = None

    def open(self) -> None:
        import termios
        import tty

        if not os.isatty(self.fd):
            raise SystemExit("--terminal reads the keys from the terminal, but stdin is not a terminal")
        self._saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)

    def close(self) -> None:
        if self._saved is None:
            return
        import termios

        termios.tcflush(self.fd, termios.TCIFLUSH)
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self._saved)
        self._saved = None

    def read(self) -> str | None:
        """The next key, or None after one tick without a key."""
        if not select.select([self.fd], [], [], self.tick)[0]:
            return None
        data = os.read(self.fd, 1)
        if data == b"\x1b":  # a lone Esc, or the start of an arrow / function key?
            while select.select([self.fd], [], [], 0.03)[0]:
                more = os.read(self.fd, 16)
                if not more:
                    break
                data += more
        return decode_key(data)


def points_moved(xy0, vis0, xy1, vis1):
    """Mean image motion (dx, dy) of the points seen in both results, or None."""
    if xy0 is None or xy1 is None:
        return None
    both = np.asarray(vis0, bool) & np.asarray(vis1, bool)
    if not both.any():
        return None
    return np.mean(np.asarray(xy1, float)[both] - np.asarray(xy0, float)[both], axis=0)


def describe(result: dict, summary: dict | None, target: AlignTarget, since: dict | None = None) -> str:
    """One terminal line: the error per point, where the points must move, and what the last key did."""
    if result.get("error"):
        return f"tracker error: {result['error']}"
    if summary is None or summary["seen"] == 0:
        return "no point found in both images: is the object in view?"
    errs = ", ".join(f"{name} {e:.0f}" for name, e in zip(target.points, summary["errors"]) if np.isfinite(e))
    text = f"error {summary['mean']:.0f} px ({errs}) | {guidance(summary)}"
    if since is not None and result["seq"] > since["seq"]:
        moved = points_moved(since["xy"], since["visible"], result["xy"], result["visible"])
        if moved is not None:
            dx, dy = moved
            parts = ([f"{'right' if dx > 0 else 'left'} {abs(dx):.0f} px"] if abs(dx) >= 0.5 else []) + \
                    ([f"{'down' if dy > 0 else 'up'} {abs(dy):.0f} px"] if abs(dy) >= 0.5 else [])
            text += f" | after '{since['key']}': " + (
                "points moved " + ", ".join(parts) if parts else "points did not move (yet)")
            if np.isfinite(since["mean"]):
                text += f", error {since['mean']:.0f} -> {summary['mean']:.0f} px"
    return text


# ── the session ───────────────────────────────────────────────────────────────


HELP = ("w/s fwd/back(z)  a/d -y/+y  r/f +x/-x  |  j/l i/k u/o turn x/y/z  |  1-4 step  "
        "t re-sync  h,y home  Enter {enter}  q {quit}")


class AlignSession:
    """The live loop: camera -> tracker -> window; keys -> jog -> impedance target.

    The robot, camera, window and keyboard are reached only through ``env``,
    ``show`` and ``read_key``, so the loop runs in tests without ROS or a
    display. ``make_pose(position, rotation)`` builds crisp_py's Pose.

    Recording (both optional): ``log_dir`` writes an AlignLog per session;
    ``recorder`` (an AlignEpisodeRecorder) records LeRobot episodes. An
    episode runs from the session start (and from each Enter or homing in
    standalone mode) and is SAVED only when Enter confirms the alignment;
    quitting or homing discards it. The log keeps everything.

    ``terminal`` (or the environment variable ALIGN_TERMINAL=1): no window;
    keys come from the terminal and ``say`` (default: print) gets a line every
    ``print_every`` seconds with the errors, where the points must move, and
    how the last jog key moved them.
    """

    def __init__(self, target: AlignTarget, track_fn, *, camera_key: str, make_pose,
                 jog_kwargs: dict | None = None, min_visibility: float = VISIBLE,
                 show=None, read_key=None, window: str = "align_to_demo", tick_ms: int = 30,
                 log_dir=None, recorder=None, terminal: bool = False, say=None,
                 print_every: float = 1.0):
        self.target, self.track_fn, self.camera_key = target, track_fn, camera_key
        self.make_pose, self.jog_kwargs = make_pose, dict(jog_kwargs or {})
        self.min_visibility, self.window, self.tick_ms = min_visibility, window, int(tick_ms)
        self.show, self.read_key = show, read_key
        self.log_dir, self.recorder = log_dir, recorder
        self.terminal = bool(terminal) or os.environ.get("ALIGN_TERMINAL", "").strip() not in ("", "0")
        self.say = say if say is not None else (lambda line: print(line, flush=True))
        self.print_every = float(print_every)
        self._keys = None

    def _camera(self, env):
        for cam in env.cameras:
            if f"observation.images.{cam.config.camera_name}" == self.camera_key:
                return cam
        names = [f"observation.images.{c.config.camera_name}" for c in env.cameras]
        raise SystemExit(f"the env has no camera {self.camera_key} (it has {names})")

    def _io(self):
        if self.show is not None and self.read_key is not None:
            return self.show, self.read_key
        if self.terminal:
            self._keys = TerminalKeys(self.tick_ms)
            self._keys.open()
            return (lambda img: None), self._keys.read
        import cv2

        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)

        def show(img):
            cv2.imshow(self.window, img)

        def read_key():
            k = cv2.waitKey(self.tick_ms)
            if k < 0:
                return None
            k &= 0xFF
            return {13: "enter", 10: "enter", 27: "esc"}.get(k, chr(k).lower())

        return show, read_key

    def _close_window(self):
        if self._keys is not None:  # --terminal: give the terminal back as it was
            self._keys.close()
            self._keys = None
        elif self.show is None and not self.terminal:
            import cv2

            cv2.destroyWindow(self.window)
            cv2.waitKey(1)

    def run(self, env, mode: str = "standalone", label: str | None = None) -> str:
        """Until q (standalone) or Enter / q (deploy). Returns "start" or "quit".

        ``label`` names the log folder (deploy passes the episode number).
        """
        cam = self._camera(env)
        env.reset()  # the impedance controller active, old targets cleared
        here = env.robot.end_effector_pose
        jog = Jogger(here.position, here.orientation, **self.jog_kwargs)
        env.robot.set_target(pose=self.make_pose(jog.pos, jog.rot))
        log = AlignLog(self.log_dir, label, view_fps=1000.0 / max(self.tick_ms, 1)) if self.log_dir else None
        rec = self.recorder
        if log:
            log.row("session", mode=mode, label=label, camera=self.camera_key, points=self.target.points,
                    target_xy=self.target.xy, target_visible=self.target.visible,
                    target_source=self.target.source, jog=self.jog_kwargs,
                    start=pose_record(here.position, here.orientation))

        def end_episode(save: bool, why: str) -> None:
            if rec is None:
                return
            saved, frames = rec.end(save=save)
            if log:
                log.row("episode", saved=saved, frames=frames, why=why)
            if frames:
                logger.info("[align] alignment episode %s (%d frames, %s)",
                            "saved" if saved else "discarded", frames, why)

        if rec is not None:
            rec.begin()
        worker = TrackerWorker(self.target, self.track_fn, self.min_visibility)
        worker.start()
        message, armed_home, summary, logged_seq, reason = "", False, None, 0, "error"
        enter_word = "start the episode" if mode == "deploy" else "log pose"
        quit_word = "start without aligning" if mode == "deploy" else "quit"
        said_seq, said_at, said_msg, since = 0, -1e9, "", None  # --terminal printing
        try:
            show, read_key = self._io()
            if self.terminal:
                self.say(f"[align] terminal mode: type the keys here, no Enter needed. "
                         f"Enter = {enter_word}, q = {quit_word}.")
                self.say("[align] " + HELP.format(enter=enter_word, quit=quit_word))
                self.say("[align] the lines say where the POINTS must move in the image; after a jog key "
                         "they also say how that key moved them.")
            while True:
                frame = cam.current_image
                if frame is not None:
                    worker.submit(np.asarray(frame))
                result = worker.latest()
                measured = env.robot.end_effector_pose
                if result is not None and result.get("xy") is not None:
                    summary = alignment_summary(result["xy"], result["visible"], self.target)
                    if log and result["seq"] != logged_seq:
                        logged_seq = result["seq"]
                        log.row("track", seq=logged_seq, ms=result["ms"], frame=log.frame(logged_seq, result["frame"]),
                                xy=result["xy"], visible=result["visible"], errors=summary["errors"],
                                mean=summary["mean"], shift=summary["shift"], scale=summary["scale"],
                                angle=summary["angle"], step=jog.step,
                                measured=pose_record(measured.position, measured.orientation),
                                target=pose_record(jog.pos, jog.rot))
                off_m, off_deg = jog.offset()
                step_m, step_deg = jog.step
                status = [
                    f"tracker: {result['ms']:.0f} ms per match" if result and result.get("error") is None
                    else f"tracker: {result['error'] if result else 'starting...'}",
                    f"step {step_m * 1000:.0f} mm / {step_deg:g} deg   from start: {off_m * 1000:.0f} mm, "
                    f"{off_deg:.1f} deg   target ahead of arm: "
                    f"{np.linalg.norm(jog.pos - measured.position) * 1000:.0f} mm"
                    + ("   REC" if rec is not None else ""),
                    HELP.format(enter=enter_word, quit=quit_word),
                ]
                if message:
                    status.append(message)
                if self.terminal:
                    if message and message != said_msg:
                        self.say("[align] " + message)
                    said_msg = message or ""
                    if (result is not None and result.get("seq", 0) != said_seq
                            and time.monotonic() - said_at >= self.print_every):
                        said_seq, said_at = result.get("seq", 0), time.monotonic()
                        self.say("[align] " + describe(result, summary, self.target, since))
                if frame is not None and (not self.terminal or log):
                    view = draw_view(np.asarray(frame), self.target, result, summary, status)
                    show(view)
                    if log:
                        log.view(view)
                key = read_key()
                if key is None:
                    continue
                accepted, message = self._handle_key(key, env, jog, measured, armed_home, message)
                if (accepted and key in JOG_KEYS and result is not None
                        and result.get("xy") is not None):
                    since = {"key": key, "seq": worker.submitted, "xy": np.array(result["xy"]),
                             "visible": np.array(result["visible"]),
                             "mean": summary["mean"] if summary else float("nan")}
                if log:
                    log.row("key", key=key, accepted=accepted, message=message,
                            target=pose_record(jog.pos, jog.rot))
                if armed_home:
                    armed_home = False
                    if key == "y":
                        end_episode(False, "homed")
                        message, since = "homing...", None
                        if self.terminal:
                            self.say("[align] homing...")
                            said_msg = message
                        env.home(blocking=True)
                        env.reset()
                        here = env.robot.end_effector_pose
                        jog.restart(here.position, here.orientation)
                        env.robot.set_target(pose=self.make_pose(jog.pos, jog.rot))
                        message = "homed: this is the new start"
                        if rec is not None:
                            rec.begin()
                    else:
                        message = "home cancelled"
                    continue
                if key in ("q", "esc"):
                    reason = "quit"
                    end_episode(False, "quit without Enter")
                    return "quit"
                if key == "enter":
                    line = (f"pose {np.round(measured.position, 4).tolist()} "
                            f"rotvec {np.round(measured.orientation.as_rotvec(), 4).tolist()}"
                            + (f"  error mean {summary['mean']:.1f} px" if summary else ""))
                    logger.info("[align] %s", line)
                    end_episode(True, "confirmed with Enter")
                    if mode == "deploy":
                        reason = "start"
                        return "start"
                    message, since = "logged: " + line, None
                    if rec is not None:
                        rec.begin()
                    continue
                if key == "h":
                    armed_home, message = True, "home? press y to confirm, any other key cancels"
        finally:
            worker.stop()
            if rec is not None and rec.active:
                end_episode(False, "session ended")
            if log:
                last = env.robot.end_effector_pose
                log.row("end", reason=reason, final=pose_record(last.position, last.orientation),
                        mean=summary["mean"] if summary else None,
                        errors=summary["errors"] if summary else None)
                log.close()
                logger.info("[align] session log: %s", log.dir)
            self._close_window()

    def _handle_key(self, key, env, jog, measured, armed_home, message):
        """Jog, step size and re-sync keys. Returns (accepted, message); other keys pass through."""
        if armed_home or key in ("q", "esc", "enter", "h"):
            return True, message
        if key == "t":
            jog.sync(measured.position, measured.orientation)
            env.robot.set_target(pose=self.make_pose(jog.pos, jog.rot))
            return True, "target set to where the arm is"
        new, note = jog.press(key, measured.position, measured.orientation)
        if new is None:
            return (len(key) == 1 and key in "1234"), note or message
        pos = np.asarray(env.clip_position_for_safety(new[0]), float)
        if not np.allclose(pos, new[0]):
            note = "clipped by the env's safety box"
            jog.pos = pos
        env.robot.set_target(pose=self.make_pose(jog.pos, jog.rot))
        return True, note


# ── command line ──────────────────────────────────────────────────────────────


def export_main(args) -> int:
    from click_track_points import LerobotFrameSource, to_hwc_uint8

    source = LerobotFrameSource(args.root, args.camera, repo_id=args.repo_id)
    image = to_hwc_uint8(source.frame(int(args.episode), int(args.frame)))
    tracks = Path(args.tracks) / f"episode_{int(args.episode):06d}.npz"
    if not tracks.exists():
        raise SystemExit(f"no tracks for episode {args.episode} at {tracks} (track_points.py --out)")
    target = target_from_tracks(image, tracks, int(args.frame), args.points,
                                source={"root": str(Path(args.root).resolve()), "camera": args.camera,
                                        "episode": int(args.episode), "frame": int(args.frame)})
    target.save(args.out)
    import cv2

    preview = draw_view(image, target, None, None, [])  # the right panel: the demo frame and its points
    png = Path(args.out).with_suffix(".png")
    cv2.imwrite(str(png), preview[:, preview.shape[1] // 2:])
    seen = [p for p, v in zip(target.points, target.visible) if v]
    logger.info("wrote %s (%d of %d points visible: %s) and %s", args.out, len(seen),
                len(target.points), ", ".join(seen), png)
    return 0


def run_main(args) -> int:
    import rclpy

    import crisp_gym  # noqa: F401
    from crisp_gym.envs.manipulator_env import make_env
    from crisp_py.utils.geometry import Pose
    from track_points import load_tracker

    target = AlignTarget.load(args.target)
    track_fn = load_tracker(args.robotrack_repo, args.checkpoint)
    env = make_env(args.env_config, control_type="cartesian", namespace=args.env_namespace)
    recorder = None
    try:
        if args.home:
            env.home(blocking=True)
        if args.record_repo_id:
            fps = args.record_fps or float(getattr(env.config, "control_frequency", 15.0))
            recorder = AlignEpisodeRecorder.open(env, args.record_repo_id, args.record_task, fps)
        session = AlignSession(
            target, track_fn, camera_key=args.camera, min_visibility=args.min_visibility,
            make_pose=lambda p, r: Pose(position=np.asarray(p, float), orientation=r),
            jog_kwargs=jog_kwargs_from(args), log_dir=args.log_dir, recorder=recorder,
            terminal=args.terminal,
        )
        session.run(env, mode="standalone")
        logger.info("quit: the arm stays where it is")
    finally:
        if recorder is not None:
            recorder.close()  # finishes writing the dataset (finalize)
        env.close()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def add_jog_arguments(p: argparse.ArgumentParser, prefix: str = "") -> None:
    """The jog and safety settings."""
    p.add_argument(f"--{prefix}min-step-interval", type=float, default=0.12,
                   help="seconds; key presses closer together are ignored")
    p.add_argument(f"--{prefix}max-lead-mm", type=float, default=30.0,
                   help="the target may not run further ahead of the measured pose")
    p.add_argument(f"--{prefix}max-lead-deg", type=float, default=10.0)
    p.add_argument(f"--{prefix}max-offset-mm", type=float, default=300.0,
                   help="how far from the session's start the target may go")
    p.add_argument(f"--{prefix}max-rot-deg", type=float, default=45.0)


def add_record_arguments(p: argparse.ArgumentParser, prefix: str = "") -> None:
    """The recording settings (deploy_policy_align.py has them as --align-*)."""
    p.add_argument(f"--{prefix}log-dir", default=None,
                   help="write an analysis log per alignment session here (log.jsonl, frames, view.mp4)")
    p.add_argument(f"--{prefix}record-repo-id", default=None,
                   help="also record the alignment phase as LeRobot episodes into this dataset "
                   "(under HF_LEROBOT_HOME, like rollouts; appended if it exists). Only alignments "
                   "confirmed with Enter are saved.")
    p.add_argument(f"--{prefix}record-task", default="align the wrist camera to the demonstration start",
                   help="task string of the recorded alignment episodes")
    p.add_argument(f"--{prefix}record-fps", type=float, default=None,
                   help="sampling rate of the recorded episodes (default: the env's control frequency)")


def jog_kwargs_from(args, prefix: str = "") -> dict:
    g = lambda name: getattr(args, (prefix + name).replace("-", "_"))  # noqa: E731
    return {"min_interval": g("min-step-interval"), "max_lead_m": g("max-lead-mm") / 1000.0,
            "max_lead_deg": g("max-lead-deg"), "max_offset_m": g("max-offset-mm") / 1000.0,
            "max_rot_deg": g("max-rot-deg")}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See the module docstring for the keys and the workflow.")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="one demo frame and its tracked points -> a target file")
    e.add_argument("--root", required=True, help="the demonstration dataset")
    e.add_argument("--repo-id", default=None)
    e.add_argument("--tracks", required=True, help="its track_points.py --out folder")
    e.add_argument("--episode", type=int, required=True)
    e.add_argument("--frame", type=int, default=0, help="0 = the start; a later frame for route 2")
    e.add_argument("--camera", default="observation.images.oakw_cam")
    e.add_argument("--points", nargs="*", default=None, help="keep only these points")
    e.add_argument("--out", required=True, help="target .npz (a .png preview is written next to it)")
    r = sub.add_parser("run", help="the live alignment view with keyboard jogging (robot PC)")
    r.add_argument("--target", required=True, help="a file written by export")
    r.add_argument("--env-config", required=True, help="the deploy env config (camera and controller)")
    r.add_argument("--env-namespace", default="")
    r.add_argument("--camera", default="observation.images.oakw_cam")
    r.add_argument("--robotrack-repo", default=None)
    r.add_argument("--checkpoint", default="robotracker")
    r.add_argument("--min-visibility", type=float, default=VISIBLE)
    r.add_argument("--home", action="store_true", help="home the arm first")
    r.add_argument("--terminal", action="store_true",
                   help="no window (e.g. over ssh): read the keys from this terminal, no Enter needed, and "
                   "print where the points must move every second (also: ALIGN_TERMINAL=1)")
    add_record_arguments(r)
    add_jog_arguments(r)
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), force=True,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return export_main(args) if args.cmd == "export" else run_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
