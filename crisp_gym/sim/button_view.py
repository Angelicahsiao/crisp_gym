r"""Watch the press-button simulation live in a MuJoCo window: the demonstrator, then trained models.

What it is: the setups of `button_rollout.py`, played one at a time in a
window at real time (or slower), so a click or a miss can be seen rather than
only counted. Per setup the scripted demonstrator plays first, then each
`--checkpoint` on the same button. They are stepped by the same code as the
numbers: the demonstrator as `button_task.run_episode` steps it, a model as
`button_rollout.rollout` steps it (the deploy inference worker, composition
against the pose at observation time, the 30 mm step limit). Tests check
that the per-frame positions, forces and button depths equal theirs.

In the window:
  * the two fingertips (blue), the button cap (red, GREEN once it has
    clicked), the panel (see-through, so what is under its top shows);
  * the green ball: the command, where the spring pulls the fingertips. In a
    press it sinks below the panel's top: that gap is what pushes;
  * small yellow balls (models only): the rest of the current action chunk,
    where the model plans to go next;
  * the red arrow: the contact force on the fingertips, 2 mm per N;
  * top left: who plays, the time, the demonstrator's phase or the model's
    chunk number, the force against what the button needs, the button's depth.
The window also shows MuJoCo's own drawing of the skins, a tall red bar over
every taxel in contact; it cannot be turned off there (the video leaves it
out). Space pauses and resumes. The mouse moves the camera as in any MuJoCo
viewer.
Closing the window stops everything. After the last setup the window stays
open until it is closed.

`--robot fr3` plays the same setups on the FR3 and the Franka Hand under the
Cartesian impedance controller (crisp_gym/sim/fr3_button_task.py; needs MuJoCo
Menagerie) instead of the fingertips on an ideal spring; there the green ball
is where the controller pulls the skins, and the blue skins sit under the
hand's fingertips. A model trained on the spring then meets the arm.

The window needs a screen: run it in a desktop session on the machine, not
through a plain ssh login. Without one, `--video out.mp4` draws the same
picture on the GPU (EGL; MUJOCO_GL=osmesa draws it on the CPU) into a video
file instead, every playback one after the other, at real time times
`--slowdown`; `.webm` gives VP9 instead of H.264. That needs PyAV (`av`,
which lerobot brings). Without a checkpoint it needs only numpy and mujoco;
with one, also lerobot and torch, as `button_rollout.py`. Tests:
tests/test_sim_button_view.py.

    python crisp_gym/sim/button_view.py --stiffness 400
    python crisp_gym/sim/button_view.py --stiffness 400 --video outputs/button_demo.mp4
    python crisp_gym/sim/button_view.py --robot fr3 --video outputs/button_fr3.webm
    python crisp_gym/sim/button_view.py --setup 3 --slowdown 3 \
        --checkpoint outputs/train/sim_dit_k400_command/checkpoints/<step>/pretrained_model
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from crisp_gym.sim import button_rollout as br
from crisp_gym.sim import button_task as bt
from crisp_gym.sim import fr3_button_task as fr3

SYNC_STEPS = bt.STEPS_PER_FRAME // 4  # draw every 16 physics steps: 60 Hz of simulated time
HOLD_S = 2.0  # s of wall time the end of each playback stays on screen
FORCE_ARROW_M_PER_N = 0.002
BEHIND_S = 0.25  # this far behind the clock (a slow model), playback carries on, not rushes

PANEL_RGBA = (0.8, 0.8, 0.78, 0.6)
FINGERTIP_RGBA = (0.25, 0.45, 0.85, 1.0)
CAP_RGBA = (0.85, 0.2, 0.2, 1.0)
CLICKED_RGBA = (0.15, 0.75, 0.25, 1.0)
COMMAND_RGBA = (0.1, 0.9, 0.2, 0.6)
PLAN_RGBA = (0.95, 0.8, 0.1, 0.8)
FORCE_RGBA = (0.9, 0.1, 0.1, 1.0)
LEGEND = "green ball: command    yellow: the model's plan    red arrow: contact force, 2 mm per N"
VIDEO_FPS = 30
# --robot: what presses the button
SIMS = {"spring": bt._Sim, "fr3": fr3.FR3Sim}
ROBOT_TEXT = {"spring": "", "fr3": "FR3, "}


@dataclass
class Moment:
    """What the window shows at one instant of a playback."""

    t: float  # s of simulated time since the start
    command: np.ndarray  # m, where the spring pulls the fingertips now
    force: np.ndarray  # N on the fingertips, the mean over the last frame
    note: str  # the demonstrator's phase, or the model's chunk number
    plan: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # m, chunk targets ahead


# Shown every SYNC_STEPS physics steps; returns False when the window was closed.
Show = Callable[[bt._Sim, Moment], bool]


def _as_arrays(record: dict[str, list]) -> dict[str, np.ndarray]:
    return {key: np.asarray(value, dtype=np.float64) for key, value in record.items()}


def reset(sim: bt._Sim) -> None:
    """Put a simulation back to its start, as a new one of the same setup would be."""
    sim.reset()


def play_demonstrator(sim: bt._Sim, show: Show) -> tuple[dict[str, np.ndarray], bool]:
    """The scripted demonstrator, stepped as `bt.run_episode` steps it.

    Returns the per-frame arrays `br.score` reads (equal to
    `br.demonstrator_record`) and whether it played to the end.
    """
    demo = bt._Demonstrator(sim.cfg, sim.params, float(sim.model.opt.timestep))
    dt = float(sim.model.opt.timestep)
    record: dict[str, list] = {"tcp": [], "force": [], "depth": []}
    force, total, count = sim.sensed()[-3:], np.zeros(3), 0
    for step in range(int(bt.MAX_EPISODE_S * bt.RATE_HZ * bt.STEPS_PER_FRAME)):
        if step % bt.STEPS_PER_FRAME == 0:
            if count:
                force = total / count
            record["tcp"].append(sim.tcp())
            record["force"].append(force)
            record["depth"].append(sim.depth())
            total, count = np.zeros(3), 0
        if step % SYNC_STEPS == 0 and not show(
            sim, Moment(step * dt, demo.command.copy(), force, demo.phase)
        ):
            return _as_arrays(record), False
        if demo.step(sim.depth() >= sim.spring["click_depth"]):
            break
        sim.step(demo.command)
        total, count = total + sim.sensed()[-3:], count + 1
    return _as_arrays(record), True


def play_policy(
    sim: bt._Sim,
    client: br.PolicyClient,
    show: Show,
    time_limit_s: float,
    max_step_m: float | None,
) -> tuple[dict[str, np.ndarray], bool]:
    """One closed-loop rollout, stepped as `br.rollout` steps it, drawn as it goes.

    Returns the per-frame arrays `br.score` reads (equal to `br.rollout`'s)
    and whether it played to the end.
    """
    from crisp_gym.policy.relative_lerobot_policy import build_obs_frame, compose_relative_pose
    from crisp_gym.util.rot6d import pose9d_to_mat

    cfg, dt = sim.cfg, float(sim.model.opt.timestep)
    client.reset()
    history: deque = deque(maxlen=client.n_obs_steps)
    command = np.array(sim.params.start, dtype=np.float64)
    force = sim.sensed()[-3:]
    chunk, index, base, chunks = None, 0, None, 0
    record: dict[str, list] = {"tcp": [], "force": [], "depth": []}
    for frame in range(int(round(time_limit_s * bt.RATE_HZ))):
        raw = br.observation(sim, cfg)
        history.append(build_obs_frame(raw, br.REFERENCE_WIDTH, br.DEVICE_MAX_WIDTH))
        record["tcp"].append(sim.tcp())
        record["force"].append(force)
        record["depth"].append(sim.depth())
        if chunk is None or index >= min(client.n_action_steps, len(chunk)):
            # the base is the pose of THIS observation (HANDOFF §1.1)
            base = pose9d_to_mat(raw["observation.state.cartesian"])
            chunk, index, chunks = client.infer(list(history)), 0, chunks + 1
        end = min(client.n_action_steps, len(chunk))
        plan = np.array([compose_relative_pose(a, base)[:3, 3] for a in chunk[index:end]])
        target = br._limit(command, plan[0], max_step_m)
        index += 1
        # br._step_frame, with the window drawn in between
        total = np.zeros(3)
        for i in range(1, bt.STEPS_PER_FRAME + 1):
            if (i - 1) % SYNC_STEPS == 0:
                t = (frame * bt.STEPS_PER_FRAME + i - 1) * dt
                now = command + (target - command) * ((i - 1) / bt.STEPS_PER_FRAME)
                if not show(sim, Moment(t, now, force, f"chunk {chunks}", plan)):
                    return _as_arrays(record), False
            sim.step(command + (target - command) * (i / bt.STEPS_PER_FRAME))
            total += sim.sensed()[-3:]
        force = total / bt.STEPS_PER_FRAME
        command = target
    return _as_arrays(record), True


def scene_for(sim: bt._Sim) -> object:
    """A scene with room for the model, a skin bar per taxel and the markers.

    Sliding flat on the panel, all 144 taxels touch and the skins draw a bar
    over each; a scene that fills up drops what comes after, the markers.
    """
    import mujoco

    taxels = 2 * sim.cfg.nx * sim.cfg.ny
    return mujoco.MjvScene(sim.model, maxgeom=sim.model.ngeom + taxels + 64)


def _hide_skin_bars(scn: object, mj: object) -> None:
    """Flatten the skins' own drawing out of a scene.

    The touch-grid sensor draws a 4 cm red bar over every taxel in contact,
    whatever the force; together they hide the cap and the force arrow. No
    visualisation flag or category turns them off, so they are shrunk to
    nothing after the scene is built. Only the video can do this: the live
    window builds its scene itself.
    """
    decor, unknown = mj.mjtCatBit.mjCAT_DECOR, mj.mjtObj.mjOBJ_UNKNOWN
    for i in range(scn.ngeom):
        geom = scn.geoms[i]
        if geom.objtype == unknown and geom.category == decor:
            geom.size[:] = 0.0


def _aim(cam: object, sim: bt._Sim, mj: object) -> None:
    """Point a free camera at the button from above and to the side, as `sim.CAMERA` says."""
    distance, elevation, azimuth, height = sim.CAMERA
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [*sim.params.button_xy, height]
    cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth


class _Overlay:
    """What the window and the video draw over the scene: colours, markers and text."""

    def __init__(self, sim: bt._Sim, setup_text: str, slowdown: float) -> None:
        """Colour the scene of `sim`: see-through panel, blue skins, red cap."""
        import mujoco

        self.mj, self.sim = mujoco, sim
        self.setup_text, self.slowdown = setup_text, slowdown
        self.who, self.click_t = "", None
        m = sim.model
        self.cap = int(m.geom("cap").id)
        m.geom_rgba[int(m.geom("panel").id)] = PANEL_RGBA
        m.geom_rgba[sim.skin_geoms] = FINGERTIP_RGBA
        m.geom_rgba[self.cap] = CAP_RGBA
        # MuJoCo's default headlight (ambient 0.1, diffuse 0.4) leaves the scene dark
        m.vis.headlight.ambient[:] = 0.35
        m.vis.headlight.diffuse[:] = 0.65

    def start(self, who: str) -> None:
        """A new playback begins: forget the click, the cap is red again."""
        self.who, self.click_t = who, None
        self.sim.model.geom_rgba[self.cap] = CAP_RGBA

    def update(self, moment: Moment) -> None:
        """Note the click: the cap turns green."""
        sim = self.sim
        if self.click_t is None and sim.depth() >= sim.spring["click_depth"]:
            self.click_t = moment.t
            sim.model.geom_rgba[self.cap] = CLICKED_RGBA

    def add_markers(self, scn: object, moment: Moment) -> None:
        """Append the plan, the command and the force arrow to `scn`, after what it holds."""
        mj = self.mj

        def add(kind: int, size: float, rgba: tuple) -> object | None:
            if scn.ngeom >= scn.maxgeom:
                return None
            geom = scn.geoms[scn.ngeom]
            mj.mjv_initGeom(
                geom, kind, np.array([size, size, size]), np.zeros(3), np.eye(3).ravel(),
                np.array(rgba, dtype=np.float32),
            )  # fmt: skip
            geom.emission = 0.6  # lit from within: visible under the panel too
            scn.ngeom += 1
            return geom

        sphere = mj.mjtGeom.mjGEOM_SPHERE
        room = max(0, scn.maxgeom - scn.ngeom - 2)  # keep two for the command and the arrow
        for point in moment.plan[1 : 1 + room]:
            add(sphere, 0.001, PLAN_RGBA).pos[:] = point
        command = add(sphere, 0.002, COMMAND_RGBA)
        if command is not None:
            command.pos[:] = moment.command
        if np.linalg.norm(moment.force) > 0.05:
            arrow = add(mj.mjtGeom.mjGEOM_ARROW, 0.0, FORCE_RGBA)
            if arrow is not None:
                tcp = self.sim.tcp()
                mj.mjv_connector(
                    arrow, mj.mjtGeom.mjGEOM_ARROW, 0.0015, tcp,
                    tcp + FORCE_ARROW_M_PER_N * moment.force,
                )  # fmt: skip

    def text(self, moment: Moment) -> tuple[str, str]:
        """The text at the top left: a column of labels and a column of values."""
        sim = self.sim
        need = sim.params.activation_force
        clicked = "not yet" if self.click_t is None else f"at {self.click_t:.2f} s"
        rows = [
            ("", self.who),
            ("setup", self.setup_text),
            ("time", f"{moment.t:5.2f} s" + (f"  (x{self.slowdown:g} slower)" if self.slowdown != 1 else "")),
            ("", moment.note),
            ("push", f"{moment.force[2]:5.1f} N of {need:.1f} N the button needs"),
            ("button", f"{1e3 * sim.depth():.2f} mm in, clicks at {1e3 * sim.spring['click_depth']:.2f} mm"),
            ("clicked", clicked),
        ]  # fmt: skip
        return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)


class Window:
    """The live MuJoCo window of one setup: colours, markers, text, pacing, space to pause."""

    def __init__(self, sim: bt._Sim, setup_text: str, slowdown: float) -> None:
        """Open the window on `sim` (its model and data), looking at the button."""
        import mujoco
        import mujoco.viewer

        self.mj, self.sim, self.slowdown = mujoco, sim, slowdown
        self.t0, self.paused = None, False
        self.overlay = _Overlay(sim, setup_text, slowdown)
        self.handle = mujoco.viewer.launch_passive(
            sim.model, sim.data, key_callback=self._key, show_left_ui=False, show_right_ui=False
        )
        with self.handle.lock():
            _aim(self.handle.cam, sim, mujoco)

    def _key(self, keycode: int) -> None:
        if keycode == 32:  # space
            self.paused = not self.paused

    def start(self, who: str) -> None:
        """A new playback begins (the simulation was reset)."""
        self.t0 = None
        with self.handle.lock():
            self.overlay.start(who)

    def _draw(self, moment: Moment) -> None:
        scn = self.handle.user_scn
        self.overlay.update(moment)
        scn.ngeom = 0
        self.overlay.add_markers(scn, moment)
        labels, values = self.overlay.text(moment)
        self.handle.set_texts(
            [
                (None, None, labels, values),
                (
                    self.mj.mjtFontScale.mjFONTSCALE_100,
                    self.mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                    f"{LEGEND}\nspace: pause / resume    close the window: stop",
                    "",
                ),
            ]
        )

    def __call__(self, sim: bt._Sim, moment: Moment) -> bool:
        """Draw one moment and wait until it is due; False once the window is closed."""
        if not self.handle.is_running():
            return False
        with self.handle.lock():
            self._draw(moment)
        self.handle.sync()
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now - moment.t * self.slowdown
        due = self.t0 + moment.t * self.slowdown
        if due > now:
            time.sleep(due - now)
        elif now - due > BEHIND_S:
            self.t0 += now - due
        if self.paused:
            stopped = time.monotonic()
            while self.paused and self.handle.is_running():
                time.sleep(0.03)
                self.handle.sync()
            self.t0 += time.monotonic() - stopped
        return self.handle.is_running()

    def hold(self, seconds: float) -> bool:
        """Keep the last picture on screen for a while; False once the window is closed."""
        end = time.monotonic() + seconds
        while time.monotonic() < end and self.handle.is_running():
            self.handle.sync()
            time.sleep(0.03)
        return self.handle.is_running()

    def wait_closed(self) -> None:
        """Leave the window open until it is closed."""
        print("Done. Close the window to quit.")
        while self.handle.is_running():
            self.handle.sync()
            time.sleep(0.05)


def _gl_context(width: int, height: int) -> object:
    """An OpenGL context without a screen: EGL (on a GPU) unless MUJOCO_GL asks for osmesa."""
    backend = os.environ.get("MUJOCO_GL", "").strip().lower() or "egl"
    if sys.platform.startswith("linux") and backend == "egl":
        from mujoco.egl import GLContext
    elif sys.platform.startswith("linux") and backend == "osmesa":
        from mujoco.osmesa import GLContext
    else:
        from mujoco import GLContext
    return GLContext(width, height)


class VideoWriter:
    """One video file for the whole run, and the OpenGL context without a screen that draws it.

    `.webm` is written as VP9, anything else (`.mp4`) as H.264; both at
    VIDEO_FPS frames per second of playback time.
    """

    def __init__(
        self, path: Path, size: tuple[int, int] = (1280, 720), fps: int = VIDEO_FPS
    ) -> None:
        """Open `path` for writing and make the drawing context current."""
        import av

        self.av, self.path, self.fps = av, Path(path), fps
        self.width, self.height = size
        if self.width % 2 or self.height % 2:
            raise SystemExit(f"--video-size {self.width}x{self.height}: both must be even")
        self.gl = _gl_context(self.width, self.height)
        self.gl.make_current()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        webm = self.path.suffix.lower() == ".webm"
        self.container = av.open(
            str(self.path), "w", container_options={} if webm else {"movflags": "faststart"}
        )
        self.stream = self.container.add_stream("libvpx-vp9" if webm else "libx264", rate=fps)
        self.stream.width, self.stream.height, self.stream.pix_fmt = (
            self.width,
            self.height,
            "yuv420p",
        )
        self.stream.options = (
            {"crf": "32", "b": "0", "deadline": "realtime", "cpu-used": "8"}
            if webm
            else {"crf": "18"}
        )
        self.frames, self.last, self._window = 0, None, None

    def write(self, rgb: np.ndarray) -> None:
        """Append one picture, [height, width, 3] uint8."""
        frame = self.av.VideoFrame.from_ndarray(rgb, format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frames, self.last = self.frames + 1, rgb

    def window(self, sim: bt._Sim, setup_text: str, slowdown: float) -> VideoWindow:
        """The 'window' of one setup, drawing into this file (`run`'s make_window)."""
        if self._window is not None:
            self._window.con.free()
        self._window = VideoWindow(sim, setup_text, slowdown, self)
        return self._window

    def close(self) -> None:
        """Finish the file and free the drawing context."""
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        if self._window is not None:
            self._window.con.free()
        self.gl.free()


class VideoWindow:
    """Like `Window`, into a video file: the same picture, drawn without a screen, never paced."""

    def __init__(self, sim: bt._Sim, setup_text: str, slowdown: float, video: VideoWriter) -> None:
        """Prepare the drawing of `sim` at the video's size."""
        import mujoco

        self.mj, self.sim, self.slowdown, self.video = mujoco, sim, slowdown, video
        self.overlay = _Overlay(sim, setup_text, slowdown)
        m = sim.model
        m.vis.global_.offwidth, m.vis.global_.offheight = video.width, video.height
        video.gl.make_current()
        font = (
            mujoco.mjtFontScale.mjFONTSCALE_150
            if video.width >= 1000
            else mujoco.mjtFontScale.mjFONTSCALE_100
        )
        self.con = mujoco.MjrContext(m, font)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.scene = scene_for(sim)
        self.option, self.perturb, self.cam = (
            mujoco.MjvOption(),
            mujoco.MjvPerturb(),
            mujoco.MjvCamera(),
        )
        _aim(self.cam, sim, mujoco)
        self.rect = mujoco.MjrRect(0, 0, video.width, video.height)
        self.rgb = np.zeros((video.height, video.width, 3), dtype=np.uint8)
        self.frames = 0  # written for the current playback

    def start(self, who: str) -> None:
        """A new playback begins (the simulation was reset)."""
        self.overlay.start(who)
        self.frames = 0

    def _render(self, moment: Moment) -> np.ndarray:
        mj, sim = self.mj, self.sim
        self.overlay.update(moment)
        mj.mjv_updateScene(
            sim.model, sim.data, self.option, self.perturb, self.cam,
            mj.mjtCatBit.mjCAT_ALL, self.scene,
        )  # fmt: skip
        _hide_skin_bars(self.scene, mj)
        self.overlay.add_markers(self.scene, moment)
        mj.mjr_render(self.rect, self.scene, self.con)
        labels, values = self.overlay.text(moment)
        top, bottom = mj.mjtGridPos.mjGRID_TOPLEFT, mj.mjtGridPos.mjGRID_BOTTOMLEFT
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, top, self.rect, labels, values, self.con)
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, bottom, self.rect, LEGEND, "", self.con)
        mj.mjr_readPixels(self.rgb, None, self.rect, self.con)
        return np.ascontiguousarray(self.rgb[::-1])  # OpenGL's rows run bottom up

    def __call__(self, sim: bt._Sim, moment: Moment) -> bool:
        """Write the frames due up to this moment (none, one, or the same one repeated)."""
        last = math.floor(moment.t * self.slowdown * self.video.fps + 1e-9)
        if last >= self.frames:
            picture = self._render(moment)
            while self.frames <= last:
                self.video.write(picture)
                self.frames += 1
        return True

    def hold(self, seconds: float) -> bool:
        """Keep the last picture for a while."""
        if self.video.last is not None:
            for _ in range(int(round(seconds * self.video.fps))):
                self.video.write(self.video.last)
        return True

    def wait_closed(self) -> None:
        """Nothing to wait for: the file is finished by `VideoWriter.close`."""


def _result_line(who: str, record: dict[str, np.ndarray], params: bt.EpisodeParams) -> str:
    s = br.score(record, params)
    click = f"clicked at {s.time_to_click_s:.2f} s" if s.clicked else "did not click"
    after = "" if s.after_click_ratio is None else f", push/need {s.after_click_ratio:.2f}"
    return (
        f"  {who}: {click}{after}, slid {1e3 * s.slide_m:.0f} mm, "
        f"peak {s.peak_force_n:.1f} N{', ARTEFACT' if s.artefact else ''}"
    )


def run(
    args: argparse.Namespace, make_window: Callable = Window, worker: Callable | None = None
) -> None:
    """Play the setups; `make_window` and `worker` are replaced by fakes in the tests."""
    if args.no_reference and not args.checkpoint:
        raise SystemExit("--no-reference needs at least one --checkpoint: nothing would play")
    stiffness = args.stiffness
    for checkpoint in args.checkpoint:
        trained = br.stiffness_of(checkpoint)
        if stiffness is None:
            stiffness = trained
        elif trained is not None and trained != stiffness:
            print(
                f"WARNING: {br.label_of(checkpoint)} was trained at {trained:g} N/m, not {stiffness:g}"
            )
    if stiffness is None:
        if args.checkpoint:
            raise SystemExit("no stiffness recorded with the checkpoint: pass --stiffness")
        stiffness = 400.0
    cfg = bt.ButtonTaskConfig(stiffness=stiffness)
    max_step = None if args.max_step_mm <= 0 else args.max_step_mm / 1e3
    players: list[tuple[str, br.PolicyClient | None]] = []
    if not args.no_reference:
        players.append(("scripted demonstrator", None))
    try:
        for checkpoint in args.checkpoint:
            print(f"loading {br.label_of(checkpoint)} ...")
            client = br.PolicyClient(checkpoint, worker=worker)
            source = client.meta.get("action_source")
            source = source.get("kind", "?") if isinstance(source, dict) else source
            players.append((f"{br.label_of(checkpoint)} ({source} label)", client))
        window = None
        for i in range(args.setup, args.setup + args.count):
            params = bt.sample_params(np.random.default_rng([args.seed, i]))
            sim = SIMS[args.robot](cfg, params)
            setup_text = f"setup {i} of seed {args.seed}, {ROBOT_TEXT[args.robot]}{stiffness:g} N/m"
            print(f"{setup_text}: button needs {params.activation_force:.1f} N")
            window = make_window(sim, setup_text, args.slowdown)
            for n, (who, client) in enumerate(players):
                if n:
                    reset(sim)
                window.start(who)
                if client is None:
                    record, finished = play_demonstrator(sim, window)
                else:
                    record, finished = play_policy(sim, client, window, args.time_limit, max_step)
                if not finished:
                    print("window closed: stopped")
                    return
                print(_result_line(who, record, params))
                if not window.hold(HOLD_S):
                    return
        if window is not None:
            window.wait_closed()
    finally:
        for _, client in players:
            if client is not None:
                client.close()


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="a pretrained_model directory; repeat to watch several, one after the other",
    )
    p.add_argument(
        "--stiffness",
        type=float,
        help="spring (or the FR3's impedance) stiffness, N/m "
        "(default: the checkpoint's dataset's, else 400)",
    )
    p.add_argument(
        "--robot",
        choices=sorted(SIMS),
        default="spring",
        help="spring: the fingertips on an ideal spring, as in the datasets (default); "
        "fr3: the FR3 and the Franka Hand under the impedance controller (needs MuJoCo Menagerie)",
    )
    p.add_argument("--setup", type=int, default=0, help="first setup to play (default 0)")
    p.add_argument(
        "--count", type=int, default=1, help="setups to play, one window each (default 1)"
    )
    p.add_argument(
        "--seed",
        type=int,
        default=br.SETUP_SEED,
        help="setup seed (default 2, as button_rollout.py)",
    )
    p.add_argument(
        "--slowdown",
        type=float,
        default=1.0,
        help="play this many times slower than real time (default 1)",
    )
    p.add_argument(
        "--time-limit", type=float, default=20.0, help="seconds per model rollout (default 20)"
    )
    p.add_argument(
        "--max-step-mm",
        type=float,
        default=30.0,
        help="deploy step limit per command, mm; 0 = none (default 30)",
    )
    p.add_argument("--no-reference", action="store_true", help="skip the scripted demonstrator")
    p.add_argument(
        "--video",
        type=Path,
        help="write a video file (.mp4 or .webm) instead of opening a window; needs no screen",
    )
    p.add_argument(
        "--video-size",
        type=_size,
        default=(1280, 720),
        help="video width x height in pixels (default 1280x720)",
    )
    return p


def _size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r}: give it as WIDTHxHEIGHT, e.g. 1280x720"
        ) from None
    return width, height


def main(argv: list[str] | None = None) -> int:
    """Open the window, or write the video, and play."""
    args = build_parser().parse_args(argv)
    if args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is first imported
        video = VideoWriter(args.video, args.video_size)
        try:
            run(args, make_window=video.window)
        finally:
            video.close()
        print(f"wrote {args.video}: {video.frames / video.fps:.1f} s of video")
        return 0
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise SystemExit("no screen (DISPLAY is not set): run this in a desktop session")
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
