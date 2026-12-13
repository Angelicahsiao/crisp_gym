r"""Pick a box and set it down on a target with the FR3 and the Franka Hand, in MuJoCo.

What it is: the FR3 under the Cartesian impedance controller of `fr3_arm.py`
(the crisp_controllers settings, k_pos = `PickPlaceConfig.stiffness`), now in
a scene WITH gravity (the controller compensates the arm's own weight, as the
robot does; a held box is a load it does not know about, so the TCP hangs
m·g/K below the command). The Franka Hand opens and closes: its two coupled
fingers are a position servo on their opening, limited to
`PickPlaceConfig.grip_force` per finger, so commanding them shut on a box
squeezes it with that force, as the Franka Hand's grasp does. Each finger
carries two 6 x 12 taxel skins, each on its own body (so each touch-grid
sensor feels only its own skin): one on the inner face, which feels the grasp,
and one under the fingertip, which feels whatever the tip touches.

Per episode a box (30-56 mm across the jaw, 30-60 mm deep, 40-80 mm tall,
50-500 g, friction 0.5-1.0) stands somewhere on the 0.4 m table and a target
square elsewhere; the start, the aim and the speeds vary as well. A scripted
demonstrator, like a teleoperator who waits for the arm to arrive: hover over
the box, go down, close the hand, lift, carry it over the target, lower it
onto the table, open the hand, retreat. The TCP is Franka's (`fr3_hand_tcp`,
103.4 mm from the flange) at the fixed orientation `button_task.TCP_ROT` (z
down, y the jaw axis = world x), and the box is never turned. The gripper
reading is the distance between the bare fingers, as the Franka Hand reports
its width; the skins stand INNER_SKIN_T in front of each finger.

Success: the box rose clear of the table, stayed in the hand while carried,
ends upright, resting on the table, released, its centre within 15 mm of the
target's.

Needs numpy, mujoco and MuJoCo Menagerie (`fr3_arm.menagerie_root`); the
video also PyAV and EGL, as `button_view.py --video`. The dataset writer is
`pick_place_dataset.py`, the rollouts of trained models `pick_place_rollout.py`.

    python crisp_gym/sim/fr3_pick_place.py --count 5             # print the results
    python crisp_gym/sim/fr3_pick_place.py --count 3 --video outputs/pick_place.webm

Left out: the box's yaw (it stands square to the jaw), any wrist rotation, a
camera, sensor noise, the hand's own speed limit (the command moves at the
demonstrator's speed instead). Tests: tests/test_sim_fr3_pick_place.py.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from crisp_gym.sim import button_task as bt
from crisp_gym.sim.fr3_arm import HAND, FR3Arm, attach_fr3
from crisp_gym.util.rot6d import mat_to_rot6d

RATE_HZ = bt.RATE_HZ  # frames per second
STEPS_PER_FRAME = bt.STEPS_PER_FRAME
TIMESTEP = 1.0 / (RATE_HZ * STEPS_PER_FRAME)
SYNC_STEPS = STEPS_PER_FRAME // 4  # what a viewer is shown: 60 Hz of simulated time
MAX_EPISODE_S = 40.0

# ---- the skins: 6 x 12 taxels each, on both faces of both fingers ----
NX, NY = 6, 12
SKINS = ("inner_left", "inner_right", "tip_left", "tip_right")
# The finger in its own frame (Menagerie's hand.xml): it opens along +y, its
# inner face is the plane y = 0 (its collision mesh bulges 1.55 mm past it),
# its grip pads span x within +-8.5 mm and z 36-53 mm, its tip ends at z = 54.9 mm
# and is 10 mm thick.
FINGER_BULGE = 0.00155
PAD_HALF_WIDTH = 0.0085
INNER_Z = (0.036, 0.053)
TIP_Z = 0.0549
TIP_Y = (0.0, 0.010)
SKIN_BACKING = 0.001  # m, the carrier between the finger and the taxels
FINGER_Z = 0.0584  # the fingers' origin in the hand frame
TCP_Z = 0.1034  # Franka's fr3_hand_tcp in the hand frame


def _inner_radius() -> float:
    return 0.9 * min(PAD_HALF_WIDTH / NX, (INNER_Z[1] - INNER_Z[0]) / 2 / NY)


def _tip_radius() -> float:
    return 0.9 * min((TIP_Y[1] - TIP_Y[0]) / 2 / NX, PAD_HALF_WIDTH / NY)


# how far the inner skin's taxels stand in front of the finger's inner face
INNER_SKIN_T = FINGER_BULGE + SKIN_BACKING + 2 * _inner_radius()

# ---- the hand ----
OPEN_WIDTH = 0.078  # m between the bare fingers, nearly the hand's 80 mm
GRIP_KP = 5000.0  # N/m on the opening (the fingers' tendon)
GRIP_KV = 60.0  # N s/m

# ---- the scene and the demonstrator ----
TABLE_HALF = 0.2
TARGET_HALF = 0.04
GRASP_DEPTH = 0.012  # m the TCP goes below the box's top: the inner skins on the box, 3 mm down
HOVER_CLEAR = 0.045  # m the TCP hovers above the box's top
LIFT = 0.08  # m
HOVER_TOL = 0.0015  # m: the demonstrator waits until the TCP is this close to the command
HOVER_S, HOVER_MAX_S = 0.3, 3.0
SETTLE_S = 0.3
HOLD_UP_S = 0.5  # s at least, holding the box up, and until the arm stands still:
SETTLED_SPEED, SETTLED_S, SETTLE_MAX_S = 0.001, 0.2, 4.0  # under 1 mm/s for 0.2 s, at most 4 s
REST_S = 0.5
PLACE_TOL = 0.015  # m from the target's centre
TILT_TOL = 10.0  # deg
DROP_TOL = 0.01  # m the box may move in the hand while carried

VIDEO_FPS = 30
HOLD_S = 2.0  # s the video keeps the last picture of a setup


@dataclass(frozen=True)
class PickPlaceConfig:
    """What stays fixed within a run."""

    stiffness: float = 400.0  # N/m, the impedance controller's k_pos
    grip_force: float = 20.0  # N per finger, where the grasp's force is limited
    friction: float = 0.5  # the skins and the table


@dataclass(frozen=True)
class PickPlaceParams:
    """One episode's box, target, start, aim and speeds."""

    box_half: tuple[float, float, float]  # m: along the jaw (world x), across (y), up
    box_mass: float  # kg
    box_friction: float
    box_xy: tuple[float, float]
    target_xy: tuple[float, float]
    start: tuple[float, float, float]  # the TCP at the start
    aim_error: tuple[float, float]  # m, where the demonstrator grasps, off the box's centre
    v_free: float  # m/s through the air
    v_down: float  # m/s going down to the box and the table
    v_grip: float  # m/s of opening, closing and opening the hand


def sample_params(rng: np.random.Generator) -> PickPlaceParams:
    """Draw one episode's parameters."""
    u = rng.uniform
    half = (u(0.015, 0.028), u(0.015, 0.03), u(0.02, 0.04))
    box_xy = np.array([u(-0.1, 0.1), u(-0.1, 0.1)])
    while True:  # a target square clear of the box
        target = np.array([u(-0.12, 0.12), u(-0.12, 0.12)])
        if np.linalg.norm(target - box_xy) >= 0.12:
            break
    aim = np.clip(rng.normal(0.0, 0.0015, size=2), -0.003, 0.003)
    return PickPlaceParams(
        box_half=half,
        box_mass=u(0.05, 0.5),
        box_friction=u(0.5, 1.0),
        box_xy=(float(box_xy[0]), float(box_xy[1])),
        target_xy=(float(target[0]), float(target[1])),
        start=(u(-0.05, 0.05), u(-0.05, 0.05), u(0.17, 0.22)),
        aim_error=(float(aim[0]), float(aim[1])),
        v_free=u(0.06, 0.12),
        v_down=u(0.02, 0.04),
        v_grip=u(0.04, 0.08),
    )


def _fov(half_x: float, half_y: float) -> tuple[float, float]:
    return tuple(
        math.degrees(math.atan(bt.FOV_MARGIN * h / bt.SITE_HEIGHT)) for h in (half_x, half_y)
    )


def _skin_halves(name: str) -> tuple[float, float]:
    """The skin's half extents along its site's x (NX taxels) and y (NY taxels)."""
    if name.startswith("inner"):
        return PAD_HALF_WIDTH, (INNER_Z[1] - INNER_Z[0]) / 2
    return (TIP_Y[1] - TIP_Y[0]) / 2, PAD_HALF_WIDTH


def scene_xml(cfg: PickPlaceConfig, params: PickPlaceParams) -> str:
    """The table, the target, the box, the skins' sensors and the physics; the arm comes later."""
    hx, hy, hz = params.box_half
    bx, by = params.box_xy
    tx, ty = params.target_xy
    sensors = "\n    ".join(
        f'<plugin name="skin_{name}" plugin="mujoco.sensor.touch_grid" objtype="site" '
        f'objname="skin_{name}"><config key="size" value="{NX} {NY}"/>'
        f'<config key="fov" value="{fx:.6f} {fy:.6f}"/><config key="gamma" value="0"/>'
        f'<config key="nchannel" value="3"/></plugin>'
        for name in SKINS
        for fx, fy in [_fov(*_skin_halves(name))]
    )
    return f"""
<mujoco model="fr3_pick_place">
  <extension><plugin plugin="mujoco.sensor.touch_grid"/></extension>
  <option timestep="{TIMESTEP:.9f}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default><geom friction="{cfg.friction} 0.005 0.0001" solref="{bt.CONTACT_SOLREF}"
                 solimp="{bt.CONTACT_SOLIMP}"/></default>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.01" size="{TABLE_HALF} {TABLE_HALF} 0.01"
          rgba="0.55 0.55 0.53 1"/>
    <geom name="target" type="box" pos="{tx:.6f} {ty:.6f} 0.0003"
          size="{TARGET_HALF} {TARGET_HALF} 0.0003" contype="0" conaffinity="0"
          rgba="0.2 0.75 0.3 0.6"/>
    <body name="box" pos="{bx:.6f} {by:.6f} {hz:.6f}">
      <freejoint name="box"/>
      <geom name="box" type="box" size="{hx:.6f} {hy:.6f} {hz:.6f}" mass="{params.box_mass:.6f}"
            friction="{params.box_friction:.6f} 0.005 0.0001" rgba="0.9 0.55 0.15 1"/>
    </body>
  </worldbody>
  <sensor>
    {sensors}
  </sensor>
</mujoco>
"""


def _quat(mj: object, x: list, y: list, z: list) -> np.ndarray:
    """The quaternion of a frame whose axes, in the parent frame, are x, y and z."""
    q = np.zeros(4)
    mj.mju_mat2Quat(q, np.array([x, y, z], dtype=float).T.ravel())
    return q


def _add_skin(mj: object, finger: object, name: str, cfg: PickPlaceConfig) -> None:
    """One skin on its own body, welded to `finger`: taxel spheres, a carrier, the sensor's site.

    As in `button_task.py`, the touch grid looks along its site's -z axis from
    SITE_HEIGHT behind the skin; NX taxels along the site's x, NY along its y.
    """
    body = finger.add_body(name=f"skin_{name}")
    solref = [float(v) for v in bt.CONTACT_SOLREF.split()]
    solimp = [float(v) for v in bt.CONTACT_SOLIMP.split()] + [0.5, 2.0]
    half_x, half_y = _skin_halves(name)
    sx, sy = half_x / NX, half_y / NY
    if name.startswith("inner"):
        # facing the other finger (-y); site x = finger x, site y = finger -z, site z = finger y
        radius = _inner_radius()
        face = -FINGER_BULGE - SKIN_BACKING  # the carrier's front
        mid_z = (INNER_Z[0] + INNER_Z[1]) / 2

        def taxel(i: int, j: int) -> list[float]:
            return [-half_x + sx * (2 * i + 1), face - radius, mid_z + half_y - sy * (2 * j + 1)]

        carrier = ([half_x, SKIN_BACKING / 2, half_y], [0, -FINGER_BULGE - SKIN_BACKING / 2, mid_z])
        contact = face - 2 * radius
        site_pos = [0, contact + bt.SITE_HEIGHT, mid_z]
        site_quat = _quat(mj, [1, 0, 0], [0, 0, -1], [0, 1, 0])
    else:
        # under the tip (+z); site x = finger y, site y = finger x, site z = finger -z
        radius = _tip_radius()
        mid_y = (TIP_Y[0] + TIP_Y[1]) / 2

        def taxel(i: int, j: int) -> list[float]:
            return [
                -half_y + sy * (2 * j + 1),
                mid_y - half_x + sx * (2 * i + 1),
                TIP_Z + SKIN_BACKING + radius,
            ]

        carrier = ([half_y, half_x, SKIN_BACKING / 2], [0, mid_y, TIP_Z + SKIN_BACKING / 2])
        contact = TIP_Z + SKIN_BACKING + 2 * radius
        site_pos = [0, mid_y, contact - bt.SITE_HEIGHT]
        site_quat = _quat(mj, [0, 1, 0], [1, 0, 0], [0, 0, -1])
    for j in range(NY):
        for i in range(NX):
            body.add_geom(
                type=mj.mjtGeom.mjGEOM_SPHERE,
                size=[radius, 0, 0],
                pos=taxel(i, j),
                friction=[cfg.friction, 0.005, 0.0001],
                solref=solref,
                solimp=solimp,
                rgba=[0.25, 0.45, 0.85, 1],
                mass=0,
            )
    body.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX,
        size=carrier[0],
        pos=carrier[1],
        contype=0,
        conaffinity=0,
        rgba=[0.15, 0.15, 0.15, 1],
        mass=0,
    )
    body.add_site(name=f"skin_{name}", pos=site_pos, quat=site_quat)


def build_model(cfg: PickPlaceConfig, params: PickPlaceParams) -> object:
    """The compiled model of one episode: the scene, the arm and the hand, the skins, the grip."""
    import mujoco

    scene = mujoco.MjSpec.from_string(scene_xml(cfg, params))
    attach_fr3(scene)
    for side in ("left", "right"):
        finger = scene.body(f"{HAND}{side}_finger")
        for face in ("inner", "tip"):
            _add_skin(mujoco, finger, f"{face}_{side}", cfg)
    scene.body(f"{HAND}hand").add_site(name="tcp", pos=[0, 0, TCP_Z])
    # the fingers: a servo on their opening (the tendon = half the width), its force on the
    # tendon limited to twice the grip force, as each finger gets half of it
    grip = scene.actuator(f"{HAND}actuator8")
    gain, bias = np.zeros(10), np.zeros(10)
    gain[0], bias[1], bias[2] = GRIP_KP, -GRIP_KP, -GRIP_KV
    grip.gainprm, grip.biasprm = gain, bias
    grip.ctrlrange = [0.0, 0.04]
    grip.forcerange = [-2 * cfg.grip_force, 2 * cfg.grip_force]
    return scene.compile()


class PickPlaceSim(FR3Arm):
    """One episode's model and data, with named access to what the demonstrator and a viewer read."""

    # how a viewer looks at it: distance (m), elevation and azimuth (deg), height of the aim (m)
    CAMERA = (0.70, -25.0, 75.0, 0.09)

    def __init__(self, cfg: PickPlaceConfig, params: PickPlaceParams) -> None:
        """Build the episode's model and put the TCP at `params.start`, the hand open."""
        self.mj = bt._mujoco()
        self.cfg, self.params = cfg, params
        self.model = build_model(cfg, params)
        self.data = self.mj.MjData(self.model)
        m = self.model
        self._init_arm(cfg.stiffness)
        self.box_body = int(m.body("box").id)
        self.box_geom = int(m.geom("box").id)
        self.skin_bodies = {name: int(m.body(f"skin_{name}").id) for name in SKINS}
        self.skin_geoms = np.flatnonzero(
            np.isin(m.geom_bodyid, list(self.skin_bodies.values()))
            & (m.geom_type == self.mj.mjtGeom.mjGEOM_SPHERE)
        )
        self.tcp_body = int(m.body(f"{HAND}hand").id)
        self.grip = int(m.actuator(f"{HAND}actuator8").id)
        self.start_q = self.solve_ik(np.asarray(params.start, float), bt.TCP_ROT)
        self.reset()

    def reset(self) -> None:
        """Back to the start: the TCP at `params.start`, at rest, the hand open, the box in place."""
        m, d, mj = self.model, self.data, self.mj
        mj.mj_resetData(m, d)
        self._reset_arm(self.start_q)
        d.qpos[self.finger_q] = OPEN_WIDTH / 2
        d.ctrl[self.grip] = OPEN_WIDTH / 2
        mj.mj_forward(m, d)

    def width(self) -> float:
        """The hand's opening, m: the distance between the bare fingers, as the hand reports it."""
        return float(self.data.qpos[self.finger_q[0]] + self.data.qpos[self.finger_q[1]])

    def box_pos(self) -> np.ndarray:
        """The box's centre, world frame, m."""
        return np.array(self.data.xpos[self.box_body], dtype=np.float64)

    def box_rot(self) -> np.ndarray:
        """The box's orientation, its axes as columns."""
        return np.array(self.data.xmat[self.box_body], dtype=np.float64).reshape(3, 3)

    def taxels(self, name: str) -> np.ndarray:
        """Normal force on each taxel of one skin, N, as [NY, NX]."""
        sensor = self.model.sensor(f"skin_{name}")
        values = self.data.sensordata[int(sensor.adr[0]) : int(sensor.adr[0] + sensor.dim[0])]
        return np.array(values).reshape(3, NY, NX)[0]

    def sensed(self) -> np.ndarray:
        """The four skins' taxels, then the contact force on each skin's body (world frame, N)."""
        self.mj.mj_rnePostConstraint(self.model, self.data)
        forces = [self.data.cfrc_ext[self.skin_bodies[name], 3:6] for name in SKINS]
        return np.concatenate([self.taxels(name).reshape(-1) for name in SKINS] + forces)

    def step(self, command: np.ndarray, width: float) -> None:
        """One physics step: the arm pulled toward `command`, the hand toward `width`."""
        self.data.ctrl[self.grip] = np.clip(width / 2, 0.0, 0.04)
        super().step(command)


def _split(sensed: np.ndarray) -> dict[str, np.ndarray]:
    """`PickPlaceSim.sensed()` (or a mean of it) by name: skin.<name> [72], force.<name> [3]."""
    n = NX * NY
    out = {f"skin.{name}": sensed[k * n : (k + 1) * n] for k, name in enumerate(SKINS)}
    base = len(SKINS) * n
    out.update(
        {f"force.{name}": sensed[base + 3 * k : base + 3 * k + 3] for k, name in enumerate(SKINS)}
    )
    return out


class _Demonstrator:
    """Moves the TCP command and the hand's width like a teleoperator who waits for the arm."""

    def __init__(self, params: PickPlaceParams, dt: float) -> None:
        self.p, self.dt = params, dt
        top = 2 * params.box_half[2]
        gx = params.box_xy[0] + params.aim_error[0]
        gy = params.box_xy[1] + params.aim_error[1]
        self.hover = np.array([gx, gy, top + HOVER_CLEAR])
        self.grasp = np.array([gx, gy, top - GRASP_DEPTH])
        self.command = np.array(params.start, dtype=np.float64)
        self.width = OPEN_WIDTH
        self.phase, self.elapsed, self.still = "approach", 0.0, 0.0
        self.offset = np.zeros(2)  # the box's centre from the TCP, once it is held
        self.place: np.ndarray | None = None

    def _move_to(self, target: np.ndarray, speed: float) -> bool:
        delta = target - self.command
        dist = float(np.linalg.norm(delta))
        if dist <= speed * self.dt:
            self.command = np.array(target, dtype=np.float64)
            return True
        self.command = self.command + delta / dist * speed * self.dt
        return False

    def _grip_to(self, width: float) -> bool:
        step = self.p.v_grip * self.dt
        if abs(width - self.width) <= step:
            self.width = width
            return True
        self.width += step if width > self.width else -step
        return False

    def _arrived(self, sim: PickPlaceSim) -> bool:
        if self.elapsed >= HOVER_MAX_S:
            return True
        close = np.linalg.norm(sim.tcp()[:2] - self.command[:2]) < HOVER_TOL
        return self.elapsed >= HOVER_S and close

    def _settled(self, sim: PickPlaceSim) -> bool:
        """The arm has stood still for a while (the load has stopped swinging it)."""
        slow = np.linalg.norm(sim.tcp_velocity()) < SETTLED_SPEED
        self.still = self.still + self.dt if slow else 0.0
        if self.elapsed >= SETTLE_MAX_S:
            return True
        return self.elapsed >= HOLD_UP_S and self.still >= SETTLED_S

    def _enter(self, phase: str) -> None:
        self.phase, self.elapsed, self.still = phase, 0.0, 0.0

    def step(self, sim: PickPlaceSim) -> bool:
        """Advance one physics step; True when the episode is over."""
        p = self.p
        self.elapsed += self.dt
        phase = self.phase
        if phase == "approach":
            if self._move_to(self.hover, p.v_free):
                self._enter("hover")
        elif phase == "hover":
            if self._arrived(sim):
                self._enter("descend")
        elif phase == "descend":
            if self._move_to(self.grasp, p.v_down):
                self._enter("settle")
        elif phase == "settle":
            if self.elapsed >= SETTLE_S:
                self._enter("close")
        elif phase == "close":
            if self._grip_to(0.0):
                self._enter("squeeze")
        elif phase == "squeeze":
            if self.elapsed >= SETTLE_S:
                self._enter("lift")
        elif phase == "lift":
            if self._move_to(self.grasp + [0.0, 0.0, LIFT], p.v_free):
                self._enter("hold_up")
        elif phase == "hold_up":
            if self._settled(sim):
                # where the box sits in the hand decides where the TCP must set it down
                self.offset = sim.box_pos()[:2] - sim.tcp()[:2]
                xy = np.asarray(p.target_xy) - self.offset
                self.place = np.array([xy[0], xy[1], self.grasp[2]])
                self._enter("carry")
        elif phase == "carry":
            if self._move_to(self.place + [0.0, 0.0, LIFT], p.v_free):
                self._enter("hover_target")
        elif phase == "hover_target":
            if self._arrived(sim):
                self._enter("lower")
        elif phase == "lower":
            if self._move_to(self.place, p.v_down):
                self._enter("set_down")
        elif phase == "set_down":
            if self.elapsed >= SETTLE_S:
                self._enter("release")
        elif phase == "release":
            if self._grip_to(OPEN_WIDTH):
                self._enter("retreat")
        elif phase == "retreat":
            if self._move_to(self.place + [0.0, 0.0, LIFT], p.v_free):
                self._enter("rest")
        elif phase == "rest":
            return self.elapsed >= REST_S
        return False


@dataclass
class Moment:
    """What a viewer shows at one instant."""

    t: float  # s since the start
    command: np.ndarray  # m, where the controller pulls the TCP
    width_command: float  # m, where the hand is driven
    note: str  # the demonstrator's phase


@dataclass
class Episode:
    """One demonstration: per-frame records and how it ended."""

    params: PickPlaceParams
    # per frame: tcp, tcp_rot6d, command, width, width_command, box, box_rot6d, box_up,
    # skin.*, force.* (world frame; rot6d = the first two rows of the rotation matrix)
    record: dict[str, np.ndarray]
    phases: list[str]
    lifted: bool = False
    dropped: bool = False
    released: bool = False
    place_error_m: float = float("inf")
    tilt_deg: float = 180.0
    success: bool = False
    notes: list[str] = field(default_factory=list)


Show = Callable[[PickPlaceSim, Moment], bool]


def _outcome(episode: Episode, sim: PickPlaceSim) -> Episode:
    """Judge the episode from its record and the final state."""
    r, phases, p = episode.record, np.array(episode.phases), episode.params
    hz = p.box_half[2]
    carried = np.isin(phases, ("hold_up", "carry", "hover_target"))
    held = np.flatnonzero(phases == "hold_up")
    episode.lifted = bool(len(held)) and float(r["box"][held[-1], 2]) > hz + 0.5 * LIFT
    if episode.lifted:
        in_hand = r["box"][:, :2] - r["tcp"][:, :2]
        drift = np.linalg.norm(in_hand[carried] - in_hand[held[-1]], axis=1)
        sag = r["tcp"][carried, 2] - r["box"][carried, 2]
        episode.dropped = bool(drift.max() > DROP_TOL or np.ptp(sag) > DROP_TOL)
    up = sim.box_rot()[:, 2]
    episode.tilt_deg = float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))
    box = sim.box_pos()
    episode.place_error_m = float(np.linalg.norm(box[:2] - np.asarray(p.target_xy)))
    resting = abs(box[2] - hz) < 0.002
    touching = any(
        sim.box_geom in (int(c.geom1), int(c.geom2))
        and ({int(c.geom1), int(c.geom2)} - {sim.box_geom}) <= set(sim.skin_geoms.tolist())
        for c in sim.data.contact[: sim.data.ncon]
    )
    episode.released = not touching
    checks = {
        "not lifted": episode.lifted,
        "dropped": not episode.dropped,
        "tilted": episode.tilt_deg < TILT_TOL,
        "not on the table": resting,
        "still held": episode.released,
        "off the target": episode.place_error_m < PLACE_TOL,
    }
    episode.notes = [name for name, ok in checks.items() if not ok]
    episode.success = not episode.notes
    return episode


def run_episode(
    cfg: PickPlaceConfig,
    params: PickPlaceParams,
    make_sim: type[PickPlaceSim] | None = None,
    show: Show | None = None,
) -> Episode:
    """Simulate one demonstration; `show` (a viewer) sees it at 60 Hz and may stop it.

    The skins and the forces are averaged over each frame, as in `button_task.run_episode`.
    """
    sim = (make_sim or PickPlaceSim)(cfg, params)
    demo = _Demonstrator(params, TIMESTEP)
    rows: list[dict[str, np.ndarray]] = []
    phases: list[str] = []
    total, count = sim.sensed() * 0.0, 0
    for step in range(int(MAX_EPISODE_S / TIMESTEP)):
        if step % STEPS_PER_FRAME == 0:
            mean = total / count if count else sim.sensed()
            rows.append(
                {
                    "tcp": sim.tcp(),
                    "tcp_rot6d": mat_to_rot6d(sim.tcp_rot()),
                    "command": demo.command.copy(),
                    "width": np.array([sim.width()]),
                    "width_command": np.array([demo.width]),
                    "box": sim.box_pos(),
                    "box_rot6d": mat_to_rot6d(sim.box_rot()),
                    "box_up": sim.box_rot()[:, 2],
                    **_split(mean),
                }
            )
            phases.append(demo.phase)
            total, count = total * 0.0, 0
        if show is not None and step % SYNC_STEPS == 0:
            if not show(sim, Moment(step * TIMESTEP, demo.command.copy(), demo.width, demo.phase)):
                break
        if demo.step(sim):
            break
        sim.step(demo.command, demo.width)
        total, count = total + sim.sensed(), count + 1
    record = {key: np.stack([row[key] for row in rows]).astype(np.float64) for key in rows[0]}
    return _outcome(Episode(params, record, phases), sim)


# ---- the video ----


class _VideoPlayer:
    """Draws one setup's playback into a `button_view.VideoWriter`, without a screen."""

    def __init__(
        self,
        video: object,
        sim: PickPlaceSim,
        setup_text: str,
        slowdown: float,
        title: str = "scripted demonstrator",
    ) -> None:
        import mujoco

        from crisp_gym.sim import button_view as bv

        self.mj, self.bv, self.video, self.sim = mujoco, bv, video, sim
        self.setup_text, self.slowdown, self.frames = setup_text, slowdown, 0
        self.title = title
        m = sim.model
        m.geom_rgba[sim.skin_geoms] = bv.FINGERTIP_RGBA
        m.vis.headlight.ambient[:] = 0.35
        m.vis.headlight.diffuse[:] = 0.65
        m.vis.global_.offwidth, m.vis.global_.offheight = video.width, video.height
        video.gl.make_current()
        font = (
            mujoco.mjtFontScale.mjFONTSCALE_150
            if video.width >= 1000
            else mujoco.mjtFontScale.mjFONTSCALE_100
        )
        self.con = mujoco.MjrContext(m, font)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.scene = mujoco.MjvScene(m, maxgeom=m.ngeom + len(SKINS) * NX * NY + 64)
        self.option, self.perturb, self.cam = (
            mujoco.MjvOption(),
            mujoco.MjvPerturb(),
            mujoco.MjvCamera(),
        )
        distance, elevation, azimuth, height = sim.CAMERA
        mid = (np.asarray(sim.params.box_xy) + np.asarray(sim.params.target_xy)) / 2
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [mid[0], mid[1], height]
        self.cam.distance, self.cam.elevation, self.cam.azimuth = distance, elevation, azimuth
        self.rect = mujoco.MjrRect(0, 0, video.width, video.height)
        self.rgb = np.zeros((video.height, video.width, 3), dtype=np.uint8)

    def _text(self, moment: Moment) -> tuple[str, str]:
        sim = self.sim
        grip = [abs(sim.data.cfrc_ext[sim.skin_bodies[f"inner_{s}"], 3]) for s in ("left", "right")]
        # the box rests a few hundredths of a millimetre into the table: show that as 0
        lift = max(1e3 * (sim.box_pos()[2] - sim.params.box_half[2]), 0.0)
        rows = [
            ("", self.title),
            ("setup", self.setup_text),
            ("time", f"{moment.t:5.2f} s" + (f"  (x{self.slowdown:g} slower)" if self.slowdown != 1 else "")),
            ("", moment.note),
            ("hand", f"{1e3 * sim.width():5.1f} mm open, driven to {1e3 * moment.width_command:5.1f} mm"),
            ("grip", f"{grip[0]:5.1f} N / {grip[1]:5.1f} N on the inner skins (limit {sim.cfg.grip_force:g} N)"),
            ("box", f"{lift:6.1f} mm above the table"),
        ]  # fmt: skip
        return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)

    def _render(self, moment: Moment) -> np.ndarray:
        mj, sim = self.mj, self.sim
        mj.mj_rnePostConstraint(sim.model, sim.data)
        mj.mjv_updateScene(
            sim.model,
            sim.data,
            self.option,
            self.perturb,
            self.cam,
            mj.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        self.bv._hide_skin_bars(self.scene, mj)
        if self.scene.ngeom < self.scene.maxgeom:  # the command: a green ball
            geom = self.scene.geoms[self.scene.ngeom]
            mj.mjv_initGeom(
                geom, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.004), np.asarray(moment.command),
                np.eye(3).ravel(), np.array(self.bv.COMMAND_RGBA, dtype=np.float32),
            )  # fmt: skip
            geom.emission = 0.6
            self.scene.ngeom += 1
        mj.mjr_render(self.rect, self.scene, self.con)
        labels, values = self._text(moment)
        top, bottom = mj.mjtGridPos.mjGRID_TOPLEFT, mj.mjtGridPos.mjGRID_BOTTOMLEFT
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, top, self.rect, labels, values, self.con)
        legend = "green ball: command    blue: skins    green square: target"
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, bottom, self.rect, legend, "", self.con)
        mj.mjr_readPixels(self.rgb, None, self.rect, self.con)
        return np.ascontiguousarray(self.rgb[::-1])

    def __call__(self, sim: PickPlaceSim, moment: Moment) -> bool:
        """Write the frames due up to this moment."""
        last = math.floor(moment.t * self.slowdown * self.video.fps + 1e-9)
        if last >= self.frames:
            picture = self._render(moment)
            while self.frames <= last:
                self.video.write(picture)
                self.frames += 1
        return True

    def hold(self, seconds: float) -> None:
        """Keep the last picture for a while."""
        if self.video.last is not None:
            for _ in range(int(round(seconds * self.video.fps))):
                self.video.write(self.video.last)

    def close(self) -> None:
        """Free the drawing context of this setup."""
        self.con.free()


def result_line(episode: Episode) -> str:
    """How one demonstration ended, as one line."""
    if episode.success:
        return (
            f"  scripted demonstrator: placed {1e3 * episode.place_error_m:.1f} mm from the "
            f"target, tilted {episode.tilt_deg:.1f} deg"
        )
    return (
        f"  scripted demonstrator: FAILED ({', '.join(episode.notes)}); "
        f"{1e3 * episode.place_error_m:.0f} mm from the target, tilted {episode.tilt_deg:.0f} deg"
    )


def run(args: argparse.Namespace, video: object | None = None) -> list[Episode]:
    """Play the setups; with `video` (a `button_view.VideoWriter`) draw each into it."""
    cfg = PickPlaceConfig(stiffness=args.stiffness, grip_force=args.grip_force)
    episodes = []
    for i in range(args.setup, args.setup + args.count):
        params = sample_params(np.random.default_rng([args.seed, i]))
        hx, hy, hz = (2e3 * h for h in params.box_half)
        setup_text = f"setup {i} of seed {args.seed}, {args.stiffness:g} N/m"
        print(
            f"{setup_text}: box {hx:.0f} x {hy:.0f} x {hz:.0f} mm, {1e3 * params.box_mass:.0f} g, "
            f"friction {params.box_friction:.2f}"
        )
        player: list[_VideoPlayer] = []

        def show(sim: PickPlaceSim, moment: Moment) -> bool:
            if video is None:
                return True
            if not player:
                player.append(_VideoPlayer(video, sim, setup_text, args.slowdown))
            return player[0](sim, moment)

        episode = run_episode(cfg, params, show=show if video is not None else None)
        print(result_line(episode))
        if player:
            player[0].hold(HOLD_S)
            player[0].close()
        episodes.append(episode)
    return episodes


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--stiffness", type=float, default=400.0, help="impedance k_pos, N/m (default 400)"
    )
    p.add_argument(
        "--grip-force", type=float, default=20.0, help="grasp force per finger, N (default 20)"
    )
    p.add_argument("--setup", type=int, default=0, help="first setup (default 0)")
    p.add_argument("--count", type=int, default=1, help="setups to play (default 1)")
    p.add_argument("--seed", type=int, default=0, help="setup seed (default 0)")
    p.add_argument(
        "--slowdown", type=float, default=1.0, help="video this many times slower (default 1)"
    )
    p.add_argument(
        "--video", type=Path, help="write a video file (.webm or .mp4); needs PyAV and EGL"
    )
    p.add_argument(
        "--video-size", type=str, default="1280x720", help="video width x height (default 1280x720)"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Play the setups, print how each ended, and write the video if asked."""
    args = build_parser().parse_args(argv)
    if args.video is None:
        episodes = run(args)
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is first imported
        from crisp_gym.sim import button_view as bv

        video = bv.VideoWriter(args.video, bv._size(args.video_size), fps=VIDEO_FPS)
        try:
            episodes = run(args, video)
        finally:
            video.close()
        print(f"wrote {args.video}: {video.frames / video.fps:.1f} s of video")
    print(f"{sum(e.success for e in episodes)}/{len(episodes)} placed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
