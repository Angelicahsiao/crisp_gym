r"""The press-button task with the FR3 arm and the Franka Hand under a Cartesian impedance controller.

What it is: `button_task.py`'s panel, spring button and 6 x 12 taxel skins,
pressed by MuJoCo Menagerie's FR3 with the Franka Hand instead of fingertips
held by an ideal 3-D spring. The hand stays closed, its fingertips 2 mm apart,
and the two skins sit under the fingertips, laid out exactly as in
`button_task.py`. The arm is driven in torque by a Cartesian impedance
controller at every physics step (1.04 ms; the real one runs at 1 kHz) with
the bring-up's settings (crisp_controllers_demos config/fr3/controllers.yaml,
and crisp_controllers' defaults for what that file does not set):
  * stiffness k_pos = `ButtonTaskConfig.stiffness` (400 N/m on the robot) on
    x, y and z, and k_rot = 30 Nm/rad; damping 2·√k for each;
  * Coriolis compensation; no friction compensation in the controller
    (use_friction: false; the robot compensates its own, see below);
  * a nullspace spring of 2 Nm/rad (damping 2·√2) toward the start posture,
    through the kinematic projector;
  * the pose error clipped at 0.1 m per axis, the torque changed by at most
    0.5 Nm per step and held within the FR3's limits (87 Nm joints 1-4,
    12 Nm joints 5-7).
So the TCP now carries the arm's own inertia (not 2 kg), Menagerie's joint
damping and rotor inertia (armature), and the arm's coupling between
directions.

`FR3Sim` offers what `button_task._Sim` offers, so the rest runs on it
unchanged: `button_task.run_episode(cfg, params, make_sim=FR3Sim)`, the
scripted demonstrator, `button_rollout.score`, and `button_view.py --robot
fr3`. The frames keep their meaning: the TCP is the centre of the two skin
faces, with the same axes (`button_task.TCP_ROT`: z down into the panel, y
the jaw axis), and the command is a TCP position at that fixed orientation.

Needs MuJoCo Menagerie (Apache 2.0) for the FR3 (`franka_fr3/fr3.xml`) and the
Franka Hand (`franka_emika_panda/hand.xml`): the folder named by
$MUJOCO_MENAGERIE, else `mujoco_menagerie` beside this clone, as the training
setup expects `../lerobot`. Only those two folders are needed:

    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/google-deepmind/mujoco_menagerie.git
    cd mujoco_menagerie && git sparse-checkout set franka_fr3 franka_emika_panda

Left out: gravity (the robot compensates its own, and the scene has none, as
crisp_controllers_demos' simulated FR3; the button needs none either); the
arm's joint friction (Menagerie's frictionloss, 0.25-1.1 Nm), because in
torque mode the FR3 compensates it itself, as it does gravity: libfranka's
`franka::Torques` are "desired joint-level torques without gravity and
friction". Left in, that friction holds the TCP up to ~25 mm behind the
command at 400 N/m, so the hand stays on the cap and never slides beside it.
Also left out: the controller's input filters (EMA 0.5 on q, dq and the
torque), any motion of the hand (it stays closed), sensor noise.

The recorded orientation stays the constant `TCP_ROT6D`, as in
`button_task.py`, although the hand tilts under load (k_rot is finite): up to
~3 degrees while sliding, which lifts the TCP, midway between the skins, up to
0.25 mm above the panel. Otherwise the demonstrator's episodes match the
spring's: on 50 setups at 200, 400 and 800 N/m every one clicks and slides,
the click within a frame. Tests: tests/test_sim_fr3_button_task.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from crisp_gym.sim import button_task as bt

# the prefixes of the arm's and the hand's names in the model (their materials share names)
ARM, HAND = "arm/", "hand/"
ARM_JOINTS = tuple(f"{ARM}fr3_joint{i}" for i in range(1, 8))
TORQUE_LIMIT = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])  # Nm
K_ROT = 30.0  # Nm/rad
NULLSPACE_STIFFNESS = 2.0  # Nm/rad
ERROR_CLIP = 0.1  # m per axis
MAX_DELTA_TAU = 0.5  # Nm per control step
# where the arm stands: its base 0.45 m behind the panel's centre (0.25 m beyond its
# edge) and 0.3 m below its top
BASE_POS = (-0.45, 0.0, -0.30)
# Menagerie's "home" posture: the seed of the inverse kinematics
HOME_Q = (0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853)
FINGERTIP_Z = 0.1124  # m, the lowest point of the closed fingertips in the hand frame
SKIN_BACKING = 0.001  # m, the skin's carrier between fingertip and taxels
# the hand frame IS the TCP frame (button_task.TCP_ROT): a TCP-frame offset (x, y, z)
# is (x, y, z) in the hand frame; a WORLD offset (dx, dy, dz) at TCP_ROT is (dy, dx, -dz)


def menagerie_root() -> Path:
    """The MuJoCo Menagerie checkout: $MUJOCO_MENAGERIE, else mujoco_menagerie beside this clone."""
    env = os.environ.get("MUJOCO_MENAGERIE")
    root = Path(env) if env else Path(__file__).resolve().parents[3] / "mujoco_menagerie"
    needed = [root / "franka_fr3" / "fr3.xml", root / "franka_emika_panda" / "hand.xml"]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"MuJoCo Menagerie not found ({', '.join(missing)} missing). Clone it beside "
            "crisp_gym or set MUJOCO_MENAGERIE:\n"
            "  git clone --depth 1 --filter=blob:none --sparse "
            "https://github.com/google-deepmind/mujoco_menagerie.git\n"
            "  cd mujoco_menagerie && git sparse-checkout set franka_fr3 franka_emika_panda"
        )
    return root


def tcp_in_hand(cfg: bt.ButtonTaskConfig) -> float:
    """Height of the TCP (the skin faces) in the hand frame, m."""
    radius = 0.9 * min(cfg.pad_half_x / cfg.nx, cfg.pad_half_y / cfg.ny)
    return FINGERTIP_Z + SKIN_BACKING + 2 * radius


def scene_xml(cfg: bt.ButtonTaskConfig, params: bt.EpisodeParams) -> str:
    """The panel, the button, the skins' sensors and the physics options; the arm is attached later."""
    return f"""
<mujoco model="fr3_button_task">
  <extension><plugin plugin="mujoco.sensor.touch_grid"/></extension>
  <option timestep="{1.0 / (bt.RATE_HZ * bt.STEPS_PER_FRAME):.9f}" gravity="0 0 0"
          integrator="implicitfast"/>
  <default><geom friction="{cfg.friction} 0.005 0.0001" solref="{bt.CONTACT_SOLREF}"
                 solimp="{bt.CONTACT_SOLIMP}"/></default>
  <worldbody>
    {bt.panel_and_button_xml(cfg, params)}
  </worldbody>
  <contact><exclude body1="world" body2="button"/></contact>
  <sensor>
    {bt.skin_sensors_xml(cfg)}
  </sensor>
</mujoco>
"""


def _add_skins(mj: object, hand: object, cfg: bt.ButtonTaskConfig) -> None:
    """The two skins under the fingertips, in the hand body: taxel spheres, a carrier, a site each.

    Laid out as `button_task._pad_taxels`: per side, `nx` taxels along the jaw
    axis (TCP y) and `ny` across it (TCP x), their lowest points on the TCP
    plane. As there, the touch grid looks along its site's -z axis from
    SITE_HEIGHT behind the skin, its x along the jaw axis.
    """
    sx, sy = cfg.pad_half_x / cfg.nx, cfg.pad_half_y / cfg.ny
    radius = 0.9 * min(sx, sy)
    z_tcp = tcp_in_hand(cfg)
    solref = [float(v) for v in bt.CONTACT_SOLREF.split()]
    solimp = [float(v) for v in bt.CONTACT_SOLIMP.split()] + [0.5, 2.0]
    # the site frame in the hand frame: x = jaw axis (hand y), y = hand x, z = up (hand -z)
    site_quat = np.zeros(4)
    mj.mju_mat2Quat(site_quat, np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float).T.ravel())
    for side, centre in zip(("left", "right"), bt.pad_centres(cfg)):
        for j in range(cfg.ny):
            for i in range(cfg.nx):
                jaw = centre - cfg.pad_half_x + sx * (2 * i + 1)  # along TCP y
                across = -cfg.pad_half_y + sy * (2 * j + 1)  # along TCP x
                hand.add_geom(
                    type=mj.mjtGeom.mjGEOM_SPHERE,
                    size=[radius, 0, 0],
                    pos=[across, jaw, z_tcp - radius],
                    friction=[cfg.friction, 0.005, 0.0001],
                    solref=solref,
                    solimp=solimp,
                    rgba=[0.25, 0.45, 0.85, 1],
                    mass=0,
                )
        hand.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[cfg.pad_half_y, cfg.pad_half_x, SKIN_BACKING / 2],
            pos=[0, centre, FINGERTIP_Z + SKIN_BACKING / 2],
            contype=0,
            conaffinity=0,
            rgba=[0.15, 0.15, 0.15, 1],
            mass=0,
        )
        hand.add_site(name=f"skin_{side}", pos=[0, centre, z_tcp - bt.SITE_HEIGHT], quat=site_quat)
    hand.add_site(name="tcp", pos=[0, 0, z_tcp])


def build_model(cfg: bt.ButtonTaskConfig, params: bt.EpisodeParams) -> object:
    """The compiled MuJoCo model of one episode: the scene with the FR3 and its hand attached."""
    import mujoco

    root = menagerie_root()
    arm = mujoco.MjSpec.from_file(str(root / "franka_fr3" / "fr3.xml"))
    for actuator in list(arm.actuators):  # the controller applies joint torques itself
        arm.delete(actuator)
    for key in list(arm.keys):
        arm.delete(key)
    for joint in arm.joints:  # the robot compensates its joint friction in torque mode
        joint.frictionloss = 0.0
    hand = mujoco.MjSpec.from_file(str(root / "franka_emika_panda" / "hand.xml"))
    scene = mujoco.MjSpec.from_string(scene_xml(cfg, params))
    frame = scene.worldbody.add_frame(pos=list(BASE_POS))
    frame.attach_body(arm.body("base"), ARM, "")
    scene.site(f"{ARM}attachment_site").attach_body(hand.body("hand"), HAND, "")
    _add_skins(mujoco, scene.body(f"{HAND}hand"), cfg)
    return scene.compile()


def _rotation_error(mj: object, target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """The rotation vector (world frame) that turns `current` into `target`, rad."""
    q_target, q_current, error = np.zeros(4), np.zeros(4), np.zeros(3)
    mj.mju_mat2Quat(q_target, target.ravel())
    mj.mju_mat2Quat(q_current, current.ravel())
    mj.mju_subQuat(error, q_target, q_current)  # in the current frame
    return current @ error


class FR3Sim:
    """The FR3 and the Franka Hand pressing the button: `button_task._Sim`'s interface."""

    # how a viewer looks at it: distance (m), elevation and azimuth (deg), height of the aim (m)
    CAMERA = (0.22, -12.0, 90.0, 0.03)  # from the side: both fingers, the skins, the cap

    def __init__(self, cfg: bt.ButtonTaskConfig, params: bt.EpisodeParams) -> None:
        """Build the episode's model and put the TCP at `params.start`."""
        self.mj = bt._mujoco()
        self.cfg, self.params = cfg, params
        self.model = build_model(cfg, params)
        self.data = self.mj.MjData(self.model)
        m = self.model
        self.arm_q = np.array([int(m.joint(j).qposadr[0]) for j in ARM_JOINTS])
        self.arm_v = np.array([int(m.joint(j).dofadr[0]) for j in ARM_JOINTS])
        self.arm_range = np.array([m.joint(j).range for j in ARM_JOINTS])
        self.finger_q = [int(m.joint(f"{HAND}finger_joint{i}").qposadr[0]) for i in (1, 2)]
        self.button_q = int(m.joint("button").qposadr[0])
        self.tcp_site = int(m.site("tcp").id)
        self.tcp_body = int(m.body(f"{HAND}hand").id)
        self.skin_geoms = np.flatnonzero(
            (m.geom_bodyid == self.tcp_body) & (m.geom_type == self.mj.mjtGeom.mjGEOM_SPHERE)
        )
        self.spring = bt.button_spring(params)
        self.k_pos, self.k_rot = cfg.stiffness, K_ROT
        self.d_pos, self.d_rot = 2 * np.sqrt(self.k_pos), 2 * np.sqrt(self.k_rot)
        self.k_ns, self.d_ns = NULLSPACE_STIFFNESS, 2 * np.sqrt(NULLSPACE_STIFFNESS)
        # the closed hand: each finger open by half the gap between the fingertips
        act = m.actuator(f"{HAND}actuator8")
        self.finger_ctrl = (cfg.pad_gap / 2) * -act.biasprm[1] / act.gainprm[0]
        self.start_q = self.solve_ik(np.asarray(params.start, float), bt.TCP_ROT)
        self.reset()

    # ---- what the recorder and the viewer read, as button_task._Sim ----

    def tcp(self) -> np.ndarray:
        """The TCP position (the centre of the two skin faces), world frame, m."""
        return np.array(self.data.site_xpos[self.tcp_site], dtype=np.float64)

    def tcp_rot(self) -> np.ndarray:
        """The TCP orientation, its axes as columns (TCP_ROT while it holds)."""
        return np.array(self.data.site_xmat[self.tcp_site], dtype=np.float64).reshape(3, 3)

    def depth(self) -> float:
        """How far the button is pushed in, m (0 at rest)."""
        return max(0.0, -float(self.data.qpos[self.button_q]))

    def cap_top(self) -> np.ndarray:
        """The centre of the cap's top face, world frame, m."""
        bx, by = self.params.button_xy
        return np.array([bx, by, self.spring["protrusion"] - self.depth()])

    def taxels(self, side: str) -> np.ndarray:
        """Normal force on each taxel of one skin, N, as [ny, nx] (as `button_task._Sim`)."""
        return bt._Sim.taxels(self, side)

    def sensed(self) -> np.ndarray:
        """Left taxels, right taxels and the contact force on the hand (as `button_task._Sim`)."""
        return bt._Sim.sensed(self)

    # ---- the arm ----

    def _jacobian(self) -> np.ndarray:
        """The TCP's 6 x 7 Jacobian over the arm joints: rows linear, then angular velocity."""
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        self.mj.mj_jacSite(self.model, self.data, jacp, jacr, self.tcp_site)
        return np.vstack([jacp[:, self.arm_v], jacr[:, self.arm_v]])

    def solve_ik(self, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Arm joint angles that put the TCP at `position` with `rotation` (damped least squares)."""
        m, d, mj = self.model, self.data, self.mj
        q = np.array(HOME_Q)
        for _ in range(500):
            d.qpos[self.arm_q] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            error = np.concatenate(
                [position - self.tcp(), _rotation_error(mj, rotation, self.tcp_rot())]
            )
            if np.linalg.norm(error) < 1e-9:
                break
            jac = self._jacobian()
            q = q + jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
            q = np.clip(q, self.arm_range[:, 0], self.arm_range[:, 1])
        if np.linalg.norm(error) > 1e-6:
            raise RuntimeError(f"no posture puts the TCP at {position}: error {error}")
        return q

    def reset(self) -> None:
        """Back to the start of the episode: the TCP at `params.start`, at rest, the hand closed."""
        m, d, mj = self.model, self.data, self.mj
        mj.mj_resetData(m, d)
        d.qpos[self.arm_q] = self.start_q
        d.qpos[self.finger_q] = self.cfg.pad_gap / 2
        d.ctrl[m.actuator(f"{HAND}actuator8").id] = self.finger_ctrl
        self.nullspace_q = self.start_q.copy()
        self.tau = np.zeros(len(ARM_JOINTS))
        mj.mj_forward(m, d)

    def control(self, command: np.ndarray) -> np.ndarray:
        """The impedance controller's joint torques for a TCP target at `command`, TCP_ROT."""
        d = self.data
        jac = self._jacobian()
        dq = d.qvel[self.arm_v]
        twist = jac @ dq
        e_pos = np.clip(np.asarray(command) - self.tcp(), -ERROR_CLIP, ERROR_CLIP)
        e_rot = _rotation_error(self.mj, bt.TCP_ROT, self.tcp_rot())
        wrench = np.concatenate(
            [
                self.k_pos * e_pos - self.d_pos * twist[:3],
                self.k_rot * e_rot - self.d_rot * twist[3:],
            ]
        )
        q = d.qpos[self.arm_q]
        projector = np.eye(len(dq)) - jac.T @ np.linalg.pinv(jac).T
        tau_ns = projector @ (self.k_ns * (self.nullspace_q - q) - self.d_ns * dq)
        tau = jac.T @ wrench + tau_ns + d.qfrc_bias[self.arm_v]
        tau = np.clip(tau, self.tau - MAX_DELTA_TAU, self.tau + MAX_DELTA_TAU)
        return np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)

    def step(self, command: np.ndarray) -> None:
        """One physics step with the controller pulling the TCP toward `command`."""
        m, d = self.model, self.data
        self.mj.mj_step1(m, d)  # positions and velocities: what the controller reads
        self.tau = self.control(command)
        d.qfrc_applied[self.arm_v] = self.tau
        self.mj.mj_step2(m, d)
