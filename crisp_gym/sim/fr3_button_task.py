r"""The press-button task with the FR3 arm and the Franka Hand under a Cartesian impedance controller.

What it is: `button_task.py`'s panel, spring button and 6 x 12 taxel skins,
pressed by MuJoCo Menagerie's FR3 with the Franka Hand instead of fingertips
held by an ideal 3-D spring. The hand stays closed, its fingertips 2 mm apart,
and the two skins sit under the fingertips, laid out exactly as in
`button_task.py`. The arm, its impedance controller (the crisp_controllers
settings, k_pos = `ButtonTaskConfig.stiffness`) and why its joint friction is
left out are in `fr3_arm.py`. So the TCP now carries the arm's own inertia
(not 2 kg), Menagerie's joint damping and rotor inertia (armature), and the
arm's coupling between directions.

`FR3Sim` offers what `button_task._Sim` offers, so the rest runs on it
unchanged: `button_task.run_episode(cfg, params, make_sim=FR3Sim)`, the
scripted demonstrator, `button_rollout.py --robot fr3`, and `button_view.py
--robot fr3`. The frames keep their meaning: the TCP is the centre of the two
skin faces, with the same axes (`button_task.TCP_ROT`: z down into the panel,
y the jaw axis), and the command is a TCP position at that fixed orientation.
Needs MuJoCo Menagerie (`fr3_arm.menagerie_root`).

Left out: gravity (the robot compensates its own, and the scene has none, as
crisp_controllers_demos' simulated FR3; the button needs none either), any
motion of the hand (it stays closed), sensor noise.

The recorded orientation stays the constant `TCP_ROT6D`, as in
`button_task.py`, although the hand tilts under load (k_rot is finite): up to
~3 degrees while sliding, which lifts the TCP, midway between the skins, up to
0.25 mm above the panel. Otherwise the demonstrator's episodes match the
spring's: on 50 setups at 200, 400 and 800 N/m every one clicks and slides,
the click within a frame. Tests: tests/test_sim_fr3_button_task.py.
"""

from __future__ import annotations

import numpy as np

from crisp_gym.sim import button_task as bt
from crisp_gym.sim.fr3_arm import HAND, FR3Arm, attach_fr3
from crisp_gym.sim.fr3_arm import menagerie_root as menagerie_root  # re-exported

FINGERTIP_Z = 0.1124  # m, the lowest point of the closed fingertips in the hand frame
SKIN_BACKING = 0.001  # m, the skin's carrier between fingertip and taxels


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

    scene = mujoco.MjSpec.from_string(scene_xml(cfg, params))
    attach_fr3(scene)
    _add_skins(mujoco, scene.body(f"{HAND}hand"), cfg)
    return scene.compile()


class FR3Sim(FR3Arm):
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
        self._init_arm(cfg.stiffness)
        self.button_q = int(m.joint("button").qposadr[0])
        self.tcp_body = int(m.body(f"{HAND}hand").id)
        self.skin_geoms = np.flatnonzero(
            (m.geom_bodyid == self.tcp_body) & (m.geom_type == self.mj.mjtGeom.mjGEOM_SPHERE)
        )
        self.spring = bt.button_spring(params)
        # the closed hand: each finger open by half the gap between the fingertips
        act = m.actuator(f"{HAND}actuator8")
        self.finger_ctrl = (cfg.pad_gap / 2) * -act.biasprm[1] / act.gainprm[0]
        self.start_q = self.solve_ik(np.asarray(params.start, float), bt.TCP_ROT)
        self.reset()

    # ---- what the recorder and the viewer read, as button_task._Sim ----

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

    def reset(self) -> None:
        """Back to the start of the episode: the TCP at `params.start`, at rest, the hand closed."""
        m, d, mj = self.model, self.data, self.mj
        mj.mj_resetData(m, d)
        self._reset_arm(self.start_q)
        d.qpos[self.finger_q] = self.cfg.pad_gap / 2
        d.ctrl[m.actuator(f"{HAND}actuator8").id] = self.finger_ctrl
        mj.mj_forward(m, d)
