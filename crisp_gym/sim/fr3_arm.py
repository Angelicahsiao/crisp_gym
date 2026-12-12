r"""The FR3 and the Franka Hand under a Cartesian impedance controller, for the simulated tasks.

What it is: the part `fr3_button_task.py` (press a button) and
`fr3_pick_place.py` (pick a box and set it down) share. `attach_fr3` puts
MuJoCo Menagerie's FR3 (`franka_fr3/fr3.xml`) with the Franka Hand
(`franka_emika_panda/hand.xml`) into a scene; `FR3Arm` drives it in torque
with a Cartesian impedance controller at every physics step (1.04 ms; the
real one runs at 1 kHz) with the bring-up's settings (crisp_controllers_demos
config/fr3/controllers.yaml, and crisp_controllers' defaults for what that
file does not set):
  * stiffness k_pos (the task's K, 400 N/m on the robot) on x, y and z, and
    k_rot = 30 Nm/rad; damping 2·√k for each;
  * Coriolis compensation; no friction compensation in the controller
    (use_friction: false; the robot compensates its own, below);
  * a nullspace spring of 2 Nm/rad (damping 2·√2) toward the start posture,
    through the kinematic projector;
  * the pose error clipped at 0.1 m per axis, the torque changed by at most
    0.5 Nm per step and held within the FR3's limits (87 Nm joints 1-4,
    12 Nm joints 5-7).
The orientation target is always `button_task.TCP_ROT` (z down, y the jaw
axis); the hand frame has that orientation, so a TCP-frame offset (x, y, z) is
(x, y, z) in the hand frame.

Gravity is not the controller's: the FR3 compensates its own weight and the
hand's, and adds that torque to the commanded one OUTSIDE the controller's
rate and torque limits (libfranka's torques are "without gravity"). Here
MuJoCo's gravity compensation (`gravcomp`) on the arm's and the hand's bodies
does that; a held object is a load it does not know about, as on the robot.
In a scene without gravity (the button task) it is zero.

The arm's joint friction (Menagerie's frictionloss, 0.25-1.1 Nm) is left out:
in torque mode the FR3 compensates it itself, as it does gravity (libfranka's
`franka::Torques` are "desired joint-level torques without gravity and
friction"). Left in, it holds the TCP up to ~25 mm behind the command at
400 N/m. Menagerie's joint damping and rotor inertia (armature) stay.

Needs MuJoCo Menagerie (Apache 2.0): the folder named by $MUJOCO_MENAGERIE,
else `mujoco_menagerie` beside this clone, as the training setup expects
`../lerobot`. Only two of its folders are needed:

    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/google-deepmind/mujoco_menagerie.git
    cd mujoco_menagerie && git sparse-checkout set franka_fr3 franka_emika_panda

Left out: the controller's input filters (EMA 0.5 on q, dq and the torque),
sensor noise. Tests: tests/test_sim_fr3_button_task.py,
tests/test_sim_fr3_pick_place.py.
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


def attach_fr3(scene: object) -> None:
    """Put the FR3 (names `arm/...`) with the Franka Hand (`hand/...`) into a scene spec.

    The arm's actuators and keyframes are removed (the controller applies the
    joint torques itself), and so is its joint friction; the arm's and the
    hand's bodies are gravity-compensated (see the module docstring). The hand
    keeps its finger actuator `hand/actuator8`.
    """
    import mujoco

    root = menagerie_root()
    arm = mujoco.MjSpec.from_file(str(root / "franka_fr3" / "fr3.xml"))
    for actuator in list(arm.actuators):
        arm.delete(actuator)
    for key in list(arm.keys):
        arm.delete(key)
    for joint in arm.joints:
        joint.frictionloss = 0.0
    hand = mujoco.MjSpec.from_file(str(root / "franka_emika_panda" / "hand.xml"))
    for body in [*arm.bodies, *hand.bodies]:
        body.gravcomp = 1.0
    frame = scene.worldbody.add_frame(pos=list(BASE_POS))
    frame.attach_body(arm.body("base"), ARM, "")
    scene.site(f"{ARM}attachment_site").attach_body(hand.body("hand"), HAND, "")


def _rotation_error(mj: object, target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """The rotation vector (world frame) that turns `current` into `target`, rad."""
    q_target, q_current, error = np.zeros(4), np.zeros(4), np.zeros(3)
    mj.mju_mat2Quat(q_target, target.ravel())
    mj.mju_mat2Quat(q_current, current.ravel())
    mj.mju_subQuat(error, q_target, q_current)  # in the current frame
    return current @ error


class FR3Arm:
    """The arm under the impedance controller; a task's simulation derives from it.

    The task builds `self.model` (with `attach_fr3` and a site named `tcp`),
    `self.data` and `self.mj`, then calls `_init_arm(stiffness)`.
    """

    def _init_arm(self, stiffness: float) -> None:
        """Find the arm's joints and the TCP, and set the controller's gains."""
        m = self.model
        self.arm_q = np.array([int(m.joint(j).qposadr[0]) for j in ARM_JOINTS])
        self.arm_v = np.array([int(m.joint(j).dofadr[0]) for j in ARM_JOINTS])
        self.arm_range = np.array([m.joint(j).range for j in ARM_JOINTS])
        self.finger_q = [int(m.joint(f"{HAND}finger_joint{i}").qposadr[0]) for i in (1, 2)]
        self.tcp_site = int(m.site("tcp").id)
        self.k_pos, self.k_rot = stiffness, K_ROT
        self.d_pos, self.d_rot = 2 * np.sqrt(self.k_pos), 2 * np.sqrt(self.k_rot)
        self.k_ns, self.d_ns = NULLSPACE_STIFFNESS, 2 * np.sqrt(NULLSPACE_STIFFNESS)

    def tcp(self) -> np.ndarray:
        """The TCP position, world frame, m."""
        return np.array(self.data.site_xpos[self.tcp_site], dtype=np.float64)

    def tcp_velocity(self) -> np.ndarray:
        """The TCP's linear velocity, world frame, m/s."""
        return self._jacobian()[:3] @ self.data.qvel[self.arm_v]

    def tcp_rot(self) -> np.ndarray:
        """The TCP orientation, its axes as columns (TCP_ROT while it holds)."""
        return np.array(self.data.site_xmat[self.tcp_site], dtype=np.float64).reshape(3, 3)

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

    def _reset_arm(self, q: np.ndarray) -> None:
        """The arm at rest at `q`, the nullspace spring pulling toward it, no torque yet."""
        self.data.qpos[self.arm_q] = q
        self.nullspace_q = np.array(q, dtype=np.float64)
        self.tau = np.zeros(len(ARM_JOINTS))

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
        # Coriolis: the bias force without gravity, which MuJoCo's gravcomp takes care of
        coriolis = d.qfrc_bias[self.arm_v] - d.qfrc_gravcomp[self.arm_v]
        tau = jac.T @ wrench + tau_ns + coriolis
        tau = np.clip(tau, self.tau - MAX_DELTA_TAU, self.tau + MAX_DELTA_TAU)
        return np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)

    def step(self, command: np.ndarray) -> None:
        """One physics step with the controller pulling the TCP toward `command`."""
        m, d = self.model, self.data
        self.mj.mj_step1(m, d)  # positions and velocities: what the controller reads
        self.tau = self.control(command)
        d.qfrc_applied[self.arm_v] = self.tau
        self.mj.mj_step2(m, d)
