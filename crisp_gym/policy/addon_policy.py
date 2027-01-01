"""GR00T with the add-on on top, as the robot runs them (ROADMAP F8, step 4).

What it is: the policy `addon_policy` of deploy_policy.py. GR00T drives as
relative_lerobot_policy.py has it, and never gets a sensor. Each of its
targets passes the add-on (scripts/addon_run.py) on the way to the arm, which
sees the wrist picture, both skins, the arm's pose and GR00T's next targets,
and says where the target's place goes: nothing changed on the way, a slow
move on in front of the latch, a push that stays, sideways and back in the
door's pull. The orientation and the gripper stay GR00T's. Whoever drives, the
command never leads the fingertips by more than the add-on's cap. With `watch`
GR00T drives alone and the add-on only says what it would do. Every frame is a
row of a CSV (scripts/addon_log.py).
Runs on: the robot PC.
Imports: numpy and relative_lerobot_policy.py; the add-on's modules, and torch
for its networks, only when a policy is made; no ROS.
Tested by: tests/test_addon_policy.py.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from crisp_gym.policy.policy import Policy, register_policy
from crisp_gym.policy.relative_lerobot_policy import RelativeLerobotPolicy

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from types import ModuleType

    from crisp_gym.envs.manipulator_env import ManipulatorBaseEnv

logger = logging.getLogger(__name__)

SENSOR = "observation.state.sensors_"  # the env's key of a sensor, before its name
STOPPED_S = 0.3  # a camera or a skin whose last message is older has stopped


def _scripts() -> tuple[ModuleType, ModuleType]:
    """addon_run.py and addon_log.py, from the scripts folder."""
    folder = str(Path(__file__).resolve().parents[1] / "scripts")
    if folder not in sys.path:
        sys.path.append(folder)
    import addon_log
    import addon_run

    return addon_run, addon_log


class _Seat:
    """The env as GR00T's policy gets it: no sensor in it, and its targets go to the add-on."""

    def __init__(self, env: ManipulatorBaseEnv, take: Callable[[np.ndarray], None]) -> None:
        self.env, self._take = env, take
        self.obs: dict[str, Any] = {}  # the newest observation, all of it
        self.at = 0.0  # when it was read

    def __getattr__(self, name: str) -> Any:
        """The rest is the env's own."""
        return getattr(self.env, name)

    def look(self) -> dict[str, Any]:
        """Read a new observation."""
        self.at = time.monotonic()
        self.obs = self.env.get_obs()
        return self.obs

    def get_obs(self) -> dict[str, Any]:
        return {k: v for k, v in self.look().items() if not k.startswith(SENSOR)}

    def step(self, action: np.ndarray, block: bool = False) -> None:
        self._take(action)


class _Groot(RelativeLerobotPolicy):
    """GR00T's policy, which also tells where it wants to go next."""

    def targets(self, ahead: Sequence[int]) -> np.ndarray:
        """Its targets for this frame (0) and later ones: [len(ahead), 3], m, base frame.

        At a chunk's end its last one again. To be asked while it steps.
        """
        now, last = self._chunk_idx - 1, len(self._chunk) - 1
        logs, self._log_actions = self._log_actions, False  # these are not sent
        try:
            rows = [self._to_env_action(self._chunk[min(now + k, last)]) for k in ahead]
        finally:
            self._log_actions = logs
        return np.array(rows, dtype=float)[:, :3]


class _Streams:
    """Which stream has stopped? The env hands a stream's last message out again and again."""

    def __init__(self) -> None:
        self._last: dict[str, tuple[Any, float]] = {}

    def stopped(self, obs: Mapping[str, Any], keys: Sequence[str], now: float) -> list[str]:
        """Those of `keys` that have brought no new message for STOPPED_S."""
        for k in keys:
            if k not in self._last or self._last[k][0] is not obs[k]:
                self._last[k] = obs[k], now
        return [k for k in keys if now - self._last[k][1] >= STOPPED_S]


@register_policy("addon_policy")
class AddonPolicy(Policy):
    """GR00T drives, the add-on helps at the latch.

    Args:
        env: Manipulator env with the wrist camera and both skins, set as
            relative_lerobot_policy.py wants it.
        pretrained_path: GR00T's checkpoint, trained without the skins.
        addon: The folder train_addon.py --output wrote.
        watch: GR00T drives alone, the add-on only says what it would do.
        log_dir: Where every run makes a folder for its CSVs.
        skins: The env's names of the left and the right skin.
        torques: The env's name of the joints' external torques; they give the
            log the push in newtons. An env without them leaves it blank.
        controller: What the cartesian controller's settings have to be, by
            name; read before every episode. None: no check.
        threads: CPU threads for the add-on's networks.
        **groot: Everything else is relative_lerobot_policy's.
    """

    def __init__(
        self,
        env: ManipulatorBaseEnv,
        pretrained_path: str,
        addon: str,
        watch: bool = False,
        log_dir: str = "outputs/addon_runs",
        skins: Sequence[str] = ("tactile_left", "tactile_right"),
        torques: str = "ext_torque",
        controller: dict[str, Any] | None = None,
        threads: int = 2,
        **groot: Any,
    ) -> None:
        """Read the add-on, hold it against the env, then start GR00T."""
        on, al = _scripts()
        push, eyes, rule, meta = on.restore(Path(addon), device="cpu", threads=threads)
        self.run = on.Run(push, eyes, rule, meta)
        self.env, self.watch, self.controller = env, bool(watch), dict(controller or {})
        self.camera, self.torques = meta["camera"], SENSOR + torques
        self.skins = [SENSOR + name for name in skins]
        self.ahead, self.frame_s = on.tc.PLAN, 1.0 / rule.fps
        self.seat = _Seat(env, self._take)
        env.wait_until_ready()
        self._check_env(self.seat.look())
        self.groot = _Groot(env=self.seat, pretrained_path=pretrained_path, **groot)
        self.force = al.Force()
        about = {"addon": str(addon), "planner": str(pretrained_path), "watch": self.watch}
        self.log = al.Log(log_dir, {**about, "rule": asdict(rule), "controller": self.controller})
        logger.info("The add-on's log of this run: %s", self.log.folder)
        self._begin()

    def make_data_fn(self) -> Callable[[], tuple[dict[str, Any], np.ndarray | None]]:
        """One frame: the whole observation the add-on saw, and the command that went out."""
        frame = self.groot.make_data_fn()

        def _fn() -> tuple[dict[str, Any], np.ndarray | None]:
            self._sent = None
            frame()
            return self.seat.obs, self._sent

        return _fn

    def reset(self) -> None:
        """A new episode, for both; refused if the controller is not set as it has to be."""
        self._check_controller()
        self.groot.reset()
        self.run.reset()
        self.force.reset()
        self.log.episode()
        self._begin()

    def shutdown(self) -> None:
        """Close the log and stop GR00T's worker."""
        self.log.close()
        self.groot.shutdown()

    # ---- before the arm moves ----

    def _begin(self) -> None:
        """Nothing known yet of an episode."""
        self._streams = _Streams()
        self._failed = self._warned = False
        self._sent: np.ndarray | None = None  # this frame's command
        self._asked: np.ndarray | None = None  # where the add-on last wanted it

    def _check_env(self, obs: Mapping[str, Any]) -> None:
        """Refuse an env without the camera or the skins the add-on learned from."""
        if self.camera not in obs:
            there = [k for k in obs if k.startswith("observation.images.")]
            raise ValueError(f"the add-on reads the camera {self.camera}, the env has {there}")
        for key in self.skins:
            if key not in obs:
                there = sorted(k.removeprefix(SENSOR) for k in obs if k.startswith(SENSOR))
                raise ValueError(
                    f"the env config has no sensor {key.removeprefix(SENSOR)} for the add-on's"
                    f" skins (`skins`); it has: {', '.join(there) or 'none'}"
                )
        self.run.check(obs[self.camera], [obs[k] for k in self.skins])

    def _check_controller(self) -> None:
        """Refuse a controller that pushes harder per mm than the one the cap was measured on."""
        if not self.controller:
            return
        client = self.env.robot.cartesian_controller_parameters_client
        try:
            found = client.get_parameters(list(self.controller))
        except Exception as e:  # noqa: BLE001 - not read is not checked, whatever the reason
            raise RuntimeError(f"cannot read the cartesian controller's settings: {e}") from e
        wrong = [
            f"{name} is {is_}, not {want}"
            for (name, want), is_ in zip(self.controller.items(), found, strict=True)
            if is_ != want
        ]
        if wrong:
            raise ValueError(
                f"the cartesian controller is set otherwise than for the push cap's measurement:"
                f" {'; '.join(wrong)} (`controller` in the policy config, RUN_SHEETS sheet 39)"
            )

    # ---- every frame ----

    def _take(self, action: np.ndarray) -> None:
        """A target of GR00T's: ask the add-on, and send it on with its place changed or not."""
        if time.monotonic() - self.seat.at > self.frame_s / 2:  # GR00T thought meanwhile
            self.seat.look()
        obs = self.seat.obs
        pose = self.env.robot.end_effector_pose
        pos, rot = np.asarray(pose.position, dtype=float), pose.orientation.as_matrix()
        began = time.perf_counter()
        told = None if self._failed else self._ask(obs, pos, rot)
        ms = 1e3 * (time.perf_counter() - began)
        drives = self._drives(obs, told)
        place = self.run.alone(pos, rot, np.asarray(action[:3], dtype=float))
        if drives == "add-on":
            place = told["command"]
        sent = np.array(action)
        sent[:3] = place
        self.env.step(sent, block=False)
        self._sent = sent
        now = {"t": self.seat.at, "ms": ms, "pos": pos, "rot": rot, "sent": place}
        self.log.frame(told, drives=drives, push_n=self._push(obs, pos, rot), **now)

    def _ask(self, obs: Mapping[str, Any], pos: np.ndarray, rot: np.ndarray) -> dict | None:
        """What the add-on says; None once it failed: then it is off for the episode."""
        try:
            last = self._asked if self.watch else None  # as if its own had been sent
            if last is None:
                last = np.asarray(self.env.robot.target_pose.position, dtype=float)
            skins, plan = [obs[k] for k in self.skins], self.groot.targets(self.ahead)
            told = self.run.step(obs[self.camera], skins, pos, rot, plan, last)
            if not np.isfinite(told["command"]).all():
                raise ValueError(f"its command is no place: {told['command']}")
        except Exception:
            logger.exception("The add-on failed; GR00T drives alone until the next episode")
            self._failed = True
            return None
        self._asked = told["command"]
        return told

    def _drives(self, obs: Mapping[str, Any], told: dict | None) -> str:
        """Whose place goes out now, in the log's words (addon_log.DRIVES)."""
        stopped = self._streams.stopped(obs, [self.camera, *self.skins], self.seat.at)
        if stopped and not self._warned:
            logger.warning("No new message of %s: nothing is added meanwhile", ", ".join(stopped))
            self._warned = True
        if told is None:
            return "off"
        if stopped:
            return "blind"
        return "watch" if self.watch else "add-on"

    def _push(self, obs: Mapping[str, Any], pos: np.ndarray, rot: np.ndarray) -> float | None:
        """How hard the arm pushes along the fingertips, N, for the log; None if unknown."""
        if self.torques not in obs:
            return None
        try:
            return self.force.step(self.env.robot.joint_values, obs[self.torques], pos, rot)
        except RuntimeError:  # no joint positions yet
            return None
