"""Limits applied to a Cartesian target before it is sent to the controller.

Three guards, each configured per env YAML and off unless set:

  * the WORKSPACE BOX (`min_x` ... `max_z`): every commanded TCP position is
    clipped into it, in metres, in the robot base frame;
  * the STEP LIMIT (`max_target_step_m`, `max_target_step_deg`): a new target
    may move at most this far from the PREVIOUS TARGET in one `env.step`. At a
    15 Hz loop, 0.03 m and 5 deg per step are 0.45 m/s and 75 deg/s;
  * the PUSH CAP (`max_push_lead_m`): a target may lead the MEASURED TCP by at
    most this far along the fingertips (the measured TCP's z). Under impedance
    control that lead is what pushes: on `franka_electricbox` the push along
    the fingertips rises about 260 N/m with it (RUN_SHEETS sheet 27), and
    sheet 31 converts a force into a lead. A longer lead is pulled back along
    the fingertips only; sideways and backwards stay as asked.

The step limit is measured against the previous target, not the measured pose,
on purpose: under impedance control the target runs ahead of the arm (that gap
is the contact force), and a limit on target-minus-measured would cap the very
quantity the command-action work records. A limit on target-to-target is a
limit on how fast the command itself may move. The push cap is that other
limit, deliberately: it caps the push a model may ask for, so it is set only in
the deploy env YAMLs, and recordings stay uncapped (ROADMAP F3).

Pure numpy + scipy, so it is testable without ROS.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


def workspace_box(
    min_x: float | None = None,
    min_y: float | None = None,
    min_z: float | None = None,
    max_x: float | None = None,
    max_y: float | None = None,
    max_z: float | None = None,
) -> dict[str, np.ndarray]:
    """Lower and upper corners of the workspace box; None = unbounded.

    A bound of 0.0 is a real bound. (It used to be read with `value or inf`,
    which turns 0.0 into "no bound".)
    """

    def bound(value: float | None, unbounded: float) -> float:
        return unbounded if value is None else float(value)

    inf = float("inf")
    return {
        "lower": np.array([bound(min_x, -inf), bound(min_y, -inf), bound(min_z, -inf)]),
        "upper": np.array([bound(max_x, inf), bound(max_y, inf), bound(max_z, inf)]),
    }


def limit_target_step(
    prev_position: np.ndarray,
    prev_orientation: Rotation,
    position: np.ndarray,
    orientation: Rotation,
    max_step_m: float | None = None,
    max_step_deg: float | None = None,
) -> tuple[np.ndarray, Rotation, bool, bool]:
    """Shorten a target that moves too far from the previous one.

    Translation and rotation are limited independently. A step that is too
    long keeps its direction and is cut to the limit: for the translation along
    the straight line, for the rotation along the shortest rotation between
    the two orientations.

    Returns:
        (position, orientation, translation_was_cut, rotation_was_cut)
    """
    prev_position = np.asarray(prev_position, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    cut_translation = cut_rotation = False

    if max_step_m is not None:
        delta = position - prev_position
        length = float(np.linalg.norm(delta))
        if length > max_step_m:
            position = prev_position + delta * (max_step_m / length)
            cut_translation = True

    if max_step_deg is not None:
        delta_rot = (orientation * prev_orientation.inv()).as_rotvec()
        angle = float(np.linalg.norm(delta_rot))
        limit = np.radians(max_step_deg)
        if angle > limit:
            orientation = Rotation.from_rotvec(delta_rot * (limit / angle)) * prev_orientation
            cut_rotation = True

    return position, orientation, cut_translation, cut_rotation


def limit_push_lead(
    measured_position: np.ndarray,
    measured_orientation: Rotation,
    position: np.ndarray,
    max_lead_m: float | None = None,
) -> tuple[np.ndarray, float]:
    """Pull a target back that leads the measured TCP too far along the fingertips.

    The lead is (target - measured) along the measured TCP's z axis, where the
    fingertips point. Over `max_lead_m`, the target moves back along that axis
    until the lead is exactly `max_lead_m`; its other components, and a target
    behind the fingertips, stay as asked. None = no cap.

    Returns:
        (position, the lead asked for in metres, before the cap)
    """
    position = np.asarray(position, dtype=np.float64)
    z = measured_orientation.as_matrix()[:, 2]
    lead = float((position - np.asarray(measured_position, dtype=np.float64)) @ z)
    if max_lead_m is not None and lead > max_lead_m:
        position = position - (lead - max_lead_m) * z
    return position, lead


class PushLeadCap:
    """The push cap as an env runs it: `max_push_lead_m`, and what it did this episode.

    Calling it with a target position and the robot returns the position with
    its lead along the fingertips held to the cap. It reads
    `robot.end_effector_pose` (the measured TCP) only when the cap is on.
    `cuts` counts the steps it shortened this episode, `steps` those it saw;
    the first cut of an episode logs a warning, and `reset()` (each env.reset)
    logs how often it acted in the episode before, if at all.
    """

    def __init__(self, max_lead_m: float | None = None) -> None:
        """Hold the cap in metres; None leaves every target as it is."""
        if max_lead_m is not None and not max_lead_m > 0:
            raise ValueError(
                f"max_push_lead_m {max_lead_m}: give a positive lead in metres, or null for none"
            )
        self.max_lead_m = None if max_lead_m is None else float(max_lead_m)
        self.cuts = 0
        self.steps = 0

    def reset(self) -> None:
        """Start a new episode, saying first how often the cap acted in the last one."""
        if self.cuts:
            logger.warning(
                "Push cap acted in %d of %d steps of the last episode (the cap: %.0f mm along "
                "the fingertips).",
                self.cuts,
                self.steps,
                self.max_lead_m * 1e3,
            )
        self.cuts = 0
        self.steps = 0

    def __call__(self, position: np.ndarray, robot: Any) -> np.ndarray:
        """The target position with its lead over the measured fingertips held to the cap."""
        if self.max_lead_m is None:
            return position
        measured = robot.end_effector_pose
        self.steps += 1
        capped, lead = limit_push_lead(
            measured.position, measured.orientation, position, self.max_lead_m
        )
        if lead > self.max_lead_m:
            self.cuts += 1
            if self.cuts == 1:
                logger.warning(
                    "Push cap acted (first time this episode): the command led the arm by "
                    "%.1f mm along the fingertips; the cap is %.0f mm. Repeated cuts mean the "
                    "model is pushing at the cap.",
                    lead * 1e3,
                    self.max_lead_m * 1e3,
                )
        return capped
