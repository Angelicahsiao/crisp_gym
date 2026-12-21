r"""Simulated FR3 pick-and-place demonstrations, previewed or written as a LeRobot dataset.

What it is: the dataset writer of crisp_gym/sim/fr3_pick_place.py. `--preview`
runs one demonstration and prints what it shows; with `--root` it writes a
dataset whose columns, names and `meta/record_config.json` follow a real
Franka recording (umi_robot_full_record.yaml), so the audit, the command copy
(swap_action_offline.py) and the training launchers run on it unchanged. One
dataset holds one stiffness.

UMI-style: the action is the TCP pose and the hand's opening MEASURED one frame
later (the recorder's `next_tcp_pose`), which is all a handheld UMI can record.
The commanded pose and opening sit beside it, in `extra.target_cartesian` and
`extra.gripper_target`; the command copy takes both:

    python crisp_gym/scripts/swap_action_offline.py --input <root> --output <copy> \
        --gripper-source extra.gripper_target

Holding a box, the measured opening stops at the box (its width plus the two
inner skins) while the command goes on to closed, and only that gap squeezes:
a measured label does not show it.

Runs on any machine with mujoco and MuJoCo Menagerie; writing also needs
lerobot (0.4.4 or newer). Imports numpy, mujoco (through fr3_pick_place),
crisp_gym.record.record_config (numpy and yaml only) and, only when writing,
lerobot. Tests: tests/test_sim_pick_place_dataset.py.

    python crisp_gym/sim/pick_place_dataset.py --preview --stiffness 400
    python crisp_gym/sim/pick_place_dataset.py --root /workspace/datasets/sim_pick_place_k400/lerobot \
        --stiffness 400 --episodes 200 --seed 0

What differs from robot data, on purpose:
  * No camera. The box's centre and size and the target's centre, in the TCP
    frame, are in `observation.state` after the gripper (ROADMAP D-10) and
    again as `observation.environment_state` (lerobot's diffusion refuses to
    train with neither an image nor an environment state).
  * The gripper is a Franka Hand: `device_max_width` 0.08 m; the shared scale
    `reference_width` is the robot's 0.09 m, so the column is width / 0.09.
  * No joints or joint torques. Columns the robot cannot have: the tip skins
    (`extra.tactile.tip_left`, `.tip_right`; the inner skins are the robot's
    `extra.tactile.left`, `.right`), the true force on each skin
    (`extra.contact_force`, 4 x 3, world frame: inner left, inner right, tip
    left, tip right) and the box's pose (`extra.box_pose`, world, rot6d).
  * `meta/sim_config.json` holds the stiffness, the seed and every episode's
    parameters, so a dataset can be regenerated exactly. Demonstrations that
    fail are skipped and listed there.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from crisp_gym.record.record_config import ActionConfig, ObsFieldConfig, RecordConfig
from crisp_gym.sim import fr3_pick_place as pp
from crisp_gym.util.rot6d import rot6d_to_mat

ROBOT_TYPE = "sim_fr3_pick_place"
CONTRACT_NAME = "sim_pick_place_task"
TASK = "pick up the box and put it on the green square"
REFERENCE_WIDTH = 0.09  # m, the recording contract's shared gripper scale (HANDOFF §1.5)
DEVICE_MAX_WIDTH = 0.08  # m, the Franka Hand's stroke
_GRIPPER = {"reference_width": REFERENCE_WIDTH, "device_max_width": DEVICE_MAX_WIDTH}
# the inputs a camera would give, after the gripper in observation.state
STATE_EXTRAS = ("box_in_tcp", "box_size", "target_in_tcp")
# extra observations: key -> (source label, shape); the labels only document
# where a column comes from, they are not record sources
_SIM_EXTRAS = {
    "extra.tactile.left": ("sim.taxels_inner_left", [pp.NX * pp.NY]),
    "extra.tactile.right": ("sim.taxels_inner_right", [pp.NX * pp.NY]),
    "extra.tactile.tip_left": ("sim.taxels_tip_left", [pp.NX * pp.NY]),
    "extra.tactile.tip_right": ("sim.taxels_tip_right", [pp.NX * pp.NY]),
    "extra.contact_force": ("sim.skin_forces", [3 * len(pp.SKINS)]),
    "extra.box_pose": ("sim.box_pose", [9]),
}
_SKIN_KEYS = {
    "extra.tactile.left": "inner_left",
    "extra.tactile.right": "inner_right",
    "extra.tactile.tip_left": "tip_left",
    "extra.tactile.tip_right": "tip_right",
}


def record_contract(cfg: pp.PickPlaceConfig) -> RecordConfig:
    """The data contract of a simulated dataset, in the recorder's own terms."""
    pose = {"representation": "rotation_6d"}
    observations = [
        ObsFieldConfig("observation.state.cartesian", "robot.tcp_pose", dict(pose)),
        ObsFieldConfig("observation.state.gripper", "gripper.width_normalized", dict(_GRIPPER)),
        *(
            ObsFieldConfig(f"observation.state.{name}", f"sim.{name}", shape=[3])
            for name in STATE_EXTRAS
        ),
        ObsFieldConfig("extra.target_cartesian", "robot.target_pose", dict(pose), None, False),
        ObsFieldConfig(
            "extra.gripper_target", "gripper.target_width_normalized", dict(_GRIPPER), None, False
        ),
    ]
    for key, (source, shape) in _SIM_EXTRAS.items():
        observations.append(ObsFieldConfig(key, source, shape=list(shape), include_in_state=False))
    action = ActionConfig(
        definition="next_tcp_pose", lookahead=1, include_gripper=True, gripper_params=dict(_GRIPPER)
    )
    return RecordConfig(
        observations=observations,
        action=action,
        rate_hz=pp.RATE_HZ,
        name=CONTRACT_NAME,
        robot_type=ROBOT_TYPE,
    )


def dataset_features(cfg: pp.PickPlaceConfig) -> dict[str, dict]:
    """The LeRobot feature schema: the contract's, plus the environment state for diffusion."""
    features = record_contract(cfg).to_features(use_video=False)
    features["observation.environment_state"] = {
        "dtype": "float32",
        "shape": (3 * len(STATE_EXTRAS),),
        "names": [f"{name}_{i}" for name in STATE_EXTRAS for i in range(3)],
    }
    return features


def episode_rng(seed: int, index: int) -> np.random.Generator:
    """The random stream of one episode: the same (seed, index) gives the same demonstration."""
    return np.random.default_rng([seed, index])


def scene_in_tcp(
    tcp: np.ndarray,
    rot6d: np.ndarray,
    box: np.ndarray,
    box_half: tuple[float, float, float],
    target_xy: tuple[float, float],
) -> dict[str, np.ndarray]:
    """What a camera would give, for one frame or a stack of them: the `STATE_EXTRAS`.

    `tcp` [..., 3] and `rot6d` [..., 6] (its rows convention) are the TCP's
    pose, `box` [..., 3] the box's centre, all in the world. The target is
    the centre of the green square, on the table's top (z = 0).
    """
    tcp, box = np.asarray(tcp, dtype=np.float64), np.asarray(box, dtype=np.float64)
    rot = rot6d_to_mat(np.asarray(rot6d, dtype=np.float64))  # columns: the TCP's axes
    target = np.broadcast_to(np.array([*target_xy, 0.0]), tcp.shape)

    def to_tcp(point: np.ndarray) -> np.ndarray:  # R^T (point - tcp), per frame
        return np.einsum("...ji,...j->...i", rot, point - tcp)

    return {
        "box_in_tcp": to_tcp(box),
        "box_size": np.broadcast_to(2.0 * np.asarray(box_half), tcp.shape).copy(),
        "target_in_tcp": to_tcp(target),
    }


def gripper_normalized(width_m: np.ndarray) -> np.ndarray:
    """An opening in m, in the dataset's units: width / reference_width, clipped to [0, 1]."""
    return np.clip(np.asarray(width_m, dtype=np.float64) / REFERENCE_WIDTH, 0.0, 1.0)


def to_columns(episode: pp.Episode) -> dict[str, np.ndarray]:
    """The dataset's columns from one episode's record; the last frame only gives an action."""
    r, p = episode.record, episode.params
    n = len(r["tcp"])
    if n < 2:
        raise ValueError("an episode needs at least two frames: one to keep and one for its action")
    pose = np.concatenate([r["tcp"], r["tcp_rot6d"]], axis=1)
    gripper = gripper_normalized(r["width"])
    scene = scene_in_tcp(r["tcp"], r["tcp_rot6d"], r["box"], p.box_half, p.target_xy)
    state = np.concatenate([pose, gripper, *(scene[name] for name in STATE_EXTRAS)], axis=1)
    command = np.concatenate([r["command"], np.broadcast_to(pp.bt.TCP_ROT6D, (n, 6))], axis=1)
    columns = {
        "observation.state.cartesian": pose[:-1],
        "observation.state.gripper": gripper[:-1],
        **{f"observation.state.{name}": scene[name][:-1] for name in STATE_EXTRAS},
        "observation.state": state[:-1],
        "observation.environment_state": state[:-1, 10:],
        "action": np.concatenate([pose[1:], gripper[1:]], axis=1),
        "extra.target_cartesian": command[:-1],
        "extra.gripper_target": gripper_normalized(r["width_command"])[:-1],
        **{key: r[f"skin.{name}"][:-1] for key, name in _SKIN_KEYS.items()},
        "extra.contact_force": np.concatenate([r[f"force.{s}"] for s in pp.SKINS], axis=1)[:-1],
        "extra.box_pose": np.concatenate([r["box"], r["box_rot6d"]], axis=1)[:-1],
    }
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in columns.items()}


def sim_config(cfg: pp.PickPlaceConfig, seed: int, kept: list, skipped: list) -> dict:
    """What meta/sim_config.json records about how the dataset was made."""
    return {
        "simulator": "crisp_gym/sim/fr3_pick_place.py",
        "stiffness": cfg.stiffness,
        "config": asdict(cfg),
        "seed": seed,
        "rate_hz": pp.RATE_HZ,
        "physics_steps_per_frame": pp.STEPS_PER_FRAME,
        "gripper": dict(_GRIPPER),
        "task": TASK,
        "episodes": kept,
        "skipped_failed": skipped,
    }


def write_dataset(
    root: Path,
    repo_id: str,
    cfg: pp.PickPlaceConfig,
    n_episodes: int,
    seed: int,
    log: Callable[[str], None] = print,
) -> dict:
    """Simulate `n_episodes` demonstrations that place the box and write them under `root`."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if root.exists():
        raise FileExistsError(f"{root} exists; choose a new --root or delete it first")
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=int(pp.RATE_HZ),
        features=dataset_features(cfg),
        root=root,
        robot_type=ROBOT_TYPE,
        use_videos=False,
    )
    # lerobot >= 0.5 takes the task as an argument, older versions as a frame key
    task_argument = "task" in inspect.signature(dataset.add_frame).parameters
    kept, skipped, index = [], [], 0
    while len(kept) < n_episodes:
        if index >= 2 * n_episodes + 10:
            raise RuntimeError(f"{len(skipped)} demonstrations failed; stopping")
        params = pp.sample_params(episode_rng(seed, index))
        episode = pp.run_episode(cfg, params)
        record = {"index": index, **asdict(params)}
        index += 1
        if not episode.success:
            skipped.append({**record, "notes": episode.notes})
            continue
        columns = to_columns(episode)
        frames = len(columns["action"])
        for t in range(frames):
            frame = {key: column[t] for key, column in columns.items()}
            if task_argument:
                dataset.add_frame(frame, task=TASK)
            else:
                dataset.add_frame({**frame, "task": TASK})
        dataset.save_episode()
        kept.append(
            {
                **record,
                "frames": frames,
                "place_error_m": episode.place_error_m,
                "tilt_deg": episode.tilt_deg,
            }
        )
        if len(kept) % 10 == 0 or len(kept) == n_episodes:
            log(f"{len(kept)}/{n_episodes} episodes written")
    if hasattr(dataset, "finalize"):
        dataset.finalize()
    meta = root / "meta"
    (meta / "record_config.json").write_text(
        json.dumps(record_contract(cfg).to_metadata(), indent=4)
    )
    (meta / "sim_config.json").write_text(
        json.dumps(sim_config(cfg, seed, kept, skipped), indent=2)
    )
    return {
        "episodes": len(kept),
        "frames": sum(e["frames"] for e in kept),
        "skipped": len(skipped),
    }


def summary(cfg: pp.PickPlaceConfig, episode: pp.Episode) -> str:
    """A few numbers that show what one demonstration did."""
    c, p = to_columns(episode), episode.params
    phases = np.array(episode.phases[:-1])
    held = np.isin(phases, ("lift", "hold_up", "carry"))
    hold_up = np.flatnonzero(phases == "hold_up")[-3:]
    size = 1e3 * 2 * np.asarray(p.box_half)
    measured = 1e3 * REFERENCE_WIDTH * np.median(c["observation.state.gripper"][held, 0])
    commanded = 1e3 * REFERENCE_WIDTH * np.median(c["extra.gripper_target"][held, 0])
    grip = np.median(c["extra.tactile.left"][held].sum(axis=1))
    sag = 1e3 * np.mean(
        c["extra.target_cartesian"][hold_up, 2] - c["observation.state.cartesian"][hold_up, 2]
    )
    lines = [
        f"{cfg.stiffness:g} N/m | box {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm, "
        f"{1e3 * p.box_mass:.0f} g | {len(phases)} frames, {len(phases) / pp.RATE_HZ:.1f} s",
        pp.result_line(episode).strip(),
        f"hand while holding: measured {measured:.1f} mm, commanded {commanded:.1f} mm "
        f"(a measured label keeps the first: no squeeze)",
        f"left inner skin while holding: {grip:.1f} N (grip force {cfg.grip_force:g} N)",
        f"held up, the TCP hangs {sag:.1f} mm below the command "
        f"(box weight / K = {1e3 * p.box_mass * 9.81 / cfg.stiffness:.1f} mm)",
    ]  # fmt: skip
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--preview", action="store_true", help="simulate one episode and print it")
    what.add_argument("--root", type=Path, help="dataset directory to create (must not exist)")
    p.add_argument("--repo-id", help="dataset name (default: from --root)")
    p.add_argument(
        "--stiffness", type=float, default=400.0, help="impedance k_pos, N/m (default 400)"
    )
    p.add_argument(
        "--grip-force", type=float, default=20.0, help="grasp force per finger, N (default 20)"
    )
    p.add_argument("--episodes", type=int, default=200, help="episodes to write (default 200)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    return p


def main(argv: list[str] | None = None) -> int:
    """Preview one demonstration, or write a dataset."""
    args = build_parser().parse_args(argv)
    cfg = pp.PickPlaceConfig(stiffness=args.stiffness, grip_force=args.grip_force)
    if args.preview:
        episode = pp.run_episode(cfg, pp.sample_params(episode_rng(args.seed, 0)))
        print(summary(cfg, episode))
        return 0 if episode.success else 1
    root = args.root
    repo_id = args.repo_id or (root.parent.name if root.name == "lerobot" else root.name)
    result = write_dataset(root, repo_id, cfg, args.episodes, args.seed)
    print(
        f"Done: {result['episodes']} episodes, {result['frames']} frames, "
        f"{result['skipped']} skipped (failed), at {args.stiffness:g} N/m -> {root}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
