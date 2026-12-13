r"""Run trained checkpoints on the FR3 pick-and-place task and count what they achieve.

What it is: the closed-loop test of models trained on pick_place_dataset.py's
data, as button_rollout.py is for the button. Each checkpoint plays the same
new setups (seed 2; the training data used seed 0 and the held-out data seed
1) for `--time-limit` seconds on the FR3 and the Franka Hand. The model side IS
the deploy code: `relative_lerobot_policy.inference_worker` loads the
checkpoint and converts every observation window as on the robot. Around it
this file plays the robot: every 1/15 s it builds the frame with the deploy
`build_obs_frame`, asks for a chunk when the last one is used up, composes each
action against the pose at observation time (`compose_relative_pose`), cuts it
with the deploy step limit (`limit_target_step`, 30 mm) and drives the arm to
it, moving the command over the frame. The last action dim is the hand's
opening in the dataset's units: `gripper_ref_to_device` turns it into the
Franka Hand's (0.08 m at 1), as on the robot. The orientation stays fixed, as
in the data.

`--replay measured` / `--replay command` play, in place of a model, the
demonstration of each setup's own LABEL back through the same path: what a
model that learned its label perfectly would command, open loop in time. They
show what the label alone can achieve, before any training.

Reported per source, and for the scripted demonstrator on the same setups: how
often both inner skins grasped the box (1 N each), it rose 40 mm, it was placed
at some moment after that (on the table, upright, released, within 15 mm of
the target), and it ended placed; the placement error at the end; the grip
while carried (the weaker inner skin, median); how far the box slid down in
the hand while carried; when it was first placed; how often it was touched or
moved again after that; boxes off the table. A model does not stop when the
box is placed (the demonstrations end there): one that comes back for it shows
as placed once but not at the end. The reasons for every failure at the end
are counted.

Runs on the GPU PC (or any machine with lerobot, torch, mujoco and MuJoCo
Menagerie); the replays need no lerobot. Imports numpy and mujoco; the deploy
helpers and scipy only when it runs. Tests: tests/test_sim_pick_place_rollout.py.

    python crisp_gym/sim/pick_place_rollout.py --replay measured --replay command
    python crisp_gym/sim/pick_place_rollout.py \
        --checkpoint outputs/train/sim_pp_dit_k400_measured/checkpoints/<step>/pretrained_model \
        --checkpoint outputs/train/sim_pp_dit_k400_command/checkpoints/<step>/pretrained_model \
        --out outputs/sim_pp_rollouts_k400.json --video outputs/sim_pp_rollouts_k400.webm

Only observation.state, the task text and images reach the model: the deploy
path drops `observation.environment_state`, so this serves `multi_task_dit`
and GR00T, not diffusion trained on that input.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from crisp_gym.sim import fr3_pick_place as pp
from crisp_gym.sim import pick_place_dataset as ppd
from crisp_gym.sim.button_rollout import PolicyClient, _limit, label_of, stiffness_of
from crisp_gym.util.rot6d import mat_to_pose9d, mat_to_rot6d, pose9d_to_mat

SETUP_SEED = 2  # training data: seed 0; held-out data: seed 1
TIME_LIMIT_S = 30.0  # the demonstrations take 15-21 s
REFERENCE_WIDTH, DEVICE_MAX_WIDTH = ppd.REFERENCE_WIDTH, ppd.DEVICE_MAX_WIDTH
GRASPED_N = 1.0  # each inner skin at least this: the box is grasped
CARRIED_M = 0.01  # the box this far above where it rests: carried
RESTING_M = 0.002  # ... this close: on the table
RELEASED_N = 0.1  # both inner skins together below this: let go
LABELS = ("measured", "command")
VIDEO_SETUPS = 2  # setups per source drawn into --video


@dataclass
class Score:
    """What one rollout achieved."""

    success: bool  # lifted, then placed: on the table, upright, released, on the target
    grasped: bool
    lifted: bool
    place_error_m: float  # where the box ended, from the target's centre
    tilt_deg: float
    grip_n: float | None  # the weaker inner skin while carried, median
    slip_m: float | None  # how far the box slid down in the hand while carried
    time_to_place_s: float | None  # from when it stayed placed to the end
    off_table: bool
    placed_once: bool = False  # placed (as `success` reads it) at any frame after the lift
    first_placed_s: float | None = None  # when it was first placed
    disturbed: bool = False  # placed once, then touched or moved again
    notes: list[str] = field(default_factory=list)


def score(record: dict[str, np.ndarray], params: pp.PickPlaceParams) -> Score:
    """Score per-frame arrays: tcp, box, box_up [N, 3]; touch [N, 4], each skin's force (N)."""
    box, up, tcp, touch = record["box"], record["box_up"], record["tcp"], record["touch"]
    hz = params.box_half[2]
    inner = touch[:, :2]
    carried = box[:, 2] >= hz + CARRIED_M
    error = np.linalg.norm(box[:, :2] - np.asarray(params.target_xy), axis=1)
    tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1.0, 1.0)))
    resting = np.abs(box[:, 2] - hz) < RESTING_M
    released = inner.sum(axis=1) < RELEASED_N
    placed = resting & (tilt < pp.TILT_TOL) & released & (error < pp.PLACE_TOL)
    after_lift = np.maximum.accumulate(box[:, 2] >= hz + 0.5 * pp.LIFT)
    first = np.flatnonzero(placed & after_lift)
    time = None
    if placed[-1]:
        moved = np.flatnonzero(~placed)
        time = (int(moved[-1]) + 1 if len(moved) else 0) / pp.RATE_HZ
    grasped = bool((inner.min(axis=1) >= GRASPED_N).any())
    lifted = bool((box[:, 2] >= hz + 0.5 * pp.LIFT).any())
    # beyond the table's edge, or below its top; a box knocked onto its side is only tilted
    off_table = bool(((np.abs(box[:, :2]) > pp.TABLE_HALF).any(axis=1) | (box[:, 2] < 0)).any())
    checks = {
        "not grasped": grasped,
        "not lifted": lifted,
        "off the table": not off_table,
        "tilted": tilt[-1] < pp.TILT_TOL,
        "not on the table": bool(resting[-1]),
        "still held": bool(released[-1]),
        "off the target": error[-1] < pp.PLACE_TOL,
    }
    notes = [name for name, ok in checks.items() if not ok]
    return Score(
        success=not notes,
        grasped=grasped,
        lifted=lifted,
        place_error_m=float(error[-1]),
        tilt_deg=float(tilt[-1]),
        grip_n=float(np.median(inner[carried].min(axis=1))) if carried.any() else None,
        slip_m=float(np.ptp(tcp[carried, 2] - box[carried, 2])) if carried.any() else None,
        time_to_place_s=time,
        off_table=off_table,
        notes=notes,
        placed_once=bool(len(first)),
        first_placed_s=float(first[0] / pp.RATE_HZ) if len(first) else None,
        disturbed=bool(len(first) and not placed[first[0] :].all()),
    )


def demonstrator_record(
    cfg: pp.PickPlaceConfig, params: pp.PickPlaceParams, show: pp.Show | None = None
) -> dict[str, np.ndarray]:
    """The scripted demonstrator on one setup, as the arrays `score` reads."""
    r = pp.run_episode(cfg, params, show=show).record
    touch = np.stack([r[f"skin.{name}"].sum(axis=1) for name in pp.SKINS], axis=1)
    return {"tcp": r["tcp"], "box": r["box"], "box_up": r["box_up"], "touch": touch}


def replay_path(label: str) -> Path:
    """The stand-in checkpoint path of a replay (it names the source; nothing is read)."""
    return Path(f"replay-{label}")


class ReplayWorker:
    """Plays each setup's demonstration LABEL back, with the deploy worker's pipe protocol.

    The label is what the dataset's action holds: `measured` the next measured
    pose and opening (the dataset as written), `command` the commanded pose
    and opening (the command copy). Every chunk is that label, frame by frame
    from the episode's start, made relative to the pose at observation time:
    composed by the rollout, it commands the label exactly. A new setup (the
    next in `setups`) starts at every reset.
    """

    def __init__(
        self,
        cfg: pp.PickPlaceConfig,
        label: str,
        setups: list[pp.PickPlaceParams],
        n_action_steps: int = 12,
    ) -> None:
        """Replay `label` ("measured" or "command") of each of `setups`, in turn."""
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}, not {label!r}")
        self.cfg, self.label, self.setups, self.n_action_steps = cfg, label, setups, n_action_steps

    def labels(self, params: pp.PickPlaceParams) -> np.ndarray:
        """The demonstration's label, one [pose9 absolute, opening] row per frame."""
        c = ppd.to_columns(pp.run_episode(self.cfg, params))
        if self.label == "measured":
            return c["action"].astype(np.float64)
        return np.concatenate([c["extra.target_cartesian"], c["extra.gripper_target"]], axis=1)

    def __call__(self, conn: object, *_: object) -> None:
        """Serve the pipe until it sends None."""
        conn.send(
            {
                "n_obs_steps": 2,
                "n_action_steps": self.n_action_steps,
                "action_source": f"replay of the {self.label} label",
                "state_input": "replay",
            }
        )
        setup, t, labels = -1, 0, np.zeros((1, 10))
        while (message := conn.recv()) is not None:
            kind, payload = message
            if kind == "reset":
                setup, t = setup + 1, 0
                labels = self.labels(self.setups[setup % len(self.setups)])
            elif kind == "infer":
                to_base = np.linalg.inv(pose9d_to_mat(payload[-1]["observation.state.cartesian"]))
                rows = []
                for i in range(self.n_action_steps):
                    label = labels[min(t + i, len(labels) - 1)]
                    relative = mat_to_pose9d(to_base @ pose9d_to_mat(label[:9]))
                    rows.append(np.concatenate([relative, label[9:]]))
                t += self.n_action_steps
                conn.send(np.asarray(rows))


def observation(sim: pp.PickPlaceSim) -> dict:
    """The raw observation the deploy env would give: the dataset's observation.state.* keys.

    The gripper is the device value (width / the Franka Hand's 0.08 m), as
    crisp_py gives it; `build_obs_frame` turns it into the dataset's units.
    """
    tcp, rot6d, p = sim.tcp(), mat_to_rot6d(sim.tcp_rot()), sim.params
    scene = ppd.scene_in_tcp(tcp, rot6d, sim.box_pos(), p.box_half, p.target_xy)
    return {
        "observation.state.cartesian": np.concatenate([tcp, rot6d]),
        "observation.state.gripper": np.array([sim.width() / DEVICE_MAX_WIDTH]),
        **{f"observation.state.{name}": scene[name] for name in ppd.STATE_EXTRAS},
        "task": ppd.TASK,
    }


def _step_frame(
    sim: pp.PickPlaceSim,
    command: tuple[np.ndarray, np.ndarray],
    width: tuple[float, float],
    show: pp.Show | None,
    t0: float,
) -> np.ndarray:
    """Move the command and the opening from their first to their second value over one frame.

    Returns each skin's force, averaged over the frame (as the dataset's skins are).
    """
    total = None
    for i in range(1, pp.STEPS_PER_FRAME + 1):
        a = i / pp.STEPS_PER_FRAME
        now = command[0] + (command[1] - command[0]) * a
        opening = width[0] + (width[1] - width[0]) * a
        sim.step(now, opening)
        sensed = sim.sensed()
        total = sensed if total is None else total + sensed
        if show is not None and i % pp.SYNC_STEPS == 0:
            show(sim, pp.Moment(t0 + i * pp.TIMESTEP, now.copy(), opening, "the model drives"))
    n = pp.NX * pp.NY
    mean = total / pp.STEPS_PER_FRAME
    return np.array([mean[k * n : (k + 1) * n].sum() for k in range(len(pp.SKINS))])


def rollout(
    cfg: pp.PickPlaceConfig,
    params: pp.PickPlaceParams,
    client: PolicyClient,
    time_limit_s: float,
    max_step_m: float | None,
    show: pp.Show | None = None,
) -> dict[str, np.ndarray]:
    """One closed-loop rollout; returns the per-frame arrays `score` reads, and more.

    One row per frame at its start, and a last one for the state the time limit leaves.
    """
    from crisp_gym.policy.relative_lerobot_policy import (
        build_obs_frame,
        compose_relative_pose,
        gripper_ref_to_device,
    )

    sim = pp.PickPlaceSim(cfg, params)
    client.reset()
    history: deque = deque(maxlen=client.n_obs_steps)
    command, width = np.array(params.start, dtype=np.float64), pp.OPEN_WIDTH
    touch = np.zeros(len(pp.SKINS))
    chunk, index, base = None, 0, None
    keys = ("tcp", "box", "box_up", "width", "command", "width_command", "touch")
    record: dict[str, list] = {key: [] for key in keys}

    def keep() -> None:
        values = (sim.tcp(), sim.box_pos(), sim.box_rot()[:, 2], sim.width(), command, width, touch)
        for key, value in zip(keys, values):
            record[key].append(np.array(value, dtype=np.float64))

    for frame in range(int(round(time_limit_s * pp.RATE_HZ))):
        raw = observation(sim)
        history.append(build_obs_frame(raw, REFERENCE_WIDTH, DEVICE_MAX_WIDTH))
        keep()
        if chunk is None or index >= min(client.n_action_steps, len(chunk)):
            # the base is the pose of THIS observation (HANDOFF §1.1)
            base = pose9d_to_mat(raw["observation.state.cartesian"])
            chunk, index = client.infer(list(history)), 0
        action = chunk[index]
        index += 1
        target = _limit(command, compose_relative_pose(action[:9], base)[:3, 3], max_step_m)
        opening = DEVICE_MAX_WIDTH * gripper_ref_to_device(
            float(action[-1]), REFERENCE_WIDTH, DEVICE_MAX_WIDTH
        )
        touch = _step_frame(sim, (command, target), (width, opening), show, frame / pp.RATE_HZ)
        command, width = target, opening
    keep()
    return {key: np.asarray(value, dtype=np.float64) for key, value in record.items()}


def _median(values: list, scale: float = 1.0, digits: int = 1) -> str:
    values = [v for v in values if v is not None]
    return f"{scale * np.median(values):.{digits}f}" if values else "-"


def summary_row(name: str, scores: list[Score]) -> str:
    """One line of the results table."""
    n = len(scores)
    pct = lambda k: f"{100 * sum(getattr(s, k) for s in scores) / n:.0f}%"  # noqa: E731
    return (
        f"{name:<34} {n:>4}  {pct('grasped'):>6}  {pct('lifted'):>6}  "
        f"{pct('placed_once'):>6}  {pct('success'):>6}  "
        f"{_median([s.place_error_m for s in scores], 1e3):>7} mm  "
        f"{_median([s.grip_n for s in scores]):>6} N  "
        f"{_median([s.slip_m for s in scores], 1e3):>6} mm  "
        f"{_median([s.first_placed_s for s in scores]):>7} s  "
        f"{pct('disturbed'):>7}  {sum(s.off_table for s in scores):>4}"
    )


TABLE_HEADER = (
    f"{'':<34} {'runs':>4}  {'grasp':>6}  {'lift':>6}  {'placed':>6}  {'placed':>6}  "
    f"{'error':>10}  {'grip':>8}  {'slip':>9}  {'placed at':>9}  {'touched':>7}  {'off':>4}\n"
    f"{'':<34} {'':>4}  {'':>6}  {'':>6}  {'once':>6}  {'at end':>6}  {'(at end)':>10}  "
    f"{'(median)':>8}  {'(median)':>9}  {'(first)':>9}  {'again':>7}  {'table':>4}"
)


def why_not(scores: list[Score]) -> str:
    """How many failed rollouts each reason was given for."""
    counts: dict[str, int] = {}
    for s in scores:
        for note in s.notes:
            counts[note] = counts.get(note, 0) + 1
    return ", ".join(f"{note} {count}" for note, count in counts.items())


def _drawer(video: object | None, title: str, setup_text: str, slowdown: float) -> tuple:
    """A `show` that draws one playback into `video` (None: draws nothing), and its close."""
    player: list = []

    def show(sim: pp.PickPlaceSim, moment: pp.Moment) -> bool:
        if not player:
            player.append(pp._VideoPlayer(video, sim, setup_text, slowdown, title=title))
        return player[0](sim, moment)

    def close() -> None:
        if player:
            player[0].hold(pp.HOLD_S)
            player[0].close()

    return (show if video is not None else None), close


def evaluate(
    args: argparse.Namespace,
    log: Callable[[str], None] = print,
    worker: Callable | None = None,
    video: object | None = None,
) -> dict:
    """Score the demonstrator, every replay and every checkpoint on the same setups.

    `worker` is the checkpoints' policy worker (default the deploy one); `video`
    a `button_view.VideoWriter` that the first `args.video_setups` setups of
    every source are drawn into.
    """
    checkpoints = list(args.checkpoint or [])
    stiffness = args.stiffness
    for checkpoint in checkpoints:
        trained = stiffness_of(checkpoint)
        if stiffness is None:
            stiffness = trained
        elif trained is not None and trained != stiffness:
            log(
                f"WARNING: {label_of(checkpoint)} was trained at {trained:g} N/m, not {stiffness:g}"
            )
    if stiffness is None:
        if checkpoints:
            raise SystemExit("no stiffness recorded with the checkpoint: pass --stiffness")
        stiffness = pp.PickPlaceConfig().stiffness
    cfg = pp.PickPlaceConfig(stiffness=stiffness, grip_force=args.grip_force)
    setups = [pp.sample_params(ppd.episode_rng(args.seed, i)) for i in range(args.rollouts)]
    max_step = None if args.max_step_mm <= 0 else args.max_step_mm / 1e3
    drawn = args.video_setups if video is not None else 0

    def setup_text(i: int) -> str:
        return f"setup {i} of seed {args.seed}, {stiffness:g} N/m"

    results: dict[str, list[Score]] = {}
    if not args.no_reference:
        scores = []
        for i, params in enumerate(setups):
            show, close = _drawer(
                video if i < drawn else None, "scripted demonstrator", setup_text(i), args.slowdown
            )
            scores.append(score(demonstrator_record(cfg, params, show), params))
            close()
        results["scripted demonstrator"] = scores
    sources = [(f"replay: {label} label", replay_path(label), label) for label in args.replay or []]
    sources += [(label_of(c), c, None) for c in checkpoints]
    for name, path, label in sources:
        if label is None:
            client = PolicyClient(path, worker=worker)
        else:
            client = PolicyClient(path, worker=ReplayWorker(cfg, label, setups))
        log(
            f"{name}: arm action = {client.meta.get('action_source')}, "
            f"state = {client.meta.get('state_input')}"
        )
        scores = []
        try:
            for i, params in enumerate(setups):
                show, close = _drawer(
                    video if i < drawn else None, name, setup_text(i), args.slowdown
                )
                record = rollout(cfg, params, client, args.time_limit, max_step, show)
                close()
                scores.append(score(record, params))
                if (i + 1) % 10 == 0 or i + 1 == len(setups):
                    log(f"  {name}: {i + 1}/{len(setups)} rollouts")
        finally:
            client.close()
        results[name] = scores
    log(
        f"\n{len(setups)} setups (seed {args.seed}), FR3, {stiffness:g} N/m, "
        f"grip {args.grip_force:g} N, {args.time_limit:g} s each"
    )
    log(TABLE_HEADER)
    for name, scores in results.items():
        log(summary_row(name, scores))
    for name, scores in results.items():
        if any(not s.success for s in scores):
            log(f"  {name}, why not placed: {why_not(scores)}")
    return {
        "robot": "fr3",
        "stiffness": stiffness,
        "grip_force": args.grip_force,
        "seed": args.seed,
        "time_limit_s": args.time_limit,
        "max_step_mm": args.max_step_mm,
        "setups": [asdict(p) for p in setups],
        "results": {name: [asdict(s) for s in scores] for name, scores in results.items()},
    }


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        help="a pretrained_model directory; repeat to compare several",
    )
    p.add_argument(
        "--replay",
        choices=LABELS,
        action="append",
        help="play each setup's demonstration label back instead of a model; repeatable",
    )
    p.add_argument(
        "--stiffness",
        type=float,
        help="impedance k_pos, N/m (default: the one the checkpoint's dataset was made "
        "with; 400 for replays alone)",
    )
    p.add_argument(
        "--grip-force", type=float, default=20.0, help="grasp force per finger, N (default 20)"
    )
    p.add_argument("--rollouts", type=int, default=50, help="setups per source (default 50)")
    p.add_argument("--seed", type=int, default=SETUP_SEED, help="setup seed (default 2)")
    p.add_argument(
        "--time-limit",
        type=float,
        default=TIME_LIMIT_S,
        help=f"seconds per rollout (default {TIME_LIMIT_S:g})",
    )
    p.add_argument(
        "--max-step-mm",
        type=float,
        default=30.0,
        help="deploy step limit per command, mm; 0 = none (default 30)",
    )
    p.add_argument("--no-reference", action="store_true", help="skip the scripted demonstrator row")
    p.add_argument("--out", type=Path, help="write every rollout's numbers as JSON")
    p.add_argument(
        "--video", type=Path, help="draw the first setups of every source into a video file"
    )
    p.add_argument(
        "--video-setups",
        type=int,
        default=VIDEO_SETUPS,
        help=f"setups per source in the video (default {VIDEO_SETUPS})",
    )
    p.add_argument(
        "--video-size", type=str, default="1280x720", help="video width x height (default 1280x720)"
    )
    p.add_argument(
        "--slowdown", type=float, default=1.0, help="video this many times slower (default 1)"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Roll out every source and print the comparison."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.checkpoint and not args.replay:
        parser.error("give at least one --checkpoint or --replay")
    if args.video is None:
        report = evaluate(args)
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco draws anything
        from crisp_gym.sim import button_view as bv

        video = bv.VideoWriter(args.video, bv._size(args.video_size), fps=pp.VIDEO_FPS)
        try:
            report = evaluate(args, video=video)
        finally:
            video.close()
        print(f"wrote {args.video}: {video.frames / video.fps:.1f} s of video")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
