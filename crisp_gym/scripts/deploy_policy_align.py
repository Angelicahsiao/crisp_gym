"""deploy_policy.py with an alignment step before every episode.

The same deployment and rollout recording as deploy_policy.py (same options),
plus, before EVERY episode, the alignment view of align_to_demo.py: RoboTracker
shows where a demonstration frame's points (button, door, ...) are in the live
wrist camera and where they were in that frame, you jog the arm with the
keyboard (Cartesian impedance targets, bounded steps), and Enter starts the
policy episode from that pose. deploy_policy.py homes before every episode,
which would undo an alignment made beforehand; this script aligns after homing.

    python -m crisp_gym.scripts.deploy_policy_align \
        --env-config dric_oakcam_franka_deploy_groot_notactile \
        --policy-config groot_se3_lerobot_policy --path .../pretrained_model \
        --align-target franka_ep0_start.npz --align-robotrack-repo ~/robotrack \
        [--align-log-dir ~/align_logs] [--align-record-repo-id local/franka_align]

The target file comes from `align_to_demo.py export`. Keys, safety limits and
the recording options are described in align_to_demo.py. Needs a GPU for
RoboTracker (beside the policy's) and a display for the window.

Kept separate from deploy_policy.py on purpose: everything apart from the
alignment is a copy of it, so changes to deploy_policy.py should be carried
over here too.
"""

import argparse
import datetime
import logging
from pathlib import Path

import crisp_gym  # noqa: F401
from crisp_gym.envs.manipulator_env import make_env
from crisp_gym.envs.manipulator_env_config import list_env_configs
from crisp_gym.policy import make_policy
from crisp_gym.policy.policy import list_policy_configs
from crisp_gym.record.evaluate import Evaluator
from crisp_gym.record.recording_manager import make_recording_manager
from crisp_gym.util import prompt
from crisp_gym.util.lerobot_features import get_features
from crisp_gym.util.setup_logger import setup_logging


def main():
    """Deploy a pretrained policy and record deployment data in Lerobot Format."""
    parser = argparse.ArgumentParser(
        description="Deploy a pretrained policy, aligning the start to a demonstration "
        "before every episode, and record data in Lerobot Format"
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Instruction for this rollout. Fed to the policy as obs['task'] "
        "(the language input of a VLA such as SmolVLA) AND recorded as the "
        "task label of the evaluation dataset. Must match a task string the "
        "checkpoint was trained on.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Repository ID for the dataset",
    )
    parser.add_argument(
        "--robot-type",
        type=str,
        default="franka",
        help="Type of robot being used.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Frames per second for recording",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of episodes to record",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume recording of an already existing dataset",
    )
    parser.add_argument(
        "--push-to-hub",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to push the dataset to the Hugging Face Hub.",
    )
    parser.add_argument(
        "--recording-manager-type",
        type=str,
        default="keyboard",
        help="Type of recording manager to use. Currently only 'keyboard' and 'ros' are supported.",
    )
    parser.add_argument(
        "--joint-control",
        action="store_true",
        help="Whether to use joint control for the robot.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logger level.",
    )
    parser.add_argument(
        "--path",
        type=str,
        action="append",
        dest="paths",
        default=None,
        help="Path to the pretrained model (if not provided, a prompt will ask "
        "you to select one from 'outputs/train'). Repeatable: pass it once per "
        "--policy-config, in the same order, to load several policies in ONE "
        "process and cycle between them with <p> between episodes.",
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default=None,
        help="Configuration name for the follower robot. You can define your own configurations, please check https://utiasdsl.github.io/crisp_controllers/misc/create_own_config/.",
    )
    parser.add_argument(
        "--policy-config",
        type=str,
        action="append",
        dest="policy_configs",
        default=None,
        help="Path to a custom policy configuration file (YAML). If not "
        "provided, the default configuration for the selected policy will be "
        "used. Repeatable, paired positionally with --path.",
    )
    parser.add_argument(
        "--env-namespace",
        type=str,
        default=None,
        help="Namespace for the follower robot. This is used to identify the robot in the ROS ecosystem.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        default=False,
        help="Whether to evaluate the performance of the model after each episode.",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="Override the policy's diffusion denoising steps (lower = faster "
        "control loop). Passed through to the policy; overrides the value in "
        "the policy config YAML. Only honored by policies that accept it "
        "(e.g. relative_lerobot_policy).",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Override how many steps of each chunk to execute before "
        "re-planning (lower = re-observe more often). Overrides the policy "
        "config YAML.",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default=None,
        choices=["ddim", "ddpm"],
        help="Override the diffusion sampler (reuses the trained betas). Use "
        "'ddim' with a low --num-inference-steps (e.g. 10) to run a DDPM-trained "
        "checkpoint fast. Overrides the policy config YAML.",
    )
    parser.add_argument(
        "--async-inference",
        action="store_true",
        default=False,
        help="Overlap diffusion inference with chunk execution so the control "
        "loop never stalls on it — keep full denoising steps at a high rate. "
        "Overrides the policy config's async_inference. (relative/absolute "
        "lerobot policies only.)",
    )

    parser.add_argument(
        "--timing-csv-dir",
        type=str,
        default=None,
        help=(
            "Directory for a per-frame loop-timing CSV (one file per episode). "
            "The per-episode phase summary is logged either way; this adds the "
            "raw trace for offline analysis. Default: off."
        ),
    )

    parser.add_argument(
        "--reduce-gc-pauses",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override the recording config's reduce_gc_pauses. Pass "
            "--no-reduce-gc-pauses to A/B against stock GC behaviour on the "
            "same build. Unset = whatever the config says."
        ),
    )

    # These override the policy YAML from the command line, so a `git pull`
    # resetting the tracked config can't wipe them. Default None = use YAML.
    parser.add_argument(
        "--target-to-euler",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Convert the observation.state target sub-key from 9-D rot6d to "
        "6-D Euler (needed for datasets migrated from the Euler recorder). "
        "--target-to-euler / --no-target-to-euler; unset = policy config value.",
    )
    parser.add_argument(
        "--invert-gripper",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Invert the ACTION gripper value (command 1-value). Only for legacy "
        "migrated datasets whose action gripper was stored inverted — the obs "
        "convention is unified (0=closed/1=open) everywhere since the gripper "
        "refactor, so UMI-recorded models need this OFF. Unset = config value.",
    )
    parser.add_argument(
        "--align-target",
        type=str,
        required=True,
        help="The alignment target (written by `align_to_demo.py export`): before "
        "every episode RoboTracker shows where its demo frame's points are in the "
        "live wrist camera, you jog the arm with the keyboard (Cartesian impedance "
        "targets), and Enter starts the episode from that pose.",
    )
    parser.add_argument("--align-robotrack-repo", type=str, default=None,
                        help="robotrack clone for --align-target")
    parser.add_argument("--align-checkpoint", type=str, default="robotracker",
                        help="RoboTracker weights for --align-target")
    parser.add_argument("--align-camera", type=str, default="observation.images.oakw_cam",
                        help="image key the --align-target view tracks in")
    parser.add_argument("--align-log-dir", type=str, default=None,
                        help="--align-target: an analysis log per alignment (log.jsonl, frames, "
                        "view.mp4), in a folder named after the episode number")
    parser.add_argument("--align-record-repo-id", type=str, default=None,
                        help="--align-target: also record each alignment as a LeRobot episode in "
                        "this dataset (separate from --repo-id; only alignments confirmed with "
                        "Enter are saved)")
    parser.add_argument("--align-terminal", action="store_true",
                        help="--align-target without a window (e.g. over ssh): the alignment reads "
                        "its keys from this terminal and prints where the points must move")

    args = parser.parse_args()
    logger = logging.getLogger(__name__)
    setup_logging(level=args.log_level)

    logger.info("-" * 40)
    logger.info("Arguments:")
    for arg, value in vars(args).items():
        logger.info(f"  {arg:<30}: {value}")
    logger.info("-" * 40)

    if args.repo_id is None:
        args.repo_id = prompt.prompt(
            "Please enter the repository ID for the dataset (e.g., 'username/dataset_name'):",
        )
        logger.info(f"Using repository ID: {args.repo_id}")

    if args.paths is None:
        logger.info(" No path provided. Searching for models in 'outputs/train' directory.")

        # We check recursively in the 'outputs/train' directory for 'pretrained_model's recursively
        models_path = Path("outputs/train")
        if models_path.exists() and models_path.is_dir():
            models = [model for model in models_path.glob("**/pretrained_model") if model.is_dir()]
            models_names = sorted([str(model) for model in models], key=lambda x: x.lower())

            args.paths = [
                prompt.prompt(
                    message="Please select a model to use for deployment:",
                    options=models_names,
                    default=models_names[0] if models else None,
                )
            ]
            logger.info(f"Using model path: {args.paths[0]}")
        else:
            logger.error("'outputs/models' directory does not exist.")
            logger.error(
                "Please provide a valid path to the model using --path or create a new one."
            )
            exit(1)

    if args.env_namespace is None:
        args.env_namespace = prompt.prompt(
            "Please enter the follower robot namespace (e.g., 'left', 'right', "
            "...; empty = no namespace)",
            default="",
        )
        logger.info(f"Using follower namespace: {args.env_namespace!r}")

    if args.env_config is None:
        follower_configs = list_env_configs()
        args.env_config = prompt.prompt(
            "Please enter the follower robot configuration name.",
            options=follower_configs,
            default=follower_configs[0],
        )
        logger.info(f"Using follower configuration: {args.env_config}")

    if args.policy_configs is None:
        policy_configs = list_policy_configs()
        args.policy_configs = [
            prompt.prompt(
                "Please select the policy configuration to use.",
                options=policy_configs,
                default=policy_configs[0],
            )
        ]

    # Paired positionally, so a mismatch is a usage error rather than a silent
    # zip() truncation that would quietly drop the extra checkpoint.
    if len(args.policy_configs) != len(args.paths):
        logger.error(
            "--policy-config and --path must be given the same number of times "
            "(got %d policy config(s) and %d path(s)). They pair up in order.",
            len(args.policy_configs),
            len(args.paths),
        )
        exit(2)

    if args.evaluate:
        logger.info("Evaluation mode enabled. Will evaluate the performance after each episode.")
        datetime_now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        evaluation_file = (
            prompt.prompt(
                "Please enter the output file for evaluation results",
                default=f"evaluation_results_{args.paths[0].replace('/', '_')}_{datetime_now}",
            )
            + ".csv"
        )
    else:
        evaluation_file = "evaluation_results.csv"

    policies = None
    align_recorder = None  # --align-record-repo-id
    try:
        ctrl_type = "cartesian" if not args.joint_control else "joint"
        env = make_env(
            args.env_config,
            control_type=ctrl_type,
            namespace=args.env_namespace,
            task=args.task,
        )

        # %% Prepare the dataset
        features = get_features(env)

        evaluator = Evaluator(output_file="eval/" + evaluation_file)

        recording_manager = make_recording_manager(
            recording_manager_type=args.recording_manager_type,
            features=features,
            repo_id=args.repo_id,
            robot_type=args.robot_type,
            num_episodes=args.num_episodes,
            fps=args.fps,
            resume=args.resume,
            timing_csv_dir=args.timing_csv_dir,
            **(
                {}
                if args.reduce_gc_pauses is None
                else {"reduce_gc_pauses": args.reduce_gc_pauses}
            ),
        )
        recording_manager.wait_until_ready()

        # %% Set up multiprocessing for policy inference
        logger.info("Setting up the policy.")
        # CLI overrides win over the policy config YAML (only passed when set,
        # so the YAML value is kept otherwise).
        policy_overrides = {}
        if args.num_inference_steps is not None:
            policy_overrides["num_inference_steps"] = args.num_inference_steps
        if args.n_action_steps is not None:
            policy_overrides["n_action_steps"] = args.n_action_steps
        if args.scheduler is not None:
            policy_overrides["scheduler"] = args.scheduler
        if args.target_to_euler is not None:
            policy_overrides["target_to_euler"] = args.target_to_euler
        if args.invert_gripper is not None:
            policy_overrides["invert_gripper"] = args.invert_gripper
        if args.async_inference:  # only override when explicitly requested
            policy_overrides["async_inference"] = True
        # One process, one env, one crisp_py Robot -> ONE publisher on the
        # controller's target topic. That is the whole reason this is a list
        # rather than two processes: two Robots both republish their last
        # target from a timer at publish_frequency whether or not their policy
        # is stepping, so the arm would be pulled between them.
        #
        # policy_overrides apply to EVERY policy, which is what you want for a
        # matched A/B and worth knowing if you don't.
        policies = [
            make_policy(
                name_or_config_name=cfg,
                pretrained_path=path,
                env=env,
                **policy_overrides,
            )
            for cfg, path in zip(args.policy_configs, args.paths)
        ]
        recording_manager.policy_count = len(policies)
        if len(policies) > 1:
            logger.info(
                "Loaded %d policies; press <p> between episodes to cycle:", len(policies)
            )
            for i, (cfg, path) in enumerate(zip(args.policy_configs, args.paths)):
                logger.info("  [%d] %s  <- %s", i, cfg, path)

        logger.info("Homing robot before starting with recording.")

        env.home()
        env.reset()

        # Which policy drives the episode now being recorded. Set at the top
        # of each loop iteration and read by on_start, so reset() always lands
        # on the policy that is about to run.
        active = {"policy": policies[0], "name": args.policy_configs[0]}

        # The alignment view before every episode.
        aligner = None
        if args.align_target:
            import numpy as np
            from crisp_py.utils.geometry import Pose

            from crisp_gym.scripts.align_to_demo import (
                AlignEpisodeRecorder,
                AlignSession,
                AlignTarget,
            )
            from crisp_gym.scripts.track_points import load_tracker

            if args.align_record_repo_id:
                align_recorder = AlignEpisodeRecorder.open(
                    env, args.align_record_repo_id,
                    "align the wrist camera to the demonstration start", args.fps,
                    robot_type=args.robot_type,
                )
            aligner = AlignSession(
                AlignTarget.load(args.align_target),
                load_tracker(args.align_robotrack_repo, args.align_checkpoint),
                camera_key=args.align_camera,
                make_pose=lambda p, r: Pose(position=np.asarray(p, float), orientation=r),
                log_dir=args.align_log_dir,
                recorder=align_recorder,
                terminal=args.align_terminal,
            )
            logger.info(
                "Alignment before every episode: jog in the window, Enter starts the episode."
            )

        def on_start():
            """Hook function to be called when starting a new episode."""
            if aligner is not None:
                label = f"episode_{recording_manager.episode_count:04d}"
                # The recording manager may read keys from the terminal too; pause it so
                # an alignment key (r jogs!) is not also taken as a recording command.
                getattr(recording_manager, "_pause_stdin", lambda: None)()
                try:
                    outcome = aligner.run(env, mode="deploy", label=label)
                finally:
                    getattr(recording_manager, "_resume_stdin", lambda: None)()
                if outcome == "quit":
                    logger.warning("Alignment left with q/Esc: the episode starts from here.")
            env.reset()
            active["policy"].reset()
            evaluator.start_timer()

        def on_end():
            """Hook function to be called when stopping the recording."""
            env.robot.reset_targets()
            # Blocking, and via env.home() so the gripper is commanded only
            # after the arm arrives: the previous non-blocking home followed by
            # an immediate open released a grasped object mid-trajectory.
            env.home(blocking=True)

            logger.info("Waiting for user to decide on success/failure if evaluating...")
            if recording_manager.state != "exit":
                evaluator.evaluate(
                    episode=recording_manager.episode_count,
                    policy=active["name"],
                )

        with evaluator.start_eval(overwrite=True, activate=args.evaluate):
            with recording_manager:
                while not recording_manager.done():
                    idx = recording_manager.active_policy
                    active["policy"] = policies[idx]
                    active["name"] = args.policy_configs[idx]
                    logger.info(
                        f"→ Episode {recording_manager.episode_count + 1} / {recording_manager.num_episodes}"
                        + (
                            f"  |  policy [{idx}] {active['name']} <- {args.paths[idx]}"
                            if len(policies) > 1
                            else ""
                        )
                    )

                    recording_manager.record_episode(
                        data_fn=active["policy"].make_data_fn(),
                        task=args.task,
                        on_start=on_start,
                        on_end=on_end,
                    )

                    logger.info("Episode finished.")

        # Shutdown inference process
        logger.info("Shutting down inference process(es).")
        for p in policies:
            p.shutdown()
        if align_recorder is not None:
            align_recorder.close()  # finishes writing the alignment dataset (finalize)

        logger.info("Homing robot.")
        env.home()

        logger.info("Closing the environment.")
        env.close()

        logger.info("Finished recording.")
    except Exception as e:
        logger.exception(e)
        for p in policies or []:
            p.shutdown()
        if align_recorder is not None:
            align_recorder.close()


if __name__ == "__main__":
    main()
