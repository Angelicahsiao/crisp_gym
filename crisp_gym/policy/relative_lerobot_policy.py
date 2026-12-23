"""Local (in-process) deployment of a rot6d LeRobot checkpoint (relative OR absolute).

Handles both action conventions via `action_repr` (auto|relative|absolute):
  relative  (lerobot_relative_pose.py checkpoints): compose T_cmd = T_base @ T_rel.
  absolute  (train_absolute_next_pose.py / train_action_from_target_cartesian.py):
            the model outputs the absolute TCP pose, sent to the CIC directly —
            no composition. 'auto' picks absolute when an action_repr.json marker
            sits next to the checkpoint, else relative (every prior deploy
            unchanged). Config: absolute_lerobot_policy.yaml. Either way the
            deploy env must be rotation_6d + use_relative_actions: false.

Deployment counterpart of `scripts/lerobot_relative_pose.py` for the case where
the robot machine's lerobot version MATCHES the training version (0.4.4). Use
this to VERIFY a trained model without standing up the websocket server;
`RemotePolicy` (REMOTE_INFERENCE.md) is the canonical long-term path and this
class deliberately mirrors its division of labor, so switching later changes
only the transport:

  client role (this class, main process):
    - collects an n_obs_steps history of ABSOLUTE observations / raw units,
    - snapshots the TCP pose at OBSERVATION time for each chunk,
    - composes every returned action: T_cmd = T_base(obs time) @ T_rel
      (HANDOFF §1.1 DEPLOY INVARIANT — never the live execution-time pose),
    - converts gripper units, steps the env with ABSOLUTE commands.
  server role (worker subprocess):
    - loads the checkpoint + lerobot pre/post processors (normalization with
      the RECOMPUTED relative stats saved at training time),
    - feeds the obs window through the policy queues, returns one raw-unit
      action chunk per request via `predict_action_chunk`.

Training parity (lerobot 0.4.4 — verified against its modeling_diffusion.py):
  - The 0.4.4 policy consumes the CONCATENATED `observation.state` (OBS_STATE
    queue). Whether that tensor was ABSOLUTE or RELATIVE at training depends
    on the wrapper version that trained the checkpoint:
      * old wrapper (before observation.state conversion): ABSOLUTE state —
        no pose_repr.json next to the checkpoint, or one saying "absolute";
      * fixed wrapper: RELATIVE state (current frame -> identity) — stamped
        "relative_to_last_obs_frame" in pose_repr.json.
    The worker auto-detects this from pose_repr.json (missing => absolute,
    with a loud warning) and, for relative checkpoints, converts the obs
    window server-side (convert_window_state_to_relative — the same role the
    remote policy server owns in REMOTE_INFERENCE.md). Override with the
    `state_input` config param if needed.
  - `observation.state.cartesian` / `.gripper` sub-keys exist in the dataset
    (RecordConfig.to_features) and therefore in the checkpoint's
    input_features/normalizer, but the 0.4.4 diffusion model never reads them.
    They are sent along (converted in relative mode) to satisfy the
    normalizer.
  - `observation.state.rot_wrt_start` is wrapper-generated and NOT in the
    dataset features, hence not in the checkpoint's input_features — it is not
    sent (sending it would hit a normalizer with no stats for the key).
  - Gripper on disk: width_normalized = clip(width_m / reference_width, 0, 1)
    (record_config `gripper.width_normalized`); the env's Gripper.value is
    device-normalized [0,1] — both directions converted here.

Env requirements (see config/envs/*_deploy_umi.yaml):
  - orientation_representation: rotation_6d  (obs cartesian must be 9D)
  - use_relative_actions: false              (this class outputs ABSOLUTE
    commands; the env's own "relative" branch is a decoupled world-frame add,
    NOT the UMI body-frame composition)
  - a camera named to match the trained image key (e.g. "primary").

The module top stays torch/lerobot-free (imports are lazy inside the worker),
matching remote_policy.py, so the pure-numpy helpers are unit-testable
anywhere (tests/test_relative_deploy.py).
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Callable, List, Tuple

import numpy as np

from crisp_gym.policy.policy import Action, Observation, Policy, register_policy

if TYPE_CHECKING:
    from crisp_gym.envs.manipulator_env import ManipulatorBaseEnv
    from crisp_gym.policy.remote_worker import RemoteWorkerConnection

logger = logging.getLogger(__name__)

# Trained/recorded gripper reference scale (UMI convention, HANDOFF §1.5).
DEFAULT_REFERENCE_WIDTH = 0.09


# ── pure-numpy helpers (unit-tested without torch/ROS) ────────────────────────

def gripper_device_to_ref(
    value: float, reference_width: float, device_max_width: float
) -> float:
    """Device-normalized [0,1] -> reference-normalized (recording semantics)."""
    return float(np.clip(value * device_max_width / reference_width, 0.0, 1.0))


def gripper_ref_to_device(
    value: float, reference_width: float, device_max_width: float
) -> float:
    """Reference-normalized model output -> device-normalized [0,1] command."""
    return float(np.clip(value, 0.0, 1.0) * reference_width / device_max_width)


def compose_relative_pose(action9: np.ndarray, T_base: np.ndarray) -> np.ndarray:
    """T_cmd = T_base @ T_rel for a [pos3, rot6d6] relative action -> 4x4.

    T_base MUST be the TCP pose captured when the chunk's observation was
    taken, never the live execution-time pose (HANDOFF §1.1).
    """
    from crisp_gym.util.rot6d import pose9d_to_mat

    return T_base @ pose9d_to_mat(np.asarray(action9[:9], dtype=np.float64))


def convert_window_state_to_relative(frames: List[dict]) -> List[dict]:
    """Server-side obs conversion for RELATIVE-state checkpoints.

    Mirrors RelativePoseDataset.convert_item on a deploy window: the pose dims
    of `observation.state` (and `.cartesian`) of EVERY frame are re-expressed
    relative to the LAST frame — the current observation becomes the identity
    pose [0,0,0, 1,0,0, 0,1,0]. Gripper / extra dims pass through untouched.
    Input frames are not mutated.
    """
    from crisp_gym.util.rot6d import mat_to_pose9d, pose9d_to_mat

    base = np.asarray(frames[-1]["observation.state"][:9], dtype=np.float64)
    T_base_inv = np.linalg.inv(pose9d_to_mat(base))
    converted = []
    for frame in frames:
        out = dict(frame)
        for key in ("observation.state", "observation.state.cartesian"):
            if key in out:
                v = np.asarray(out[key], dtype=np.float64)
                rel = mat_to_pose9d(T_base_inv @ pose9d_to_mat(v[:9]))
                out[key] = np.concatenate([rel, v[9:]]).astype(np.float32)
        converted.append(out)
    return converted


def append_wrt_start_to_window(frames: List[dict], start_pose9: np.ndarray) -> List[dict]:
    """Append the wrt-start rot6d to each frame's observation.state (UMI parity).

    Mirrors the training wrapper: wrt-start is computed from the ABSOLUTE
    frame poses against the episode-start pose (rotation-only, NOISE OFF at
    inference — UMI real_inference_util.py), and appended AFTER all existing
    state dims. Must run BEFORE convert_window_state_to_relative (which only
    rewrites the first 9 dims and passes appended dims through). Input frames
    are not mutated.
    """
    from crisp_gym.util.rot6d import mat_to_pose9d, pose9d_to_mat

    T_start_inv = np.linalg.inv(pose9d_to_mat(np.asarray(start_pose9[:9], np.float64)))
    out_frames = []
    for frame in frames:
        out = dict(frame)
        v = np.asarray(out["observation.state"], dtype=np.float64)
        wrt6 = mat_to_pose9d(T_start_inv @ pose9d_to_mat(v[:9]))[3:9]
        out["observation.state"] = np.concatenate([v, wrt6]).astype(np.float32)
        out_frames.append(out)
    return out_frames


def find_pose_repr(pretrained_path: str) -> dict | None:
    """Load pose_repr.json stamped by lerobot_relative_pose.py, if present.

    The stamp lives at the training output root; pretrained_path is usually
    <output_dir>/checkpoints/<step>/pretrained_model — walk up a few levels.
    """
    import json
    from pathlib import Path

    p = Path(pretrained_path).resolve()
    for candidate in (p, *list(p.parents)[:4]):
        f = candidate / "pose_repr.json"
        if f.exists():
            try:
                return json.loads(f.read_text())
            except Exception:
                return None
    return None


def find_rename_map(pretrained_path: str) -> dict:
    """The dataset->checkpoint key renaming recorded by the training run.

    `--rename_map` at train time (e.g. observation.images.oakw_cam ->
    observation.images.camera1, to land a camera in a base model's slot) is
    stored in the checkpoint's train_config.json. Deployment has to apply the
    SAME mapping or the policy is handed keys it never saw. Reading it from the
    checkpoint means it cannot drift from what training actually did.

    Returns {} when there is no map — which makes every caller a no-op, so
    checkpoints trained without renaming are untouched.
    """
    import json
    from pathlib import Path

    f = Path(pretrained_path).resolve() / "train_config.json"
    if not f.exists():
        return {}
    try:
        data = json.loads(f.read_text())
    except Exception:  # noqa: BLE001
        return {}
    mapping = data.get("rename_map")
    return dict(mapping) if isinstance(mapping, dict) else {}


def find_action_repr(pretrained_path: str) -> dict | None:
    """Load action_repr.json stamped by the ABSOLUTE training launchers.

    train_absolute_next_pose.py and train_action_from_target_cartesian.py stamp
    action_repr.json (action.pose_repr == "absolute") at the training output
    root, next to the checkpoints — the marker that the checkpoint outputs an
    ABSOLUTE pose rather than a relative one. Relative checkpoints stamp
    pose_repr.json instead, so this file present with pose_repr "absolute" is a
    reliable absolute-action signal. Walked up the same few levels as
    find_pose_repr, since pretrained_path is usually
    <output_dir>/checkpoints/<step>/pretrained_model.
    """
    import json
    from pathlib import Path

    p = Path(pretrained_path).resolve()
    for candidate in (p, *list(p.parents)[:4]):
        f = candidate / "action_repr.json"
        if f.exists():
            try:
                return json.loads(f.read_text())
            except Exception:
                return None
    return None


def target_pose9d_to_euler6d(target9: np.ndarray) -> np.ndarray:
    """9-D [pos3, rot6d] target -> 6-D [pos3, euler_xyz] (legacy state layout).

    Datasets migrated from the old Euler recorder keep the observation.state
    TARGET sub-key in Euler (the migration converts only the cartesian obs);
    a rot6d deploy env emits the target as 9-D, so it must be converted back
    to match the trained layout.
    """
    from scipy.spatial.transform import Rotation

    from crisp_gym.util.rot6d import rot6d_to_mat

    t = np.asarray(target9, dtype=np.float64).reshape(-1)
    euler = Rotation.from_matrix(rot6d_to_mat(t[3:9])).as_euler("xyz")
    return np.concatenate([t[:3], euler]).astype(np.float32)


def build_obs_frame(
    obs_raw: dict,
    reference_width: float,
    device_max_width: float,
    image_keys: List[str] | None = None,
    target_to_euler: bool = False,
    rename_map: dict | None = None,
    pad_image_shapes: dict | None = None,
) -> dict:
    """One history frame from a raw env observation, in TRAINING units.

    Layout of `observation.state` matches the recorded dataset (UMI robot
    record config): [cartesian9 absolute, gripper reference-normalized].
    """
    cart = np.asarray(obs_raw["observation.state.cartesian"], dtype=np.float32)
    if cart.shape[-1] != 9:
        raise ValueError(
            f"observation.state.cartesian has dim {cart.shape[-1]}, expected 9 "
            "(pos3 + rot6d). Configure the deploy env with "
            "orientation_representation: rotation_6d."
        )
    # Gripper obs is the crisp_py device value directly (0 = closed, 1 = open):
    # the env _get_obs, the record source gripper.width_normalized, and the
    # command side all use this one convention, so no inversion is needed here —
    # just the reference-width rescale to training units. (The ACTION side
    # likewise needs no inversion; invert_gripper stays false for UMI
    # record-config models and exists only for legacy inverted-action datasets.)
    g_dev = float(np.asarray(obs_raw["observation.state.gripper"]).reshape(-1)[0])
    g_ref = gripper_device_to_ref(g_dev, reference_width, device_max_width)

    # observation.state must reproduce the DATASET's concatenation: every
    # observation.state.* sub-key the env produces, in the env's insertion
    # order — the same order the recording side concatenated them (a UMI
    # record config yields [cartesian9, gripper1]; legacy/promoted-state
    # datasets add joints/target/... — the env config controls which sub-keys
    # exist, and it must match the recording env). The gripper sub-key is
    # unit-converted; everything else passes through.
    frame: dict = {}
    state_parts = []
    for key, value in obs_raw.items():
        if not key.startswith("observation.state.") or key == "observation.state":
            continue
        if key == "observation.state.gripper":
            part = np.array([g_ref], dtype=np.float32)
        elif key == "observation.state.cartesian":
            part = cart
        elif key == "observation.state.target" and target_to_euler:
            part = target_pose9d_to_euler6d(np.asarray(value))
        else:
            part = np.asarray(value, dtype=np.float32).reshape(-1)
        frame[key] = part
        state_parts.append(part.reshape(-1))
    frame["observation.state"] = np.concatenate(state_parts)
    renames = rename_map or {}
    for key, value in obs_raw.items():
        if key.startswith("observation.images"):
            # The checkpoint may know this camera under a different name (the
            # training --rename_map). An empty map leaves target == key, so
            # checkpoints trained without renaming take the identical path.
            target = renames.get(key, key)
            if image_keys is None or target in image_keys:
                if value is None:
                    raise ValueError(
                        f"camera image '{key}' is None — the camera has not "
                        "published a frame yet. Check the topic is streaming "
                        "(ros2 topic hz) and the deploy env camera name/topic "
                        "match what the checkpoint was trained on."
                    )
                frame[target] = np.asarray(value)

    # Opt-in zero-fill for image inputs the robot cannot produce (a base
    # model's unused camera slots, --policy.empty_cameras padding). OFF unless
    # pad_image_shapes is passed, because a KeyError on a missing camera is how
    # a wrong deploy-env camera_name gets caught — silently substituting black
    # frames would hide that for every checkpoint.
    pad_targets = pad_image_shapes or {}
    if pad_targets:
        # All image inputs are stacked into ONE tensor, so every pad must match
        # the REAL camera's resolution. The declared shape is the wrong source:
        # a checkpoint finetuned from a base model carries that model's image
        # size (the policy resizes internally), so the declaration is metadata,
        # not what flows at runtime. Mirror a real frame when there is one and
        # fall back to the declaration only when the robot produces no image.
        real = next(
            (v for k, v in frame.items() if k.startswith("observation.images")), None
        )
        for key, shape in pad_targets.items():
            if key in frame:
                continue
            if real is not None:
                sample = np.asarray(real)
                hwc, dtype = sample.shape, sample.dtype
            else:
                # Declared shapes are CHW; env images (and numpy_obs_to_torch,
                # which permutes 2,0,1) are HWC. Pad in HWC or the permute
                # silently produces a transposed tensor.
                chw = tuple(int(d) for d in shape)
                hwc = (chw[1], chw[2], chw[0]) if len(chw) == 3 else chw
                dtype = np.uint8
            frame[key] = np.zeros(hwc, dtype=dtype)
    # Language instruction, for VLA checkpoints (SmolVLA and friends). The env
    # publishes it as obs["task"] every step and numpy_obs_to_torch passes
    # "task" keys through untouched, so carrying it here is all that is needed.
    # Policies that take no language input simply never read it.
    if "task" in obs_raw:
        frame["task"] = obs_raw["task"]
    return frame


# ── where the model runs: the `server` setting ────────────────────────────────

_SERVER_KEYS = ("uri", "host", "port", "scheme", "connect_timeout_s",
                "infer_timeout_s", "reconnect_attempts")


def parse_server_setting(server: str | dict | None) -> dict | None:
    """The policy config's `server` value -> connection settings, or None for local.

    Accepts None / "" (local worker), a websocket address
    ("ws://192.168.1.50:8765", or "192.168.1.50:8765"), or a mapping with
    `uri`, or `host` (+ `port`, default 8765), and optionally
    `connect_timeout_s`, `infer_timeout_s`, `reconnect_attempts`.

    Raises:
        ValueError: an unknown key (a typo must not silently mean "defaults"),
            or a mapping that names no server.
    """
    if server is None or server == "" or server is False:
        return None
    if isinstance(server, str):
        server = {"uri": server}
    if not isinstance(server, dict):
        raise ValueError(
            f"server must be a websocket address or a mapping, got {type(server).__name__}"
        )
    unknown = sorted(set(server) - set(_SERVER_KEYS))
    if unknown:
        raise ValueError(
            f"unknown key(s) in server: {unknown}. Known: {list(_SERVER_KEYS)}"
        )
    uri = server.get("uri")
    if not uri:
        host = server.get("host")
        if not host:
            raise ValueError("server: give `uri`, or `host` (and `port`)")
        uri = f"{server.get('scheme', 'ws')}://{host}:{int(server.get('port', 8765))}"
    elif "://" not in uri:
        uri = f"ws://{uri}"
    return {
        "uri": uri,
        "connect_timeout": float(server.get("connect_timeout_s", 10.0)),
        "infer_timeout": float(server.get("infer_timeout_s", 5.0)),
        "reconnect_attempts": int(server.get("reconnect_attempts", 3)),
    }


def connect_remote_worker(remote: dict, *, pretrained_path: str, state_input: str,
                          overrides: dict | None, num_inference_steps: int | None,
                          scheduler: str | None) -> "RemoteWorkerConnection":
    """Connect to a policy server and return its WorkerConnection.

    The server holds the checkpoint, so the settings that shape the MODEL are
    its own (`policy_server.py --state-input / --num-inference-steps /
    --scheduler / --set`). A value given on this side is not applied; it is
    checked where the server reports the fact, and reported loudly where it
    does not — never dropped in silence.

    Raises:
        ValueError: `state_input` was set explicitly and the server runs the
            checkpoint in another mode.
    """
    from crisp_gym.policy.remote_worker import RemoteWorkerConnection

    conn = RemoteWorkerConnection(
        remote["uri"],
        connect_timeout=remote["connect_timeout"],
        infer_timeout=remote["infer_timeout"],
        reconnect_attempts=remote["reconnect_attempts"],
    )
    served = (conn.client.server_meta.get("meta") or {}).get("state_input")
    if state_input != "auto" and served != state_input:
        conn.close()
        raise ValueError(
            f"state_input={state_input!r} here, but the policy server at "
            f"{remote['uri']} runs the checkpoint as {served!r}. The server "
            "owns that conversion: restart it with --state-input "
            f"{state_input}, or set state_input: auto here."
        )
    logger.info(
        "Model runs on the policy server %s, serving %s. The local path %r is "
        "not used (infer timeout %.1f s).",
        remote["uri"], conn.model_id, pretrained_path, remote["infer_timeout"],
    )
    not_applied = {
        name: value
        for name, value in (("num_inference_steps", num_inference_steps),
                            ("scheduler", scheduler), ("overrides", overrides))
        if value
    }
    if not_applied:
        logger.warning(
            "NOT APPLIED, because the model runs on the policy server: %s. Set "
            "them where the server is started (policy_server.py "
            "--num-inference-steps / --scheduler / --set KEY=VALUE).",
            not_applied,
        )
    return conn


# ── the policy ────────────────────────────────────────────────────────────────

@register_policy("relative_lerobot_policy")
class RelativeLerobotPolicy(Policy):
    """Deploys a lerobot checkpoint trained via lerobot_relative_pose.py.

    This class is the robot-side half: observation history, gripper units,
    state / image checks, command composition, prefetch. The model lives in an
    inference worker reached through a WorkerConnection (worker_connection.py)
    — a subprocess on this machine by default, or a policy server on another
    machine when `server` is set.

    Args:
        env: Manipulator env (rotation_6d obs, use_relative_actions=false).
        pretrained_path: Path to the checkpoint's `pretrained_model` directory.
        device_max_width: Physical gripper width in meters at Gripper.value=1.0
            (0.140 Robotiq 2F-140, 0.085 2F-85, 0.08 Franka Hand). REQUIRED —
            wrong value silently mis-scales the gripper channel both ways.
        reference_width: Shared UMI reference width used at recording (0.09).
        n_action_steps: Execute at most this many steps of each chunk before
            requesting a new one (receding horizon — the rest of the chunk is
            discarded and a fresh one requested). None -> the policy config's
            own value. LOWER it (e.g. 2-4) to re-observe/re-plan more often
            when the control loop runs well below the training fps, which
            shrinks the open-loop window that lets action bias accumulate.
        num_inference_steps: Override the diffusion denoising steps. LOWER it
            (e.g. 10) to speed up inference toward the training fps — the
            single biggest lever on control-loop rate. None -> checkpoint
            default (for a DDPM checkpoint with num_inference_steps=None that
            is num_train_timesteps, e.g. 100). Verify accuracy still holds with
            check_policy_openloop.py --num-inference-steps before trusting a
            low value.
        scheduler: Override the diffusion sampler: "ddim" or "ddpm" (reuses the
            SAME trained betas). A DDPM-trained model can be sampled with DDIM
            at ~10 steps with little quality loss — the recommended way to run
            a 100-step DDPM checkpoint fast. None -> keep the trained scheduler.
        state_input: What the checkpoint's observation.state input was at
            training. "auto" (default) reads pose_repr.json next to the
            checkpoint (missing => absolute, with a warning — all checkpoints
            trained before the wrapper converted observation.state).
            "absolute" / "relative" / "relative_wrt_start" (16-D UMI parity:
            wrt-start rot6d appended server-side, noise off) force it.
        pad_missing_images: Zero-fill image inputs the checkpoint declares but
            the robot cannot produce (a base model's unused camera slots, or
            --policy.empty_cameras padding). DEFAULT FALSE, and deliberately
            so: a missing camera key normally raises, which is how a wrong
            deploy-env camera_name gets caught. Enable ONLY for a checkpoint
            known to declare slots that were blank during training — every
            padded key is logged once at startup.
        overrides: Optional lerobot policy-config overrides (as LerobotPolicy).
        server: Where the model runs. None (default): in a subprocess on this
            machine, which then needs torch, lerobot and the checkpoint. A
            websocket address ("ws://192.168.1.50:8765") or a mapping
            {host, port, infer_timeout_s, connect_timeout_s,
            reconnect_attempts}: on a GPU machine running
            scripts/policy_server.py — this machine then needs neither torch
            nor lerobot nor the checkpoint, and `pretrained_path` is only a
            label. The server owns the checkpoint, so `state_input`,
            `num_inference_steps`, `scheduler` and `overrides` are set THERE
            (its command line); given here they are checked or reported, never
            silently dropped. Everything else in this class — history, gripper
            units, checks, command composition, prefetch — is the same code in
            both modes. See REMOTE_INFERENCE.md.
    """

    # Zero-fill targets for declared image inputs the robot cannot produce.
    # Class-level so every construction path (including tests that bypass
    # __init__) sees the safe default: empty == pad nothing == raise as before.
    _pad_shapes: dict = {}

    # One-shot preflight latches. Class-level for the same reason: a path that
    # bypasses __init__ reads "not checked yet", so the check still runs once
    # instead of raising AttributeError. __init__ shadows both per instance.
    _image_keys_checked: bool = False
    _state_dim_checked: bool = False

    def __init__(
        self,
        env: "ManipulatorBaseEnv",
        pretrained_path: str,
        device_max_width: float | None = None,
        reference_width: float = DEFAULT_REFERENCE_WIDTH,
        n_action_steps: int | None = None,
        num_inference_steps: int | None = None,
        scheduler: str | None = None,
        state_input: str = "auto",
        action_repr: str = "auto",
        target_to_euler: bool = False,
        compose_mode: str = "coupled",
        invert_gripper: bool = False,
        log_actions: int = 0,
        async_inference: bool = False,
        prefetch_lead: int | None = None,
        pad_missing_images: bool = False,
        overrides: dict | None = None,
        server: str | dict | None = None,
    ):
        if compose_mode not in ("coupled", "decoupled"):
            raise ValueError(
                f"compose_mode must be 'coupled' (UMI 'relative', T_base@T_rel) "
                f"or 'decoupled' (UMI 'rel', base-frame position delta), got "
                f"{compose_mode!r}"
            )
        if action_repr not in ("auto", "relative", "absolute"):
            raise ValueError(
                "action_repr must be 'auto', 'relative' or 'absolute', got "
                f"{action_repr!r}"
            )
        if state_input not in ("auto", "absolute", "relative", "relative_wrt_start"):
            raise ValueError(
                "state_input must be 'auto', 'absolute', 'relative' or "
                f"'relative_wrt_start', got {state_input!r}"
            )
        if device_max_width is None:
            raise ValueError(
                "device_max_width is required (meters at gripper value 1.0): "
                "0.140 for Robotiq 2F-140, 0.085 for 2F-85, 0.08 for Franka "
                "Hand. It must match the value used in the record config."
            )
        use_rel = getattr(env.config, "use_relative_actions", True)
        if use_rel:
            raise ValueError(
                "The deploy env must set use_relative_actions: false — this "
                "policy composes ABSOLUTE commands (T_cmd = T_base @ T_rel); "
                "the env's relative branch is a decoupled world-frame add, not "
                "the UMI body-frame composition. See config/envs/"
                "ur7e_robotiq_deploy_umi.yaml."
            )

        self.env = env
        self.reference_width = float(reference_width)
        self.device_max_width = float(device_max_width)
        self.target_to_euler = bool(target_to_euler)
        self.compose_mode = compose_mode
        self.invert_gripper = bool(invert_gripper)

        # log_actions = how many steps to log PER CHUNK (reset every new
        # inference), so later chunks are logged too — not just the first.
        self._log_actions = int(log_actions) > 0
        self._log_actions_n = int(log_actions)
        self._action_log_left = int(log_actions)
        self._requested_n_action_steps = n_action_steps

        # Where the model runs is decided in ONE place, _start_worker. From
        # here on this class only sees a WorkerConnection (worker_connection.py)
        # and behaves the same whether the worker is a local subprocess or sits
        # behind a policy server on another machine.
        self.parent_conn, self.inf_proc = self._start_worker(
            server=server,
            pretrained_path=pretrained_path,
            state_input=state_input,
            overrides=overrides,
            num_inference_steps=num_inference_steps,
            scheduler=scheduler,
        )

        meta = self.parent_conn.recv()
        if isinstance(meta, tuple) and meta[0] == "error":
            raise RuntimeError(f"Inference worker failed to load: {meta[1]}")
        self.meta = meta

        # ACTION representation: does the checkpoint output an ABSOLUTE pose
        # (train_absolute_next_pose.py / train_action_from_target_cartesian.py)
        # or a RELATIVE one (lerobot_relative_pose.py)? Relative composes
        # T_cmd = T_base @ T_rel; absolute sends the pose straight through. Auto
        # reads action_repr.json (absolute marker) next to the checkpoint and
        # falls back to relative, preserving every existing deployment.
        # Resolved AFTER the worker's metadata is in, because a remote worker
        # reports it there (the stamp file is on the server's disk, not here).
        if action_repr == "auto":
            served = meta.get("action_pose_repr")
            ar = (
                {"action": {"pose_repr": served, "source": "policy server handshake"}}
                if served
                else find_action_repr(pretrained_path)
            )
            if ar and ar.get("action", {}).get("pose_repr") == "absolute":
                self.action_repr = "absolute"
                logger.info(
                    "action_repr=auto -> ABSOLUTE (action_repr.json: source=%s). "
                    "Sending the model's pose directly; NOT composing T_base@T_rel.",
                    ar.get("action", {}).get("source", "?"),
                )
            else:
                self.action_repr = "relative"
                logger.info(
                    "action_repr=auto -> RELATIVE (no absolute action_repr.json "
                    "found). Composing T_cmd = T_base @ T_rel (compose_mode=%s).",
                    self.compose_mode,
                )
        else:
            self.action_repr = action_repr
            logger.info("action_repr=%s (explicit).", self.action_repr)

        # Which declared image inputs get zero-filled. Empty unless the caller
        # opted in, so the default path keeps raising on a missing camera.
        self._pad_shapes: dict = {}
        if pad_missing_images:
            renames = meta.get("rename_map") or {}
            producible = {renames.get(k, k) for k in self.env.get_obs()}
            producible |= set(meta.get("object_image_keys") or [])  # the worker makes the crop
            self._pad_shapes = {
                key: shape
                for key, shape in (meta.get("image_shapes") or {}).items()
                if key not in producible
            }
            if self._pad_shapes:
                logger.warning(
                    "pad_missing_images: zero-filling %d image input(s) the robot "
                    "cannot produce: %s. These were blank during training too — if "
                    "a REAL camera is in this list, the deploy env camera_name or "
                    "the checkpoint's rename_map is wrong.",
                    len(self._pad_shapes),
                    sorted(self._pad_shapes),
                )
            else:
                logger.info("pad_missing_images set, but nothing needed padding.")

        self.n_obs_steps = int(meta["n_obs_steps"])
        chunk_len = int(meta["n_action_steps"])
        self.n_action_steps = (
            min(int(n_action_steps), chunk_len) if n_action_steps else chunk_len
        )
        logger.info(
            f"Relative policy ready: n_obs_steps={self.n_obs_steps}, chunk="
            f"{chunk_len}, executing {self.n_action_steps}/chunk, "
            f"image_keys={meta.get('image_keys')}, "
            f"state_input={meta.get('state_input')}"
        )

        from collections import deque

        self._history: deque = deque(maxlen=self.n_obs_steps)
        self._state_dim_checked = False
        self._image_keys_checked = False
        self._chunk: np.ndarray | None = None
        self._chunk_idx = 0
        # Base pose for the CURRENT chunk, captured at observation time
        # (HANDOFF §1.1 DEPLOY INVARIANT; same as RemotePolicy._chunk_base).
        self._chunk_base: np.ndarray | None = None

        # ── async inference (opt-in) ────────────────────────────────────────
        # Default False -> EXACTLY the synchronous behavior (block on recv each
        # new chunk). When True, the NEXT chunk is requested `prefetch_lead`
        # steps before the current one ends and collected without blocking, so
        # the control loop never stalls on inference — letting you keep full
        # denoising steps at a high rate. prefetch_lead=None auto-sizes it from
        # the measured inference latency and tick rate.
        self._async = bool(async_inference)
        self._prefetch_lead = prefetch_lead
        self._pending = False                 # an infer request is in flight
        self._pending_base: np.ndarray | None = None   # obs-time base for it
        self._pending_t0: float | None = None
        self._next_chunk: np.ndarray | None = None     # prefetched, not yet swapped
        # Steps that will elapse between a prefetch's obs and the swap that uses
        # it. The prefetched chunk[j] predicts the pose j+1 steps after ITS obs,
        # so on swap the arm has already advanced `offset` of those — start the
        # new chunk at index `offset`, not 0, or it commands already-passed poses
        # (the arm jerks backward). offset = n_action_steps - idx_at_prefetch.
        self._pending_offset = 0
        if self._async:
            logger.info(
                "Async inference ON (prefetch_lead=%s). Set async_inference: "
                "false for the classic synchronous loop.",
                self._prefetch_lead if self._prefetch_lead is not None else "auto",
            )

        # ── control-loop rate tracking ──────────────────────────────────────
        # Real execution frequency of the policy (how fast the robot actually
        # gets new commands). Compare to the training fps: a large shortfall
        # means the n_obs_steps window spans more real time than in training
        # (OOD obs -> drift). _last_infer_ms is the latency of the most recent
        # chunk inference (usually the bottleneck).
        self._tick_times: deque = deque(maxlen=30)   # wall-clock of recent ticks
        self._last_infer_ms: float = 0.0
        self._rate_log_every = 15                     # log the rate every N ticks
        self._tick_count = 0

    # ── where the model runs ──────────────────────────────────────────────────

    def _start_worker(self, *, server, pretrained_path: str, state_input: str,  # noqa: ANN001
                      overrides: dict | None, num_inference_steps: int | None,
                      scheduler: str | None) -> tuple:
        """Start the inference worker, or reach one that is already running.

        THE one place that decides where the model runs. Everything else in
        this class talks to the returned connection and cannot tell the
        difference.

        Returns:
            (connection, process): a WorkerConnection (worker_connection.py),
            and the local subprocess to join at shutdown — None when the
            worker is on a policy server, which keeps running after we leave.
        """
        remote = parse_server_setting(server)
        if remote is not None:
            return (
                connect_remote_worker(
                    remote,
                    pretrained_path=pretrained_path,
                    state_input=state_input,
                    overrides=overrides,
                    num_inference_steps=num_inference_steps,
                    scheduler=scheduler,
                ),
                None,
            )

        # num_inference_steps / scheduler are applied worker-side on the loaded
        # DIFFUSION model (its step count + scheduler are cached at load time,
        # so a policy.config setattr alone does NOT take effect) — passed
        # explicitly, separate from the generic policy-config overrides.
        #
        # SPAWN, not fork: the worker initializes CUDA (loads the model on the
        # GPU). Linux defaults multiprocessing to 'fork', but CUDA cannot be
        # re-initialized in a forked child once the parent has touched CUDA
        # ("Cannot re-initialize CUDA in forked subprocess") — deploy_policy runs
        # in the ROS process, which does. A spawn context starts a fresh
        # interpreter that initializes CUDA cleanly. inference_worker is a
        # module-level function and every kwarg is picklable, so spawn works;
        # deploy_policy.py has the required `if __name__ == "__main__"` guard.
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        inf_proc = ctx.Process(
            target=inference_worker,
            kwargs={
                "conn": child_conn,
                "pretrained_path": pretrained_path,
                "state_input": state_input,
                "overrides": dict(overrides or {}),
                "num_inference_steps": num_inference_steps,
                "scheduler": scheduler,
            },
            daemon=True,
        )
        inf_proc.start()
        return parent_conn, inf_proc

    # ── client-side geometry ──────────────────────────────────────────────────

    def _current_pose_mat(self) -> np.ndarray:
        """Measured TCP pose as a 4x4 homogeneous matrix."""
        pose = self.env.robot.end_effector_pose
        T = np.eye(4)
        T[:3, :3] = pose.orientation.as_matrix()
        T[:3, 3] = pose.position
        return T

    # ── chunk acquisition (shared by the sync and async loops) ──────────────
    def _send_infer(self) -> np.ndarray:
        """Snapshot the obs-time base and send the current obs window to the worker.

        Returns the base pose (4x4) that the resulting chunk must be composed
        against — captured NOW, the same tick as the newest obs in the window
        (HANDOFF §1.1: base = last obs frame, obs-time not execution-time).
        """
        base = self._current_pose_mat()
        self.parent_conn.send(("infer", list(self._history)))
        return base

    def _recv_chunk(self) -> np.ndarray | None:
        """Block for one chunk result. None on a worker error (caller holds pose)."""
        result = self.parent_conn.recv()
        if isinstance(result, tuple) and result[0] == "error":
            logger.error(f"Inference failed: {result[1]} — holding pose.")
            return None
        return np.asarray(result)

    def _replay_tick_ms(self) -> float:
        """Estimated cost of a REPLAY tick (obs + step, no inference), in ms.

        The MIN consecutive gap over the recent window: replay ticks are the
        fast ones, inference/stall ticks the slow ones, so the minimum is a
        robust estimate of a pure replay tick. Using the MEAN would be polluted
        by the very inference ticks the prefetch is meant to hide, yielding a
        too-small lead and a stall. 0 if not enough samples yet.
        """
        ts = list(self._tick_times)
        gaps = [(ts[i + 1] - ts[i]) * 1e3 for i in range(len(ts) - 1)]
        gaps = [g for g in gaps if g > 0]
        return min(gaps) if gaps else 0.0

    def _effective_prefetch_lead(self) -> int:
        """Steps before a chunk's end to kick off the next inference.

        Explicit prefetch_lead wins. Otherwise auto: enough REPLAY ticks to
        cover the last inference latency (+2 margin), so the next chunk is ready
        just in time and the obs it used is as FRESH as possible. Clamped to
        [1, n_action_steps-1]; if it can't fit, use the max lead (best effort —
        inference longer than a whole chunk will still stall, use fewer
        denoising steps).
        """
        if self._prefetch_lead is not None:
            return max(1, min(int(self._prefetch_lead), self.n_action_steps - 1))
        replay_ms = self._replay_tick_ms()
        if replay_ms <= 0 or self._last_infer_ms <= 0:
            return max(1, self.n_action_steps // 2)
        lead = int(-(-self._last_infer_ms // replay_ms)) + 2  # ceil + margin
        if lead >= self.n_action_steps:
            # Inference is LONGER than a whole chunk's execution time — async
            # cannot hide it. The lead saturates, so each cycle executes ~1
            # (often the farthest-future, least reliable) step and re-plans,
            # which reads as the arm barely moving or oscillating. Make it
            # visible: raise n_action_steps so the chunk outlasts inference, or
            # lower the denoising steps (--num-inference-steps / --scheduler ddim).
            if not getattr(self, "_warned_async_too_slow", False):
                logger.warning(
                    "async inference cannot keep up: last inference %.0f ms > "
                    "chunk execution ~%.0f ms (%d steps x %.0f ms replay). Async "
                    "is DEGENERATE here (barely moves / oscillates). Raise "
                    "n_action_steps above ~%d, or cut denoising steps "
                    "(--num-inference-steps 20 --scheduler ddim).",
                    self._last_infer_ms, self.n_action_steps * replay_ms,
                    self.n_action_steps, replay_ms,
                    int(-(-self._last_infer_ms // replay_ms)) + 2,
                )
                self._warned_async_too_slow = True
        return max(1, min(lead, self.n_action_steps - 1))

    def _to_env_action(self, action: np.ndarray) -> np.ndarray:
        """Model action -> absolute env command in the env's units.

        action_repr 'absolute': the model already outputs the absolute TCP pose
        (train_absolute_next_pose.py), so the command IS action[:9] — no
        composition with the obs-time base. 'relative': compose T_cmd =
        T_base @ T_rel (or the decoupled variant).
        """
        from scipy.spatial.transform import Rotation

        from crisp_gym.util.rot6d import rot6d_to_mat

        if self.action_repr == "absolute":
            # The model's [pos3, rot6d6] IS the absolute target pose. _chunk_base
            # is irrelevant here (do not compose), matching how the dataset's
            # action column was the absolute next_tcp_pose / target_cartesian.
            T_cmd = np.eye(4)
            T_cmd[:3, :3] = rot6d_to_mat(np.asarray(action[3:9]))
            T_cmd[:3, 3] = np.asarray(action[:3])
        elif self.compose_mode == "decoupled":
            # UMI 'rel' (legacy/decoupled): position is a BASE-frame delta
            # (NOT rotated by the current EE orientation), rotation composes
            # in the body frame. Use only if the checkpoint was trained with
            # action_pose_repr: rel rather than relative.
            T_cmd = np.eye(4)
            T_cmd[:3, :3] = (
                rot6d_to_mat(np.asarray(action[3:9])) @ self._chunk_base[:3, :3]
            )
            T_cmd[:3, 3] = np.asarray(action[:3]) + self._chunk_base[:3, 3]
        else:  # coupled (UMI 'relative'): T_cmd = T_base @ T_rel
            T_cmd = compose_relative_pose(action[:9], self._chunk_base)

        pos = T_cmd[:3, 3]
        rot = Rotation.from_matrix(T_cmd[:3, :3])
        rep = self.env.config.orientation_representation
        rep_value = getattr(rep, "value", rep)
        if rep_value == "quaternion":
            rot_arr = rot.as_quat()
        elif rep_value == "angle_axis":
            rot_arr = rot.as_rotvec()
        elif rep_value == "rotation_6d":
            from crisp_gym.util.rot6d import mat_to_rot6d

            rot_arr = mat_to_rot6d(rot.as_matrix())
        else:  # euler
            rot_arr = rot.as_euler("xyz")

        # gripper is the LAST action dim (robust to any pose-dim count).
        # invert_gripper: obs, command and UMI record-config action all share the
        # device convention (0=closed/1=open), so it stays FALSE by default. It
        # exists only for LEGACY datasets whose action gripper was stored in an
        # inverted convention (e.g. migrated demos where the action gripper ==
        # an inverted obs at t+1); for those, flip it back before commanding,
        # otherwise the gripper oscillates (cmd close -> cmd open -> ...).
        a_grip = float(action[-1])
        if self.invert_gripper:
            a_grip = 1.0 - a_grip
        gripper = gripper_ref_to_device(
            a_grip, self.reference_width, self.device_max_width
        )

        if self._log_actions and self._action_log_left > 0:
            self._action_log_left -= 1
            # T_base_tcp_current — the OBS-time TCP pose used as the
            # composition base: T_cmd = T_base_tcp_current @ T_rel.
            Tb = self._chunk_base
            base_euler = Rotation.from_matrix(Tb[:3, :3]).as_euler("xyz")
            # (a) MODEL OUTPUT — relative action, EE/body frame (identity
            #     current frame -> pure translation reads as EE-axis motion),
            #     INCLUDING the raw gripper value the policy predicts.
            model_euler = Rotation.from_matrix(
                rot6d_to_mat(np.asarray(action[3:9]))
            ).as_euler("xyz")
            # In absolute mode the model output IS the pose (not an EE-frame
            # delta), so label it accordingly; the numbers are the raw output.
            model_label = "abs   " if self.action_repr == "absolute" else "rel(EE)"
            mode_label = self.action_repr if self.action_repr == "absolute" else self.compose_mode
            # (c) gripper value actually PUBLISHED to the gripper ROS2 topic:
            #     crisp_py Gripper.set_target(t) publishes _unnormalize(t) =
            #     (max-min)*t + min (GripperCommand position / command topic).
            g_min = float(getattr(self.env.gripper, "min_value", 0.0))
            g_max = float(getattr(self.env.gripper, "max_value", 1.0))
            topic_cmd = (g_max - g_min) * float(np.clip(gripper, 0.0, 1.0)) + g_min
            # (b) CIC INPUT — absolute command, ROBOT-BASE frame.
            cmd_euler = rot.as_euler("xyz")
            logger.info(
                "[base ] T_base_tcp_current pos=%s rot_euler=%s"
                % (np.round(Tb[:3, 3], 4).tolist(),
                   np.round(base_euler, 4).tolist())
            )
            logger.info(
                "[action] MODEL %s  pos=%s rot_euler=%s grip=%.4f  (dim=%d)"
                % (model_label,
                   np.round(action[:3], 4).tolist(),
                   np.round(model_euler, 4).tolist(),
                   float(action[-1]), len(action))
            )
            logger.info(
                "[action] CIC   abs(base) pos=%s rot_euler=%s  "
                "(mode=%s, Δpos_base=%s, |Δ|=%.1fmm)"
                % (np.round(pos, 4).tolist(),
                   np.round(cmd_euler, 4).tolist(),
                   mode_label,
                   np.round(pos - Tb[:3, 3], 4).tolist(),
                   float(np.linalg.norm(pos - Tb[:3, 3]) * 1000))
            )
            logger.info(
                "[gripper] model=%.4f -> invert(%s)=%.4f -> device=%.4f "
                "-> ROS2 topic cmd=%.4f  (gripper norm range min=%.3f max=%.3f)"
                % (float(action[-1]), self.invert_gripper,
                   (1.0 - float(action[-1])) if self.invert_gripper else float(action[-1]),
                   float(gripper), topic_cmd, g_min, g_max)
            )

        return np.concatenate([pos, rot_arr, [gripper]]).astype(np.float32)

    def _maybe_autofix_target_euler(self, obs_raw: dict) -> None:
        """Enable target_to_euler if it would make the state dim match.

        Migrated-Euler datasets keep observation.state.target as 6-D Euler; a
        rot6d deploy env emits it as 9-D, leaving the built state exactly 3
        dims too large. If reducing the 9-D target to 6-D Euler makes the total
        match the checkpoint, flip the flag automatically (and log it) so a
        wiped config value doesn't block deployment.
        """
        expected = self.meta.get("state_dim")
        if not expected:
            return
        try:
            frame = build_obs_frame(
                obs_raw, self.reference_width, self.device_max_width,
                image_keys=self.meta.get("image_keys"), target_to_euler=False,
            )
        except Exception:
            return
        wrt = 6 if self.meta.get("state_input") == "relative_wrt_start" else 0
        built = int(frame["observation.state"].shape[-1])
        tgt = frame.get("observation.state.target")
        has_target9 = tgt is not None and int(np.asarray(tgt).shape[-1]) == 9
        if built + wrt != int(expected) and has_target9 and (built - 3) + wrt == int(expected):
            logger.warning(
                "[auto] observation.state is 3 dims too large and a 9-D target "
                "is present -> enabling target_to_euler (migrated-Euler layout). "
                "Set target_to_euler explicitly to silence this."
            )
            self.target_to_euler = True

    def _verify_state_dim(self, frame: dict) -> None:
        """Fail BEFORE inference if the built observation.state cannot match
        the checkpoint's normalizer — a mismatch inside lerobot's normalize
        step is a cryptic 'size of tensor a must match tensor b' error.
        """
        if self._state_dim_checked:
            return
        self._state_dim_checked = True
        expected = self.meta.get("state_dim")
        if not expected:
            return
        wrt_extra = 6 if self.meta.get("state_input") == "relative_wrt_start" else 0
        obj_extra = int(self.meta.get("object_dims") or 0)
        built = int(frame["observation.state"].shape[-1])
        if built + wrt_extra + obj_extra != int(expected):
            parts = {
                k: int(np.prod(np.asarray(v).shape))
                for k, v in frame.items()
                if k.startswith("observation.state.")
            }
            raise ValueError(
                f"observation.state dim mismatch: checkpoint expects {expected}, "
                f"client built {built}"
                + (f" (+{wrt_extra} wrt-start appended in the worker)" if wrt_extra else "")
                + (f" (+{obj_extra} object-target values appended in the worker)" if obj_extra else "")
                + f". Sub-keys from the env (insertion order): {parts}. "
                "Fix by making the deploy env config produce the SAME state "
                "components (observations_to_include_to_state / sensors) and "
                "representations as the RECORDING env of the training dataset "
                "— compare with the dataset's info.json "
                "features['observation.state']['names']. For datasets migrated "
                "from the Euler recorder, the state's target sub-key stayed "
                "6-D Euler — set target_to_euler: true in the policy config. "
                "If the wrt-start +6 is wrong for this checkpoint, a stale "
                "pose_repr.json from another run may sit in a parent directory "
                "of --path; override with state_input: 'absolute' or 'relative'."
            )

    def _verify_image_keys(self, frame: dict) -> None:
        """Fail BEFORE inference if a camera the checkpoint declares is absent
        from the built frame — a deploy-env `camera_name` that disagrees with
        the training dataset otherwise surfaces as a bare KeyError inside the
        worker's batch assembly, indistinguishable from a policy whose
        preprocessor consumed the image keys.
        """
        if self._image_keys_checked:
            return
        self._image_keys_checked = True
        expected = list(self.meta.get("image_keys") or [])
        synthesized = set(self.meta.get("object_image_keys") or [])  # the worker adds these
        missing = [k for k in expected if k not in frame and k not in synthesized]
        if not expected or not missing:
            return
        produced = sorted(k for k in frame if k.startswith("observation.images"))
        renames = self.meta.get("rename_map") or {}
        raise ValueError(
            f"camera key mismatch: the checkpoint expects {expected}, the "
            f"deploy env produced {produced}"
            + (f" (after the train-time rename_map {renames})" if renames else "")
            + f". Missing: {missing}. Fix by setting the deploy env camera's "
            "`camera_name` to the name the RECORDING env used (the suffix "
            "after 'observation.images.'), or by giving the checkpoint a "
            "rename_map. Use pad_missing_images only for slots that were blank "
            "during training too."
        )

    # ── Policy interface ──────────────────────────────────────────────────────

    def make_data_fn(self) -> Callable[[], Tuple[Observation, Action]]:
        """Observation/action generator driving env.step (recording-loop hook)."""

        def _fn() -> tuple:
            tick_start = time.monotonic()
            obs_raw: Observation = self.env.get_obs()
            # On the first tick, auto-enable target_to_euler if the state is
            # exactly 3 dims too big AND there is a 9-D target sub-key — the
            # signature of a migrated-Euler dataset (target stored 6-D Euler).
            # Saves re-setting the config after every git pull.
            if not self._state_dim_checked and not self.target_to_euler:
                self._maybe_autofix_target_euler(obs_raw)
            frame = build_obs_frame(
                obs_raw,
                self.reference_width,
                self.device_max_width,
                image_keys=self.meta.get("image_keys"),
                target_to_euler=self.target_to_euler,
                rename_map=self.meta.get("rename_map"),
                pad_image_shapes=self._pad_shapes,
            )
            self._verify_state_dim(frame)
            self._verify_image_keys(frame)
            self._history.append(frame)

            if self._log_actions and self._action_log_left > 0:
                # What gripper value the MODEL is being fed (must vary as the
                # gripper moves, else the model can't learn to actuate it).
                g_obs = float(np.asarray(frame["observation.state.gripper"]).reshape(-1)[0])
                g_raw = float(getattr(self.env.gripper, "value", float("nan")))
                logger.info(
                    "[gripper-obs] fed_to_model=%.4f  (raw gripper.value=%.4f, "
                    "env obs = value, 0=closed/1=open)" % (g_obs, g_raw)
                )
                # Absolute TCP pose the model is being fed this tick — the
                # observation.state the policy consumes (rot6d decoded to euler
                # for readability). This is the RAW absolute obs in the record
                # frame, BEFORE the server-side relative conversion.
                from scipy.spatial.transform import Rotation
                from crisp_gym.util.rot6d import rot6d_to_mat

                cart = np.asarray(frame["observation.state.cartesian"], dtype=np.float64)
                obs_euler = Rotation.from_matrix(rot6d_to_mat(cart[3:9])).as_euler("xyz")
                state_vec = np.asarray(frame["observation.state"], dtype=np.float64)
                sub_keys = [k for k in frame if k.startswith("observation.state.")]
                logger.info(
                    "[obs-state] cartesian abs pos=%s rot_euler=%s gripper=%.4f  "
                    "(observation.state dim=%d, sub-keys=%s)"
                    % (np.round(cart[:3], 4).tolist(),
                       np.round(obs_euler, 4).tolist(),
                       g_obs,
                       int(state_vec.shape[0]),
                       sub_keys)
                )

            if not self._async:
                # ── SYNCHRONOUS (default): block for a new chunk when exhausted.
                if self._chunk is None or self._chunk_idx >= min(
                    self.n_action_steps, len(self._chunk)
                ):
                    # Snapshot the base pose NOW — the same tick as the newest
                    # obs of the window being sent (training base = last obs).
                    t0 = time.monotonic()
                    chunk_base = self._send_infer()
                    result = self._recv_chunk()
                    if result is None:
                        return obs_raw, None
                    self._chunk = result
                    self._chunk_idx = 0
                    self._chunk_base = chunk_base
                    self._last_infer_ms = (time.monotonic() - t0) * 1e3
                    # Re-arm per-chunk logging so every new chunk logs its first
                    # _log_actions_n steps (not only the very first chunk).
                    self._action_log_left = self._log_actions_n
                    logger.debug(
                        f"Chunk {self._chunk.shape} in {self._last_infer_ms:.1f} ms"
                    )
            else:
                # ── ASYNC: overlap inference with chunk execution.
                # (a) Bootstrap: the very first chunk must block.
                if self._chunk is None:
                    t0 = time.monotonic()
                    base = self._send_infer()
                    result = self._recv_chunk()
                    if result is None:
                        return obs_raw, None
                    self._chunk, self._chunk_idx, self._chunk_base = result, 0, base
                    self._last_infer_ms = (time.monotonic() - t0) * 1e3
                    self._action_log_left = self._log_actions_n
                # (b) Collect a prefetched result if it has arrived (non-blocking).
                if self._pending and self.parent_conn.poll(0):
                    self._next_chunk = self._recv_chunk()   # may be None on error
                    self._pending = False
                # (c) Prefetch the next chunk once we are `lead` steps from the
                #     end — its base is the pose NOW (obs-time for that window).
                lead = self._effective_prefetch_lead()
                if (
                    not self._pending
                    and self._next_chunk is None
                    and self._chunk_idx >= self.n_action_steps - lead
                ):
                    # Steps still to run before the swap = how far into the new
                    # chunk we'll already be by the time we use it.
                    self._pending_offset = self.n_action_steps - self._chunk_idx
                    self._pending_t0 = time.monotonic()
                    self._pending_base = self._send_infer()
                    self._pending = True
                # (d) Swap when the current chunk is exhausted.
                if self._chunk_idx >= min(self.n_action_steps, len(self._chunk)):
                    if self._next_chunk is None and self._pending:
                        # Inference slower than the chunk — block for it (a stall,
                        # rare once lead is right; raise prefetch_lead if frequent).
                        self._next_chunk = self._recv_chunk()
                        self._pending = False
                    if self._next_chunk is not None:
                        self._chunk = self._next_chunk
                        self._chunk_base = self._pending_base
                        # Skip the steps already executed since the prefetch obs
                        # (see _pending_offset) so we command the NEXT pose, not
                        # a passed one.
                        self._chunk_idx = min(self._pending_offset, len(self._chunk) - 1)
                        self._next_chunk = None
                        if self._pending_t0 is not None:
                            self._last_infer_ms = (time.monotonic() - self._pending_t0) * 1e3
                        self._action_log_left = self._log_actions_n
                    else:
                        # Prefetch errored / nothing pending: re-issue, blocking.
                        t0 = time.monotonic()
                        base = self._send_infer()
                        result = self._recv_chunk()
                        if result is None:
                            return obs_raw, None
                        self._chunk, self._chunk_idx, self._chunk_base = result, 0, base
                        self._last_infer_ms = (time.monotonic() - t0) * 1e3
                        self._action_log_left = self._log_actions_n

            action = self._chunk[self._chunk_idx]
            self._chunk_idx += 1
            env_action = self._to_env_action(action)

            try:
                self.env.step(env_action, block=False)
            except Exception as e:
                logger.exception(f"Error during environment step: {e}")

            # ── real execution-rate log ─────────────────────────────────────
            # Wall-clock frequency at which the robot actually receives new
            # commands. Ticks on an inference chunk are slow (~ the model
            # latency); ticks replaying a cached chunk step are fast. The mean
            # over a rolling window is the effective control rate to compare
            # against the training fps.
            self._tick_times.append(tick_start)
            self._tick_count += 1
            if len(self._tick_times) >= 2 and self._tick_count % self._rate_log_every == 0:
                span = self._tick_times[-1] - self._tick_times[0]
                fps = (len(self._tick_times) - 1) / span if span > 0 else float("inf")
                inferred = self._chunk_idx == 1  # this tick just ran inference
                logger.info(
                    "[rate] effective control ~%.2f FPS (mean over last %d ticks) "
                    "| last inference %.0f ms | executing %d/%d of each chunk%s"
                    % (fps, len(self._tick_times), self._last_infer_ms,
                       self.n_action_steps, len(self._chunk) if self._chunk is not None else 0,
                       "  <-- inference tick" if inferred else "")
                )

            return obs_raw, env_action

        return _fn

    def reset(self):
        """Clear obs history / chunk state here and policy queues in the worker."""
        # Drain an in-flight async prefetch: the worker will still send its
        # result (it processes messages in order), so read and discard it now,
        # or the next tick would poll a stale chunk from the pipe.
        if self._pending:
            try:
                self.parent_conn.recv()
            except Exception:
                pass
            self._pending = False
        self._pending_base = None
        self._pending_t0 = None
        self._next_chunk = None
        self._history.clear()
        self._chunk = None
        self._chunk_idx = 0
        self._chunk_base = None
        self.parent_conn.send(("reset", None))

    def shutdown(self):
        """Stop the inference worker (local) or say goodbye to the server (remote)."""
        try:
            self.parent_conn.send(None)
        except Exception:
            pass
        if self.inf_proc is not None:
            self.inf_proc.join(timeout=10.0)
        else:
            # Remote: the server and its model keep running. Wait for the
            # goodbye to go out so the server is free for the next process.
            try:
                self.parent_conn.close()
            except Exception:
                pass


# ── worker (subprocess: torch + lerobot live only here) ───────────────────────

def _apply_diffusion_speed(policy, num_inference_steps, scheduler, wlog):  # noqa: ANN001
    """Apply inference-speed settings on a loaded DIFFUSION policy.

    lerobot caches the denoising step count and the noise scheduler on
    policy.diffusion at load time, so setting policy.config alone is a no-op.
    Here we (1) optionally swap the sampler to DDIM/DDPM reusing the SAME
    trained betas (DDPM-train + DDIM-infer is standard and valid), and
    (2) set the cached num_inference_steps. No-op for non-diffusion policies.
    """
    diff = getattr(policy, "diffusion", None)
    if diff is None:
        if num_inference_steps is not None or scheduler is not None:
            wlog.warning("[RelInference] num_inference_steps/scheduler ignored "
                         "(policy is not a diffusion policy).")
        return
    if scheduler is not None and hasattr(diff, "noise_scheduler"):
        want = str(scheduler).upper()
        cur = diff.noise_scheduler
        try:
            if want == "DDIM":
                from diffusers import DDIMScheduler
                diff.noise_scheduler = DDIMScheduler.from_config(cur.config)
            elif want == "DDPM":
                from diffusers import DDPMScheduler
                diff.noise_scheduler = DDPMScheduler.from_config(cur.config)
            else:
                raise ValueError(f"unknown scheduler {scheduler!r} (use ddim/ddpm)")
            wlog.info(f"[RelInference] noise scheduler -> {want} "
                      "(same trained betas; DDPM-train/DDIM-infer is valid)")
        except Exception as e:
            wlog.warning(f"[RelInference] scheduler swap failed: {e}")
    if num_inference_steps is not None:
        n = int(num_inference_steps)
        if hasattr(diff, "num_inference_steps"):
            diff.num_inference_steps = n           # the value actually used
        try:
            policy.config.num_inference_steps = n  # keep config in sync
        except Exception:
            pass
        wlog.info(f"[RelInference] num_inference_steps -> {n}")


def inference_worker(conn, pretrained_path: str, overrides: dict,
                     state_input: str = "auto",
                     num_inference_steps=None, scheduler=None):  # noqa: ANN001
    """Load the checkpoint; per request, run the obs window through the policy
    queues and return one raw-unit action chunk (numpy (n, dim)).

    Mirrors lerobot_policy.inference_worker's loading path (lerobot 0.4.4:
    processors carry normalization; the stats are the RELATIVE ones recomputed
    at training time and saved with the checkpoint).
    """
    from crisp_gym.util.setup_logger import setup_logging

    setup_logging()
    wlog = logging.getLogger(__name__ + ".worker")

    try:
        import torch
        from lerobot.configs.train import TrainPipelineConfig
        from lerobot.policies.factory import get_policy_class
        from lerobot.policies.utils import populate_queues

        try:
            from lerobot.constants import OBS_IMAGES
        except ImportError:  # older/newer layout
            OBS_IMAGES = "observation.images"
        try:
            from lerobot.constants import ACTION
        except ImportError:
            ACTION = "action"

        from crisp_gym.util.lerobot_features import numpy_obs_to_torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wlog.info(f"[RelInference] Loading {pretrained_path} on {device} ...")

        train_config = TrainPipelineConfig.from_pretrained(pretrained_path)
        if train_config.policy is None:
            raise ValueError(f"No policy config in {pretrained_path}")
        policy_cls = get_policy_class(train_config.policy.type)
        policy = policy_cls.from_pretrained(pretrained_path)
        for k, v in (overrides or {}).items():
            wlog.warning(f"[RelInference] Override {k}: "
                         f"{getattr(policy.config, k, None)} -> {v}")
            setattr(policy.config, k, v)
        # inference-speed knobs applied on the loaded diffusion model (cached
        # scheduler / step count — a config setattr alone would not take effect)
        _apply_diffusion_speed(policy, num_inference_steps, scheduler, wlog)
        policy.to(device).eval()
        policy.reset()

        if not hasattr(policy, "predict_action_chunk"):
            raise RuntimeError(
                f"{type(policy).__name__} has no predict_action_chunk (needs "
                "lerobot >= 0.4). Chunk-wise inference is required to keep the "
                "obs-time composition base."
            )

        preprocessor = postprocessor = None
        try:
            from lerobot.policies.factory import make_pre_post_processors

            preprocessor, postprocessor = make_pre_post_processors(
                policy_cfg=policy.config, pretrained_path=pretrained_path
            )
            wlog.info("[RelInference] Using lerobot pre/post processors.")
        except ImportError:
            wlog.info("[RelInference] No processor support; assuming the "
                      "policy normalizes internally.")

        # ── what did this checkpoint train on? (pose_repr.json provenance) ──
        # Three generations:
        #   absolute           — pre-fix checkpoints (no stamp / no fields)
        #   relative           — state converted, 10-D
        #   relative_wrt_start — state converted + wrt-start appended (16-D,
        #                        UMI parity)
        pose_repr = find_pose_repr(pretrained_path)
        if state_input == "auto":
            obs_stamp = (pose_repr or {}).get("observation", {})
            stamped = obs_stamp.get("observation.state", "")
            if str(stamped).startswith("relative"):
                state_mode = (
                    "relative_wrt_start"
                    if obs_stamp.get("state_includes_wrt_start")
                    else "relative"
                )
            else:
                state_mode = "absolute"
                if pose_repr is None:
                    wlog.warning(
                        "[RelInference] No pose_repr.json found next to the "
                        "checkpoint — assuming ABSOLUTE observation.state "
                        "(all checkpoints trained before the wrapper converted "
                        "observation.state). Force with state_input if wrong."
                    )
        else:
            state_mode = state_input
        wlog.info(f"[RelInference] observation.state input mode: {state_mode}")
        wlog.info(
            "[RelInference] checkpoint input_features: "
            f"{list(getattr(policy.config, 'input_features', {}) or {})}"
        )

        image_features = list(getattr(policy.config, "image_features", []) or [])
        in_feats = getattr(policy.config, "input_features", {}) or {}
        image_shapes = {
            k: tuple(int(d) for d in getattr(in_feats[k], "shape", ()) or ())
            for k in image_features
            if k in in_feats
        }
        rename_map = find_rename_map(pretrained_path)
        if rename_map:
            wlog.info(f"[RelInference] train-time rename_map: {rename_map}")

        state_dim = None
        try:
            if "observation.state" in in_feats:
                state_dim = int(np.prod(in_feats["observation.state"].shape))
        except Exception:
            pass

        # input_features can disagree with the normalization statistics: a
        # finetune started from a base model (--policy.path) keeps the BASE
        # feature shapes while the stats are refit on the new data. The stats
        # are what runs, so ask them. A checkpoint whose metadata is correct
        # returns the same number and takes an identical path.
        if preprocessor is not None and state_dim:
            try:
                import re as _re

                import torch as _torch

                probe = {
                    k: _torch.zeros((1, *tuple(int(d) for d in getattr(v, "shape", ()) or ())))
                    for k, v in in_feats.items()
                }
                probe["task"] = "probe"
                preprocessor(probe)
            except RuntimeError as exc:
                m = _re.search(
                    r"tensor a \((\d+)\) must match the size of tensor b \((\d+)\)",
                    str(exc),
                )
                if m and int(m.group(1)) == state_dim:
                    wlog.warning(
                        "[RelInference] checkpoint input_features says "
                        f"observation.state is {state_dim}, but its normalization "
                        f"statistics want {m.group(2)}. The stats are what runs; "
                        "using them. (Typical when a finetune keeps the base "
                        "model's input_features.)"
                    )
                    state_dim = int(m.group(2))
            except Exception:  # noqa: BLE001
                pass
        # ── object targets (a build_object_dataset.py copy) ────────────────
        # The checkpoint's observation.state carries (x, y, visible) per SAM3
        # target, and it may take a crop camera. Both are rebuilt HERE, on the
        # frames of each window, with the code that built the training copy.
        object_record = (pose_repr or {}).get("object_targets")
        fixed_record = (pose_repr or {}).get("fixed_crops")
        object_detector = None
        _ot = None
        if object_record or fixed_record:
            try:
                from crisp_gym.scripts import object_targets as _ot
            except ImportError:  # a scripts-only checkout (policy server box)
                import sys as _sys
                from pathlib import Path as _Path

                _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
                import object_targets as _ot
        if fixed_record:
            # Cameras cut from a fixed region of another camera (a
            # build_fixed_crop_dataset.py copy, e.g. fingertip close-ups).
            wlog.info(
                "[RelInference] fixed crops %s from camera %s",
                [c["key"] for c in fixed_record["crops"]], fixed_record["camera"],
            )
        if object_record:
            object_detector = _ot.detector_for(object_record)
            wlog.info(
                "[RelInference] object targets %s from camera %s (SAM3 %s)%s",
                object_record["targets"], object_record["camera"], object_record.get("sam3"),
                f"; crop camera {object_record['crop_key']} around {object_record['crop_target']}"
                if object_record.get("crop_key") else "",
            )
        object_crop_key = (object_record or {}).get("crop_key")
        synthesized_keys = ([object_crop_key] if object_crop_key else []) + [
            c["key"] for c in (fixed_record or {}).get("crops", [])]
        meta = {
            "n_obs_steps": int(getattr(policy.config, "n_obs_steps", 1)),
            "n_action_steps": int(getattr(policy.config, "n_action_steps", 1)),
            "image_keys": image_features,
            "policy_type": train_config.policy.type,
            "state_input": state_mode,
            # Total observation.state dim the checkpoint's normalizer expects —
            # the client verifies its built state against this BEFORE the first
            # inference (a mismatch inside the normalizer is cryptic).
            "state_dim": state_dim,
            # Train-time dataset->checkpoint key renaming; {} for checkpoints
            # trained without --rename_map, which makes the client a no-op.
            "rename_map": rename_map,
            "image_shapes": image_shapes,
            # Dims the worker appends to observation.state (object targets) and
            # cameras it synthesizes (the crop): the client must not expect
            # them from the env.
            "object_dims": len((object_record or {}).get("state_names") or []),
            "object_image_keys": [rename_map.get(k, k) for k in synthesized_keys],
        }
        conn.send(meta)
        wlog.info(f"[RelInference] Ready: {meta}")

        first_infer = True
        episode_start_pose = None  # captured on the first infer after reset

        def _prepare(frame: dict) -> dict:
            batch = numpy_obs_to_torch(frame)
            if preprocessor is not None:
                batch = preprocessor(batch)
            # Stack the per-camera keys into the single observation.images
            # tensor diffusion/ACT/VQ-BeT consume — but only if they SURVIVED
            # the preprocessor. GR00T's pack step packs every camera into one
            # `video` tensor and pops every observation.images.* key, so the
            # stack would KeyError on a key the checkpoint legitimately
            # declares. Policies that keep the keys take the identical path as
            # before (and stack for themselves in select_action anyway).
            if image_features and all(key in batch for key in image_features):
                batch = dict(batch)
                batch[OBS_IMAGES] = torch.stack(
                    [batch[key] for key in image_features], dim=-4
                )
            return batch

        while True:
            msg = conn.recv()
            if msg is None:
                break
            kind, payload = msg
            if kind == "reset":
                policy.reset()
                episode_start_pose = None  # next infer re-captures it
                if preprocessor is not None:
                    preprocessor.reset()
                    postprocessor.reset()
                continue
            if kind != "infer":
                wlog.warning(f"[RelInference] Unknown message {kind!r}")
                continue
            try:
                # Server-side obs conversion (mirrors the training wrapper /
                # the remote server's role). Order matters and mirrors
                # training: wrt-start is computed from the ABSOLUTE poses
                # first, then the window is re-expressed against its LAST
                # frame (which only rewrites dims 0-8, keeping the appended
                # wrt dims intact).
                window = payload
                if fixed_record:
                    window = _ot.window_with_fixed_crops(window, fixed_record, rename_map)
                    if first_infer:
                        wlog.info(
                            "[RelInference] CHECK first fixed crops %s",
                            {rename_map.get(c["key"], c["key"]): (
                                list(np.shape(window[-1][rename_map.get(c["key"], c["key"])])), c["pixels"])
                             for c in fixed_record["crops"]},
                        )
                if object_detector is not None:
                    # Before wrt-start: training appends wrt AFTER the on-disk
                    # state, which already ends with the objects block.
                    t_obj = time.monotonic()
                    window = _ot.window_with_objects(window, object_record, object_detector, rename_map)
                    if first_infer:
                        objs = np.asarray(window[-1][object_record.get("state_key", "observation.state.objects")])
                        wlog.info(
                            "[RelInference] CHECK first object targets %s = %s (SAM3 %.0f ms for %d frames)",
                            object_record.get("state_names"), np.round(objs, 3).tolist(),
                            (time.monotonic() - t_obj) * 1e3, len(window),
                        )
                if state_mode == "relative_wrt_start":
                    if episode_start_pose is None:
                        # Episode start = first obs after reset = the oldest
                        # frame of the first post-reset window (noise OFF).
                        episode_start_pose = np.asarray(
                            window[0]["observation.state"][:9], np.float64
                        ).copy()
                        wlog.info(
                            "[RelInference] Captured episode-start pose for "
                            f"wrt_start: {np.round(episode_start_pose, 4).tolist()}"
                        )
                    window = append_wrt_start_to_window(window, episode_start_pose)
                if state_mode in ("relative", "relative_wrt_start"):
                    window = convert_window_state_to_relative(window)
                if first_infer:
                    # One-shot sanity print: what the policy actually eats.
                    # Relative state => |pos| ~ 0 and rot6d ~ [1,0,0,0,1,0];
                    # absolute state => workspace-scale positions (~0.3-0.8 m).
                    s = np.asarray(window[-1]["observation.state"], np.float64)
                    wlog.info(
                        "[RelInference] CHECK first observation.state fed to "
                        f"the policy ({state_mode} mode): "
                        f"{np.round(s, 4).tolist()}"
                    )
                    wlog.info(
                        f"[RelInference] CHECK |pos| = {np.linalg.norm(s[:3]):.4f} m "
                        f"-> looks {'RELATIVE (near zero)' if np.linalg.norm(s[:3]) < 0.05 else 'ABSOLUTE (workspace scale)'}"
                    )
                    first_infer = False
                with torch.inference_mode():
                    # Deterministic windowing: rebuild the obs queues from the
                    # client's window every request (deques cap at n_obs_steps;
                    # populate_queues pads a short window by repeating the
                    # first frame, matching lerobot's own reset behavior).
                    policy.reset()
                    batch = None
                    for frame in window:
                        batch = _prepare(frame)
                        # The lerobot preprocessor injects an `action` key into
                        # the observation batch; left in, populate_queues pushes
                        # it into the policy's ACTION queue and
                        # predict_action_chunk then torch.stacks a NoneType.
                        # select_action drops it for the same reason — mirror it.
                        batch.pop(ACTION, None)
                        # Observation-queue policies (diffusion/ACT/VQ-BeT)
                        # want the window pushed through populate_queues;
                        # predict_action_chunk then stacks the queues into the
                        # n_obs_steps dimension. GR00T keeps NO observation
                        # queue — its reset() builds an action queue only and
                        # predict_action_chunk consumes the batch directly — so
                        # touching _queues raises AttributeError there. With
                        # n_obs_steps=1 the window is one frame anyway, which
                        # IS the batch that gets predicted on.
                        if hasattr(policy, "_queues"):
                            policy._queues = populate_queues(policy._queues, batch)
                    actions = policy.predict_action_chunk(batch)
                    if postprocessor is not None:
                        actions = postprocessor(actions)
                chunk = actions.squeeze(0).to("cpu").numpy()
                conn.send(chunk)
            except Exception as e:  # keep serving; client holds pose
                wlog.exception(f"[RelInference] infer failed: {e}")
                conn.send(("error", str(e)))
    except Exception as e:
        wlog.exception(f"[RelInference] worker died: {e}")
        try:
            conn.send(("error", str(e)))
        except Exception:
            pass
    finally:
        conn.close()
        wlog.info("[RelInference] Worker shut down.")
