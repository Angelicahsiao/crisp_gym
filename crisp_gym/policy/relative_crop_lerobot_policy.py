"""relative_lerobot_policy for checkpoints with inputs the robot does not produce.

A checkpoint trained on a copy made by build_fixed_crop_dataset.py (fixed
close-ups, e.g. of the fingertips) or build_object_dataset.py (SAM3 object
targets: (x, y, visible) per target in observation.state, and a crop around
one target) takes inputs no camera or sensor on the robot gives. The training
wrapper (lerobot_relative_pose.py) records them in the checkpoint's
pose_repr.json under "fixed_crops" / "object_targets". This policy rebuilds
them from every observation window the model is about to see, with
crisp_gym/scripts/object_targets.py, the code that built the training copy.

Everything else is RelativeLerobotPolicy, unchanged. This module does not edit
relative_lerobot_policy.py; it wraps it:

    worker   inference_worker() here runs relative_lerobot_policy's own
             inference_worker() behind a connection (InputsConnection) that
             completes each window before the worker reads it: the crop
             cameras are cut from their source camera, and the object values
             are appended to observation.state BEFORE the worker appends
             wrt-start (the order the training wrapper used). The metadata the
             worker sends gets "object_dims" and "object_image_keys", and
             "inputs_worker" to say this worker is the one serving.
    client   RelativeCropLerobotPolicy extends the two start-up checks: the
             state the robot sends is object_dims shorter than the
             checkpoint's, and the crop cameras are not expected from the env.

Deploy:   python -m crisp_gym.scripts.deploy_policy_crops --env-config ... --path .../pretrained_model
          (deploy_policy.py with --policy-config relative_crop_lerobot_policy does the same)
Server:   python scripts/policy_server.py --path .../pretrained_model --crop-inputs
          and server: in config/policy/relative_crop_lerobot_policy.yaml.

The module top imports neither torch nor lerobot (as relative_lerobot_policy),
so a robot machine that only talks to a policy server can import it.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from crisp_gym.policy import relative_lerobot_policy as rlp
from crisp_gym.policy.policy import register_policy

logger = logging.getLogger(__name__)

WORKER_NAME = "relative_crop"


def object_targets_module():
    """crisp_gym/scripts/object_targets.py, also from a checkout where scripts/ is not a package."""
    try:
        from crisp_gym.scripts import object_targets as ot
    except ImportError:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import object_targets as ot
    return ot


def input_records(pretrained_path: str) -> tuple[dict | None, dict | None]:
    """(fixed_crops record, object_targets record) of a checkpoint; None for each it does not have."""
    pose_repr = rlp.find_pose_repr(pretrained_path) or {}
    return pose_repr.get("fixed_crops") or None, pose_repr.get("object_targets") or None


def synthesized_image_keys(fixed: dict | None, objects: dict | None, rename_map: dict | None) -> list[str]:
    """The camera keys this worker makes, after the checkpoint's train-time renames."""
    renames = rename_map or {}
    keys = [c["key"] for c in (fixed or {}).get("crops", [])]
    if (objects or {}).get("crop_key"):
        keys.append(objects["crop_key"])
    return [renames.get(k, k) for k in keys]


class InputsConnection:
    """The worker's connection, completing each observation window on its way in.

    recv(): an ("infer", window) message comes back with the crop cameras and
    object values added (frames are copied, never changed in place). If that
    fails (a missing camera, SAM3 failing), the client gets ("error", reason),
    its usual inference-failure reply, and the next message is read.
    send(): the first metadata dict gets object_dims, object_image_keys and
    inputs_worker. Everything else passes through.
    """

    def __init__(self, conn, *, fixed: dict | None, objects: dict | None, detector=None,
                 rename_map: dict | None = None, ot=None, log: logging.Logger | None = None):
        self._conn = conn
        self.fixed = fixed
        self.objects = objects
        self.detector = detector
        self.renames = rename_map or {}
        self.ot = ot or object_targets_module()
        self.log = log or logger
        self._meta_sent = False
        self._first = True

    def complete(self, window):
        t0 = time.monotonic()
        if self.fixed:
            window = self.ot.window_with_fixed_crops(window, self.fixed, self.renames)
        if self.objects:
            window = self.ot.window_with_objects(window, self.objects, self.detector, self.renames)
        if self._first:
            self._first = False
            self._log_first(window, time.monotonic() - t0)
        return window

    def _log_first(self, window, seconds: float) -> None:
        """What the first window got (never fails the inference it describes)."""
        try:
            last = window[-1]
            made = synthesized_image_keys(self.fixed, self.objects, self.renames)
            self.log.info("[CropInputs] CHECK first window: %s made in %.0f ms for %d frames",
                          {k: list(np.shape(last[k])) if k in last else "MISSING" for k in made},
                          seconds * 1e3, len(window))
            if self.fixed:
                self.log.info("[CropInputs] fixed crop pixel boxes %s",
                              {c["key"]: c.get("pixels") for c in self.fixed["crops"]})
            if self.objects:
                key = self.objects.get("state_key", "observation.state.objects")
                self.log.info("[CropInputs] CHECK first object targets %s = %s", self.objects.get("state_names"),
                              np.round(np.asarray(last[key]), 3).tolist() if key in last else "MISSING")
        except Exception as exc:  # noqa: BLE001
            self.log.warning("[CropInputs] could not log the first window: %s", exc)

    def recv(self):
        while True:
            msg = self._conn.recv()
            if not (isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "infer"):
                return msg
            try:
                return ("infer", self.complete(msg[1]))
            except Exception as exc:  # noqa: BLE001
                self.log.error("[CropInputs] could not complete the observation window: %s", exc)
                self._conn.send(("error", f"crop inputs: {exc}"))

    def send(self, obj):
        if not self._meta_sent and isinstance(obj, dict) and "n_obs_steps" in obj:
            self._meta_sent = True
            obj = {
                **obj,
                "object_dims": len((self.objects or {}).get("state_names") or []),
                "object_image_keys": synthesized_image_keys(self.fixed, self.objects, self.renames),
                "inputs_worker": WORKER_NAME,
            }
        return self._conn.send(obj)

    def __getattr__(self, name):  # poll, close, fileno, ...
        return getattr(self._conn, name)


def inference_worker(conn, pretrained_path: str, overrides: dict, state_input: str = "auto",
                     num_inference_steps=None, scheduler=None):  # noqa: ANN001
    """relative_lerobot_policy.inference_worker with the checkpoint's derived inputs added to each window.

    Same arguments, so policy_server.py and the local subprocess start it the
    same way. A checkpoint without a fixed_crops / object_targets record runs
    exactly as under relative_lerobot_policy.
    """
    from crisp_gym.util.setup_logger import setup_logging

    setup_logging()
    wlog = logging.getLogger(__name__ + ".worker")
    fixed, objects = input_records(pretrained_path)
    if not fixed and not objects:
        wlog.warning("[CropInputs] %s has no fixed_crops or object_targets record in pose_repr.json; "
                     "running as relative_lerobot_policy", pretrained_path)
        return rlp.inference_worker(conn, pretrained_path, overrides, state_input=state_input,
                                    num_inference_steps=num_inference_steps, scheduler=scheduler)
    try:
        ot = object_targets_module()
        rename_map = rlp.find_rename_map(pretrained_path)
        detector = None
        if fixed:
            wlog.info("[CropInputs] fixed crops %s cut from %s", [c["key"] for c in fixed["crops"]], fixed["camera"])
        if objects:
            detector = ot.detector_for(objects)
            wlog.info("[CropInputs] object targets %s from %s (SAM3 %s)%s", objects["targets"], objects["camera"],
                      objects.get("sam3"),
                      f"; crop camera {objects['crop_key']} around {objects['crop_target']}"
                      if objects.get("crop_key") else "")
    except Exception as exc:  # noqa: BLE001
        wlog.exception("[CropInputs] cannot prepare the derived inputs")
        conn.send(("error", f"crop inputs: {exc}"))
        return None
    proxy = InputsConnection(conn, fixed=fixed, objects=objects, detector=detector, rename_map=rename_map,
                             ot=ot, log=wlog)
    return rlp.inference_worker(proxy, pretrained_path, overrides, state_input=state_input,
                                num_inference_steps=num_inference_steps, scheduler=scheduler)


@register_policy("relative_crop_lerobot_policy")
class RelativeCropLerobotPolicy(rlp.RelativeLerobotPolicy):
    """RelativeLerobotPolicy whose worker adds fixed crops and SAM3 object inputs (see the module docstring)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.meta.get("inputs_worker") != WORKER_NAME:
            raise RuntimeError(
                "the inference worker serving this policy does not add crop / object inputs: a policy "
                "server must be started with --crop-inputs (scripts/policy_server.py --path ... "
                "--crop-inputs), or use relative_lerobot_policy for a checkpoint without them"
            )
        made = set(self.meta.get("object_image_keys") or [])
        for key in made:  # the worker makes these; never zero-fill them
            self._pad_shapes.pop(key, None)
        logger.info("relative_crop_lerobot_policy: the worker makes %s%s", sorted(made) or "no cameras",
                    f" and {self.meta['object_dims']} object-target state values"
                    if self.meta.get("object_dims") else "")

    def _start_worker(self, *, server, pretrained_path: str, state_input: str,  # noqa: ANN001
                      overrides: dict | None, num_inference_steps: int | None,
                      scheduler: str | None) -> tuple:
        """As RelativeLerobotPolicy's, with this module's worker in the local subprocess.

        A policy server runs whichever worker it was started with; the
        constructor checks the metadata says it is this one.
        """
        if rlp.parse_server_setting(server) is not None:
            return super()._start_worker(server=server, pretrained_path=pretrained_path, state_input=state_input,
                                         overrides=overrides, num_inference_steps=num_inference_steps,
                                         scheduler=scheduler)
        import multiprocessing as mp

        # spawn, as RelativeLerobotPolicy (the worker initializes CUDA)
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

    def _verify_state_dim(self, frame: dict) -> None:
        """The checkpoint's state includes object_dims values the worker appends; the robot sends the rest."""
        extra = int(self.meta.get("object_dims") or 0)
        if not extra or not self.meta.get("state_dim"):
            return super()._verify_state_dim(frame)
        meta = self.meta
        self.meta = {**meta, "state_dim": int(meta["state_dim"]) - extra}
        try:
            super()._verify_state_dim(frame)
        except ValueError as exc:
            raise ValueError(f"{exc} (the checkpoint's {meta['state_dim']} state dims include {extra} "
                             "object-target values the worker appends)") from None
        finally:
            self.meta = meta

    def _verify_image_keys(self, frame: dict) -> None:
        """The crop cameras come from the worker, not from the env."""
        made = set(self.meta.get("object_image_keys") or [])
        if not made:
            return super()._verify_image_keys(frame)
        meta = self.meta
        self.meta = {**meta, "image_keys": [k for k in meta.get("image_keys") or [] if k not in made]}
        try:
            super()._verify_image_keys(frame)
        finally:
            self.meta = meta
