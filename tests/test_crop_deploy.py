"""relative_crop_lerobot_policy: deploy checkpoints with crop cameras / SAM3 object inputs, beside the original.

relative_lerobot_policy.py stays as it was; the crop policy wraps its worker's
connection (InputsConnection completes each observation window) and extends
its two client checks. deploy_policy_crops.py is deploy_policy.py with that
policy as the default; policy_server.py serves it with --crop-inputs.

A full run (a real multi_task_dit checkpoint, local and through the server) is
not repeated here: it needs lerobot's multi_task_dit extra and the CLIP
weights. These tests cover every piece of the path without them.

Run: python -m pytest tests/test_crop_deploy.py -v
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from crisp_gym.policy import relative_crop_lerobot_policy as rcp  # noqa: E402
from crisp_gym.policy import relative_lerobot_policy as rlp  # noqa: E402

HAVE_CV2 = importlib.util.find_spec("cv2") is not None
needs_cv2 = pytest.mark.skipif(not HAVE_CV2, reason="needs opencv")
CAM = "observation.images.oakw_cam"
TIPS = "observation.images.oakw_cam_tips"
FIXED = {"version": 1, "camera": CAM, "image_size": [48, 64],
         "crops": [{"name": "tips", "box": [0.3, 0.55, 0.7, 1.0], "key": TIPS, "pixels": [19, 26, 45, 48]}]}


def image(v=0):
    img = np.zeros((48, 64, 3), np.uint8)
    img[26:48, 19:45] = 200
    img[0, 0] = v
    return img


def frame(v=0):
    return {"observation.state": np.zeros(10, np.float32), CAM: image(v), "task": "press"}


class Pipe:
    """One end of a pipe: recv() from a script, send() recorded."""

    def __init__(self, incoming):
        self.incoming = list(incoming)
        self.sent = []

    def recv(self):
        return self.incoming.pop(0)

    def send(self, obj):
        self.sent.append(obj)

    def poll(self, timeout=0):
        return bool(self.incoming)


# ── the original stays the original ──────────────────────────────────────────


def test_relative_lerobot_policy_has_none_of_the_crop_code():
    src = (REPO / "crisp_gym" / "policy" / "relative_lerobot_policy.py").read_text()
    for word in ("object_image_keys", "object_dims", "fixed_crops", "object_targets", "window_with_"):
        assert word not in src, word


def test_both_policies_are_registered_and_have_configs():
    from crisp_gym.policy.policy import policy_registry

    assert policy_registry["relative_lerobot_policy"] is rlp.RelativeLerobotPolicy
    assert policy_registry["relative_crop_lerobot_policy"] is rcp.RelativeCropLerobotPolicy
    assert issubclass(rcp.RelativeCropLerobotPolicy, rlp.RelativeLerobotPolicy)
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((REPO / "crisp_gym/config/policy/relative_crop_lerobot_policy.yaml").read_text())
    orig = yaml.safe_load((REPO / "crisp_gym/config/policy/relative_lerobot_policy.yaml").read_text())
    assert cfg.pop("name") == "relative_crop_lerobot_policy" and orig.pop("name") == "relative_lerobot_policy"
    assert cfg == orig                                       # the same settings, the same defaults


# ── the worker side: completing each window ──────────────────────────────────


@needs_cv2
def test_the_connection_adds_the_crop_before_the_worker_reads_the_window():
    window = [frame(1), frame(2)]
    pipe = Pipe([("reset", None), ("infer", window), None])
    conn = rcp.InputsConnection(pipe, fixed=FIXED, objects=None)
    assert conn.recv() == ("reset", None)
    kind, got = conn.recv()
    assert kind == "infer" and [TIPS in f for f in got] == [True, True]
    assert got[0][TIPS].shape == (48, 64, 3) and got[0][TIPS].dtype == np.uint8
    assert got[1][TIPS][-1, -1].tolist() == [200, 200, 200]   # cut from the "fingers" region
    assert TIPS not in window[0]                              # the caller's frames are untouched
    assert conn.recv() is None
    assert pipe.sent == []


@needs_cv2
def test_a_window_that_cannot_be_completed_is_an_inference_error_and_the_next_is_read():
    bad = [{"observation.state": np.zeros(10, np.float32), "observation.images.other": image()}]
    pipe = Pipe([("infer", bad), ("infer", [frame()])])
    conn = rcp.InputsConnection(pipe, fixed=FIXED, objects=None)
    kind, got = conn.recv()
    assert kind == "infer" and TIPS in got[0]
    assert len(pipe.sent) == 1 and pipe.sent[0][0] == "error" and "fixed crops need camera" in pipe.sent[0][1]


def test_the_first_metadata_says_what_the_worker_makes():
    pipe = Pipe([])
    objects = {"state_names": ["button_x", "button_y", "button_visible"], "crop_key": "observation.images.cam_crop"}
    conn = rcp.InputsConnection(pipe, fixed=FIXED, objects=objects, rename_map={TIPS: "observation.images.tips"})
    conn.send({"n_obs_steps": 2, "state_dim": 19})
    conn.send(np.zeros((8, 10)))
    meta = pipe.sent[0]
    assert meta["object_dims"] == 3 and meta["inputs_worker"] == "relative_crop"
    assert meta["object_image_keys"] == ["observation.images.tips", "observation.images.cam_crop"]
    assert isinstance(pipe.sent[1], np.ndarray)


def test_object_values_are_appended_before_the_worker_appends_wrt_start():
    calls = []

    class FakeOT:
        def window_with_fixed_crops(self, window, record, renames):
            calls.append("crops")
            return window

        def window_with_objects(self, window, record, detector, renames):
            calls.append("objects")
            return [{**f, "observation.state": np.append(f["observation.state"], [0.1, 0.2, 1.0]),
                     "observation.state.objects": np.array([0.1, 0.2, 1.0])} for f in window]

    objects = {"state_names": ["b_x", "b_y", "b_visible"], "state_key": "observation.state.objects"}
    conn = rcp.InputsConnection(Pipe([("infer", [frame()])]), fixed=FIXED, objects=objects, ot=FakeOT())
    _, got = conn.recv()
    assert calls == ["crops", "objects"] and got[0]["observation.state"].shape == (13,)


def test_the_worker_wraps_the_original_only_for_a_checkpoint_with_inputs(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(rlp, "inference_worker", lambda conn, path, *a, **kw: seen.append((conn, a, kw)))
    monkeypatch.setattr(rlp, "find_rename_map", lambda path: {})
    monkeypatch.setattr(rlp, "find_pose_repr", lambda path: {})
    pipe = Pipe([])
    rcp.inference_worker(pipe, str(tmp_path), {"x": 1}, state_input="absolute")
    assert seen[-1] == (pipe, ({"x": 1},), {"state_input": "absolute"})   # forwarded as given
    monkeypatch.setattr(rlp, "find_pose_repr", lambda path: {"fixed_crops": FIXED})
    rcp.inference_worker(pipe, str(tmp_path), {})
    assert isinstance(seen[-1][0], rcp.InputsConnection) and seen[-1][0].fixed == FIXED


def test_the_worker_never_calls_itself_while_an_older_start_up_has_swapped_it_in(monkeypatch):
    calls = []
    monkeypatch.setattr(rcp, "_ORIGINAL_WORKER", lambda conn, path, *a, **kw: calls.append("original"))
    monkeypatch.setattr(rlp, "inference_worker", rcp.inference_worker)   # as during an older start-up
    monkeypatch.setattr(rlp, "find_pose_repr", lambda path: {})
    rcp.inference_worker(Pipe([]), "ckpt", {})
    assert calls == ["original"]


# ── where the crop boxes come from ───────────────────────────────────────────


def test_records_come_from_pose_repr_then_files_beside_the_checkpoint_then_the_dataset(tmp_path):
    ckpt = tmp_path / "run" / "checkpoints" / "104280" / "pretrained_model"
    ckpt.mkdir(parents=True)
    assert rcp.locate_records(str(ckpt)) == {}
    dataset = tmp_path / "datasets" / "merged_tips"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta" / "fixed_crops.json").write_text(json.dumps({**FIXED, "where": "dataset"}))
    (ckpt / "train_config.json").write_text(json.dumps({"dataset": {"root": str(dataset)}}))
    assert rcp.locate_records(str(ckpt))["fixed_crops"][0]["where"] == "dataset"
    (ckpt / "fixed_crops.json").write_text(json.dumps({**FIXED, "where": "copied"}))
    rec, where = rcp.locate_records(str(ckpt))["fixed_crops"]
    assert rec["where"] == "copied" and where == str(ckpt / "fixed_crops.json")
    (tmp_path / "run" / "pose_repr.json").write_text(json.dumps({"fixed_crops": {**FIXED, "where": "stamp"}}))
    rec, where = rcp.locate_records(str(ckpt))["fixed_crops"]
    assert rec["where"] == "stamp" and where == "pose_repr.json"
    fixed, objects = rcp.input_records(str(ckpt))
    assert fixed["where"] == "stamp" and objects is None


# ── an older relative_lerobot_policy, and checkpoints without pose_repr.json ─


def test_an_older_policy_class_gets_the_crop_worker_through_its_own_start_up(monkeypatch, tmp_path):
    started = {}

    def old_init(self, env, pretrained_path, device_max_width=None, reference_width=0.05, action_repr="auto",
                 state_input="auto"):
        started["worker"] = rlp.inference_worker     # what an old __init__ hands to Process(target=...)
        self.meta = {"inputs_worker": "relative_crop", "object_image_keys": [TIPS]}
        self._pad_shapes = {}

    monkeypatch.setattr(rlp.RelativeLerobotPolicy, "__init__", old_init)
    monkeypatch.delattr(rlp.RelativeLerobotPolicy, "_start_worker")
    (tmp_path / "pose_repr.json").write_text(json.dumps({"fixed_crops": FIXED}))
    original = rlp.inference_worker
    rcp.RelativeCropLerobotPolicy(env=None, pretrained_path=str(tmp_path), device_max_width=0.05, server=None)
    assert started["worker"] is rcp.inference_worker and rlp.inference_worker is original
    with pytest.raises(ValueError, match="cannot reach a policy server"):
        rcp.RelativeCropLerobotPolicy(env=None, pretrained_path="remote", device_max_width=0.05,
                                      action_repr="relative", server="ws://gpu:8765")


def test_action_repr_auto_is_refused_for_a_checkpoint_without_pose_repr(monkeypatch, tmp_path):
    def init(self, *a, **k):
        self.meta = {"inputs_worker": "relative_crop"}
        self._pad_shapes = {}

    monkeypatch.setattr(rlp.RelativeLerobotPolicy, "__init__", init)
    with pytest.raises(ValueError, match="groot_crop_lerobot_policy"):
        rcp.RelativeCropLerobotPolicy(env=None, pretrained_path=str(tmp_path), device_max_width=0.05)
    rcp.RelativeCropLerobotPolicy(env=None, pretrained_path=str(tmp_path), device_max_width=0.05,
                                  action_repr="absolute", state_input="absolute")


def test_the_groot_crop_config_matches_the_groot_config_except_its_name():
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((REPO / "crisp_gym/config/policy/groot_crop_lerobot_policy.yaml").read_text())
    orig = yaml.safe_load((REPO / "crisp_gym/config/policy/groot_lerobot_policy.yaml").read_text())
    assert cfg.pop("name") == "relative_crop_lerobot_policy" and orig.pop("name") == "relative_lerobot_policy"
    assert cfg == orig and cfg["action_repr"] == "absolute" and cfg["state_input"] == "absolute"


def test_a_detector_that_cannot_load_is_reported_as_a_load_error(monkeypatch):
    monkeypatch.setattr(rlp, "find_pose_repr", lambda path: {"object_targets": {"targets": [["b", "red"]],
                                                                              "camera": CAM, "sam3": "sam3"}})
    monkeypatch.setattr(rlp, "find_rename_map", lambda path: {})
    ot = rcp.object_targets_module()
    monkeypatch.setattr(ot, "detector_for", lambda record: (_ for _ in ()).throw(SystemExit("SAM3 is not installed")))
    pipe = Pipe([])
    with pytest.raises(SystemExit):
        rcp.inference_worker(pipe, "ckpt", {})
    monkeypatch.setattr(ot, "detector_for", lambda record: (_ for _ in ()).throw(RuntimeError("no GPU")))
    rcp.inference_worker(pipe, "ckpt", {})
    assert pipe.sent[-1] == ("error", "crop inputs: no GPU")


# ── the client side ──────────────────────────────────────────────────────────


def bare(meta):
    pol = object.__new__(rcp.RelativeCropLerobotPolicy)
    pol.meta, pol._state_dim_checked, pol._image_keys_checked = meta, False, False
    return pol


def test_the_client_counts_the_workers_object_dims_and_crop_cameras():
    meta = {"state_dim": 22, "state_input": "relative_wrt_start", "object_dims": 6,
            "image_keys": [CAM, TIPS], "object_image_keys": [TIPS]}
    f = {"observation.state": np.zeros(10, np.float32), CAM: image()}
    pol = bare(meta)
    pol._verify_state_dim(f)                                  # 10 + 6 wrt + 6 objects = 22
    pol._verify_image_keys(f)                                 # the crop comes from the worker
    assert pol.meta is meta
    with pytest.raises(ValueError, match="dim mismatch.*6 object-target values"):
        bare({**meta, "state_dim": 23})._verify_state_dim(f)
    with pytest.raises(ValueError, match="camera key mismatch"):
        bare({**meta, "image_keys": [CAM, TIPS, "observation.images.other"]})._verify_image_keys(f)


def test_the_original_client_would_refuse_this_checkpoint():
    meta = {"state_dim": 16, "state_input": "relative_wrt_start", "image_keys": [CAM, TIPS]}
    pol = object.__new__(rlp.RelativeLerobotPolicy)
    pol.meta, pol._image_keys_checked = meta, False
    with pytest.raises(ValueError, match="camera key mismatch.*oakw_cam_tips"):
        pol._verify_image_keys({CAM: image()})


def test_a_server_without_the_crop_worker_is_refused(monkeypatch):
    def fake_init(self, *a, **k):
        self.meta = {"image_keys": [CAM, TIPS]}
        self._pad_shapes = {}

    monkeypatch.setattr(rlp.RelativeLerobotPolicy, "__init__", fake_init)
    with pytest.raises(RuntimeError, match="--crop-inputs"):
        rcp.RelativeCropLerobotPolicy()

    def crop_init(self, *a, **k):
        self.meta = {"image_keys": [CAM, TIPS], "object_image_keys": [TIPS], "inputs_worker": "relative_crop"}
        self._pad_shapes = {TIPS: (3, 48, 64)}

    monkeypatch.setattr(rlp.RelativeLerobotPolicy, "__init__", crop_init)
    pol = rcp.RelativeCropLerobotPolicy()
    assert pol._pad_shapes == {}                              # never zero-filled


def test_the_local_subprocess_runs_the_crop_worker(monkeypatch):
    import multiprocessing as mp

    started = {}

    class Ctx:
        def Pipe(self):  # noqa: N802
            return "parent", "child"

        def Process(self, target, kwargs, daemon):  # noqa: N802
            started.update(target=target, kwargs=kwargs)
            return types.SimpleNamespace(start=lambda: None)

    monkeypatch.setattr(mp, "get_context", lambda kind: Ctx())
    pol = object.__new__(rcp.RelativeCropLerobotPolicy)
    conn, _ = pol._start_worker(server=None, pretrained_path="ckpt", state_input="auto", overrides=None,
                                num_inference_steps=None, scheduler=None)
    assert conn == "parent" and started["target"] is rcp.inference_worker
    assert started["kwargs"]["pretrained_path"] == "ckpt" and started["kwargs"]["conn"] == "child"


# ── deploy_policy_crops.py and policy_server.py --crop-inputs ────────────────


def _load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_crop_deploy_script_adds_its_policy_config_per_path(tmp_path):
    dpc = _load_script("deploy_policy_crops", REPO / "crisp_gym" / "scripts" / "deploy_policy_crops.py")
    assert dpc.with_crop_policy(["--env-config", "franka", "--path", "a"]) == [
        "--env-config", "franka", "--path", "a", "--policy-config", "relative_crop_lerobot_policy"]
    assert dpc.with_crop_policy(["--path", "a", "--path=b"]).count("relative_crop_lerobot_policy") == 2
    assert dpc.with_crop_policy([]) == ["--policy-config", "relative_crop_lerobot_policy"]
    kept = ["--path", "a", "--policy-config", "relative_lerobot_policy"]
    assert dpc.with_crop_policy(kept) == kept
    assert dpc.paths_of(["--path", "a", "--path=b", "--env-config", "x"]) == ["a", "b"]
    ckpt = tmp_path / "run" / "checkpoints" / "last" / "pretrained_model"
    ckpt.mkdir(parents=True)
    (tmp_path / "run" / "pose_repr.json").write_text(json.dumps({"fixed_crops": FIXED}))
    assert dpc.describe(str(ckpt)) == f"fixed crops {TIPS} = box [0.3, 0.55, 0.7, 1.0] of {CAM} (from pose_repr.json)"


def test_the_server_refuses_a_crop_checkpoint_without_the_flag(tmp_path, capfd):
    pytest.importorskip("msgpack")
    pytest.importorskip("websockets")
    ps = _load_script("policy_server_crops", REPO / "scripts" / "policy_server.py")
    if ps.missing_requirements():
        pytest.skip(f"policy_server needs {ps.missing_requirements()}")
    ckpt = tmp_path / "pretrained_model"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "pose_repr.json").write_text(json.dumps({"fixed_crops": FIXED}))
    assert ps.main(["--path", str(ckpt)]) == 2             # main() sets up its own logging: read stderr
    err = capfd.readouterr().err
    assert "--crop-inputs" in err and TIPS in err
    assert "--crop-inputs" in ps.build_parser().format_help()
