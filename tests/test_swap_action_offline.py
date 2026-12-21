"""Test the offline action-swap core (swap_arm + feature guard), numpy-only.

swap_action_offline.py rewrites the `action` column on disk so its arm dims come
from extra.target_cartesian, keeping the gripper. The parquet/stats plumbing is
reused (and already tested) from migrate_euler_delta_to_rot6d.py; here we pin the
pure logic: the arm is replaced, the gripper survives, the input is not mutated,
and the feature guard rejects a missing target or a wrong-width action.

pandas + the migrate import are stubbed so this runs anywhere numpy is present.

Run:  python tests/test_swap_action_offline.py   (or via pytest)
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np


def _load_by_path(name, path):
    """Import the file at `path` as module `name`."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # registered first: dataclasses and pickle look a module up by its name
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


REPO = Path(__file__).resolve().parents[1]


def _load():
    stub = types.ModuleType("migrate_euler_delta_to_rot6d")
    stub.data_parquet_files = lambda *a, **k: []
    stub.load_info = lambda *a, **k: {}
    stub.update_stats_files = lambda *a, **k: None
    sys.modules["migrate_euler_delta_to_rot6d"] = stub
    sys.modules.setdefault("pandas", types.ModuleType("pandas"))
    return _load_by_path(
        "swap_offline", str(REPO / "crisp_gym" / "scripts" / "swap_action_offline.py")
    )


def test_swap_arm_replaces_arm_keeps_gripper_and_does_not_mutate():
    m = _load()
    act = np.array(
        [[-1, -1, -1, -1, -1, -1, -1, -1, -1, 0.3], [-2, -2, -2, -2, -2, -2, -2, -2, -2, 0.7]],
        dtype=np.float32,
    )
    tc = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1]], dtype=np.float32)
    out = m.swap_arm(act, tc)
    assert out.shape == (2, 10)
    assert np.allclose(out[:, :9], tc), "arm dims must become target_cartesian"
    assert np.allclose(out[:, 9], [0.3, 0.7]), "gripper (dim 9) must be preserved"
    assert np.allclose(act[:, :9], [[-1] * 9, [-2] * 9]), "input act must not be mutated"


def test_features_guard_rejects_missing_target():
    m = _load()
    try:
        m._assert_features({"features": {"action": {"shape": [10]}}})
        raise AssertionError("missing target not rejected")
    except KeyError as e:
        assert "extra.target_cartesian" in str(e)


def test_features_guard_rejects_wrong_action_dim():
    m = _load()
    try:
        m._assert_features(
            {
                "features": {
                    "action": {"shape": [7]},
                    "extra.target_cartesian": {"shape": [9]},
                }
            }
        )
        raise AssertionError("wrong action dim not rejected")
    except ValueError as e:
        assert "10D" in str(e)


def test_features_guard_accepts_valid():
    m = _load()
    m._assert_features(
        {
            "features": {
                "action": {"shape": [10]},
                "extra.target_cartesian": {"shape": [9]},
            }
        }
    )


def test_features_guard_checks_the_chosen_source_column():
    # --source extra.command_relabelled (relabel_command.py's column, ROADMAP F8)
    m = _load()
    source = "extra.command_relabelled"
    try:
        m._assert_features(
            {"features": {"action": {"shape": [10]}, "extra.target_cartesian": {"shape": [9]}}},
            source=source,
        )
        raise AssertionError("missing source column not rejected")
    except KeyError as e:
        assert source in str(e)
    m._assert_features(
        {"features": {"action": {"shape": [10]}, source: {"shape": [9]}}}, source=source
    )


def test_swap_arm_takes_the_gripper_from_a_column_when_given():
    # --gripper-source extra.gripper_target: the COMMANDED opening, which keeps
    # squeezing below an object's width where the measured width stalls on it
    m = _load()
    act = np.array([[-1] * 9 + [0.6], [-2] * 9 + [0.6]], dtype=np.float32)
    tc = np.arange(18, dtype=np.float32).reshape(2, 9)
    target = np.array([[0.0], [0.25]], dtype=np.float32)
    out = m.swap_arm(act, tc, gripper=target)
    assert np.allclose(out[:, :9], tc)
    assert np.allclose(out[:, 9], [0.0, 0.25]), "gripper must become the gripper column"
    assert np.allclose(act[:, 9], 0.6), "input mutated"
    # without one, the recorded gripper stays (the default, as before)
    assert np.allclose(m.swap_arm(act, tc)[:, 9], 0.6)


def test_features_guard_checks_the_gripper_column():
    m = _load()
    base = {"action": {"shape": [10]}, "extra.target_cartesian": {"shape": [9]}}
    try:
        m._assert_features({"features": base}, gripper_source="extra.gripper_target")
        raise AssertionError("missing gripper column not rejected")
    except KeyError as e:
        assert "extra.gripper_target" in str(e)
    try:
        m._assert_features(
            {"features": {**base, "extra.gripper_target": {"shape": [2]}}},
            gripper_source="extra.gripper_target",
        )
        raise AssertionError("a 2-D gripper column not rejected")
    except ValueError as e:
        assert "1D" in str(e)
    m._assert_features(
        {"features": {**base, "extra.gripper_target": {"shape": [1]}}},
        gripper_source="extra.gripper_target",
    )


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} offline-swap tests passed.")
