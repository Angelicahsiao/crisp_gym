"""scripts/scene_track_check.sh: the four commands it builds, its skips and its gates.

A FAKE `python` first on PATH records each argv and exits 0, so the exact
commands handed to the pre-fill, RoboTracker, the builder and the open-loop
check are captured after bash's quoting, without lerobot, torch or a GPU.
(`python3`, which the script uses only to count episodes, stays the real one.)
The tools themselves have their own tests; the full chain was also run on CPU
with real lerobot data for steps 3-4 (see the commit message).
"""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "scene_track_check.sh"
TOOLS = REPO / "crisp_gym" / "scripts"


@pytest.fixture
def layout(tmp_path):
    scene = tmp_path / "datasets" / "scene_b" / "lerobot"
    (scene / "meta").mkdir(parents=True)
    (scene / "meta" / "info.json").write_text(json.dumps({"total_episodes": 3}))
    ckpt = tmp_path / "run" / "checkpoints" / "last" / "pretrained_model"
    ckpt.mkdir(parents=True)
    ref = tmp_path / "datasets" / "franka" / "lerobot"
    ref.mkdir(parents=True)
    queries = tmp_path / "datasets" / "franka" / "track_queries.json"
    queries.write_text("{}")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "python"
    fake.write_text(textwrap.dedent("""\
        #!/usr/bin/env python3
        import json, os, sys
        with open(os.environ["FAKE_PY_LOG"], "a") as f:
            f.write(json.dumps(sys.argv[1:]) + "\\n")
        sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
    """))
    fake.chmod(0o755)
    env = {"DATASET": str(scene), "CKPT": str(ckpt), "REF_DATASET": str(ref),
           "REF_QUERIES": str(queries)}
    return {"tmp": tmp_path, "scene": scene, "env": env, "bin": fake_bin,
            "log": tmp_path / "calls.jsonl", "out": tmp_path / "datasets" / "scene_b_scene_check"}


def _run(layout, env=None, args=()):
    e = dict(os.environ)
    e["PATH"] = f"{layout['bin']}{os.pathsep}{e['PATH']}"
    e["FAKE_PY_LOG"] = str(layout["log"])
    e.update(layout["env"])
    e.update(env or {})
    proc = subprocess.run(["bash", str(SCRIPT), *args], env=e, capture_output=True, text=True)
    calls = ([json.loads(x) for x in layout["log"].read_text().splitlines()]
             if layout["log"].exists() else [])
    return proc, calls


def _tool(call):
    return Path(call[0]).name


def _value(call, flag):
    i = call.index(flag)
    return call[i + 1]


def test_the_four_steps_in_order_with_their_arguments(layout):
    proc, calls = _run(layout, {"ROBOTRACK": "/rt", "REF_EPISODE": "4"}, args=["--num-inference-steps", "10"])
    assert proc.returncode == 0, proc.stderr
    assert [_tool(c) for c in calls] == [
        "prefill_track_points.py", "track_points.py", "build_track_dataset.py", "check_policy_openloop.py"]
    out = layout["out"]
    prefill, track, build, check = calls
    assert _value(prefill, "--root") == str(layout["scene"])
    assert _value(prefill, "--out") == f"{out}/suggestions.json"
    assert _value(prefill, "--reference-episode") == "4" and _value(prefill, "--robotrack-repo") == "/rt"
    assert _value(track, "--queries") == f"{out}/suggestions.json"
    assert track[track.index("--preview") + 1:track.index("--preview") + 4] == ["0", "1", "2"]
    assert _value(build, "--out") == f"{out}/track_copy"
    assert _value(check, "--repo-id") == f"{out}/track_copy"
    assert check[check.index("--episodes") + 1:check.index("--episodes") + 4] == ["0", "1", "2"]
    assert _value(check, "--track-score-json") == f"{out}/score.json"
    assert "--track-score" in check and "--occlusion" not in check
    assert check[-2:] == ["--num-inference-steps", "10"]  # extra arguments go last


def test_occlusion_on_request(layout):
    _, calls = _run(layout, {"OCCLUSION": "1"})
    assert _value(calls[-1], "--occlusion") == f"{layout['out']}/occlusion"


def test_finished_steps_are_skipped(layout):
    out = layout["out"]
    (out / "tracks").mkdir(parents=True)
    (out / "suggestions.json").write_text("{}")
    for e in range(3):
        (out / "tracks" / f"episode_{e:06d}.npz").write_text("")
    (out / "track_copy" / "meta").mkdir(parents=True)
    (out / "track_copy" / "meta" / "track_targets.json").write_text("{}")
    proc, calls = _run(layout)
    assert proc.returncode == 0
    assert [_tool(c) for c in calls] == ["check_policy_openloop.py"]
    assert "not redone" in proc.stdout and "not rebuilt" in proc.stdout


def test_missing_tracks_are_tracked_again(layout):
    out = layout["out"]
    (out / "tracks").mkdir(parents=True)
    (out / "suggestions.json").write_text("{}")
    (out / "tracks" / "episode_000000.npz").write_text("")  # 1 of 3
    _, calls = _run(layout)
    assert [_tool(c) for c in calls][:2] == ["track_points.py", "build_track_dataset.py"]


def test_an_interrupted_build_is_refused(layout):
    (layout["out"] / "track_copy").mkdir(parents=True)
    (layout["out"] / "suggestions.json").write_text("{}")
    proc, calls = _run(layout)
    assert proc.returncode == 2 and "interrupted build" in proc.stderr
    assert "build_track_dataset.py" not in [_tool(c) for c in calls]


def test_dry_run_runs_nothing(layout):
    proc, calls = _run(layout, {"DRY_RUN": "1"})
    assert proc.returncode == 0 and calls == []
    assert proc.stdout.count("==> python") == 4 and "dry run" in proc.stdout
    assert not layout["out"].exists()


def test_a_failing_step_stops_the_script_with_its_exit_code(layout):
    proc, calls = _run(layout, {"FAKE_EXIT": "3"})
    assert proc.returncode == 3 and [_tool(c) for c in calls] == ["prefill_track_points.py"]


def test_a_failed_check_is_reported_with_its_log(layout):
    out = layout["out"]
    (out / "tracks").mkdir(parents=True)
    (out / "suggestions.json").write_text("{}")
    for e in range(3):
        (out / "tracks" / f"episode_{e:06d}.npz").write_text("")
    (out / "track_copy" / "meta").mkdir(parents=True)
    (out / "track_copy" / "meta" / "track_targets.json").write_text("{}")
    proc, _ = _run(layout, {"FAKE_EXIT": "3"})
    assert proc.returncode == 3 and "check FAILED (exit 3)" in proc.stderr
    assert (out / "check.log").exists()


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"DATASET": ""}, "Set DATASET"),
        ({"CKPT": "/nowhere"}, "No checkpoint folder"),
        ({"STRIDE": "five"}, "STRIDE must be a whole number"),
        ({"OCCLUSION": "yes"}, "OCCLUSION must be 0 or 1"),
    ],
)
def test_bad_settings_exit_2_before_anything_runs(layout, env, message):
    proc, calls = _run(layout, env)
    assert proc.returncode == 2 and message in proc.stderr and calls == []


def test_the_work_folder_may_not_be_inside_the_dataset(layout):
    proc, calls = _run(layout, {"OUT": str(layout["scene"] / "check")})
    assert proc.returncode == 2 and "inside the dataset folder" in proc.stderr and calls == []


def test_a_dataset_folder_above_lerobot_is_accepted(layout):
    proc, calls = _run(layout, {"DATASET": str(layout["scene"].parent)})
    assert proc.returncode == 0 and _value(calls[0], "--root") == str(layout["scene"])


def test_the_tools_it_calls_exist():
    for t in ("prefill_track_points.py", "track_points.py", "build_track_dataset.py",
              "check_policy_openloop.py"):
        assert (TOOLS / t).is_file()
