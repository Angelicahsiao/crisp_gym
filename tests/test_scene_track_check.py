"""scripts/scene_track_check.sh: the commands it builds, its skips and its gates.

A FAKE `python` first on PATH records each argv and exits 0, so the exact
commands handed to the pre-fill, RoboTracker, the builder and the open-loop
check are captured after bash's quoting, without lerobot, torch or a GPU. Like
the real pre-fill, the fake writes the pre-fill's --out file. (`python3`, which
the script uses only to count episodes and hash the starting points, stays the
real one.) The tools themselves have their own tests; steps 3-4 of the chain
were also run on CPU with real lerobot data (see the commit messages).
"""

from __future__ import annotations

import hashlib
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
    clicks = tmp_path / "datasets" / "scene_b_clicks.json"
    clicks.write_text('{"version": 1, "episodes": {"0": {"button_a": null}}}')  # differs from any pre-fill
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "python"
    fake.write_text(textwrap.dedent("""\
        #!/usr/bin/env python3
        import json, os, sys
        with open(os.environ["FAKE_PY_LOG"], "a") as f:
            f.write(json.dumps(sys.argv[1:]) + "\\n")
        code = int(os.environ.get("FAKE_EXIT", "0"))
        if code == 0 and sys.argv[1].endswith("prefill_track_points.py"):
            out = sys.argv[sys.argv.index("--out") + 1]
            open(out, "w").write('{"version": 1, "kind": "suggestions", "episodes": {}}')
        sys.exit(code)
    """))
    fake.chmod(0o755)
    env = {"DATASET": str(scene), "CKPT": str(ckpt), "REF_DATASET": str(ref),
           "REF_QUERIES": str(queries)}
    return {"tmp": tmp_path, "scene": scene, "env": env, "bin": fake_bin, "clicks": clicks,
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
    return call[call.index(flag) + 1]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _earlier_run(out, starts=None, tracks=3, copy=False):
    """OUT as an earlier run left it: starting points, `tracks` episodes tracked, maybe the copy.

    ``starts`` is the starting-points file that run used (default: its own
    suggestions.json); its hash is recorded the way the script records it.
    """
    out.mkdir(parents=True, exist_ok=True)
    if starts is None:
        starts = out / "suggestions.json"
        starts.write_text('{"version": 1, "episodes": {}}')
    (out / "tracks").mkdir(exist_ok=True)
    for e in range(tracks):
        (out / "tracks" / f"episode_{e:06d}.npz").write_text("")
    if copy:
        (out / "track_copy" / "meta").mkdir(parents=True)
        (out / "track_copy" / "meta" / "track_targets.json").write_text("{}")
    (out / "starting_points.sha256").write_text(_sha(starts) + "\n")


# ── the default route: points carried over from a reference ──────────────────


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
    assert "--max-frames" not in track  # whole episodes unless TRACK_FRAMES
    assert _value(build, "--queries") == f"{out}/suggestions.json"
    assert _value(build, "--out") == f"{out}/track_copy"
    assert _value(check, "--repo-id") == f"{out}/track_copy"
    assert check[check.index("--episodes") + 1:check.index("--episodes") + 4] == ["0", "1", "2"]
    assert _value(check, "--track-score-json") == f"{out}/score.json"
    assert "--track-score" in check and "--occlusion" not in check
    assert check[-2:] == ["--num-inference-steps", "10"]  # extra arguments go last
    # the starting points the tracks were made from are remembered
    assert (out / "starting_points.sha256").read_text().strip() == _sha(out / "suggestions.json")


def test_track_frames_limits_the_tracking_to_the_start_of_each_episode(layout):
    proc, calls = _run(layout, {"TRACK_FRAMES": "1500"})
    assert proc.returncode == 0, proc.stderr
    track = [c for c in calls if _tool(c) == "track_points.py"][0]
    assert _value(track, "--max-frames") == "1500"


def test_occlusion_on_request(layout):
    _, calls = _run(layout, {"OCCLUSION": "1"})
    assert _value(calls[-1], "--occlusion") == f"{layout['out']}/occlusion"


def test_finished_steps_are_skipped(layout):
    _earlier_run(layout["out"], copy=True)
    proc, calls = _run(layout)
    assert proc.returncode == 0, proc.stderr
    assert [_tool(c) for c in calls] == ["check_policy_openloop.py"]
    assert "not redone" in proc.stdout and "not rebuilt" in proc.stdout


def test_an_interrupted_tracking_run_continues(layout):
    _earlier_run(layout["out"], tracks=1)  # 1 of 3 episodes tracked, same starting points
    proc, calls = _run(layout)
    assert proc.returncode == 0, proc.stderr
    assert [_tool(c) for c in calls][:2] == ["track_points.py", "build_track_dataset.py"]


def test_an_interrupted_build_is_refused(layout):
    _earlier_run(layout["out"])
    (layout["out"] / "track_copy").mkdir()
    proc, calls = _run(layout)
    assert proc.returncode == 2 and "interrupted build" in proc.stderr
    assert "build_track_dataset.py" not in [_tool(c) for c in calls]


# ── QUERIES: your own clicks ──────────────────────────────────────────────────


def test_your_clicks_replace_the_pre_fill(layout):
    env = {"QUERIES": str(layout["clicks"]), "REF_DATASET": "", "REF_QUERIES": ""}
    proc, calls = _run(layout, env)
    assert proc.returncode == 0, proc.stderr
    assert [_tool(c) for c in calls] == [
        "track_points.py", "build_track_dataset.py", "check_policy_openloop.py"]
    track, build, _ = calls
    assert _value(track, "--queries") == str(layout["clicks"])
    assert _value(build, "--queries") == str(layout["clicks"])
    assert "your clicks" in proc.stdout
    assert not (layout["out"] / "suggestions.json").exists()
    assert (layout["out"] / "starting_points.sha256").read_text().strip() == _sha(layout["clicks"])


def test_with_queries_the_reference_is_not_needed_but_harmless(layout):
    proc, calls = _run(layout, {"QUERIES": str(layout["clicks"])})  # REF_* still set
    assert proc.returncode == 0 and "not used" in proc.stderr
    assert "prefill_track_points.py" not in [_tool(c) for c in calls]


def test_tracks_from_other_starting_points_are_not_reused(layout):
    _earlier_run(layout["out"], copy=True)  # made from the carried-over points
    proc, calls = _run(layout, {"QUERIES": str(layout["clicks"])})
    assert proc.returncode == 2 and calls == []
    assert "made from other starting points" in proc.stderr
    assert f"rm -rf {layout['out']}/tracks {layout['out']}/track_copy" in proc.stderr


def test_changed_clicks_are_not_mixed_with_old_tracks(layout):
    _earlier_run(layout["out"], starts=layout["clicks"], tracks=2)
    layout["clicks"].write_text('{"version": 1, "episodes": {"0": {"button_a": {"frame": 3}}}}')  # re-clicked
    proc, calls = _run(layout, {"QUERIES": str(layout["clicks"])})
    assert proc.returncode == 2 and calls == [] and "other starting points" in proc.stderr


def test_unchanged_clicks_continue_where_they_stopped(layout):
    _earlier_run(layout["out"], starts=layout["clicks"], copy=True)
    proc, calls = _run(layout, {"QUERIES": str(layout["clicks"])})
    assert proc.returncode == 0, proc.stderr
    assert [_tool(c) for c in calls] == ["check_policy_openloop.py"]


def test_outputs_without_a_record_of_their_starting_points_are_not_reused(layout):
    _earlier_run(layout["out"])
    (layout["out"] / "starting_points.sha256").unlink()  # e.g. left by an older version
    proc, calls = _run(layout)
    assert proc.returncode == 2 and calls == []


def test_dry_run_with_queries(layout):
    proc, calls = _run(layout, {"QUERIES": str(layout["clicks"]), "DRY_RUN": "1"})
    assert proc.returncode == 0 and calls == []
    assert proc.stdout.count("==> python") == 3


# ── gates ─────────────────────────────────────────────────────────────────────


def test_dry_run_runs_nothing(layout):
    proc, calls = _run(layout, {"DRY_RUN": "1"})
    assert proc.returncode == 0 and calls == []
    assert proc.stdout.count("==> python") == 4 and "dry run" in proc.stdout
    assert not layout["out"].exists()


def test_a_failing_step_stops_the_script_with_its_exit_code(layout):
    proc, calls = _run(layout, {"FAKE_EXIT": "3"})
    assert proc.returncode == 3 and [_tool(c) for c in calls] == ["prefill_track_points.py"]


def test_a_failed_check_is_reported_with_its_log(layout):
    _earlier_run(layout["out"], copy=True)
    proc, _ = _run(layout, {"FAKE_EXIT": "3"})
    assert proc.returncode == 3 and "check FAILED (exit 3)" in proc.stderr
    assert (layout["out"] / "check.log").exists()


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"DATASET": ""}, "Set DATASET"),
        ({"CKPT": "/nowhere"}, "No checkpoint folder"),
        ({"REF_DATASET": "", "REF_QUERIES": ""}, "Set QUERIES="),
        ({"QUERIES": "/nowhere/clicks.json"}, "No clicks at QUERIES="),
        ({"STRIDE": "five"}, "STRIDE must be a whole number"),
        ({"OCCLUSION": "yes"}, "OCCLUSION must be 0 or 1"),
        ({"TRACK_FRAMES": "0"}, "TRACK_FRAMES must be a whole number above 0"),
        ({"TRACK_FRAMES": "1.5k"}, "TRACK_FRAMES must be a whole number above 0"),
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
