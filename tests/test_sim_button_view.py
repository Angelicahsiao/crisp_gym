"""The live viewer of the press-button simulation (crisp_gym/sim/button_view.py).

The window itself needs a screen and is not opened here. What is checked is
that what it plays is the same simulation the numbers come from: the scripted
demonstrator stepped by the viewer gives exactly `button_rollout.
demonstrator_record`, and a policy stepped by the viewer gives exactly
`button_rollout.rollout` (with a FAKE worker that speaks the deploy worker's
pipe protocol, as in test_sim_button_rollout.py). Also: the window is asked to
draw often enough to look smooth, closing it stops the playback, a reset model
replays the same episode, and the command line plays the demonstrator and then
each checkpoint on the same setup. The same with `--robot fr3`, the FR3 and the
Franka Hand (crisp_gym/sim/fr3_button_task.py).

Needs `mujoco` and scipy (tests/requirements.txt); skipped without mujoco. The
FR3 tests also need MuJoCo Menagerie, and are skipped without it.
"""

import numpy as np
import pytest

pytest.importorskip("mujoco")

from crisp_gym.sim import button_rollout as br  # noqa: E402
from crisp_gym.sim import button_task as bt  # noqa: E402
from crisp_gym.sim import button_view as bv  # noqa: E402
from crisp_gym.sim import fr3_button_task as fr  # noqa: E402

IDENTITY_ROT6D = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _has_menagerie():
    try:
        fr.menagerie_root()
    except FileNotFoundError:
        return False
    return True


needs_menagerie = pytest.mark.skipif(
    not _has_menagerie(), reason="MuJoCo Menagerie (franka_fr3, franka_emika_panda) not found"
)


def _setup(i, seed=br.SETUP_SEED):
    return bt.sample_params(np.random.default_rng([seed, i]))


def _fake_worker(push_m):
    """A policy that goes above the button, then commands `push_m` past its top."""

    def worker(conn, path, overrides, state_input="auto"):
        conn.send({"n_obs_steps": 2, "n_action_steps": 12, "action_source": {"kind": "command"}})
        while True:
            msg = conn.recv()
            if msg is None:
                return
            kind, window = msg
            if kind != "infer":
                continue
            button = np.asarray(window[-1]["observation.state.button_in_tcp"], dtype=np.float64)
            target = button.copy()  # in the TCP frame, whose z points down
            if np.linalg.norm(button[:2]) > 0.002:
                target[2] -= 0.01
            else:
                target[2] += push_m
            conn.send(np.tile(np.concatenate([target, IDENTITY_ROT6D, [0.0]]), (16, 1)))

    return worker


class _Recorder:
    """Stands in for the window: remembers every moment it is shown; can be 'closed'."""

    def __init__(self, close_after=None):
        self.moments, self.close_after = [], close_after

    def __call__(self, sim, moment):
        self.moments.append(moment)
        return self.close_after is None or len(self.moments) < self.close_after


def _assert_same(record, reference):
    assert record.keys() == reference.keys()
    for key in reference:
        # the reference demonstrator record went through the dataset's float32
        np.testing.assert_allclose(record[key], reference[key], rtol=0, atol=1e-5, err_msg=key)


def test_the_viewer_plays_the_demonstrator_exactly_as_it_is_scored():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(0)
    show = _Recorder()
    record, finished = bv.play_demonstrator(bt._Sim(cfg, params), show)
    assert finished
    _assert_same(record, br.demonstrator_record(cfg, params))
    s = br.score(record, params)
    assert s.clicked and s.slid
    # the demonstrator's phases reach the window, in order
    notes = [m.note for m in show.moments]
    assert notes[0] == "approach" and "press" in notes and "slide" in notes


def test_the_viewer_plays_a_policy_exactly_as_the_rollout_scores_it():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(1)
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.06))
    try:
        reference = br.rollout(cfg, params, client, 4.0, 0.03)
        record, finished = bv.play_policy(bt._Sim(cfg, params), client, _Recorder(), 4.0, 0.03)
    finally:
        client.close()
    assert finished
    _assert_same(record, reference)
    assert len(record["tcp"]) == 4 * bt.RATE_HZ


@needs_menagerie
def test_on_the_fr3_the_viewer_plays_a_policy_exactly_as_the_rollout_scores_it():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(1)
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.06))
    try:
        reference = br.rollout(cfg, params, client, 4.0, 0.03, fr.FR3Sim)
        sim = fr.FR3Sim(cfg, params)
        record, finished = bv.play_policy(sim, client, _Recorder(), 4.0, 0.03)
    finally:
        client.close()
    assert finished
    _assert_same(record, reference)
    assert br.score(record, params).clicked


def test_the_policy_plan_is_shown_where_the_composed_targets_are():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(1)
    show = _Recorder()
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.06))
    try:
        bv.play_policy(bt._Sim(cfg, params), client, show, 1.0, 0.03)
    finally:
        client.close()
    first = show.moments[0]
    # 12 action steps of which the first is being executed; all at one point for this fake
    assert first.plan.shape == (12, 3)
    np.testing.assert_allclose(first.plan, first.plan[:1].repeat(12, axis=0))
    assert first.note == "chunk 1"


def test_the_window_is_drawn_at_60_hz_of_simulated_time():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    show = _Recorder()
    bv.play_demonstrator(bt._Sim(cfg, _setup(0)), show)
    times = np.array([m.t for m in show.moments])
    assert times[0] == 0.0
    np.testing.assert_allclose(np.diff(times), 1 / 60, rtol=1e-6)


def test_closing_the_window_stops_the_playback():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(0)
    record, finished = bv.play_demonstrator(bt._Sim(cfg, params), _Recorder(close_after=30))
    assert not finished
    assert len(record["tcp"]) < 10
    client = br.PolicyClient("unused", worker=_fake_worker(push_m=0.06))
    try:
        record, finished = bv.play_policy(
            bt._Sim(cfg, params), client, _Recorder(close_after=30), 4.0, 0.03
        )
    finally:
        client.close()
    assert not finished
    assert len(record["tcp"]) < 10


def test_a_reset_model_replays_the_same_episode():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(2)
    sim = bt._Sim(cfg, params)
    first, _ = bv.play_demonstrator(sim, _Recorder())
    bv.reset(sim)
    again, _ = bv.play_demonstrator(sim, _Recorder())
    for key in first:
        np.testing.assert_array_equal(again[key], first[key])


@needs_menagerie
def test_on_the_fr3_the_viewer_plays_the_demonstrator_as_run_episode_and_replays_it():
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(0)
    c = bt.run_episode(cfg, params, make_sim=fr.FR3Sim).columns
    reference = {
        "tcp": c["observation.state.cartesian"][:, :3].astype(np.float64),
        "force": c["extra.contact_force"].astype(np.float64),
        "depth": c["extra.button_depth"][:, 0].astype(np.float64),
    }
    sim = fr.FR3Sim(cfg, params)
    record, finished = bv.play_demonstrator(sim, _Recorder())
    assert finished
    _assert_same(record, reference)
    bv.reset(sim)
    again, _ = bv.play_demonstrator(sim, _Recorder())
    for key in record:
        np.testing.assert_array_equal(again[key], record[key])


class _FakeWindow:
    """Records what the command line asks of the window."""

    opened = []

    def __init__(self, sim, setup_text, slowdown):
        self.sim, self.calls = sim, [("open", setup_text, slowdown)]
        _FakeWindow.opened.append(self)

    def start(self, who):
        self.calls.append(("start", who))

    def __call__(self, sim, moment):
        return True

    def hold(self, seconds):
        self.calls.append(("hold", seconds))
        return True

    def wait_closed(self):
        self.calls.append(("wait_closed",))


def test_the_command_line_plays_the_demonstrator_then_each_checkpoint(monkeypatch, capsys):
    _FakeWindow.opened = []
    monkeypatch.setattr(br, "stiffness_of", lambda checkpoint: 400.0)
    args = bv.build_parser().parse_args(
        ["--checkpoint", "/x/run_a/checkpoints/10/pretrained_model", "--checkpoint", "/x/run_b/checkpoints/20/pretrained_model",
         "--setup", "3", "--count", "2", "--time-limit", "1", "--slowdown", "4"]
    )  # fmt: skip
    bv.run(args, make_window=_FakeWindow, worker=_fake_worker(push_m=0.06))
    assert len(_FakeWindow.opened) == 2  # one window per setup
    first = _FakeWindow.opened[0].calls
    assert first[0][0] == "open" and "setup 3" in first[0][1] and first[0][2] == 4.0
    starts = [c[1] for c in first if c[0] == "start"]
    assert starts[0] == "scripted demonstrator"
    assert starts[1].startswith("run_a@10") and starts[2].startswith("run_b@20")
    assert "command" in starts[1]
    assert "setup 4" in _FakeWindow.opened[1].calls[0][1]
    assert _FakeWindow.opened[-1].calls[-1] == ("wait_closed",)
    out = capsys.readouterr().out
    assert out.count("scripted demonstrator") == 2 and "clicked" in out


def test_without_a_checkpoint_only_the_demonstrator_plays(monkeypatch):
    _FakeWindow.opened = []
    args = bv.build_parser().parse_args(["--stiffness", "200"])
    bv.run(args, make_window=_FakeWindow)
    calls = _FakeWindow.opened[0].calls
    assert "200 N/m" in calls[0][1]
    assert [c[1] for c in calls if c[0] == "start"] == ["scripted demonstrator"]


def test_the_spring_is_the_default_robot():
    _FakeWindow.opened = []
    bv.run(bv.build_parser().parse_args([]), make_window=_FakeWindow)
    assert type(_FakeWindow.opened[0].sim) is bt._Sim
    assert "FR3" not in _FakeWindow.opened[0].calls[0][1]


@needs_menagerie
def test_the_command_line_plays_on_the_fr3(capsys):
    _FakeWindow.opened = []
    bv.run(bv.build_parser().parse_args(["--robot", "fr3"]), make_window=_FakeWindow)
    window = _FakeWindow.opened[0]
    assert isinstance(window.sim, fr.FR3Sim)
    assert "FR3" in window.calls[0][1] and "400 N/m" in window.calls[0][1]
    assert "scripted demonstrator: clicked at" in capsys.readouterr().out


def test_an_unknown_robot_is_refused():
    with pytest.raises(SystemExit):
        bv.build_parser().parse_args(["--robot", "ur5"])


def test_no_reference_without_a_checkpoint_is_refused():
    with pytest.raises(SystemExit):
        bv.run(bv.build_parser().parse_args(["--no-reference"]), make_window=_FakeWindow)


class _FakeHandle:
    """The passive viewer's handle without a screen: a real scene and camera, no window."""

    def __init__(self, model, data, key_callback=None, **_):
        import contextlib

        import mujoco

        self.user_scn = mujoco.MjvScene(model, maxgeom=40)
        self.cam = mujoco.MjvCamera()
        self.key_callback, self.texts, self.syncs, self.running = key_callback, None, 0, True
        self.lock = contextlib.nullcontext

    def set_texts(self, texts):
        self.texts = texts

    def sync(self):
        self.syncs += 1

    def is_running(self):
        return self.running


def _fake_viewer(monkeypatch):
    import sys
    import types

    import mujoco

    handles = []

    def launch_passive(model, data, **kwargs):
        handles.append(_FakeHandle(model, data, **kwargs))
        return handles[-1]

    fake = types.SimpleNamespace(launch_passive=launch_passive)
    monkeypatch.setitem(sys.modules, "mujoco.viewer", fake)
    monkeypatch.setattr(mujoco, "viewer", fake, raising=False)
    return handles


def test_the_window_marks_the_command_the_force_and_the_click(monkeypatch):
    handles = _fake_viewer(monkeypatch)
    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    params = _setup(0)
    sim = bt._Sim(cfg, params)
    window = bv.Window(sim, "setup 0 of seed 2, 400 N/m", slowdown=1e-4)
    handle = handles[0]
    np.testing.assert_allclose(handle.cam.lookat[:2], params.button_xy)
    cap = int(sim.model.geom("cap").id)
    np.testing.assert_allclose(sim.model.geom_rgba[cap], bv.CAP_RGBA)
    window.start("scripted demonstrator")
    pressing = []

    def show(sim, moment):
        alive = window(sim, moment)
        if moment.note == "hold":
            pressing.append([handle.user_scn.geoms[k].type for k in range(handle.user_scn.ngeom)])
        return alive

    record, finished = bv.play_demonstrator(sim, show)
    assert finished and handle.syncs > 100
    # pressed: the command ball and the force arrow are drawn, the cap is green
    import mujoco

    assert pressing and mujoco.mjtGeom.mjGEOM_SPHERE in pressing[0]
    assert mujoco.mjtGeom.mjGEOM_ARROW in pressing[0]
    np.testing.assert_allclose(sim.model.geom_rgba[cap], bv.CLICKED_RGBA)
    labels, values = handle.texts[0][2], handle.texts[0][3]
    assert "clicked" in labels and "at " in values and "scripted demonstrator" in values
    # a new playback turns the cap red again; closing the window stops it
    bv.reset(sim)
    window.start("again")
    np.testing.assert_allclose(sim.model.geom_rgba[cap], bv.CAP_RGBA)
    handle.running = False
    assert window(sim, bv.Moment(0.0, np.zeros(3), np.zeros(3), "x")) is False
    window.wait_closed()  # returns at once once closed


@needs_menagerie
def test_on_the_fr3_the_window_looks_from_its_camera_and_colours_only_the_skins(monkeypatch):
    handles = _fake_viewer(monkeypatch)
    params = _setup(0)
    sim = fr.FR3Sim(bt.ButtonTaskConfig(), params)
    hand = np.flatnonzero(sim.model.geom_bodyid == sim.tcp_body)
    others = np.setdiff1d(hand, sim.skin_geoms)
    assert len(others)  # the hand's own geoms, besides the skins
    before = sim.model.geom_rgba[others].copy()
    bv.Window(sim, "setup", slowdown=1.0)
    distance, elevation, azimuth, height = fr.FR3Sim.CAMERA
    cam = handles[0].cam
    np.testing.assert_allclose(cam.lookat, [*params.button_xy, height])
    assert (cam.distance, cam.elevation, cam.azimuth) == (distance, elevation, azimuth)
    np.testing.assert_allclose(sim.model.geom_rgba[sim.skin_geoms], [bv.FINGERTIP_RGBA] * 144)
    np.testing.assert_array_equal(sim.model.geom_rgba[others], before)


def test_space_pauses_the_window(monkeypatch):
    handles = _fake_viewer(monkeypatch)
    sim = bt._Sim(bt.ButtonTaskConfig(), _setup(0))
    window = bv.Window(sim, "setup", slowdown=1.0)
    handles[0].key_callback(32)
    assert window.paused
    handles[0].key_callback(32)
    assert not window.paused


def test_the_command_line_runs_with_the_real_window_class(monkeypatch, capsys):
    _fake_viewer(monkeypatch)
    monkeypatch.setattr(bv, "HOLD_S", 0.0)
    monkeypatch.setattr(bv.Window, "wait_closed", lambda self: None)
    args = bv.build_parser().parse_args(
        ["--checkpoint", "/x/run_a/checkpoints/10/pretrained_model", "--stiffness", "400",
         "--time-limit", "2", "--slowdown", "0.0001"]
    )  # fmt: skip
    bv.run(args, worker=_fake_worker(push_m=0.06))
    out = capsys.readouterr().out
    assert "scripted demonstrator: clicked at" in out
    assert "run_a@10 (command label): clicked at" in out


def _egl_works():
    """Can this machine draw without a screen (EGL)? Asked in a fresh process."""
    import os
    import subprocess
    import sys

    code = "from mujoco.egl import GLContext; c = GLContext(64, 64); c.make_current(); c.free()"
    env = {**os.environ, "MUJOCO_GL": "egl"}
    try:
        done = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, timeout=120
        )
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0


def _red_pixels(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return int(((r > 80) & (r > 2.5 * g) & (r > 2.5 * b)).sum())


@pytest.mark.parametrize(
    "robot, slowdown",
    [("spring", 1.0), ("spring", 2.0), pytest.param("fr3", 1.0, marks=needs_menagerie)],
)
def test_the_video_holds_the_whole_playback_and_the_cap_turns_green(tmp_path, robot, slowdown):
    import os
    import subprocess
    import sys

    av = pytest.importorskip("av")
    if not _egl_works():
        pytest.skip("no EGL here: no GPU to draw on without a screen")
    out = tmp_path / "demo.mp4"
    done = subprocess.run(
        [sys.executable, bv.__file__, "--stiffness", "400", "--video", str(out),
         "--video-size", "640x360", "--slowdown", str(slowdown), "--robot", robot],
        env={**os.environ, "MUJOCO_GL": "egl"}, capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    assert "scripted demonstrator: clicked at" in done.stdout
    assert f"wrote {out}" in done.stdout
    with av.open(str(out)) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert frames[0].shape == (360, 640, 3)
    # the episode at `slowdown` times real time, then HOLD_S of its last picture
    make_sim = fr.FR3Sim if robot == "fr3" else None
    episode = bt.run_episode(bt.ButtonTaskConfig(stiffness=400.0), _setup(0), make_sim=make_sim)
    episode_s = len(episode.columns["action"]) / bt.RATE_HZ
    assert len(frames) / bv.VIDEO_FPS == pytest.approx(
        slowdown * episode_s + bv.HOLD_S, abs=0.2 * slowdown
    )
    # the red cap is in the first picture; at the end it has clicked and is green
    assert _red_pixels(frames[0]) > 30
    assert _red_pixels(frames[-1]) < _red_pixels(frames[0]) / 10


def test_a_video_size_must_be_even_and_well_formed():
    with pytest.raises(SystemExit):
        bv.build_parser().parse_args(["--video", "x.mp4", "--video-size", "big"])
    assert bv.build_parser().parse_args(["--video-size", "640x360"]).video_size == (640, 360)


def test_the_video_scene_keeps_the_markers_while_every_taxel_touches():
    import mujoco

    cfg = bt.ButtonTaskConfig(stiffness=400.0)
    sim = bt._Sim(cfg, _setup(0))
    seen = {}

    def show(sim, moment):
        if moment.note == "slide":
            seen["moment"] = moment
            return False  # stop in the slide: both fingertips flat on the panel
        return True

    bv.play_demonstrator(sim, show)
    scn = bv.scene_for(sim)
    mujoco.mjv_updateScene(
        sim.model, sim.data, mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera(),
        mujoco.mjtCatBit.mjCAT_ALL, scn,
    )  # fmt: skip
    bars = sum(scn.geoms[i].objtype == mujoco.mjtObj.mjOBJ_UNKNOWN for i in range(scn.ngeom))
    assert bars > 100  # most taxels touch
    bv._hide_skin_bars(scn, mujoco)
    overlay = bv._Overlay(sim, "setup", 1.0)
    before = scn.ngeom
    overlay.add_markers(scn, seen["moment"])
    kinds = [scn.geoms[i].type for i in range(before, scn.ngeom)]
    assert kinds == [mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ARROW]  # command, force
    assert scn.ngeom < scn.maxgeom
    # the bars are still in the scene, flattened to nothing
    assert all(
        not scn.geoms[i].size.any()
        for i in range(before)
        if scn.geoms[i].objtype == mujoco.mjtObj.mjOBJ_UNKNOWN
    )
