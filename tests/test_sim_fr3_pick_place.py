"""The pick-and-place task on the FR3 and the Franka Hand (crisp_gym/sim/fr3_pick_place.py).

The arm holds its pose against gravity, the hand closes to its command in free
air and squeezes a box with the set grip force, which the two inner skins feel
and the tip skins do not; a lifted box hangs m·g/K below the command, as the
impedance law says; and the scripted demonstrator picks the box and sets it
down upright on the target at every stiffness, touching it with the skins
only.

Needs `mujoco` and MuJoCo Menagerie's franka_fr3 and franka_emika_panda
folders ($MUJOCO_MENAGERIE, else mujoco_menagerie beside this clone); skipped
without them. The video test also needs PyAV and EGL.
"""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from crisp_gym.sim import fr3_arm  # noqa: E402
from crisp_gym.sim import fr3_pick_place as pp  # noqa: E402


def _has_menagerie():
    try:
        fr3_arm.menagerie_root()
    except FileNotFoundError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_menagerie(), reason="MuJoCo Menagerie (franka_fr3, franka_emika_panda) not found"
)
STIFFNESSES = (200.0, 400.0, 800.0)
STEPS_PER_S = int(round(1.0 / pp.TIMESTEP))


def _setup(i=0, seed=0):
    return pp.sample_params(np.random.default_rng([seed, i]))


def test_every_sampled_box_fits_the_open_hand_and_the_target_is_clear_of_it():
    for i in range(200):
        p = _setup(i)
        assert 2 * p.box_half[0] + 2 * pp.INNER_SKIN_T + 2 * abs(p.aim_error[0]) < pp.OPEN_WIDTH
        # the box and the target square do not overlap
        assert (
            np.linalg.norm(np.subtract(p.box_xy, p.target_xy))
            > pp.TARGET_HALF + max(p.box_half[:2]) * 1.5
        )
        for xy in (p.box_xy, p.target_xy):
            assert np.abs(xy).max() < 0.2 - pp.TARGET_HALF  # on the table


def test_each_finger_carries_an_inner_and_a_tip_skin_on_its_own_body():
    sim = pp.PickPlaceSim(pp.PickPlaceConfig(), _setup())
    m = sim.model
    for name in pp.SKINS:
        body = sim.skin_bodies[name]
        side = name.split("_")[1]
        assert m.body_parentid[body] == m.body(f"{fr3_arm.HAND}{side}_finger").id
        assert m.body_jntnum[body] == 0  # welded to the finger
        spheres = (m.geom_bodyid == body) & (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        assert spheres.sum() == pp.NX * pp.NY
        assert sim.taxels(name).shape == (pp.NY, pp.NX)
    assert len(sim.skin_geoms) == 4 * pp.NX * pp.NY


def test_the_arm_holds_its_start_against_gravity_and_the_hand_stays_open():
    params = _setup()
    sim = pp.PickPlaceSim(pp.PickPlaceConfig(), params)
    assert sim.model.opt.gravity[2] == pytest.approx(-9.81)
    np.testing.assert_allclose(sim.tcp(), params.start, atol=1e-6)
    for _ in range(STEPS_PER_S):
        sim.step(np.asarray(params.start), pp.OPEN_WIDTH)
    np.testing.assert_allclose(sim.tcp(), params.start, atol=2e-4)
    assert sim.width() == pytest.approx(pp.OPEN_WIDTH, abs=5e-4)
    assert np.abs(sim.sensed()).max() == 0.0


def test_the_hand_closes_to_its_command_in_free_air():
    params = _setup()
    sim = pp.PickPlaceSim(pp.PickPlaceConfig(), params)
    for target in (0.05, 0.03):
        width = sim.width()
        for i in range(STEPS_PER_S):  # ramp the command over 0.5 s, then hold
            ramp = min(1.0, i / (0.5 * STEPS_PER_S))
            sim.step(np.asarray(params.start), width + ramp * (target - width))
        assert sim.width() == pytest.approx(target, abs=5e-4)


@pytest.mark.parametrize("stiffness", STIFFNESSES)
@pytest.mark.parametrize("setup", (0, 1))
def test_the_demonstrator_picks_the_box_and_sets_it_down_on_the_target(stiffness, setup):
    params = _setup(setup)
    episode = pp.run_episode(pp.PickPlaceConfig(stiffness=stiffness), params)
    assert episode.success, episode
    assert not episode.dropped
    assert episode.place_error_m < 0.01
    assert episode.tilt_deg < 5.0
    # it was lifted, not pushed: the box rose clear of the table on the way
    box_z = episode.record["box"][:, 2]
    assert box_z.max() > params.box_half[2] + 0.05


def test_a_grasp_squeezes_with_the_grip_force_and_only_the_inner_skins_feel_it():
    cfg = pp.PickPlaceConfig(grip_force=20.0)
    episode = pp.run_episode(cfg, _setup(2))
    phases = np.array(episode.phases)
    held = np.flatnonzero(phases == "hold_up")
    assert len(held) >= 3
    r = episode.record
    for side in ("left", "right"):
        inner = r[f"skin.inner_{side}"][held].sum(axis=1)
        tip = r[f"skin.tip_{side}"][held].sum(axis=1)
        np.testing.assert_allclose(inner, 20.0, rtol=0.05)
        assert tip.max() < 0.05
        # the force on the inner skin is a squeeze along the jaw axis (world x)
        force = r[f"force.inner_{side}"][held]
        np.testing.assert_allclose(np.abs(force[:, 0]), 20.0, rtol=0.05)


@pytest.mark.parametrize("stiffness", STIFFNESSES)
def test_a_lifted_box_hangs_its_weight_over_k_below_the_command(stiffness):
    """The controller does not know the load: held still, the TCP sits m·g/K low."""
    params = _setup(3)
    episode = pp.run_episode(pp.PickPlaceConfig(stiffness=stiffness), params)
    held = np.flatnonzero(np.array(episode.phases) == "hold_up")[-3:]
    r = episode.record
    sag = r["command"][held, 2] - r["tcp"][held, 2]
    np.testing.assert_allclose(sag, params.box_mass * 9.81 / stiffness, rtol=0.1)


def test_only_the_skins_and_the_table_touch_the_box():
    touched = set()

    class Probe(pp.PickPlaceSim):
        def step(self, command, width):
            super().step(command, width)
            for c in self.data.contact[: self.data.ncon]:
                pair = {int(c.geom1), int(c.geom2)}
                if self.box_geom in pair:
                    touched.update(pair - {self.box_geom})

    cfg, params = pp.PickPlaceConfig(), _setup(4)
    assert pp.run_episode(cfg, params, make_sim=Probe).success
    sim = pp.PickPlaceSim(cfg, params)
    allowed = set(sim.skin_geoms.tolist()) | {int(sim.model.geom("table").id)}
    assert touched and touched <= allowed


def test_in_free_motion_the_skins_feel_nothing():
    episode = pp.run_episode(pp.PickPlaceConfig(), _setup(5))
    free = np.flatnonzero(np.array(episode.phases) == "approach")[1:]
    assert len(free) > 3
    for name in pp.SKINS:
        assert episode.record[f"skin.{name}"][free].max() == 0.0


def test_the_same_parameters_give_the_same_episode_and_reset_returns_to_the_start():
    cfg, params = pp.PickPlaceConfig(), _setup(6)
    a, b = pp.run_episode(cfg, params), pp.run_episode(cfg, params)
    for key in a.record:
        np.testing.assert_array_equal(a.record[key], b.record[key], err_msg=key)
    fresh, used = pp.PickPlaceSim(cfg, params), pp.PickPlaceSim(cfg, params)
    for _ in range(500):
        used.step(np.asarray(params.start) + [0.0, 0.0, -0.05], 0.03)
    used.reset()
    for name in ("qpos", "qvel", "ctrl"):
        np.testing.assert_array_equal(getattr(used.data, name), getattr(fresh.data, name), name)


def _egl_works():
    import os
    import subprocess
    import sys

    code = "from mujoco.egl import GLContext; c = GLContext(64, 64); c.make_current(); c.free()"
    try:
        done = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "MUJOCO_GL": "egl"},
            capture_output=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0


def test_the_video_shows_the_whole_episode(tmp_path):
    import os
    import subprocess
    import sys

    av = pytest.importorskip("av")
    if not _egl_works():
        pytest.skip("no EGL here: no GPU to draw on without a screen")
    out = tmp_path / "pick.webm"
    done = subprocess.run(
        [sys.executable, pp.__file__, "--video", str(out), "--video-size", "640x360"],
        env={**os.environ, "MUJOCO_GL": "egl"}, capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    assert "scripted demonstrator: placed" in done.stdout
    assert f"wrote {out}" in done.stdout
    with av.open(str(out)) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert frames[0].shape == (360, 640, 3)
    episode = pp.run_episode(pp.PickPlaceConfig(), _setup(0))
    episode_s = len(episode.phases) / pp.RATE_HZ
    assert len(frames) / pp.VIDEO_FPS == pytest.approx(episode_s + pp.HOLD_S, abs=0.3)
