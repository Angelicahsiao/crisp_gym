"""The press-button task on the FR3 and the Franka Hand, against the spring-held fingertips.

`fr3_button_task.FR3Sim` must be a drop-in for `button_task._Sim`: the same
panel, button and skins, laid out the same way around the TCP; the same
statics (at rest the impedance force K x (measured - command), the contact
force and the summed taxels agree); and the scripted demonstrator must click,
slide and stay free of artefacts at every stiffness, as on the spring.

Needs `mujoco` and MuJoCo Menagerie's franka_fr3 and franka_emika_panda
folders ($MUJOCO_MENAGERIE, else mujoco_menagerie beside this clone); skipped
without them, except the test of the message that asks for Menagerie.
"""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from crisp_gym.sim import button_rollout as br  # noqa: E402
from crisp_gym.sim import button_task as bt  # noqa: E402
from crisp_gym.sim import fr3_button_task as fr  # noqa: E402

STIFFNESSES = (200.0, 400.0, 800.0)


def _has_menagerie():
    try:
        fr.menagerie_root()
    except FileNotFoundError:
        return False
    return True


needs_menagerie = pytest.mark.skipif(
    not _has_menagerie(), reason="MuJoCo Menagerie (franka_fr3, franka_emika_panda) not found"
)


def _setup(i=0):
    """A setup as `button_rollout.py` draws it (seed 2)."""
    return bt.sample_params(np.random.default_rng([br.SETUP_SEED, i]))


def _record(episode):
    c = episode.columns
    return {
        "tcp": c["observation.state.cartesian"][:, :3].astype(np.float64),
        "force": c["extra.contact_force"].astype(np.float64),
        "depth": c["extra.button_depth"][:, 0].astype(np.float64),
    }


def test_without_menagerie_the_error_says_where_to_get_it(monkeypatch, tmp_path):
    monkeypatch.setenv("MUJOCO_MENAGERIE", str(tmp_path))
    with pytest.raises(FileNotFoundError) as error:
        fr.menagerie_root()
    message = str(error.value)
    assert str(tmp_path / "franka_fr3" / "fr3.xml") in message
    assert "MUJOCO_MENAGERIE" in message
    assert "git sparse-checkout set franka_fr3 franka_emika_panda" in message


@needs_menagerie
def test_the_tcp_starts_at_the_episode_start_and_holds_still():
    params = _setup()
    sim = fr.FR3Sim(bt.ButtonTaskConfig(), params)
    np.testing.assert_allclose(sim.tcp(), params.start, atol=1e-6)
    np.testing.assert_allclose(sim.tcp_rot(), bt.TCP_ROT, atol=1e-6)
    for _ in range(int(bt.RATE_HZ * bt.STEPS_PER_FRAME)):  # 1 s
        sim.step(np.asarray(params.start))
    np.testing.assert_allclose(sim.tcp(), params.start, atol=1e-5)
    assert np.abs(sim.sensed()).max() == 0.0  # free in the air


@needs_menagerie
def test_the_arm_has_menageries_damping_but_no_joint_friction():
    """The FR3 compensates its joint friction in torque mode, as it does gravity."""
    sim = fr.FR3Sim(bt.ButtonTaskConfig(), _setup())
    m = sim.model
    assert (m.dof_frictionloss[sim.arm_v] == 0.0).all()
    assert (m.dof_damping[sim.arm_v] > 0.0).all()
    assert (m.dof_armature[sim.arm_v] > 0.0).all()
    assert m.opt.gravity.tolist() == [0.0, 0.0, 0.0]


@needs_menagerie
def test_the_panel_and_the_button_are_those_of_the_spring_simulation():
    cfg, params = bt.ButtonTaskConfig(), _setup(3)
    spring, arm = bt._Sim(cfg, params).model, fr.FR3Sim(cfg, params).model
    for name in ("panel", "cap"):
        a, b = spring.geom(name), arm.geom(name)
        for field in ("size", "pos", "quat", "friction", "solref", "solimp", "type"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=name)
    np.testing.assert_array_equal(spring.body("button").pos, arm.body("button").pos)
    np.testing.assert_array_equal(spring.body("button").mass, arm.body("button").mass)
    a, b = spring.joint("button"), arm.joint("button")
    np.testing.assert_array_equal(a.stiffness, b.stiffness)
    np.testing.assert_array_equal(a.range, b.range)
    assert spring.qpos_spring[a.qposadr[0]] == arm.qpos_spring[b.qposadr[0]]
    assert spring.dof_damping[a.dofadr[0]] == arm.dof_damping[b.dofadr[0]]
    assert spring.opt.timestep == arm.opt.timestep


@needs_menagerie
def test_the_skins_sit_around_the_tcp_as_on_the_spring_fingertips():
    cfg, params = bt.ButtonTaskConfig(), _setup()
    spring, arm = bt._Sim(cfg, params), fr.FR3Sim(cfg, params)

    def layout(sim):
        """Taxel centres and radii, and the skin sites, in the TCP frame."""
        d, m = sim.data, sim.model
        rot = sim.tcp_rot() if isinstance(sim, fr.FR3Sim) else bt.TCP_ROT  # the spring's is fixed
        geoms = sim.skin_geoms
        centres = (d.geom_xpos[geoms] - sim.tcp()) @ rot
        sites = {}
        for side in ("left", "right"):
            site = int(m.site(f"skin_{side}").id)
            sites[side] = (
                (d.site_xpos[site] - sim.tcp()) @ rot,
                rot.T @ d.site_xmat[site].reshape(3, 3),
            )
        return centres, m.geom_size[geoms, 0], sites

    (c_spring, r_spring, s_spring), (c_arm, r_arm, s_arm) = layout(spring), layout(arm)
    assert len(c_arm) == 2 * cfg.nx * cfg.ny
    order = lambda c: np.lexsort(np.round(c, 9).T)  # noqa: E731
    np.testing.assert_allclose(c_arm[order(c_arm)], c_spring[order(c_spring)], atol=1e-6)
    np.testing.assert_allclose(r_arm, r_spring[0])
    for side in ("left", "right"):
        np.testing.assert_allclose(s_arm[side][0], s_spring[side][0], atol=1e-6)
        np.testing.assert_allclose(s_arm[side][1], s_spring[side][1], atol=1e-6)


def _press_and_settle(cfg, params, force):
    """Move the command onto the button until the arm pushes with `force`, then wait."""
    spring = bt.button_spring(params)
    preload = bt.PRELOAD_FRACTION * params.activation_force
    depth = max(0.0, (force - preload) / spring["stiffness"])
    target_z = spring["protrusion"] - depth - force / cfg.stiffness
    sim = fr.FR3Sim(cfg, params)
    bx, by = params.button_xy
    above = np.array([bx, by, spring["protrusion"] + 0.005])
    for t in np.linspace(0.0, 1.0, 1500):
        sim.step(np.asarray(params.start) + t * (above - params.start))
    for z in np.linspace(above[2], target_z, 3000):
        sim.step(np.array([bx, by, z]))
    for _ in range(3000):
        sim.step(np.array([bx, by, target_z]))
    return sim, target_z


@needs_menagerie
@pytest.mark.parametrize("stiffness", STIFFNESSES)
def test_at_rest_impedance_force_contact_force_and_taxels_agree(stiffness):
    cfg = bt.ButtonTaskConfig(stiffness=stiffness)
    params = bt.EpisodeParams(**{**_setup().__dict__, "activation_force": 8.0, "travel": 0.003})
    sim, target_z = _press_and_settle(cfg, params, 6.0)
    impedance_force = stiffness * (sim.tcp()[2] - target_z)
    sensed = sim.sensed()
    taxels, contact = sensed[: 2 * cfg.nx * cfg.ny], sensed[-3:]
    assert impedance_force == pytest.approx(6.0, rel=0.03)
    assert contact[2] == pytest.approx(impedance_force, rel=0.03)  # pushes the skins UP
    assert taxels.sum() == pytest.approx(contact[2], rel=0.03)
    assert sim.depth() < bt.button_spring(params)["click_depth"]  # 6 N < 8 N: no click
    cap_top = bt.button_spring(params)["protrusion"] - sim.depth()
    assert sim.tcp()[2] == pytest.approx(cap_top, abs=3e-4)


@needs_menagerie
@pytest.mark.parametrize("stiffness", STIFFNESSES)
@pytest.mark.parametrize("setup", (0, 1))
def test_the_demonstrator_clicks_slides_and_leaves_no_artefact(stiffness, setup):
    cfg, params = bt.ButtonTaskConfig(stiffness=stiffness), _setup(setup)
    arm = bt.run_episode(cfg, params, make_sim=fr.FR3Sim)
    score = br.score(_record(arm), params)
    assert arm.clicked and score.clicked
    assert score.slid and not score.artefact
    # as on the spring: the measured pose stays at the button, the command carries the push
    c = arm.columns
    click = int(np.flatnonzero(c["extra.button_pressed"][:, 0] > 0)[0])
    gap = c["observation.state.cartesian"][click, 2] - c["extra.target_cartesian"][click, 2]
    assert stiffness * gap == pytest.approx(params.activation_force, rel=0.15)
    # and it runs as on the spring: the click within a frame or two, most of the slide.
    # Friction tilts the hand up to ~3 deg while sliding (k_rot is finite), so the TCP,
    # midway between the skins, rides up to 0.25 mm over the panel and a frame at the
    # slide's ends can miss `score`'s 0.3 mm (on 50 setups: 0.65-1.19 of the spring's).
    spring = br.score(br.demonstrator_record(cfg, params), params)
    assert abs(score.time_to_click_s - spring.time_to_click_s) <= 2 / bt.RATE_HZ
    assert score.slide_m >= 0.6 * spring.slide_m


@needs_menagerie
def test_only_the_skins_touch_the_panel_and_the_button():
    """The fingers, the hand's housing and the arm never touch anything."""
    touched = set()

    class Probe(fr.FR3Sim):
        def step(self, command):
            super().step(command)
            for contact in self.data.contact[: self.data.ncon]:
                touched.update({int(contact.geom1), int(contact.geom2)})

    cfg = bt.ButtonTaskConfig()
    sim = Probe(cfg, _setup())
    assert bt.run_episode(cfg, _setup(), make_sim=Probe).clicked
    world = {int(sim.model.geom("panel").id), int(sim.model.geom("cap").id)}
    assert touched - world  # something touched
    assert touched - world <= set(sim.skin_geoms.tolist())


@needs_menagerie
def test_the_columns_are_those_of_the_spring_simulation():
    cfg, params = bt.ButtonTaskConfig(), _setup(4)
    spring = bt.run_episode(cfg, params).columns
    arm = bt.run_episode(cfg, params, make_sim=fr.FR3Sim).columns
    assert spring.keys() == arm.keys()
    for key in spring:
        assert spring[key].shape[1:] == arm[key].shape[1:], key
        assert spring[key].dtype == arm[key].dtype, key
    rot6d = "observation.state.cartesian"
    np.testing.assert_array_equal(np.unique(arm[rot6d][:, 3:], axis=0), spring[rot6d][:1, 3:])


@needs_menagerie
def test_the_same_parameters_give_the_same_episode():
    cfg, params = bt.ButtonTaskConfig(), _setup(5)
    a = bt.run_episode(cfg, params, make_sim=fr.FR3Sim).columns
    b = bt.run_episode(cfg, params, make_sim=fr.FR3Sim).columns
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@needs_menagerie
def test_reset_puts_the_arm_back_as_a_new_simulation_would():
    cfg, params = bt.ButtonTaskConfig(), _setup()
    fresh, used = fr.FR3Sim(cfg, params), fr.FR3Sim(cfg, params)
    bx, by = params.button_xy
    for _ in range(2000):
        used.step(np.array([bx, by, 0.0]))
    used.reset()
    for name in ("qpos", "qvel", "ctrl", "qacc_warmstart", "act"):
        np.testing.assert_array_equal(getattr(used.data, name), getattr(fresh.data, name), name)
    np.testing.assert_array_equal(used.tau, fresh.tau)
    np.testing.assert_array_equal(used.nullspace_q, fresh.nullspace_q)
