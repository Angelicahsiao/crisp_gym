"""crisp_gym/policy/addon_policy.py: GR00T with the add-on on top, on a stand-in robot.

GR00T's own policy class runs as it is, its worker replaced by one that always
wants to go 2 mm a frame along the fingertips; the add-on's two networks are
replaced by fixed answers, its rule (addon_run.Run) is the real one.
Pinned: GR00T never gets a sensor; only the place is the add-on's, the
orientation and the gripper stay GR00T's; the add-on gets GR00T's next four
targets, the last one again at a chunk's end, and the command that stands; a
slow answer of GR00T's makes it look again before it acts; the whole
observation and the command really sent are handed back for the recording;
with `watch` GR00T drives alone under the cap while the log says what the
add-on would do; a failed add-on is off until the next episode, a stopped
camera or skin keeps it still, and the cap holds all the while; without a
measured pose nothing is sent; a new episode starts both afresh; an env, a
camera or a controller it was not made for is refused before the arm moves;
the two policy files differ in `watch` alone.
"""

import dataclasses
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_live as lv  # noqa: E402
import addon_log as al  # noqa: E402
import addon_run as on  # noqa: E402
import audit_command_residual as audit  # noqa: E402
import tactile_corrector as tc  # noqa: E402
from test_addon_run import AT, META, OUT, PLACE, RULE, TILT, WAY, Eyes, Says, _picture  # noqa: E402

from crisp_gym.policy import addon_policy as ap  # noqa: E402
from crisp_gym.policy import make_policy  # noqa: E402
from crisp_gym.policy import relative_lerobot_policy as rlp  # noqa: E402
from crisp_gym.util.rot6d import mat_to_rot6d  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "crisp_gym" / "config" / "policy"
CAMERA = "observation.images.oakw_cam"
SKINS = ["observation.state.sensors_tactile_left", "observation.state.sensors_tactile_right"]
TORQUES = "observation.state.sensors_ext_torque"
SOFT = {"task.k_pos_x": 400.0, "task.k_pos_y": 400.0, "task.k_pos_z": 400.0, "use_friction": False}
GROOT = {
    "device_max_width": 0.05,
    "reference_width": 0.05,
    "action_repr": "relative",
    "state_input": "relative_wrt_start",
}
GO = np.array([0.5, 0.0, 2.0])  # GR00T's way, mm a frame, seen from the fingertips


class Clock:
    """Stands for the time module; a frame takes what the test says."""

    def __init__(self):
        self.now = 50.0

    def monotonic(self):
        return self.now

    perf_counter = monotonic


class Arm:
    """Stands where it is put; remembers the command."""

    def __init__(self):
        self.pos, self.target, self.lost = PLACE.copy(), PLACE.copy(), False
        self.joint_values = np.array([0.42, -0.01, -0.33, -2.69, 0.10, 4.26, -0.01])
        self.settings = dict(SOFT)
        ask = SimpleNamespace(get_parameters=lambda names: [self.settings.get(n) for n in names])
        self.cartesian_controller_parameters_client = ask

    @property
    def end_effector_pose(self):
        if self.lost:
            raise RuntimeError("no pose")
        return SimpleNamespace(
            position=self.pos.copy(), orientation=Rotation.from_matrix(TILT), to_array=None
        )

    @property
    def target_pose(self):
        return SimpleNamespace(position=self.target.copy())


class Env:
    """The env: every observation brings new messages, but of the streams that stopped."""

    def __init__(self, clock):
        self.clock, self.robot = clock, Arm()
        self.config = SimpleNamespace(
            orientation_representation="rotation_6d", use_relative_actions=False
        )
        self.gripper = SimpleNamespace(value=0.6, min_value=0.0, max_value=1.0)
        self.row, self.counts, self.tau, self.stopped = 0, 0.0, np.zeros(7), set()
        self.sent, self.ready, self.kept, self.shift = [], 0, {}, np.zeros(3)

    def wait_until_ready(self):
        self.ready += 1

    def get_obs(self):
        new = {CAMERA: _picture(self.row), TORQUES: np.array(self.tau)}
        new |= {k: np.full(72, 5.0 + self.counts / 144, np.float32) for k in SKINS}
        self.kept |= {k: v for k, v in new.items() if k not in self.stopped}
        pose = np.r_[self.robot.pos, mat_to_rot6d(TILT)].astype(np.float32)
        return {
            "task": "open the box",
            "observation.state.cartesian": pose,
            "observation.state.gripper": np.array([0.6], np.float32),
            **self.kept,
        }

    def step(self, action, block=True):
        assert action.shape == (10,) and action.dtype == np.float32 and block is False
        self.sent.append(action.copy())
        self.robot.target = action[:3] + self.shift  # the env's own limits


class Worker:
    """GR00T's worker: a chunk straight on along the fingertips, each after `takes` s."""

    def __init__(self, clock, rows=8, steps=8, takes=0.05):
        self.clock, self.rows, self.takes, self.go = clock, rows, takes, GO
        self.got, self.says, self.ready = [], None, 0.0
        self.answer = {"n_obs_steps": 1, "n_action_steps": steps, "state_dim": 16}
        self.answer |= {"state_input": "relative_wrt_start", "image_keys": [CAMERA]}

    def send(self, msg):
        self.got.append(msg)
        if msg and msg[0] == "infer":
            self.ready = self.clock.now + self.takes
            if self.says is not None:  # no chunk but an error
                self.answer = self.says
                return
            ahead = np.arange(1, self.rows + 1)[:, None] * self.go / 1e3
            turn = np.tile(np.r_[mat_to_rot6d(np.eye(3)), 0.7], (self.rows, 1))
            self.answer = np.c_[ahead, turn].astype(np.float32)

    def poll(self, timeout):
        return self.clock.now >= self.ready

    def recv(self):
        self.clock.now = max(self.clock.now, self.ready)  # waited for
        return self.answer


@pytest.fixture
def made(monkeypatch, tmp_path):
    """Makes (the policy, the env, GR00T's worker); `go` runs frames and gives what comes back."""
    clock = Clock()
    monkeypatch.setattr(ap, "time", clock)
    env, worker = Env(clock), Worker(clock)

    def make(says=(0.0, 0.0, 12.0), readings=(WAY, AT, OUT), name=None, **settings):
        learned = (Says(*says), Eyes(readings), RULE, {**META, "camera": CAMERA, "dataset": "d"})

        def restore(path, **how):
            make.restored = str(path), how
            return learned

        monkeypatch.setattr(on, "restore", restore)
        start = lambda self, **_: (worker, None)  # noqa: E731
        monkeypatch.setattr(rlp.RelativeLerobotPolicy, "_start_worker", start)
        fixed = {"env": env, "pretrained_path": "outputs/groot", "log_dir": str(tmp_path)}
        if name is not None:
            policy = make_policy(name, **fixed)
        else:
            policy = ap.AddonPolicy(**fixed, addon="outputs/addon3", **{**GROOT, **settings})
        policy.fn = policy.make_data_fn()  # before the episode begins, as deploy_policy.py does
        policy.reset()
        return policy, env, worker

    def go(policy, frames, **now):
        vars(env).update(now)
        out = []
        for _ in range(frames):
            clock.now += 1 / 15
            out.append(policy.fn())
        return out

    make.go, make.clock = go, clock
    return make


def _lead(env, action):
    """A command seen from the fingertips, mm."""
    return 1e3 * TILT.T @ (action[:3] - env.robot.pos)


def _rows(policy):
    """What the log says of the episode."""
    return al.read(policy.log.folder / f"episode_{policy.log.number:03d}.csv")


def _pressing(made, frames=12, **settings):
    """A policy that has pressed for so many frames."""
    policy, env, worker = made(**settings)
    made.go(policy, 15)
    out = made.go(policy, frames, row=1, counts=500.0)
    return policy, env, worker, out


# ---- who does what ----


def test_gr00t_never_gets_a_sensor_and_the_recording_gets_everything(made):
    policy, env, worker = made()
    (obs, action), *_ = made.go(policy, 3)
    frames = [f for kind, window in worker.got[1:] if kind == "infer" for f in window]
    assert frames and not any("sensor" in key for f in frames for key in f)
    assert frames[0]["observation.state"].shape == (10,)  # its place and the gripper
    assert set(obs) >= {CAMERA, TORQUES, *SKINS, "task", "observation.state.cartesian"}
    np.testing.assert_array_equal(action, env.sent[0])


def test_on_the_way_everything_is_gr00ts(made):
    policy, env, _ = made()
    made.go(policy, 8)
    for k, action in enumerate(env.sent, 1):
        np.testing.assert_allclose(_lead(env, action), k * GO, atol=1e-3)
        np.testing.assert_allclose(action[3:9], mat_to_rot6d(TILT), atol=1e-6)
        assert action[9] == pytest.approx(0.7)


def test_in_a_push_only_the_place_is_the_addons(made):
    policy, env, _, _ = _pressing(made, says=(0.0, 3.0, 12.0))
    for action in env.sent[15:]:
        np.testing.assert_allclose(action[3:9], mat_to_rot6d(TILT), atol=1e-6)
        assert action[9] == pytest.approx(0.7)
    np.testing.assert_allclose(_lead(env, env.sent[-1])[1:], [3.0, 12.0], atol=1e-3)
    assert set(_rows(policy)["act"][15:]) == {"push"}


def test_it_pushes_as_well_while_gr00t_thinks_ahead(made, monkeypatch):
    policy, env, worker = made(async_inference=True)
    monkeypatch.setattr(rlp, "time", made.clock)
    made.go(policy, 15)
    made.go(policy, 12, row=1, counts=500.0)
    assert len(env.sent) == 27 and len(worker.got) > 4  # the start, and a chunk every 5 frames
    np.testing.assert_allclose([_lead(env, a)[2] for a in env.sent[15:]], 12.0, atol=1e-3)
    assert set(_rows(policy)["act"][15:]) == {"push"}


def test_it_gets_gr00ts_next_targets_and_the_command_that_stands(made, monkeypatch):
    policy, env, _ = made(n_action_steps=6, log_actions=3)  # two of the eight are never sent
    asked, step, env.shift = [], policy.run.step, np.array([0.0, 0.001, 0.0])

    def spy(picture, skins, pos, rot, plan, last):
        asked.append((1e3 * (plan - PLACE) @ TILT, last.copy(), env.robot.target.copy()))
        return step(picture, skins, pos, rot, plan, last)

    monkeypatch.setattr(policy.run, "step", spy)
    made.go(policy, 2)
    assert policy.groot._action_log_left == 1  # asking for the plan is not in GR00T's own log
    made.go(policy, 5)
    assert tc.PLAN == (0, 1, 2, 3)
    for k, (plan, last, stands) in enumerate(asked):
        rows = np.minimum(k % 6 + np.array(tc.PLAN), 7) + 1
        np.testing.assert_allclose(plan, rows[:, None] * GO, atol=1e-3)
        np.testing.assert_array_equal(last, stands)


def test_after_a_slow_answer_of_gr00ts_it_looks_again(made):
    policy, env, worker = made()
    worker.takes = 0.4
    send = worker.send

    def moves_on(msg):  # while GR00T thinks the fingertips reach the latch
        send(msg)
        env.row = 1

    worker.send = moves_on
    [(obs, _)] = made.go(policy, 1)
    assert obs[CAMERA][0, 0, 1] == 1 and _rows(policy)["latch"][0] == 0.9
    seen = worker.got[-1][1][0][CAMERA]
    assert seen[0, 0, 1] == 0  # GR00T thought about the picture before


def test_without_an_answer_of_gr00ts_nothing_is_sent(made):
    policy, env, worker = made()
    worker.says = ("error", "out of memory")
    [(obs, action)] = made.go(policy, 1)
    assert action is None and not env.sent and SKINS[0] in obs


def test_without_a_measured_pose_nothing_is_sent(made):
    policy, env, _ = made()
    made.go(policy, 2)
    env.robot.lost = True
    assert [action for _, action in made.go(policy, 2)] == [None, None] and len(env.sent) == 2
    env.robot.lost = False
    assert made.go(policy, 1)[0][1] is not None and _rows(policy)["drives"][-1] == "add-on"


# ---- GR00T alone ----


def test_watching_it_says_what_it_would_do_and_gr00t_drives(made):
    policy, env, _, _ = _pressing(made, watch=True)
    rows = _rows(policy)
    assert set(rows["drives"]) == {"watch"} and set(rows["act"][15:]) == {"push"}
    for action, k in zip(env.sent, [*range(8)] * 4, strict=False):
        np.testing.assert_allclose(_lead(env, action), (k + 1) * GO, atol=1e-3)
    assert rows["lead_z"][-1] == 12.0  # it grew as if it were sent


def test_the_cap_holds_whoever_drives(made):
    policy, env, worker = made(watch=True)
    worker.rows = policy.groot.n_action_steps = 30
    made.go(policy, 30)
    along = [_lead(env, action)[2] for action in env.sent]
    np.testing.assert_allclose(along, np.minimum(2.0 * np.arange(1, 31), 20.0), atol=1e-3)


@pytest.mark.parametrize("how", ["raises", "no number"])
def test_a_failed_addon_is_off_until_the_next_episode(made, how, monkeypatch, caplog):
    policy, env, _, _ = _pressing(made, frames=10)
    assert _lead(env, env.sent[-1])[2] == pytest.approx(12.0, abs=1e-3)

    def fails(inputs):
        if how == "raises":
            raise RuntimeError("a network broke")
        return np.full((1, 3), np.nan)

    with monkeypatch.context() as broken, caplog.at_level(logging.ERROR):
        broken.setattr(policy.run.push, "predict", fails)
        made.go(policy, 5)
    for k, action in enumerate(env.sent[-5:], 2):  # GR00T's fourth chunk, from its second row on
        np.testing.assert_allclose(_lead(env, action), k * GO, atol=1e-3)
    assert set(_rows(policy)["drives"][-5:]) == {"off"}
    assert sum("add-on failed" in r.message for r in caplog.records) == 1
    policy.reset()
    made.go(policy, 15, counts=0.0)
    made.go(policy, 8, counts=500.0)
    assert set(_rows(policy)["drives"]) == {"add-on"} and _lead(env, env.sent[-1])[2] > 10


@pytest.mark.parametrize("stream", [CAMERA, SKINS[1]])
def test_while_a_stream_has_stopped_nothing_is_added(made, stream, caplog):
    policy, env, worker, _ = _pressing(made, frames=6)
    worker.takes = 0.0
    with caplog.at_level(logging.WARNING):
        made.go(policy, 10, stopped={stream})
    drives = _rows(policy)["drives"][-10:].tolist()
    assert drives == ["add-on"] * 4 + ["blind"] * 6  # 0.3 s
    np.testing.assert_allclose(_lead(env, env.sent[-1]), 7 * GO, atol=1e-3)  # GR00T's own
    assert sum(stream in r.message for r in caplog.records) == 1
    made.go(policy, 1, stopped=set())
    assert _rows(policy)["drives"][-1] == "add-on"


# ---- episodes ----


def test_a_new_episode_starts_both_afresh(made):
    policy, env, worker, _ = _pressing(made, frames=3)
    policy.reset()
    assert worker.got[-1] == ("reset", None)
    made.go(policy, 2)  # the skins still read 500: the new zero
    made.go(policy, 15)
    rows = _rows(policy)
    assert policy.log.number == 2 and len(rows["t_s"]) == 17
    assert not np.nansum(rows["touch"]) and set(rows["act"]) <= {"nothing", "forward"}
    assert np.isnan(rows["push_n"][:9]).all()  # the torques' level is taken again
    policy.shutdown()
    assert worker.got[-1] is None and policy.log.file is None


def test_from_the_way_in_to_the_doors_pull(made):
    """The arm follows its command; the skins touch at 12 mm, the handle comes out at 15 mm."""
    policy, env, worker = made(says=(0.0, 0.0, 15.0))
    worker.go = np.zeros(3)  # GR00T stops in front of the latch
    for _ in range(70):
        on_mm = 1e3 * (env.robot.pos - PLACE) @ TILT[:, 2]
        out = on_mm > 15 or env.row == 2
        made.go(policy, 1, row=2 if out else 1, counts=400.0 * (on_mm >= 12))
        env.robot.pos += 0.3 * (env.robot.target - env.robot.pos)
    acts = _rows(policy)["act"]
    assert acts[np.r_[True, acts[1:] != acts[:-1]]].tolist() == [
        "nothing",
        "forward",
        "push",
        "pull",
    ]
    text = "\n".join(al.report(policy.log.folder))
    assert "then a touch" in text and "then the handle was out" in text


def test_the_log_says_how_hard_the_arm_pushed(made):
    policy, env, _ = made()
    env.tau = np.full(7, 0.3)  # the sensors' own level
    made.go(policy, 15)
    J = audit.fr3_jacobian_at(env.robot.joint_values[None], PLACE[None])[0]
    made.go(policy, 5, tau=env.tau + J[:3].T @ TILT @ [0.0, 0.0, 9.0])
    push = _rows(policy)["push_n"]
    assert np.isnan(push[:9]).all() and np.allclose(push[9:15], 0.0, atol=1e-6)
    np.testing.assert_allclose(push[15:], 9.0, rtol=1e-4)


def test_without_joint_torques_the_log_has_no_newtons(made):
    policy, *_ = _pressing(made, torques="no_such_sensor")
    assert np.isnan(_rows(policy)["push_n"]).all()


# ---- what it refuses ----


def test_an_env_without_what_it_reads_is_refused(made):
    with pytest.raises(ValueError, match="no sensor pad_left.*tactile_left, tactile_right"):
        made(skins=["pad_left", "tactile_right"])


def test_another_camera_or_picture_is_refused(made, monkeypatch):
    policy, env, _ = made()
    get_obs = env.get_obs
    monkeypatch.setattr(
        env, "get_obs", lambda: {k.replace("oakw", "front"): v for k, v in get_obs().items()}
    )
    with pytest.raises(ValueError, match="oakw_cam.*front_cam"):
        made()
    wide = lambda: {**get_obs(), CAMERA: np.zeros((4, 8, 3), np.uint8)}  # noqa: E731
    monkeypatch.setattr(env, "get_obs", wide)
    with pytest.raises(ValueError, match="4 x 8 pictures"):
        made()
    assert not env.sent


def test_a_controller_set_otherwise_is_refused_before_every_episode(made):
    policy, env, worker = made(controller=SOFT)
    env.robot.settings["task.k_pos_z"] = 680.0
    asked = len(worker.got)
    with pytest.raises(ValueError, match="task.k_pos_z is 680.0, not 400.0"):
        policy.reset()
    assert len(worker.got) == asked
    del env.robot.settings["use_friction"]  # a controller without it
    env.robot.settings["task.k_pos_z"] = 400.0
    with pytest.raises(ValueError, match="use_friction is None, not False"):
        policy.reset()

    def not_ready(names):
        raise AssertionError("service not ready")

    env.robot.cartesian_controller_parameters_client.get_parameters = not_ready
    with pytest.raises(RuntimeError, match="cannot read"):
        policy.reset()
    policy.controller = {}  # no check asked for
    policy.reset()


# ---- the policy files ----


def _config(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


def test_the_two_policy_files_differ_in_watch_alone():
    on_, watch = _config("groot_addon_policy"), _config("groot_addon_watch_policy")
    assert (on_.pop("watch"), watch.pop("watch")) == (False, True) and on_ == watch
    assert on_["controller"] == SOFT  # where the cap was measured (sheet 32)
    theirs = _config("groot_se3_lerobot_policy")
    del theirs["name"]
    assert {k: on_.get(k) for k in theirs} == theirs


@pytest.mark.parametrize("name", ["groot_addon_policy", "groot_addon_watch_policy"])
def test_the_policy_files_make_the_policy(made, name):
    policy, env, _ = made(name=name)
    made.go(policy, 2)
    assert isinstance(policy, ap.AddonPolicy) and env.ready == 1 and len(env.sent) == 2
    assert policy.watch is ("watch" in name)
    assert made.restored == ("outputs/addon3", {"device": "cpu", "threads": 2})


def test_the_log_keeps_the_settings_of_the_run(made):
    policy, *_ = made(watch=True)
    about = (policy.log.folder / "run.json").read_text()
    for said in ("outputs/addon3", "outputs/groot", '"cap_mm": 20.0', '"watch": true'):
        assert said in about
    assert dataclasses.asdict(lv.Rule()) == yaml.safe_load(about)["rule"]
