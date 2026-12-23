"""crisp_gym/scripts/press_encoder.py: press / no-press from the skins, scored on unseen episodes.

Checked on the Franka-like dataset tests/test_latch_presses.py writes (joint
torques from a known push at the TCP; each episode presses the latch with the
gripper closed; episode 1 first touches something with the gripper open):
the labels come from the arm alone (the press frames lie inside the push, the
open-gripper touch is a touch without a press); the folds hold whole
episodes, each scored once by a model that never saw it, and the later
episodes are scored by a model fitted on the earlier ones only; the scores
count press frames found, false alarms where the skins read and where they
read nothing, balanced accuracy and presses with no frame found; the
printout is one pooled table per split, with no line per episode; --save
writes a model press_models.load reads. numpy and pandas.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "crisp_gym" / "scripts"))

import latch_presses as lp  # noqa: E402
import press_encoder as enc  # noqa: E402

from crisp_gym.util import press_models as pm  # noqa: E402


def _load_by_path(name, path):
    """Import the file at `path` as module `name`."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# the latch tests' dataset writer, under its own name: pytest imports that file itself
latch = _load_by_path("latch_dataset_for_press_encoder", REPO / "tests" / "test_latch_presses.py")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return latch._write(tmp_path_factory.mktemp("franka"))


def _args(root, *more):
    return enc.build_parser().parse_args([str(root), "--zero-s", "0.5", *more])


def test_the_labels_come_from_the_arm_alone(dataset):
    _, cols = lp.read_frames(dataset, None)
    press, touch, spans = enc.labels(cols, latch.FPS, _args(dataset))
    t, ep = cols["frame"] / latch.FPS, cols["episode"]
    assert len(spans) == 3 and all(press[s:e].all() for s, e in spans)  # one press each
    assert press.sum() == sum(e - s for s, e in spans)
    assert ((t[press] >= 1.5) & (t[press] < 2.8)).all()  # only while the fingertips push
    assert press[(t >= 1.7) & (t < 2.7)].all()  # pushing 7 N or more
    early = (ep == 1) & (t >= 0.8) & (t < 1.0)  # skins 1000 counts, the gripper open
    assert touch[early].all() and not press[early].any()
    assert not touch[t < 0.8].any() and touch[press].all()


def test_the_folds_hold_whole_episodes_each_in_one_fold():
    episodes = np.repeat(np.array([3, 4, 5, 7, 8, 9, 10, 11, 12, 20, 21, 22, 30]), 4)
    fold = enc.fold_of(episodes, 5, seed=0)
    for e in np.unique(episodes):
        assert len(set(fold[episodes == e])) == 1
    assert sorted(np.bincount(fold[::4]).tolist()) == [2, 2, 3, 3, 3]
    assert not np.array_equal(enc.fold_of(episodes, 5, seed=1), fold)  # a seeded shuffle


def test_the_later_episodes_start_70_percent_in_unless_given():
    episodes = np.repeat(np.arange(100), 3)
    later, first = enc.later_of(episodes, None)
    assert first == 70 and later.tolist() == (episodes >= 70).tolist()
    assert enc.later_of(episodes, 40)[1] == 40
    with pytest.raises(SystemExit, match="test-from"):
        enc.later_of(episodes, 100)


class _Memory:
    """A fake model: p 1 on the episodes it was fitted on (feature 0), 0 elsewhere."""

    def fit(self, x, y):
        self.seen = set(x[:, 0].tolist())
        return self

    def prob(self, x):
        return np.isin(x[:, 0], list(self.seen)).astype(float)


def test_no_frame_is_scored_by_a_model_that_saw_its_episode():
    episodes = np.repeat(np.arange(10), 5)
    x = np.c_[episodes, np.zeros((50, 3))].astype(float)
    y = np.zeros(50, bool)
    fold = enc.fold_of(episodes, 5, seed=0)
    p, _ = enc.held_out(x, y, fold, range(5), _Memory)
    assert p.tolist() == [0.0] * 50  # every frame scored, none by a model that saw it
    later, _ = enc.later_of(episodes, 7)
    p, _ = enc.held_out(x, y, later, [1], _Memory)
    assert np.isnan(p[episodes < 7]).all() and (p[episodes >= 7] == 0.0).all()


def test_the_scores_count_found_false_alarms_and_presses_missed():
    press = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    touch = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0], bool)
    p = np.array([0.9, 0.9, 0.1, 0.1, 0.9, 0.1, 0.9, 0.1, 0.1, np.nan])  # the last unscored
    s = enc.score(p, press, touch, [(0, 3), (3, 4)])  # the first found on 2 of 3 frames
    assert (s["press_frames"], s["touch_frames"], s["none_frames"]) == (4, 2, 3)
    assert s["found"] == 0.5 and s["alarm_touch"] == 0.5 and s["alarm_none"] == pytest.approx(1 / 3)
    assert s["balanced"] == pytest.approx(0.5 * (0.5 + 1 - 2 / 5))
    assert (s["presses"], s["missed"]) == (2, 1)


def test_the_report_is_one_pooled_table_per_split_and_save_writes_the_model(
    dataset, tmp_path, capsys
):
    out, saved = tmp_path / "report.json", tmp_path / "press_encoder.json"
    argv = ["--folds", "3", "--models", "sum", "logistic", "--json", str(out), "--save", str(saved)]
    assert enc.main([str(dataset), "--zero-s", "0.5", *argv]) == 0
    text = capsys.readouterr().out
    assert "3 episodes, 180 frames at 15 fps" in text and "3 presses" in text
    assert "held-out episodes, 3 folds" in text and "later episodes" in text
    rows = [line for line in text.splitlines() if line.startswith(("  sum ", "  logistic "))]
    assert len(rows) == 4  # a row per model per split, nothing per episode
    assert "episode 1:" not in text and "  ep " not in text
    result = json.loads(out.read_text())
    folds = result["folds"]["rows"]
    assert set(folds) == {"sum", "logistic"} and folds["logistic"]["weights"] == 145
    r = folds["logistic"]
    assert r["press_frames"] + r["touch_frames"] + r["none_frames"] == 180  # every frame once
    assert result["later"]["test_from"] == 2 and result["later"]["rows"]["sum"]["presses"] == 1
    model = json.loads(saved.read_text())
    assert model["model"] == result["best"] and model["scores"]["folds"] == folds[result["best"]]
    _, cols = lp.read_frames(dataset, None)
    x = pm.features(cols["extra.tactile.left"], cols["extra.tactile.right"])
    press, _, _ = enc.labels(cols, latch.FPS, _args(dataset))
    again = pm.make(result["best"]).fit(x, press)  # refitted on every episode
    assert np.allclose(pm.load(saved).prob(x), again.prob(x))
