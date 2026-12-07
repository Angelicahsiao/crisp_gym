"""crisp_gym/scripts/score_tactile_force.py: do the skins carry the load the arm feels?

Models predicting the push at the TCP (from the FR3 joint torques) out of the
motion and the skins are cross-fitted by episode and scored on held-out
episodes, per kind of frame: skin and arm both in contact, skin only, arm
only, neither. Checked on the Franka-like data of test_inspect_tactile.py,
whose press force IS the left skin's summed reading / 10 and whose
self-contact carries no force: the summed reading predicts the presses, the
motion alone does not, and a skin-only reading is not mistaken for a load.
The encoders need torch and are skipped without it.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import score_tactile_force as stf  # noqa: E402
from test_inspect_tactile import _write, _write_franka  # noqa: E402


def _digest(root):
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture
def franka(tmp_path):
    return _write_franka(tmp_path / "franka")


def test_the_summed_reading_predicts_the_presses_and_motion_alone_does_not(franka):
    report = stf.score_dataset(franka, models=("motion", "linear"), log=False)
    both = {m: report["scores"][m]["both"] for m in ("motion", "linear")}
    assert both["linear"]["r2"] > 0.95, both
    assert both["motion"]["r2"] < 0.5, both


def test_a_reading_without_a_load_is_not_taken_for_one(franka):
    report = stf.score_dataset(franka, models=("linear",), log=False)
    skin_only = report["scores"]["linear"]["skin_only"]
    assert skin_only["frames"] == 5  # the self-contact of episode 1
    assert skin_only["mean_pred_n"] < 1.0 and skin_only["mean_true_n"] < 1e-6


def test_the_kinds_of_frame_cover_every_frame_once(franka):
    report = stf.score_dataset(franka, models=("motion",))
    shares = report["share"]
    assert set(shares) == {"both", "skin_only", "arm_only", "neither"}
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["both"] == pytest.approx(18 / 120) and shares["skin_only"] == pytest.approx(
        5 / 120
    )
    assert report["log_readings"] is True


def test_it_reads_and_writes_nothing_in_the_dataset(franka, tmp_path, capsys):
    before = _digest(franka)
    out = tmp_path / "scores.json"
    assert stf.main([str(franka), "--models", "motion", "linear", "--json", str(out)]) == 0
    assert _digest(franka) == before
    text = capsys.readouterr().out
    assert "linear" in text and "skin only" in text
    assert json.loads(out.read_text())["scores"]["linear"]["both"]["frames"] == 18


def test_a_dataset_without_joint_torques_is_refused(tmp_path):
    with pytest.raises(ValueError, match="extra.ext_torque"):
        stf.score_dataset(_write(tmp_path / "umi", command=False))


def test_the_encoders_run(franka):
    pytest.importorskip("torch")
    models = ("motion_net", "encoder", "taxels")
    report = stf.score_dataset(franka, models=models, epochs=2, tactile_shape=(8, 9))
    for model in models:
        assert report["scores"][model]["both"]["frames"] == 18


def test_the_motion_only_models_see_no_skins():
    rng = np.random.default_rng(0)
    inputs = {
        k: rng.random((5, n))
        for k, n in (
            ("motion", 18),
            ("tactile_sum", 2),
            ("tactile_left", 72),
            ("tactile_right", 72),
        )
    }
    for name in ("motion", "motion_net"):
        x = stf.inputs_for(name, inputs)
        assert not x["tactile_sum"].any()
        assert (x["motion"] == inputs["motion"]).all()
    assert not stf.inputs_for("motion_net", inputs)["tactile_left"].any()
    assert (stf.inputs_for("encoder", inputs)["tactile_left"] == inputs["tactile_left"]).all()
