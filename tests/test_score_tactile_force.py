"""crisp_gym/scripts/score_tactile_force.py: do the skins carry the load the arm feels?

Models predicting the push at the TCP (from the FR3 joint torques) out of the
motion and the skins are cross-fitted by episode and scored on held-out
episodes, per kind of frame: skin and arm both in contact, skin only, arm
only, neither. Checked on the Franka-like data of test_inspect_tactile.py,
whose press force IS the left skin's summed reading / 10 and whose
self-contact carries no force: the summed reading predicts the presses, the
motion alone does not, and a skin-only reading is not mistaken for a load.
With `--target command` the same models predict K × (command − measured); a
command written here leads the pose by that press force / K along the TCP's z.
The encoders need torch and are skipped without it.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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


K = 400.0


@pytest.fixture
def franka(tmp_path):
    return _write_franka(tmp_path / "franka")


def _add_command(root, zero=False):
    """A recorded command leading the pose by the press force / K along the TCP's +z."""
    pf = root / "data" / "chunk-000" / "file-000.parquet"
    df = pd.read_parquet(pf)
    cart = np.stack(df["observation.state.cartesian"].to_numpy())
    push = np.stack(df["extra.tactile.left"].to_numpy()).sum(1) / 10.0  # N, as the torques say
    rot = stf.rot6d_to_mat(cart[:, 3:9])
    lead = np.einsum("nij,nj->ni", rot, np.c_[np.zeros((len(df), 2)), push / K])
    command = np.c_[cart[:, :3] + lead, cart[:, 3:9]] * (0.0 if zero else 1.0)
    df["extra.target_cartesian"] = list(command.astype(np.float32))
    df.to_parquet(pf, index=False)
    info = json.loads((root / "meta" / "info.json").read_text())
    info["features"]["extra.target_cartesian"] = {"dtype": "float32", "shape": [9]}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    return root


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


def test_the_command_target_is_the_push_the_command_asked_for(franka):
    report = stf.score_dataset(
        _add_command(franka), models=("none", "motion", "linear"), log=False, target="command"
    )
    both = {m: report["scores"][m]["both"] for m in ("none", "motion", "linear")}
    assert report["target"] == "command" and report["stiffness_n_m"] == K
    assert both["linear"]["r2"] > 0.95 and both["motion"]["r2"] < 0.5, both
    # no correction: the label misses the whole lead, the press force / K
    assert both["none"]["rmse_mm"] == pytest.approx(1000 * both["none"]["rmse_n"] / K)
    assert both["none"]["mean_true_n"] > 10 and both["none"]["mean_pred_n"] == 0.0
    assert report["scores"]["linear"]["neither"]["rmse_mm"] < 0.5


def test_the_command_target_needs_a_recorded_command(franka, tmp_path):
    with pytest.raises(ValueError, match="needs the command"):
        stf.score_dataset(franka, models=("none",), target="command")
    with pytest.raises(ValueError, match="all zero"):
        stf.score_dataset(_add_command(franka, zero=True), models=("none",), target="command")


def test_the_command_scores_are_printed_in_mm_too(franka, capsys):
    argv = [str(_add_command(franka)), "--models", "none", "linear", "--target", "command"]
    assert stf.main([*argv, "--stiffness", "200"]) == 0
    text = capsys.readouterr().out
    assert "K = 200 N/m" in text and "RMSE N (mm)" in text
