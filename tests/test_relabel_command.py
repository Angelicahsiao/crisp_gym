"""crisp_gym/scripts/relabel_command.py: a dataset copy with a predicted command column.

The script fits the correction model (command_correction.py) on a dataset
whose command is known, cross-fitted so no episode is labelled by a model that
saw it, and writes a COPY with the new column `extra.command_relabelled`:
declared in meta/info.json, with stats, and meta/command_relabel.json saying
how it was made. `action` and every other column stay as they were, and so
does the source. Checked on a small dataset written here with pandas; the
lerobot-marked test runs the real writer, lerobot's loader and the action swap.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import relabel_command as rc  # noqa: E402

K = 400.0
TCP_ROT6D = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]  # rows of [[0,1,0],[1,0,0],[0,0,-1]]
STATS = ["min", "max", "mean", "std", "count"]


def _vec(name, n):
    return {"dtype": "float32", "shape": [n], "names": [f"{name}_{i}" for i in range(n)]}


def _write_dataset(root, episodes=6, frames=12, seed=0, command=True, contact_force=False):
    """A v3.0-style dataset whose command leads the pose by force / K along the TCP's z.

    The force is the left skin's summed reading, so the law is exactly learnable.
    `command=False` leaves the command out, as in handheld data; `contact_force`
    adds the true force ON the fingertips (base frame), as the simulation records.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(episodes):
        for f in range(frames):
            pos = np.array([0.01 * f, 0.002 * e, 0.05 - 0.002 * f])
            left = rng.uniform(0, 0.2, 72) * (f % 3 != 0)
            right = rng.uniform(0, 0.1, 72) * (f % 2 == 0)
            force = left.sum()  # N, along the TCP's +z = base -z
            cmd = pos + np.array([0.0, 0.0, -force / K])
            row = {
                "observation.state.cartesian": np.r_[pos, TCP_ROT6D].astype(np.float32),
                "extra.target_cartesian": np.r_[cmd, TCP_ROT6D].astype(np.float32),
                "extra.tactile.left": left.astype(np.float32),
                "extra.tactile.right": right.astype(np.float32),
                # the surface pushes back up, along base +z
                "extra.contact_force": np.array([0.0, 0.0, force], dtype=np.float32),
                "action": np.r_[pos, TCP_ROT6D, 0.0].astype(np.float32),
                "timestamp": np.float32(f / 15),
                "frame_index": f,
                "episode_index": e,
                "index": len(rows),
                "task_index": 0,
            }
            if not command:
                del row["extra.target_cartesian"]
            if not contact_force:
                del row["extra.contact_force"]
            rows.append(row)
    df = pd.DataFrame(rows)
    (root / "data" / "chunk-000").mkdir(parents=True)
    df.to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)
    meta = root / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True)
    features = {
        "observation.state.cartesian": _vec("cart", 9),
        "extra.target_cartesian": _vec("target", 9),
        "extra.tactile.left": _vec("left", 72),
        "extra.tactile.right": _vec("right", 72),
        "extra.contact_force": _vec("force", 3),
        "action": _vec("action", 10),
    }
    features = {k: v for k, v in features.items() if k in df.columns}
    (meta / "info.json").write_text(json.dumps({"fps": 15, "features": features}))
    with_stats = [k for k in ("observation.state.cartesian", "extra.target_cartesian") if k in df]
    (meta / "stats.json").write_text(
        json.dumps({k: {s: [0.0] * 9 for s in STATS} for k in with_stats})
    )
    ep_rows = []
    for e in range(episodes):
        row = {"episode_index": e}
        for key in with_stats:
            seg = np.stack(df[key].to_numpy())[df["episode_index"].to_numpy() == e]
            row.update(
                {
                    f"stats/{key}/min": seg.min(0),
                    f"stats/{key}/max": seg.max(0),
                    f"stats/{key}/mean": seg.mean(0),
                    f"stats/{key}/std": seg.std(0),
                    f"stats/{key}/count": np.array([len(seg)]),
                }
            )
        ep_rows.append(row)
    pd.DataFrame(ep_rows).to_parquet(meta / "episodes" / "chunk-000" / "file-000.parquet")
    return root


def _digest(root):
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture
def dataset(tmp_path):
    return _write_dataset(tmp_path / "src")


def _relabel(src, out, **kwargs):
    kwargs.setdefault("model", "linear")
    return rc.relabel_dataset(src, out, stiffness=K, log=lambda *_: None, **kwargs)


def test_the_copy_gets_the_new_column_and_nothing_else_changes(dataset, tmp_path):
    before = _digest(dataset)
    out = tmp_path / "out"
    _relabel(dataset, out)
    assert _digest(dataset) == before  # the source is untouched
    old = pd.read_parquet(dataset / "data" / "chunk-000" / "file-000.parquet")
    new = pd.read_parquet(out / "data" / "chunk-000" / "file-000.parquet")
    assert list(new.columns) == list(old.columns) + [rc.RELABEL_KEY]
    for col in old.columns:  # action included
        assert all(np.array_equal(a, b) for a, b in zip(old[col], new[col], strict=True)), col
    assert all(np.asarray(v).shape == (9,) for v in new[rc.RELABEL_KEY])


def test_with_an_exact_law_the_label_is_the_true_command(dataset, tmp_path):
    out = tmp_path / "out"
    _relabel(dataset, out)
    new = pd.read_parquet(out / "data" / "chunk-000" / "file-000.parquet")
    label = np.stack(new[rc.RELABEL_KEY].to_numpy())
    true = np.stack(new["extra.target_cartesian"].to_numpy())
    np.testing.assert_allclose(label[:, :3], true[:, :3], atol=2e-5)  # 0.02 mm
    np.testing.assert_allclose(label[:, 3:], true[:, 3:])  # the measured rotation


def test_the_new_column_is_declared_and_has_stats(dataset, tmp_path):
    out = tmp_path / "out"
    _relabel(dataset, out)
    info = json.loads((out / "meta" / "info.json").read_text())
    feature = info["features"][rc.RELABEL_KEY]
    assert feature["dtype"] == "float32" and feature["shape"] == [9]
    assert len(feature["names"]) == 9
    stats = json.loads((out / "meta" / "stats.json").read_text())
    assert set(stats[rc.RELABEL_KEY]) == set(STATS)
    new = pd.read_parquet(out / "data" / "chunk-000" / "file-000.parquet")
    label = np.stack(new[rc.RELABEL_KEY].to_numpy()).astype(np.float64)
    np.testing.assert_allclose(stats[rc.RELABEL_KEY]["mean"], label.mean(0), atol=1e-6)
    episodes = pd.read_parquet(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    for name in STATS:
        assert f"stats/{rc.RELABEL_KEY}/{name}" in episodes.columns
    ep = new["episode_index"].to_numpy()
    for i, e in enumerate(episodes["episode_index"]):
        mean = episodes[f"stats/{rc.RELABEL_KEY}/mean"].iloc[i]
        np.testing.assert_allclose(mean, label[ep == e].mean(0), atol=1e-6)
        assert (
            int(np.asarray(episodes[f"stats/{rc.RELABEL_KEY}/count"].iloc[i]).ravel()[0])
            == (ep == e).sum()
        )


def test_the_copy_says_how_its_label_was_made(dataset, tmp_path):
    out = tmp_path / "out"
    report = _relabel(dataset, out)
    meta = json.loads((out / "meta" / "command_relabel.json").read_text())
    assert meta["column"] == rc.RELABEL_KEY
    assert meta["model"] == "linear" and meta["stiffness"] == K and meta["folds"] == 2
    assert meta["source"] == str(dataset)
    assert meta["window"] == list(rc.cc.WINDOW)
    assert set(meta["scores"]["linear"]) == {"contact", "free"}
    assert meta["scores"]["linear"]["contact"]["r2"] > 0.99
    # the baseline: what a label with no correction (the measured pose) is off by
    assert meta["scores"]["measured"]["contact"]["rmse_n"] > 1.0
    assert report == meta


def test_best_picks_the_model_with_the_lower_contact_error(dataset, tmp_path, monkeypatch):
    scores = {"linear": 2.0, "encoder": 1.0}

    def fake_fit(name, *args, **kwargs):
        n = len(args[1])  # the target
        return np.zeros((n, 3)), {"contact": {"rmse_n": scores[name]}, "free": {}}

    monkeypatch.setattr(rc, "_fit_and_score", fake_fit)
    out = tmp_path / "out"
    meta = _relabel(dataset, out, model="best")
    assert meta["model"] == "encoder"


def test_it_refuses_an_existing_output_and_a_missing_column(dataset, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileExistsError):
        _relabel(dataset, out)
    info = json.loads((dataset / "meta" / "info.json").read_text())
    del info["features"]["extra.target_cartesian"]
    (dataset / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(KeyError, match="extra.target_cartesian"):
        _relabel(dataset, tmp_path / "out2")
    assert not (tmp_path / "out2").exists()


def test_fit_on_one_dataset_and_label_another_that_has_no_command(tmp_path):
    robot = _write_dataset(tmp_path / "robot", seed=0)
    handheld = _write_dataset(tmp_path / "handheld", seed=1, command=False)
    truth = _write_dataset(tmp_path / "truth", seed=1)  # the same frames, command kept
    out = tmp_path / "out"
    meta = _relabel(handheld, out, fit_on=robot)
    assert meta["fit_on"] == str(robot) and meta["source"] == str(handheld)
    assert meta["scores"]["linear"]["contact"]["r2"] > 0.99  # held-out episodes of the robot data
    new = pd.read_parquet(out / "data" / "chunk-000" / "file-000.parquet")
    true = pd.read_parquet(truth / "data" / "chunk-000" / "file-000.parquet")
    label = np.stack(new[rc.RELABEL_KEY].to_numpy())
    np.testing.assert_allclose(
        label[:, :3], np.stack(true["extra.target_cartesian"].to_numpy())[:, :3], atol=2e-5
    )
    # declared, with stats shaped like the measured pose's (there is no command column)
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["features"][rc.RELABEL_KEY]["shape"] == [9]
    episodes = pd.read_parquet(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert f"stats/{rc.RELABEL_KEY}/mean" in episodes.columns


def test_the_labelled_dataset_is_scored_against_its_true_contact_force(tmp_path):
    robot = _write_dataset(tmp_path / "robot", seed=0)
    handheld = _write_dataset(tmp_path / "handheld", seed=1, command=False, contact_force=True)
    meta = _relabel(handheld, tmp_path / "out", fit_on=robot, true_force_key="extra.contact_force")
    vs_truth = meta["scores_vs_true_force"]
    assert vs_truth["linear"]["contact"]["r2"] > 0.99
    assert vs_truth["measured"]["contact"]["rmse_n"] > 1.0  # no correction misses the push
    # free motion is not scored: there the robot's push is its lag, not a contact force
    assert set(vs_truth["linear"]) == {"contact"}


def test_fit_on_needs_the_command_there_and_the_skins_in_both(tmp_path):
    robot = _write_dataset(tmp_path / "robot", seed=0)
    no_command = _write_dataset(tmp_path / "no_command", seed=1, command=False)
    with pytest.raises(KeyError, match="extra.target_cartesian"):
        _relabel(robot, tmp_path / "out1", fit_on=no_command)
    with pytest.raises(KeyError, match="extra.tactile.missing"):
        _relabel(
            no_command,
            tmp_path / "out2",
            fit_on=robot,
            tactile_keys=("extra.tactile.left", "extra.tactile.missing"),
        )
    assert not (tmp_path / "out1").exists() and not (tmp_path / "out2").exists()


@pytest.mark.lerobot
def test_lerobot_loads_the_copy_and_the_swap_trains_on_the_new_label(tmp_path):
    pytest.importorskip("mujoco")
    import subprocess

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from crisp_gym.sim import button_dataset as bd
    from crisp_gym.sim import button_task as bt

    src = tmp_path / "sim" / "lerobot"
    bd.write_dataset(src, "local/sim", bt.ButtonTaskConfig(stiffness=K), 6, 0, log=lambda *_: None)
    relabelled = tmp_path / "relabelled" / "lerobot"
    meta = _relabel(src, relabelled)
    assert meta["scores"]["linear"]["contact"]["r2"] > 0.8
    ds = LeRobotDataset("local/relabelled", root=relabelled)
    item = ds[5]
    assert item[rc.RELABEL_KEY].shape == (9,)

    swapped = tmp_path / "swapped" / "lerobot"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "swap_action_offline.py"),
            "--input",
            str(relabelled),
            "--output",
            str(swapped),
            "--source",
            rc.RELABEL_KEY,
        ],
        check=True,
        capture_output=True,
    )
    ds = LeRobotDataset("local/swapped", root=swapped)
    np.testing.assert_allclose(ds[5]["action"][:9].numpy(), ds[5][rc.RELABEL_KEY].numpy())
    marker = json.loads((swapped / "meta" / "action_repr.json").read_text())
    assert marker["action"]["source"] == rc.RELABEL_KEY


def test_real_skins_can_be_read_on_a_log_scale(dataset):
    frames, _, _ = rc.read_frames(dataset, rc.TACTILE_KEYS)
    frames["left"][0, 0] = -3.0  # real skins also read below zero
    _, _, raw, contact = rc._prepare(frames)
    _, _, logged, contact_logged = rc._prepare(frames, log_readings=True)
    np.testing.assert_allclose(logged["tactile_left"], np.log1p(np.clip(frames["left"], 0, None)))
    np.testing.assert_allclose(logged["motion"], raw["motion"])
    assert (contact_logged == contact).all()  # contact frames: the raw readings


def test_the_command_line_writes_a_label_from_logged_readings(dataset, tmp_path, monkeypatch):
    out = tmp_path / "out"
    argv = ["relabel_command.py", "--input", str(dataset), "--output", str(out)]
    argv += ["--stiffness", str(K), "--model", "linear", "--log-readings"]
    monkeypatch.setattr(sys, "argv", argv)
    assert rc.main() == 0
    meta = json.loads((out / "meta" / "command_relabel.json").read_text())
    assert meta["log_readings"] is True
    assert _relabel(dataset, tmp_path / "raw")["log_readings"] is False
