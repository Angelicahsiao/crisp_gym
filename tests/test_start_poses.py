"""check_start_poses.py: episode start poses, their spread, and whether another start is inside it.

Synthetic datasets with known first poses (no lerobot needed: the script reads
the parquet files and meta/info.json directly).

Run: python -m pytest tests/test_start_poses.py -v
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


csp = _load("check_start_poses", REPO / "crisp_gym" / "scripts" / "check_start_poses.py")
rot6d = _load("rot6d_ref", REPO / "crisp_gym" / "util" / "rot6d.py")
HAVE_MPL = importlib.util.find_spec("matplotlib") is not None

BASE = Rotation.from_euler("xyz", [180, 0, 90], degrees=True).as_matrix()  # gripper pointing down


def pose9(pos, rot):
    return np.concatenate([pos, rot6d.mat_to_rot6d(rot)])


def make_dataset(root: Path, starts, T=5, names=True, shuffle=True):
    """One episode per (pos, rot) start; later frames drift away from it."""
    rows = []
    for ep, (pos, rot) in enumerate(starts):
        for t in range(T):
            state = np.append(pose9(np.asarray(pos) + [0.01 * t, 0, -0.01 * t], rot), 0.5).astype(np.float32)
            rows.append({"episode_index": ep, "frame_index": t, "observation.state": state.tolist()})
    df = pd.DataFrame(rows)
    if shuffle:
        df = df.sample(frac=1.0, random_state=0)
    (root / "data" / "chunk-000").mkdir(parents=True)
    df.to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    (root / "meta").mkdir()
    state_names = ["x", "y", "z", *(f"rot6d_{i}" for i in range(6)), "gripper"] if names else None
    (root / "meta" / "info.json").write_text(json.dumps(
        {"features": {"observation.state": {"dtype": "float32", "shape": [10], "names": state_names}}}))
    return root


def spun(deg):
    return BASE @ Rotation.from_euler("z", deg, degrees=True).as_matrix()


TRAIN = [([0.40, 0.00, 0.30], spun(-10)), ([0.45, 0.05, 0.30], spun(10)),
         ([0.50, 0.00, 0.35], BASE), ([0.45, -0.05, 0.32], BASE)]


def test_the_rot6d_math_is_crisp_gyms():
    R = Rotation.random(5, random_state=1).as_matrix()
    np.testing.assert_allclose(csp.rot6d_to_mat(rot6d.mat_to_rot6d(R)), R, atol=1e-12)


def test_each_episode_starts_at_its_first_frame(tmp_path):
    root = make_dataset(tmp_path / "train", TRAIN)
    st = csp.read_starts(root, "train")
    assert st.labels == ["0", "1", "2", "3"]
    np.testing.assert_allclose(st.pos, [p for p, _ in TRAIN], atol=1e-6)
    np.testing.assert_allclose(st.rot[2], BASE, atol=1e-6)
    later = csp.read_starts(root, "train", start_frame=2)
    np.testing.assert_allclose(later.pos[0], [0.42, 0.0, 0.28], atol=1e-6)


def test_the_spread_is_in_mm_and_about_the_mean_starts_own_axes(tmp_path):
    s = csp.spread(csp.read_starts(make_dataset(tmp_path / "train", TRAIN), "train"))
    np.testing.assert_allclose(s["pos_min"], [0.40, -0.05, 0.30], atol=1e-6)
    np.testing.assert_allclose(s["pos_max"], [0.50, 0.05, 0.35], atol=1e-6)
    np.testing.assert_allclose(s["ref_rot"], BASE, atol=1e-6)                 # +-10 deg spins cancel
    np.testing.assert_allclose(s["rotvec"][:, 2], [-10, 10, 0, 0], atol=1e-4)  # spin about the TOOL z
    np.testing.assert_allclose(s["rotvec"][:, :2], 0, atol=1e-4)
    # nearest-start gaps 70.7, 70.7, 76.8, 73.5 mm -> median 72.1
    assert s["nn_gap"] == pytest.approx((np.hypot(0.05, 0.05) + np.linalg.norm([0.05, 0.05, 0.02])) / 2, rel=1e-6)


def test_a_compared_start_reports_its_nearest_training_start_and_where_it_is_outside(tmp_path):
    train = csp.read_starts(make_dataset(tmp_path / "train", TRAIN), "train")
    s = csp.spread(train)
    rollouts = csp.read_starts(make_dataset(tmp_path / "roll", [([0.45, 0.10, 0.31], spun(25)),
                                                                ([0.46, -0.04, 0.315], BASE)]), "rollouts")
    far, near = csp.coverage(train, s, rollouts)
    assert far["outside"] == ["y +50 mm", "spin z +15.0 deg"]
    assert far["nearest_episode"] == "1" and far["nearest_mm"] == pytest.approx(50.99, abs=0.01)
    assert far["nearest_rot_deg"] == pytest.approx(15.0, abs=1e-3)
    assert near["outside"] == [] and near["nearest_episode"] == "3"
    marks = csp.parse_marks(["fail1=0.55,0.0,0.30"])
    (m,) = csp.coverage(train, s, marks)
    assert m["outside"] == ["x +50 mm"] and m["nearest_rot_deg"] is None
    text = csp.report(train, s, [far, near, m])
    assert "rollouts 0: nearest training start = episode 1 (51 mm, 15.0 deg); OUTSIDE: y +50 mm" in text
    assert "marks fail1: nearest training start = episode 2 (71 mm); OUTSIDE: x +50 mm" in text
    assert "rollouts 1: nearest training start = episode 3 (15 mm, 0.0 deg); inside the training range" in text


def test_bad_marks_and_compares_stop_with_a_reason():
    for bad, msg in ((["fail"], "NAME=x,y,z"), (["f=1,2"], "x,y,z in metres"), (["f=a,b,c"], "three numbers")):
        with pytest.raises(SystemExit, match=msg):
            csp.parse_marks(bad)
    with pytest.raises(SystemExit, match="NAME=ROOT"):
        csp.parse_compare(["/some/path"])


def test_unexpected_state_names_are_warned_about(tmp_path, caplog):
    root = make_dataset(tmp_path / "train", TRAIN, names=False)
    info = json.loads((root / "meta" / "info.json").read_text())
    info["features"]["observation.state"]["names"] = [f"j{i}" for i in range(10)]
    (root / "meta" / "info.json").write_text(json.dumps(info))
    with caplog.at_level("WARNING"):
        csp.read_starts(root, "joints")
    assert "reads dims 0-8 as x, y, z, rot6d" in caplog.text


@pytest.mark.skipif(not HAVE_MPL, reason="needs matplotlib")
def test_the_run_prints_the_spread_and_writes_the_plot_and_table(tmp_path, capsys):
    root = make_dataset(tmp_path / "franka" / "lerobot", TRAIN)
    roll = make_dataset(tmp_path / "roll", [([0.45, 0.10, 0.31], spun(25))])
    out = tmp_path / "out" / "starts.png"
    csp.main(["--root", str(root), "--compare", f"rollouts={roll}", "--mark", "fail1=0.55,0,0.3",
              "--out", str(out)])
    text = capsys.readouterr().out
    assert text.startswith("franka: 4 episode starts")
    assert "neighbouring starts are typically 72 mm apart" in text
    assert out.exists() and out.stat().st_size > 10_000
    rows = (tmp_path / "out" / "starts.csv").read_text().splitlines()
    assert rows[0] == "set,start,x_m,y_m,z_m,tilt_x_deg,tilt_y_deg,spin_z_deg"
    assert rows[1].startswith("franka,0,0.40000,0.00000,0.30000,") and rows[1].endswith(",-10.00")
    assert rows[-1] == "marks,fail1,0.55000,0.00000,0.30000,,,"
