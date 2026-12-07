"""crisp_gym/scripts/compare_tactile.py: two recordings' skins side by side.

The comparison behind ROADMAP F8 on real data: a model fitted on robot data
labels handheld data only if the two skins read alike. Checked on two small
recordings written here whose left skins differ in a known way (the second
lights twice the taxels, each twice as hard, so it reads 4× harder), and on
the Franka-like data of test_inspect_tactile.py for the encoder fitted on the
arm's force. The page is checked for what it embeds and, where Playwright and
its browser are installed, for drawing without a script error.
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

import compare_tactile as ct  # noqa: E402
import compare_tactile_page as page  # noqa: E402
from test_inspect_tactile import TCP_ROT6D, _write_franka  # noqa: E402
from test_inspect_tactile import _write as _write_handheld  # noqa: E402

EPISODES, FRAMES, FPS = 4, 30, 15


def _write(root, lit, level, closed_on_press):
    """The left skin presses on frames 10-14 of every episode: `lit` taxels read `level` each.

    The right skin touches taxel 72 with 5 on frames 20-21, the same in every
    recording. The gripper is open (0.6) but closed (0.0) on frames 25-29 and,
    if `closed_on_press`, during the press.
    """
    rows = []
    for e in range(EPISODES):
        for f in range(FRAMES):
            left, right = np.zeros(72), np.zeros(72)
            press = 10 <= f <= 14
            if press:
                left[:lit] = level
            if 20 <= f <= 21:
                right[71] = 5.0
            closed = f >= 25 or (press and closed_on_press)
            rows.append(
                {
                    "observation.state.cartesian": np.r_[0.0, 0.0, 0.5 - 0.001 * f, TCP_ROT6D],
                    "observation.state.gripper": np.float32(0.0 if closed else 0.6),
                    "extra.tactile.left": left.astype(np.float32),
                    "extra.tactile.right": right.astype(np.float32),
                    "episode_index": e,
                    "frame_index": f,
                    "index": len(rows),
                }
            )
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)
    (root / "meta").mkdir()
    features = {k: {"dtype": "float32", "shape": [1]} for k in rows[0]}
    (root / "meta" / "info.json").write_text(json.dumps({"fps": FPS, "features": features}))
    return root


@pytest.fixture
def pair(tmp_path):
    return [
        _write(tmp_path / "robot", lit=2, level=10.0, closed_on_press=True),
        _write(tmp_path / "hand", lit=4, level=20.0, closed_on_press=False),
    ]


@pytest.fixture
def summary(pair):
    return ct.compare(pair, transfer=False)


def _digest(root):
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def test_reading_4x_harder_splits_into_more_taxels_and_harder_each(summary):
    left, right = summary["ratios"]["left"], summary["ratios"]["right"]
    assert left["sum_median"] == pytest.approx(4.0)
    assert left["lit_gmean"] == pytest.approx(2.0) and left["per_lit_gmean"] == pytest.approx(2.0)
    assert left["sum_gmean"] == pytest.approx(left["lit_gmean"] * left["per_lit_gmean"])
    assert right["sum_median"] == pytest.approx(1.0)


def test_the_maps_show_the_pressed_and_the_dead_taxels(summary):
    robot, hand = summary["skins"]["left"]["map"]
    assert robot["read_share"][:2] == [1.0, 1.0] and robot["read_share"][2] == 0.0
    assert robot["median_reading"][0] == 10.0 and hand["median_reading"][3] == 20.0
    assert robot["dead"] == list(range(2, 72)) and hand["dead"] == list(range(4, 72))


def test_a_typical_press_starts_at_its_onset(summary):
    robot = summary["skins"]["left"]["onset"][0]
    zero = robot["t_s"].index(0.0)
    assert robot["n"] == EPISODES
    assert robot["q50"][zero - 1] == 0.0 and robot["q50"][zero] == 20.0
    assert robot["t_s"][0] == pytest.approx(-8 / FPS, abs=1e-3)


def test_contacts_are_timed_and_the_gripper_is_read(summary):
    contacts = summary["contacts"]
    assert contacts["per_episode"] == [2.0, 2.0]  # the press and the right skin's touch
    assert contacts["duration_s"]["q"][0][4] == pytest.approx(5 / FPS, abs=1e-3)
    robot, hand = summary["gripper"]
    assert robot["closed_share"]["left"] == 1.0 and hand["closed_share"]["left"] == 0.0
    assert sum(robot["counts"]["left"]) == EPISODES * 5


def test_recordings_that_press_differently_are_told_apart_and_alike_ones_are_not(pair):
    apart = ct.compare(pair, transfer=False)["overlap"]["classifier"]["balanced_accuracy"]
    alike = ct.compare([pair[0], pair[0]], transfer=False)["overlap"]["classifier"]
    assert apart["where"] >= 0.8 and apart["sums"] >= 0.8
    assert max(alike["balanced_accuracy"].values()) <= 0.55


def test_the_encoder_fitted_on_the_arm_force_is_applied_to_the_other(tmp_path):
    pytest.importorskip("torch")
    roots = [_write_franka(tmp_path / "franka"), _write_handheld(tmp_path / "umi", command=False)]
    t = ct.compare(roots, epochs=2)["overlap"]["transfer"]
    assert t["present"] is True
    assert t["rows"]["a_measured"]["n"] == 23  # 18 presses + 5 self-contact frames
    assert t["rows"]["b_predicted"]["n"] == t["rows"]["b_predicted_level_matched"]["n"] == 23


def test_without_joint_torques_the_encoder_is_not_fitted(summary, pair):
    pytest.importorskip("torch")
    assert ct.compare(pair)["overlap"]["transfer"] == {"present": False, "why": "no_arm_force"}
    assert summary["overlap"]["transfer"]["why"] == "skipped"


def test_a_layout_that_does_not_fit_the_taxels_is_refused(pair):
    with pytest.raises(ValueError, match="72 taxels, not 12 x 7"):
        ct.compare(pair, shape=(12, 7), transfer=False)


def test_the_command_line_reads_and_writes_nothing_in_the_datasets(pair, tmp_path, capsys):
    before = [_digest(r) for r in pair]
    out, html = tmp_path / "s.json", tmp_path / "s.html"
    argv = [*map(str, pair), "--no-transfer", "--json", str(out), "--html", str(html)]
    assert ct.main(argv) == 0
    assert [_digest(r) for r in pair] == before
    assert "4.00x" in capsys.readouterr().out
    assert page.load_summary(out.read_text())["ratios"]["left"]["sum_median"] == 4.0
    frag = tmp_path / "f.html"
    assert ct.main(["--render", str(out), "--html", str(frag), "--fragment"]) == 0
    assert "<html" in html.read_text() and "<html" not in frag.read_text()


def test_a_paste_with_broken_lines_loads(summary):
    text = page.dumps(summary)
    assert " " not in text
    wrapped = "\n".join(text[i : i + 80] for i in range(0, len(text), 80))
    assert page.load_summary(wrapped) == summary
    with pytest.raises(ValueError, match="compare_tactile"):
        page.load_summary('{"version": 1}')


def test_the_page_never_closes_its_script_early(summary):
    summary["datasets"][0]["label"] = "</script><b>x"
    text = page.render(summary, standalone=False)
    assert text.count("</script>") == 2 and "/*SUMMARY*/" not in text


def test_the_page_draws_without_a_script_error(summary, tmp_path):
    sync = pytest.importorskip("playwright.sync_api")
    path = tmp_path / "page.html"
    path.write_text(page.render(summary))
    errors = []
    with sync.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as e:  # no browser installed for this Playwright
            pytest.skip(f"no browser: {e}")
        tab = browser.new_page()
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.on(
            "console",
            lambda m: errors.append(m.text)
            if m.type == "error" and "Failed to load resource" not in m.text
            else None,
        )
        tab.goto(path.as_uri())
        tab.wait_for_timeout(300)
        lead, svgs = tab.text_content("#lead"), tab.locator("svg").count()
        browser.close()
    assert errors == []
    assert "left skin reads 4× harder" in lead
    assert svgs >= 15
