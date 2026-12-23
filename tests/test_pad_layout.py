"""crisp_gym/scripts/pad_layout.py: which way of folding a pad's 72 values makes one patch.

Checked on contact patches drawn on a known grid (round blobs of random size,
place and strength), then stored in that grid's order: every fold of 72 is
listed once, row by row and snake; neighbours are one step along a row or a
column (a snake's row ends meet the next row); a field that reads alike scores
1 and a single lit taxel 0; patches stored 6 x 12, 8 x 9 or 8 x 9 snake are
found as such in every resample of the episodes; the JSON latch_presses.py
writes is read pad by pad, skipping episodes with no press; and the printout
always shows the fold the code assumes (press_events.COLUMNS) and names
the winner. numpy only.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_by_path(name, path):
    """Import the file at `path` as module `name`."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # registered first: dataclasses and pickle look a module up by its name
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


pl = _load_by_path("pad_layout", REPO / "crisp_gym" / "scripts" / "pad_layout.py")


def _layout(name):
    return next(lay for lay in pl.layouts() if lay["name"] == name)


def _patches(name, clicks=60, episodes=30, seed=1, wide=False):
    """Contact patches on the grid `name`, stored in its order; one episode per pair.

    Round blobs anywhere, or with `wide` blobs up to 3 times wider than tall in the
    front three rows, as the latch's clicks are.
    """
    lay = _layout(name)
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0 : lay["rows"], 0 : lay["cols"]]
    grids = []
    for _ in range(clicks):
        r0 = rng.uniform(0, 2) if wide else rng.uniform(0, lay["rows"] - 1)
        c0 = rng.uniform(0, lay["cols"] - 1)
        size = rng.uniform(0.8, 1.8)
        tall, broad = (rng.uniform(0.5, 1.0), rng.uniform(1.0, 3.0)) if wide else (size, size)
        peak = 10 ** rng.uniform(2, 4.3)
        field = peak * np.exp(
            -((rows - r0) ** 2 / (2 * tall**2) + (cols - c0) ** 2 / (2 * broad**2))
        )
        field[field < 20] = 0.0  # the skins read nothing below a few counts
        grids.append(field[lay["pos"][:, 0], lay["pos"][:, 1]])  # stored index -> its cell
    groups = np.repeat(np.arange(episodes), clicks // episodes)
    sides = np.tile(np.array(["left", "right"]), clicks // 2)
    return np.array(grids), groups, sides


def test_every_fold_of_72_is_listed_once_row_by_row_and_snake():
    names = [lay["name"] for lay in pl.layouts(max_aspect=None)]
    assert len(names) == len(set(names)) == 20  # 10 shapes from 2 x 36 to 36 x 2, two orders
    assert {"8 x 9", "6 x 12", "12 x 6", "8 x 9 snake", "36 x 2"} <= set(names)
    for lay in pl.layouts(max_aspect=None):
        cells = {tuple(p) for p in lay["pos"].tolist()}
        assert len(cells) == 72 == lay["rows"] * lay["cols"]  # each taxel its own cell
    snake = _layout("8 x 9 snake")["pos"]
    assert snake[9].tolist() == [1, 8] and snake[17].tolist() == [1, 0]  # row 1 runs back


def test_only_folds_a_fingertip_pad_could_have_are_scored_by_default():
    names = {lay["name"] for lay in pl.layouts()}  # at most twice as long as wide
    assert names == {
        f"{s}{o}" for s in ("6 x 12", "8 x 9", "9 x 8", "12 x 6") for o in ("", " snake")
    }


@pytest.mark.parametrize("name", ["6 x 12", "12 x 6", "8 x 9 snake"])
def test_wide_front_patches_like_the_clicks_are_found_among_pad_shapes(name):
    # a 2-column fold compares only taxels 1 and 2 apart, which agree along any long
    # row: over all 20 folds 36 x 2 or 24 x 3 can win these; among pad shapes the truth does
    for seed in range(5):
        grids, groups, sides = _patches(name, seed=seed, wide=True)
        assert pl.score(grids, groups, sides, resamples=20)["layouts"][0]["name"] == name


def test_neighbours_are_one_step_along_a_row_or_a_column():
    pos = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]])  # 2 x 3, row by row
    a, b = pl.neighbour_pairs(pos)
    assert set(zip(a.tolist(), b.tolist())) == {
        (0, 1),
        (1, 2),
        (3, 4),
        (4, 5),
        (0, 3),
        (1, 4),
        (2, 5),
    }
    snake = np.array([[0, 0], [0, 1], [0, 2], [1, 2], [1, 1], [1, 0]])  # row 1 runs back
    a, b = pl.neighbour_pairs(snake)
    assert set(zip(a.tolist(), b.tolist())) == {
        (0, 1),
        (1, 2),
        (3, 4),
        (4, 5),
        (2, 3),
        (1, 4),
        (0, 5),
    }


def test_a_field_that_reads_alike_scores_1_and_a_single_taxel_0():
    pairs = pl.neighbour_pairs(_layout("8 x 9")["pos"])
    v = np.zeros((3, 72))
    v[0] = 5.0  # alike everywhere
    v[1, 40] = 5.0  # one taxel
    score = pl.agreement(v, pairs)
    assert score[0] == pytest.approx(1.0)
    assert score[1] == 0.0
    assert np.isnan(score[2])  # nothing read: no score


@pytest.mark.parametrize("name", ["6 x 12", "8 x 9", "8 x 9 snake"])
def test_patches_stored_on_a_grid_are_found_on_it_in_every_resample(name):
    grids, groups, sides = _patches(name)
    result = pl.score(grids, groups, sides, resamples=200, seed=0)
    best = result["layouts"][0]
    assert best["name"] == name
    assert best["wins"] == 1.0
    assert sum(r["wins"] for r in result["layouts"]) == pytest.approx(1.0)
    assert best["left"] > result["chance"] and best["right"] > result["chance"]
    scores = [r["both"] for r in result["layouts"]]
    assert scores == sorted(scores, reverse=True)


def test_grids_that_read_nothing_are_left_out_and_counted():
    grids, groups, sides = _patches("6 x 12")
    grids[0] = 0.0
    grids[1] = -3.0  # below the zero: reads as nothing
    result = pl.score(grids, groups, sides, resamples=10)
    assert result["skipped"] == 2
    assert result["grids"] == len(grids) - 2
    assert result["sides"] == {"left": 29, "right": 29}


def _report(tmp_path, grids, groups, sides):
    """A latch_presses.py JSON holding these grids, one press per episode, and one with none."""
    episodes = {}
    for grid, ep, side in zip(grids, groups, sides):
        press = episodes.setdefault(int(ep), {"episode": int(ep), "press": {}})["press"]
        press[side] = {"sum_at_click": float(grid.sum()), "grid_at_click": grid.tolist()}
    reports = list(episodes.values()) + [{"episode": 999, "press": None}]
    path = tmp_path / "latch_presses.json"
    path.write_text(json.dumps({"episodes": reports, "fps": 15}))
    return path


def test_the_json_is_read_pad_by_pad_skipping_episodes_without_a_press(tmp_path):
    grids, groups, sides = _patches("6 x 12", clicks=6, episodes=3)
    got, got_groups, got_sides = pl.read_grids(_report(tmp_path, grids, groups, sides))
    assert got.shape == (6, 72)
    assert np.allclose(got, grids)
    assert got_groups.tolist() == [0, 0, 1, 1, 2, 2]
    assert got_sides.tolist() == ["left", "right"] * 3
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"episodes": [{"episode": 0, "press": None}]}))
    with pytest.raises(ValueError, match="no press"):
        pl.read_grids(empty)


def test_the_printout_names_the_winner_and_always_shows_the_fold_the_code_assumes(tmp_path, capsys):
    grids, groups, sides = _patches("8 x 9")
    out = tmp_path / "layout.json"
    report = _report(tmp_path, grids, groups, sides)
    assert pl.main([str(report), "--top", "1", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "6 x 12" in text and "<- what the code assumes" in text  # though not the best
    assert "best: 8 x 9" in text
    assert "9 x 8 column by column" in text  # the same fold, read the other way
    saved = json.loads(out.read_text())
    assert saved["layouts"][0]["name"] == "8 x 9"
    assert "pos" not in saved["layouts"][0]  # numbers only


def test_the_fold_shown_as_assumed_is_the_one_the_code_reads():
    pe = _load_by_path("press_events", REPO / "crisp_gym" / "util" / "press_events.py")
    assert pl.ASSUMED == f"{72 // pe.COLUMNS} x {pe.COLUMNS}"
