"""crisp_gym/scripts/compare_skin_rates.py: does the push network gain from the skins' full rate?

Checked on test_train_addon.py's made-up recording with `tactile_raw/` beside
it, three readings a frame, the last of them the one the dataset holds. How far
a press has to go shows in one taxel, in three ways: the same in every reading
(the full rate adds nothing); flickering, right in the mean of a frame only;
and only between the frames, where neither the newest reading nor the mean
shows it. Pinned: a window holds the readings up to the frame and none after;
which version finds which; no episode is scored by a fit that saw it, and the
later ones only by fits of the earlier; CSV files on another clock stop the
run; an episode without them is left out and named; what counts as worth
building; the settings are the training's; no picture is read; the dataset
stays as it was. With torch: the real network takes every reading.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import addon_live as lv  # noqa: E402
import addon_picture as pic  # noqa: E402
import compare_skin_rates as csr  # noqa: E402
import train_addon as ta  # noqa: E402
from test_refit_corrector import Ridge  # noqa: E402
from test_train_addon import EPISODES, FPS, FRAMES, NO_TRY, NO_VIDEO  # noqa: E402
from test_train_addon import _write as write_recording  # noqa: E402

PER = 3  # readings a frame
MS, MONO0 = 1_000_000, 4_325_796_732_235_277
TELLS, WHO = 26, 40  # the right pad's taxel that shows the press; the left's, whose episode it is
KEPT = sorted(set(range(EPISODES)) - {NO_TRY, NO_VIDEO})
SIDES = ("left", "right")


def _same(level, rng):
    return np.repeat(level[:, None], PER, axis=1)


def _flicker(level, rng):
    """Each reading up to 95 % off, their mean right."""
    turn = rng.uniform(0, 2 * np.pi, len(level))[:, None] + 2 * np.pi / PER * np.arange(PER)
    return level[:, None] * (1 + 0.95 * np.cos(turn))


def _between(level, rng):
    """The mean and the newest reading the same in every press; the first two tell it."""
    mm = 4.0 * np.log1p(level)[:, None]
    return 20.0 * (level[:, None] > 0) + mm * np.array([1.0, -1.0, 0.0])


def _recording(tmp_path, how, late_ms=0, after=False, who=False, sent=PER, newer=False):
    """(the report, the dataset, each episode's readings {side: [frames, PER, 72]}).

    late_ms: the CSV files' clock runs so far off; after: a wild reading 1 ms
    after each frame; who: the left pad tells the episode; sent: only the last
    so many of a frame's readings came in; newer: one more came in between the
    reading the dataset holds and the frame's own time.
    """
    report, root = write_recording(tmp_path)
    path, rng, kept = root / "data" / "chunk-000" / "file-000.parquet", np.random.default_rng(3), {}
    df = pd.read_parquet(path)
    (root / "tactile_raw").mkdir()
    for e, rows in df.groupby("episode_index").groups.items():
        start = MONO0 + e * 60_000 * MS + np.round(np.arange(FRAMES) * 1e9 / FPS).astype(np.int64)
        end = start + 2 * MS
        times = dict(zip(csr.tr.FRAME_COLUMNS, (np.arange(FRAMES), start, end), strict=True))
        pd.DataFrame(times).to_csv(root / "tactile_raw" / f"episode_{e:06d}_frames.csv")
        back = np.round((PER - 1 - np.arange(PER)) * 1e9 / (FPS * PER)).astype(np.int64)
        stamps = (end[:, None] - back - MS).reshape(-1) + late_ms * MS
        kept[e] = {}
        for side in SIDES:
            pad = np.stack(df.loc[rows, f"extra.tactile.{side}"])
            x = np.repeat(pad[:, None], PER, axis=1)
            if side == "right":
                x[..., TELLS] = how(pad[:, TELLS], rng)
            elif who:
                x[..., WHO] = e + 1
            kept[e][side] = x
            for row, newest in zip(rows, x[:, -1], strict=True):
                df.at[row, f"extra.tactile.{side}"] = newest
            came = np.tile(np.arange(PER) >= PER - sent, FRAMES)
            t, x = stamps[came], x.reshape(-1, 72)[came]
            if after:
                t, x = np.r_[t, end + MS], np.r_[x, np.full((FRAMES, 72), 1e6)]
            if newer:
                t, x = np.r_[t, end - MS // 2], np.r_[x, kept[e][side][:, -1] + 1.0]
            raw = pd.DataFrame(x, columns=[f"taxel_{i:02d}" for i in range(72)])
            raw.insert(0, csr.tr.RECEIVE_COLUMN, t)
            raw.to_csv(root / "tactile_raw" / f"episode_{e:06d}_{side}.csv", index=False)
    df.to_parquet(path)
    return report, root, kept


def _args(report, *more):
    few = ["--folds", "4", "--passes", "1", "--margin-s", "0.2", "--readings", str(PER)]
    return csr.build_parser().parse_args([str(report), *few, *more])


def _line(seed, steps):
    """A straight line from all it reads, in place of the network."""
    return Ridge(seed)


@pytest.fixture(autouse=True)
def _no_picture(monkeypatch):
    monkeypatch.setattr(pic, "read_episode", lambda *a, **k: pytest.fail("it read a picture"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The comparison on each of the three recordings."""
    out = {}
    for how in (_same, _flicker, _between):
        report, _, _ = _recording(tmp_path_factory.mktemp(how.__name__), how)
        out[how] = csr.run(_args(report), _line)
    return out


def _off(r, table, name, at="push", key="off_mm"):
    return r[table]["rows"][name][at][key]


# ---- what each version reads ----


def test_a_window_holds_the_readings_up_to_the_frame_and_none_after(tmp_path):
    report, _, readings = _recording(tmp_path, _flicker, after=True)
    data = csr.load(_args(report))
    n = len(data["episode"])
    assert n > 200 and sorted(set(data["episode"].tolist())) == KEPT
    assert set(np.unique(data["truth"])) == {lv.PUSH, lv.PULL}  # where the network is asked
    for side in SIDES:
        assert data["skins"][side].shape == (n, 3 * PER, 72)
    for i in range(0, n, 7):
        e, f = int(data["episode"][i]), int(data["frame"][i])
        for side in SIDES:
            want = readings[e][side][f - 2 : f + 1].reshape(3 * PER, 72)
            np.testing.assert_allclose(data["skins"][side][i], want, rtol=1e-6)


@pytest.mark.parametrize("sent", [PER, 1])
def test_it_says_how_many_different_readings_a_frame_has(tmp_path, sent):
    data = csr.load(_args(_recording(tmp_path, _same, sent=sent)[0]))
    assert data["different"] == pytest.approx(sent)
    assert data["found"] == 1.0


def test_a_version_reads_the_newest_the_mean_or_every_reading():
    counts = np.arange(1.0, 7.0).reshape(1, 6, 1)  # three frames of two readings, one taxel
    got = {name: np.expm1(csr.reads(name, counts, 2)).tolist() for name in csr.VERSIONS}
    assert got["one"] == [pytest.approx([2.0, 4.0, 6.0])]
    assert got["mean"] == [pytest.approx([1.5, 3.5, 5.5])]
    assert got["all"] == [pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]
    assert (csr.reads("one", -counts, 2) == 0).all()  # a reading under zero counts as none


# ---- which version finds what ----


def test_where_the_full_rate_adds_nothing_no_version_is_worth_building(runs):
    r = runs[_same]
    for table in ("every", "later"):
        for at in ("push", "pull"):
            for key in ("off_mm", "sideways_mm"):
                one = _off(r, table, "one", at, key)
                assert _off(r, table, "mean", at, key) == pytest.approx(one, abs=1e-6)
                assert _off(r, table, "all", at, key) == pytest.approx(one, abs=0.05)
    assert _off(r, "every", "one") < 1.0 < _off(r, "every", "nothing")
    assert [r["worth"][name]["worth"] for name in ("mean", "all")] == [False, False]


def test_a_flickering_skin_is_worth_its_mean(runs):
    r = runs[_flicker]
    for table in ("every", "later"):
        assert _off(r, table, "mean") < 1.0 < _off(r, table, "one") - 1.0
    assert r["worth"]["mean"]["worth"] and ["push", "ahead"] in r["worth"]["mean"]["gains"]


def test_what_shows_only_between_the_frames_is_worth_every_reading(runs):
    r = runs[_between]
    for table in ("every", "later"):
        assert _off(r, table, "all") < 1.0
        assert min(_off(r, table, "one"), _off(r, table, "mean")) > 2.0
    assert r["worth"]["all"]["worth"] and not r["worth"]["mean"]["worth"]


# ---- who saw what ----


def test_no_episode_is_scored_by_a_fit_that_saw_it(tmp_path):
    fits = []

    class Spy(Ridge):
        def _who(self, inputs):
            steps = inputs["tactile_left"].shape[1] // 72
            shown = inputs["tactile_left"].reshape(-1, steps, 72)[:, :, WHO]
            return set(np.round(np.expm1(shown[:, -1]) - 1).astype(int).tolist())

        def fit(self, inputs, target, aside):
            self.saw, self.scored = self._who(inputs), set()
            fits.append((self, inputs["tactile_left"].shape[1] // 72, len(target)))
            return super().fit(inputs, target, aside)

        def predict(self, inputs):
            self.scored |= self._who(inputs)
            return super().predict(inputs)

    report, _, _ = _recording(tmp_path, _same, who=True)
    asked = []

    def make(seed, steps):
        asked.append((seed, steps))
        return Spy(seed)

    r = csr.run(_args(report, "--passes", "2"), make)
    assert r["test_from"] == 9  # 70 % in, of the ten episodes kept
    assert len(fits) == len(asked) == 3 * 2 * (4 + 1)  # versions, passes, groups and the later ones
    assert all(steps == said for (_, steps, _), (_, said) in zip(fits, asked, strict=True))
    assert {steps for _, steps, _ in fits} == {3, 3 * PER}
    for spy, _, _ in fits:
        assert spy.scored and not spy.saw & spy.scored
    later = [spy for spy, _, _ in fits if spy.saw == {e for e in KEPT if e < 9}]
    assert len(later) == 3 * 2 and all(spy.scored == {9, 10, 11} for spy in later)
    groups = [spy for spy, _, _ in fits if spy not in later]
    assert set().union(*(spy.scored for spy in groups)) == set(KEPT)
    # every version is fitted on the same frames
    sizes = {}
    for (_, steps, n), (seed, _) in zip(fits, asked, strict=True):
        sizes.setdefault((seed, steps), []).append(n)
    assert sizes[0, 3][:5] == sizes[0, 3][5:] == sizes[0, 3 * PER]


# ---- recordings it cannot use ----


def test_only_a_reading_of_the_last_30_ms_is_from_just_before():
    stamps, counts = np.array([0, 100, 101, 102, 103]) * MS, 10.0 * np.arange(5)[:, None]
    end = np.array([60, 104, 104, 102]) * MS
    own = np.log1p([[0.0], [20.0], [40.0], [40.0]])
    # too old; there, and not the newest any more; the newest; not there yet
    assert csr.came_in((stamps, counts), end, own).tolist() == [False, True, True, False]


def test_a_reading_that_came_in_after_the_datasets_own_is_no_other_clock(tmp_path):
    # the real files: in 82 and 90 % of the frames the one held is still the newest (sheet 27)
    data = csr.load(_args(_recording(tmp_path, _flicker, newer=True)[0]))
    assert data["found"] == 1.0


@pytest.mark.parametrize("late_ms", [67, -67])
def test_csv_files_on_another_clock_stop_the_run(tmp_path, late_ms):
    report, _, _ = _recording(tmp_path, _flicker, late_ms=late_ms)
    with pytest.raises(SystemExit, match="another clock"):
        csr.load(_args(report))


def test_an_episode_without_its_csv_files_is_left_out_and_named(tmp_path):
    report, root, _ = _recording(tmp_path, _same)
    (root / "tactile_raw" / "episode_000004_left.csv").unlink()
    r = csr.run(_args(report), _line)
    assert r["left_out"]["no raw skins"] == [4]
    assert r["left_out"]["no try that worked"] == [NO_TRY]
    assert r["episodes"] == len(KEPT) - 1
    assert "no raw skins: 4" in csr.describe(r)


def test_frames_without_a_time_in_the_files_are_left_out_and_counted(tmp_path):
    report, root, _ = _recording(tmp_path, _same)
    whole = len(csr.load(_args(report))["episode"])
    for e, rows in ((2, slice(0, 100)), (6, slice(0, 2))):  # the last 70 frames, all but two
        path = root / "tactile_raw" / f"episode_{e:06d}_frames.csv"
        pd.read_csv(path).iloc[rows].to_csv(path, index=False)
    r = csr.run(_args(report), _line)
    assert r["left_out"]["no raw skins"] == [6]
    assert r["untimed"] > 0
    assert sum(r["frames"].values()) < whole - r["untimed"]  # and episode 6's
    assert f"{r['untimed']} frames more have no time in them" in csr.describe(r)


def test_a_recording_without_any_csv_file_says_so(tmp_path):
    report, _ = write_recording(tmp_path)
    with pytest.raises(SystemExit, match="tactile_raw"):
        csr.load(_args(report))


# ---- when it is worth building ----


def _compared(every_mm, answer, later_mm, at="push", way="ahead", a="mean"):
    every = {"mm": every_mm, "low": every_mm - 0.5, "high": every_mm + 0.5, "answer": answer}
    return {"a": a, "b": "one", "at": at, "way": way, "every": every, "later": {"mm": later_mm}}


def test_it_is_worth_building_from_1_mm_clear_and_on_the_later_episodes_too():
    def worth(*compared):
        return csr.judge(list(compared))["mean"]["worth"]

    assert worth(_compared(1.0, "closer", 0.2))
    assert not worth(_compared(0.9, "closer", 0.2))
    assert not worth(_compared(1.5, "no clear difference", 1.5))
    assert not worth(_compared(1.5, "closer", -0.1))
    good = _compared(1.5, "closer", 1.0, at="pull")
    assert worth(good, _compared(-0.4, "farther off", -0.4))
    assert not worth(good, _compared(-1.0, "farther off", -0.4))  # as much lost elsewhere
    assert worth(good, _compared(-1.0, "farther off", -0.4, a="all"))  # not its loss


# ---- the whole ----


def test_its_settings_are_the_trainings():
    mine, theirs = csr.build_parser(), ta.build_parser()
    given = {a.dest: a.default for a in theirs._actions}
    own = {a.dest: a.default for a in mine._actions}
    assert own.pop("readings") == 15
    assert own == {k: given[k] for k in own}
    assert "output" not in own  # it saves no model


def test_the_report_and_the_json(tmp_path, monkeypatch, capsys):
    report, root, _ = _recording(tmp_path, _between)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    monkeypatch.setattr(csr, "network", lambda args: _line)
    out = tmp_path / "out" / "rates.json"
    argv = [str(report), "--folds", "4", "--readings", str(PER), "--passes", "2"]
    assert csr.main([*argv, "--json", str(out)]) == 0
    text, r = capsys.readouterr().out, json.loads(out.read_text())
    assert text.startswith(csr.describe(r))
    for said in (
        "no try that worked: 5; no video: 8",
        "GR00T's targets alone",
        "1 reading a frame, the newest",
        "the mean of each frame's 3",
        "all 3 of each frame",
        "episodes from 9 on",
        "the mean of each frame's 3: not worth building",
        "all 3 of each frame: worth building (the push, ahead)",
    ):
        assert said in text
    assert all(len(line) <= 112 for line in text.splitlines()[1:-1])
    assert len(r["compared"]) == 2 * 4
    assert all(len(d["every"]["by_pass"]) == len(d["later"]["by_pass"]) == 2 for d in r["compared"])
    assert sorted(p for p in root.rglob("*") if p.is_file()) == files
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in files] == before


def test_the_real_network_takes_every_reading(tmp_path):
    torch = pytest.importorskip("torch")
    args = _args("unused.json", "--epochs", "3")
    make, rng, n = csr.network(args), np.random.default_rng(0), 80
    for name, steps in (("one", 3), ("all", 3 * PER)):
        skins = {p: csr.reads(name, rng.uniform(0, 9, (n, 3 * PER, 72)), PER) for p in csr.rc.PADS}
        x, aside = {"motion": rng.normal(size=(n, 19)), **skins}, np.arange(n) % 5 == 0
        push = make(1, steps).fit(x, rng.normal(size=(n, 3)), aside)
        assert (push.seed, push.epochs) == (1, 3)
        assert push.net["skin"][0].weight.shape == torch.Size([8, steps, 3, 3])
        assert push.predict(x).shape == (n, 3)
