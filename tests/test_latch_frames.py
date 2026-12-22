"""crisp_gym/scripts/latch_frames.py: the wrist camera at every try, and the CSV to mark.

Checked on hand-made reports and a small LeRobot v3.0-style dataset written
here: one mp4 holding two episodes (the second starts 20 frames in), each
frame one gray level (6 x its index in the file), so a tile shows which frame
it holds. Pinned: the episodes picked spread over those with retries, then
those with one try, skipping episodes already in a CSV; each episode's video
file and start in it (v3.0 and v2.1 layouts); a frame grabbed at its time;
one picture per episode with a row per try and four tiles (before, hardest
push, 0.5 s and 2 s after its end, clipped to the episode); the CSV's rows,
which latch_attempts.read_marks reads; and that no CSV is ever overwritten.
"""

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"))

import latch_attempts as la  # noqa: E402
import latch_frames as lf  # noqa: E402

FPS = 15
KEY = "observation.images.oakw_cam"
V3 = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
V2 = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def _episode(ep, tries, frames=20):
    """A latch_presses.py report of one episode whose tries are (start, hardest, end) frames."""
    arms = [{"frames": list(f), "start_s": f[0] / FPS, "try": k} for k, f in enumerate(tries)]
    return {
        "episode": ep,
        "frames": frames,
        "frames_without_time": 0,
        "arm_presses": arms,
        "attempts": {"tries": list(range(len(tries)))},
    }


def test_the_episodes_spread_over_those_with_retries_then_those_with_one_try():
    reports = [_episode(ep, [(1, 2, 3)] * (2 if ep % 3 == 0 else 1)) for ep in range(12)]
    reports.append(_episode(12, []))  # no try: nothing to look at
    multi = [0, 3, 6, 9]
    assert lf.pick_episodes(reports, 3, set()) == [0, 6, 9]  # spread over the retries
    assert lf.pick_episodes(reports, 6, set()) == [0, 1, 3, 6, 9, 11]  # then single tries
    assert lf.pick_episodes(reports, 4, {0, 3}) == [1, 6, 9, 11]  # already in a CSV
    assert lf.pick_episodes(reports, 50, set()) == list(range(12))
    assert multi == [r["episode"] for r in reports if len(r["attempts"]["tries"]) > 1]


def test_each_episodes_video_file_and_its_start_in_it(tmp_path):
    meta = tmp_path / "meta" / "episodes" / "chunk-000"
    meta.mkdir(parents=True)
    pd.DataFrame(
        {
            "episode_index": [0, 1, 2],
            f"videos/{KEY}/chunk_index": [0, 0, 1],
            f"videos/{KEY}/file_index": [0, 0, 3],
            f"videos/{KEY}/from_timestamp": [0.0, 1.5, 0.0],
        }
    ).to_parquet(meta / "file-000.parquet")
    got = lf.videos(tmp_path, {"video_path": V3}, KEY, [1, 2])
    assert got == {
        1: (tmp_path / f"videos/{KEY}/chunk-000/file-000.mp4", 1.5),
        2: (tmp_path / f"videos/{KEY}/chunk-001/file-003.mp4", 0.0),
    }
    old = tmp_path / "v2"  # v2.1: a file per episode, chunks of 1000
    assert lf.videos(old, {"video_path": V2, "chunks_size": 1000}, KEY, [1234]) == {
        1234: (old / f"videos/chunk-001/{KEY}/episode_001234.mp4", 0.0)
    }


def _video(path, n):
    """An mp4 of n frames at FPS, frame i one gray level, 6 i."""
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=FPS)
        cc = s.codec_context
        cc.width, cc.height, cc.pix_fmt, cc.bit_rate = 64, 48, "yuv420p", 4_000_000
        for i in range(n):
            f = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 6 * i, np.uint8), format="rgb24")
            f.pts, f.time_base = i, Fraction(1, FPS)
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def _gray(img, x=None, y=None):
    a = np.asarray(img.convert("L"))
    return int(a[a.shape[0] // 2 if y is None else y, a.shape[1] // 2 if x is None else x])


def test_a_frame_is_grabbed_at_its_time(tmp_path):
    _video(tmp_path / "v.mp4", 40)
    got = lf.grab(tmp_path / "v.mp4", [25 / FPS, 2 / FPS, 2 / FPS + 0.03, 39 / FPS])
    assert {t: round(_gray(img) / 6) for t, img in got.items()} == {
        25 / FPS: 25,
        2 / FPS: 2,
        2 / FPS + 0.03: 2,  # under half a frame late: still frame 2
        39 / FPS: 39,
    }


@pytest.fixture
def dataset(tmp_path):
    """Two episodes of 20 frames in one file; episode 1 starts 20 frames in."""
    root = tmp_path / "franka"
    _video(root / V3.format(video_key=KEY, chunk_index=0, file_index=0), 40)
    meta = root / "meta" / "episodes" / "chunk-000"
    meta.mkdir(parents=True)
    pd.DataFrame(
        {
            "episode_index": [0, 1],
            f"videos/{KEY}/chunk_index": [0, 0],
            f"videos/{KEY}/file_index": [0, 0],
            f"videos/{KEY}/from_timestamp": [0.0, 20 / FPS],
        }
    ).to_parquet(meta / "file-000.parquet")
    info = {"fps": FPS, "video_path": V3, "features": {KEY: {"dtype": "video"}}}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    report = {
        "dataset": str(root),
        "fps": FPS,
        "episodes": [_episode(0, [(2, 4, 6), (10, 12, 14)]), _episode(1, [(5, 8, 9)])],
    }
    path = tmp_path / "out" / "latch_presses.json"
    path.parent.mkdir()
    path.write_text(json.dumps(report))
    return path


def test_one_picture_per_episode_a_row_per_try_and_the_csv_to_mark(dataset, capsys):
    out = dataset.parent / "latch_frames"
    assert lf.main([str(dataset)]) == 0
    from PIL import Image

    first, second = Image.open(out / "episode_000000.png"), Image.open(out / "episode_000001.png")
    assert first.width == 4 * lf.TILE_W and first.height > second.height  # two rows, one row
    tile_h = lf.TILE_W * 48 // 64
    # episode 0, try 0: before (frame 2 - 8: clipped to 0), the hardest push (4), 0.5 s after
    # its end (14), 2 s after (36: clipped to the episode's last frame, 19)
    centres = [lf.tile_origin(0, col, tile_h) for col in range(4)]
    grays = [round(_gray(first, x + lf.TILE_W // 2, y + tile_h // 2) / 6) for x, y in centres]
    assert grays == [0, 4, 14, 19]
    # episode 1 starts 20 frames into the file: its hardest push, frame 8, is frame 28 there
    x, y = lf.tile_origin(0, 1, tile_h)
    assert round(_gray(second, x + lf.TILE_W // 2, y + tile_h // 2) / 6) == 28
    rows = pd.read_csv(out / "attempts.csv", keep_default_na=False)
    assert rows.columns.tolist() == [
        "episode",
        "try",
        "start_frame",
        "hardest_frame",
        "end_frame",
        "start_s",
        "success",
        "note",
    ]
    assert rows[["episode", "try", "hardest_frame"]].values.tolist() == [
        [0, 0, 4],
        [0, 1, 12],
        [1, 0, 8],
    ]
    assert (rows["success"] == "").all()
    text = capsys.readouterr().out
    assert "2 episodes, 3 tries" in text and "attempts.csv" in text
    # the owner marks episode 0's second try; latch_presses.py --success reads it
    rows.loc[1, "success"] = "1"
    rows.to_csv(out / "attempts.csv", index=False)
    assert la.read_marks([out / "attempts.csv"]) == {0: 12, 1: None}


def test_a_csv_is_never_overwritten_and_its_episodes_are_skipped(dataset, capsys):
    out = dataset.parent / "latch_frames"
    out.mkdir()
    (out / "attempts.csv").write_text("episode,try,hardest_frame,success\n0,0,4,1\n")
    assert lf.main([str(dataset)]) == 0
    assert (out / "attempts.csv").read_text() == "episode,try,hardest_frame,success\n0,0,4,1\n"
    rows = pd.read_csv(out / "attempts_1.csv")
    assert rows["episode"].tolist() == [1]  # episode 0 is in attempts.csv
    assert not (out / "episode_000000.png").exists()
    capsys.readouterr()
    assert lf.main([str(dataset)]) == 0  # every episode is in a CSV now
    assert "no new episode" in capsys.readouterr().out
    assert not (out / "attempts_2.csv").exists()


def test_an_episode_without_its_video_is_skipped_with_a_note(dataset, capsys):
    report = json.loads(dataset.read_text())
    report["episodes"].append(_episode(5, [(1, 2, 3)]))  # not in meta/episodes
    dataset.write_text(json.dumps(report))
    assert lf.main([str(dataset), "--episodes", "5", "1"]) == 0
    text = capsys.readouterr().out
    assert "episode 5: no video" in text and "1 episodes, 1 tries" in text
    rows = pd.read_csv(dataset.parent / "latch_frames" / "attempts.csv")
    assert rows["episode"].tolist() == [1]
