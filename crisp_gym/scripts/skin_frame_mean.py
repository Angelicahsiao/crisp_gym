"""One raw skin row per frame against the mean of the frame's raw rows, on a Franka recording (ROADMAP F8).

What it is: a READ-ONLY report on a LeRobot dataset recorded on the FR3 with the skins' raw streams in
`tactile_raw/` beside it (`franka_electricbox`). Each frame stores the latest raw row of each pad, about 5 ms
old (RUN_SHEETS sheet 27). The tactile corrector was trained in simulation on the skins averaged over each
frame; there, one sample per frame instead cost releases from low starts (Notion, back-off results log, fast
tactile test, 2026-12-27). This measures how far the one row is from the mean of the rows received in the
frame's period, the 1/fps before the frame was gathered: whether averaging the rows on the robot would change
what the corrector reads. RUN_SHEETS sheet 29 runs it.
Runs on: the original GPU PC, or any machine with numpy, pandas and pyarrow; no ROS, crisp_py or lerobot.
Imports: latch_presses.py and inspect_tactile.py beside it (the frames, their times, the raw rows) and
crisp_gym/util/press_events.py (the zero).
Tested by: tests/test_skin_frame_mean.py.

Per episode, on the recording PC's monotonic clock (`episode_<N>_frames.csv` and the rows'
`receive_monotonic_ns`, as sheet 27):

  * a frame's rows: those received in the 1/fps before its `data_fn_end_monotonic_ns`, and their mean; its one
    row: the skins the dataset stores, checked against the latest raw row received by then (the join);
  * each taxel's zero over the first `--zero-s`: untouched frames; in contact: Both (the two pads' summed
    counts above the zero, the frame's mean) above `--min-counts` and `--noise-k` x its noise, as sheet 27;
  * per pad: |one row - mean| of the summed counts above the zero, in counts and over the mean's sum; the
    taxels: the norm of (one row - mean) over that of (mean - zero); Both alike;
  * steady: Both changing by less than `--steady` of itself a frame (central difference); else changing, and
    rising or falling. There the newest row runs ahead of the mean: the difference is the mean's lag, not noise.

Over all episodes, pooled (no line per episode in the printout): the rows per frame, the join, the ages of the
row and of the mean, and the differences untouched, in contact, steady and changing. `--json` keeps the numbers
and a line per episode.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import inspect_tactile as it  # noqa: E402 - beside this file
import latch_presses as lp  # noqa: E402 - beside this file

from crisp_gym.util import press_events as pe  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable


def frame_rows(stamps: np.ndarray, taxels: np.ndarray, ends: np.ndarray, *, period_ns: int) -> dict:
    """Per frame, the raw rows received in (end - period, end], and the latest row received by `end`.

    For the rows: how many, their mean, and its age (end minus the rows' mean stamp); for the latest row, the one
    a frame stores: the row and its age. A frame with no row in its period gets a NaN mean; one before the first
    row, a NaN latest row and age -1.
    """
    stamps = np.asarray(stamps, dtype=np.int64)
    taxels = np.asarray(taxels, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.int64)
    lo = np.searchsorted(stamps, ends - period_ns, side="right")
    hi = np.searchsorted(stamps, ends, side="right")
    count = hi - lo
    csum = np.vstack([np.zeros((1, taxels.shape[1])), np.cumsum(taxels, axis=0)])
    tsum = np.r_[0.0, np.cumsum((stamps - stamps[0]).astype(np.float64))]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (csum[hi] - csum[lo]) / count[:, None]
        mean_stamp = (tsum[hi] - tsum[lo]) / count
    mean[count == 0] = np.nan
    has = hi > 0
    latest = np.full((len(ends), taxels.shape[1]), np.nan)
    latest[has] = taxels[hi[has] - 1]
    row_age = np.where(has, ends - stamps[np.maximum(hi - 1, 0)], -1)
    mean_age = np.where(count > 0, (ends - stamps[0]) - mean_stamp, np.nan)
    return {
        "count": count,
        "mean": mean,
        "latest": latest,
        "row_age_ns": row_age,
        "mean_age_ns": mean_age,
    }


def pad_errors(one: np.ndarray, mean: np.ndarray, zero: np.ndarray) -> dict:
    """Per frame, one pad: the one row against the mean.

    The summed counts above the zero (one row, mean), |one - mean| of them in counts and over the mean's sum, and
    the taxels' norm of (one - mean) over that of (mean - zero).
    """
    s_one, s_mean = (one - zero).sum(1), (mean - zero).sum(1)
    diff = np.abs(s_one - s_mean)
    rel_sum = diff / np.maximum(np.abs(s_mean), 1.0)
    rel_taxels = np.linalg.norm(one - mean, axis=1) / np.maximum(
        np.linalg.norm(mean - zero, axis=1), 1.0
    )
    return {
        "sum_one": s_one,
        "sum_mean": s_mean,
        "diff": diff,
        "rel_sum": rel_sum,
        "rel_taxels": rel_taxels,
    }


def frame_kinds(
    both_one: np.ndarray, both_mean: np.ndarray, quiet: np.ndarray, args: argparse.Namespace
) -> dict:
    """Untouched, in contact, steady or changing (rising, falling): masks over one episode's frames."""
    noise = float(np.nanstd(both_one[quiet])) if quiet.any() else 0.0
    threshold = max(args.min_counts, args.noise_k * noise)
    with np.errstate(invalid="ignore"):
        contact = both_mean > threshold
        slope = np.gradient(both_mean) if len(both_mean) > 1 else np.zeros_like(both_mean)
        rate = np.abs(slope) / np.maximum(both_mean, 1.0)
        steady = contact & (rate < args.steady)
        changing = contact & (rate >= args.steady)
    return {
        "quiet": quiet,
        "contact": contact,
        "steady": steady,
        "changing": changing,
        "rising": changing & (slope > 0),
        "falling": changing & (slope < 0),
        "threshold": threshold,
    }


def episode(
    cols: dict, rows: np.ndarray, times: dict, raw: dict, fps: float, args: argparse.Namespace
) -> dict | None:
    """One episode's frames that its frames CSV times: their rows per pad, the one row against the mean, the kinds."""
    frame = cols["frame"][rows]
    pos = np.clip(np.searchsorted(times["frame"], frame), 0, len(times["frame"]) - 1)
    keep = times["frame"][pos] == frame
    if keep.sum() < 2:
        return None
    ends, t0 = times["end"][pos[keep]], int(times["start"][0])
    zero_end = t0 + int(args.zero_s * 1e9)
    out = {"frames": int(keep.sum())}
    both_one = both_mean = 0.0
    for side in lp.SIDES:
        stamps, taxels = raw[side]
        w = frame_rows(stamps, taxels, ends, period_ns=int(round(1e9 / fps)))
        quiet_rows = (stamps >= t0) & (stamps < zero_end)
        zero, _ = pe.zero_and_noise(taxels[quiet_rows] if quiet_rows.any() else taxels[:1])
        one = np.asarray(cols[it.SKINS[side]][rows][keep], dtype=np.float64)
        err = pad_errors(one, w["mean"], zero)
        err["join"] = np.where(
            np.isnan(w["latest"]).any(1), np.nan, np.all(one == w["latest"], axis=1)
        )
        out[side] = {**err, **{k: w[k] for k in ("count", "row_age_ns", "mean_age_ns")}}
        both_one, both_mean = both_one + err["sum_one"], both_mean + err["sum_mean"]
    out["both"] = {
        "sum_one": both_one,
        "sum_mean": both_mean,
        "rel_sum": np.abs(both_one - both_mean) / np.maximum(np.abs(both_mean), 1.0),
    }
    out["kinds"] = frame_kinds(both_one, both_mean, ends < zero_end, args)
    return out


def _spread(x: np.ndarray, digits: int = 3) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "median": None, "p90": None}
    return {
        "n": int(len(x)),
        "median": round(float(np.median(x)), digits),
        "p90": round(float(np.percentile(x, 90)), digits),
    }


def _share(mask: np.ndarray, of: np.ndarray) -> float | None:
    n = int(of.sum())
    return round(float((mask & of).sum()) / n, 4) if n else None


def pool(eps: list[dict]) -> dict:
    """The pooled numbers over all episodes."""

    def cat(f: Callable[[dict], np.ndarray]) -> np.ndarray:
        return np.concatenate([f(e) for e in eps])

    kinds = {
        k: cat(lambda e, k=k: e["kinds"][k])
        for k in ("quiet", "contact", "steady", "changing", "rising", "falling")
    }
    counts = np.stack([cat(lambda e, s=s: e[s]["count"]) for s in lp.SIDES])
    join = np.stack([cat(lambda e, s=s: e[s]["join"]) for s in lp.SIDES])
    known = ~np.isnan(join).any(0)
    out = {
        "rows_per_frame": {
            "median": float(np.median(counts)),
            "p10": float(np.percentile(counts, 10)),
            "p90": float(np.percentile(counts, 90)),
            "none": int((counts == 0).any(0).sum()),
        },
        "join": {
            "frames": int(known.sum()),
            "share": _share(join[:, known].all(0), np.ones(int(known.sum()), bool)),
        },
        "age_ms": {
            "row_median": round(float(np.median(cat(lambda e: e["left"]["row_age_ns"]) / 1e6)), 2),
            "mean_median": round(
                float(np.nanmedian(cat(lambda e: e["left"]["mean_age_ns"]) / 1e6)), 2
            ),
        },
        "quiet": {
            "frames": int(kinds["quiet"].sum()),
            "sum_diff_counts": {
                s: _spread(cat(lambda e, s=s: e[s]["diff"])[kinds["quiet"]], 1) for s in lp.SIDES
            },
        },
    }
    rel = {s: cat(lambda e, s=s: e[s]["rel_sum"]) for s in (*lp.SIDES, "both")}
    c = kinds["contact"]
    out["contact"] = {
        "frames": int(c.sum()),
        "rel_sum": {
            s: {
                **_spread(rel[s][c]),
                "over_10": _share(rel[s] > 0.10, c),
                "over_25": _share(rel[s] > 0.25, c),
            }
            for s in rel
        },
        "rel_taxels": {s: _spread(cat(lambda e, s=s: e[s]["rel_taxels"])[c]) for s in lp.SIDES},
        "steady": {
            "frames": int(kinds["steady"].sum()),
            **{s: _spread(rel[s][kinds["steady"]]) for s in rel},
        },
    }
    lead = cat(lambda e: e["both"]["sum_one"]) - cat(lambda e: e["both"]["sum_mean"])
    out["contact"]["changing"] = {
        "frames": int(kinds["changing"].sum()),
        "rising": int(kinds["rising"].sum()),
        "falling": int(kinds["falling"].sum()),
        "both": _spread(rel["both"][kinds["changing"]]),
        "lead_on_rise": _share(lead > 0, kinds["rising"]),
        "lag_on_fall": _share(lead < 0, kinds["falling"]),
    }
    return out


def describe(result: dict, args: argparse.Namespace) -> str:
    """The printout: pooled numbers only."""
    r, c = result, result["contact"]
    rows, age, q = r["rows_per_frame"], r["age_ms"], r["quiet"]["sum_diff_counts"]
    period_ms = 1e3 / r["fps"]

    def pads(d: dict, fmt: str = "{:.3f}") -> str:
        return ", ".join(
            f"{s} median {fmt.format(d[s]['median'])} (p90 {fmt.format(d[s]['p90'])})"
            for s in d
            if d[s]["n"]
        )

    lines = [
        f"{r['episodes']} episodes, {r['frames']} frames at {r['fps']:g} fps"
        + (f"; no frame times or raw skins for {r['missing']}" if r["missing"] else ""),
        f"raw rows per frame (each pad, the {period_ms:.1f} ms before the frame was gathered): median {rows['median']:g} "
        f"(p10 {rows['p10']:g}, p90 {rows['p90']:g}); frames with none: {rows['none']}",
        f"the frames' skins: the latest raw row in {100 * (r['join']['share'] or 0):.1f} % of {r['join']['frames']} frames, "
        f"median {age['row_median']} ms old; the mean of the frame's rows: median {age['mean_median']} ms old",
        f"untouched (the first {args.zero_s:g} s, {r['quiet']['frames']} frames), |one row - mean| of each pad's summed "
        f"counts: {pads(q, '{:.1f}')}",
        f"in contact (Both above {args.min_counts:g} counts and {args.noise_k:g} x its noise, {c['frames']} frames):",
        "  |one row - mean| / mean, the summed counts: " + pads(c["rel_sum"]),
        "    over 10 % of the mean: "
        + ", ".join(f"{s} {100 * (v['over_10'] or 0):.1f} %" for s, v in c["rel_sum"].items())
        + "; over 25 %: "
        + ", ".join(f"{s} {100 * (v['over_25'] or 0):.1f} %" for s, v in c["rel_sum"].items()),
        "  the taxels, |one row - mean| / |mean - zero|: " + pads(c["rel_taxels"]),
        f"  steady (Both changes under {100 * args.steady:g} % a frame, {c['steady']['frames']} frames): "
        + pads({s: c["steady"][s] for s in (*lp.SIDES, "both")}),
        f"  changing ({c['changing']['frames']} frames: rising {c['changing']['rising']}, falling "
        f"{c['changing']['falling']}): "
        + pads({"both": c["changing"]["both"]})
        + f"; the row ahead of the mean on the rise in {100 * (c['changing']['lead_on_rise'] or 0):.1f} % of those frames, "
        f"behind it on the fall in {100 * (c['changing']['lag_on_fall'] or 0):.1f} %",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """The command line; the contact thresholds are sheet 27's."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("dataset", type=Path, help="LeRobot dataset folder with tactile_raw/ in it")
    p.add_argument("--episodes", type=int, nargs="+", help="only these episodes")
    p.add_argument("--zero-s", type=float, default=1.0, help="untouched start, s (default 1.0)")
    p.add_argument("--min-counts", type=float, default=100.0, help="contact: Both above (100)")
    p.add_argument("--noise-k", type=float, default=5.0, help="and above k x its noise (5)")
    p.add_argument(
        "--steady",
        type=float,
        default=0.10,
        help="steady: Both changes under this share a frame (0.10)",
    )
    p.add_argument("--json", type=Path, help="write the numbers here")
    return p


def run(root: Path, args: argparse.Namespace) -> dict:
    """Every episode, then the pooled numbers."""
    info, cols = lp.read_frames(root, args.episodes)
    fps = float(info.get("fps") or 15)
    eps, per_episode, missing = [], [], []
    for ep in np.unique(cols["episode"]).tolist():
        times = lp.load_times(root / lp.RAW_DIR, ep)
        raw = None if times is None else lp.load_raw(root / lp.RAW_DIR, times, ep)
        e = (
            None
            if raw is None
            else episode(cols, np.flatnonzero(cols["episode"] == ep), times, raw, fps, args)
        )
        if e is None:
            missing.append(ep)
            continue
        eps.append(e)
        c = e["kinds"]["contact"]
        per_episode.append(
            {
                "episode": ep,
                "frames": e["frames"],
                "contact": int(c.sum()),
                "rows_median": float(np.median(e["left"]["count"])),
                "both_rel_median_contact": _spread(e["both"]["rel_sum"][c])["median"],
            }
        )
    if not eps:
        raise SystemExit(f"{root}: no episode with frame times and raw skins")
    result = pool(eps)
    settings = {k: v for k, v in vars(args).items() if k not in ("dataset", "json")}
    result.update(
        dataset=str(root),
        fps=fps,
        episodes=len(eps),
        frames=sum(e["frames"] for e in eps),
        missing=missing,
        settings=settings,
        per_episode=per_episode,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    """Print the pooled report, and write the numbers to --json if given."""
    args = build_parser().parse_args(argv)
    result = run(args.dataset, args)
    print(describe(result, args))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
