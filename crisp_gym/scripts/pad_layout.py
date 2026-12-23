"""Which way of folding a pad's 72 values makes one contact patch: a check of the skin layout.

What it is: a READ-ONLY check for RUN_SHEETS sheet 27 step 7. It reads the
JSON latch_presses.py wrote (`--json`), takes each pad's 72 values (reading -
zero) at every latch click, and scores each way of folding 72 values into
rows x columns, row by row and snake (every other row runs back), by how
alike neighbouring taxels read: the mean product over pairs one step apart
along a row or a column, over the mean square, on log1p(counts) with
negatives as 0 (1: every taxel reads alike; 0: no taxel ever reads with a
neighbour). A wrong fold cuts a contact patch where its rows break, so the
right fold scores highest. Only folds a fingertip pad could have are scored:
at most twice as long as wide (`--max-aspect`; for 72: 6 x 12, 8 x 9, 9 x 8,
12 x 6). A fold 2 or 3 wide compares only taxels 1 to 3 apart, which agree
along any long row, so on patches wide along a row, as the clicks are, 36 x 2
or 24 x 3 can beat the true fold. Column by column is the row-by-row fold of
the transposed grid, so it scores the same as columns x rows and is not
listed. Each click counts once; resampling the episodes shows how firm the
winner is.
Runs on: any machine; the JSON is on the original GPU PC.
Imports: numpy only.
Tested by: tests/test_pad_layout.py.

    python crisp_gym/scripts/pad_layout.py outputs/latch_presses_marked.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TAXELS = 72
SIDES = ("left", "right")
ASSUMED = "6 x 12"  # the layout the code reads (press_events.COLUMNS), row by row
FIRM = 0.95  # a winner in this share of the resamples is firm
MAX_ASPECT = 2.0  # a fingertip pad is at most this many times as long as wide


def layouts(n: int = TAXELS, max_aspect: float | None = MAX_ASPECT) -> list[dict]:
    """Every fold of n values into rows x columns, row by row and snake.

    Folds longer than `max_aspect` times their width are left out (None: every
    fold with 2 or more rows and columns). `pos[i]` is the (row, column) of
    stored value i.
    """
    out = []
    for rows in range(2, n // 2 + 1):
        if n % rows:
            continue
        cols = n // rows
        if max_aspect is not None and max(rows, cols) > max_aspect * min(rows, cols):
            continue
        r, c = np.divmod(np.arange(n), cols)
        for order in ("rows", "snake"):
            col = np.where(r % 2 == 1, cols - 1 - c, c) if order == "snake" else c
            name = f"{rows} x {cols}" + (" snake" if order == "snake" else "")
            pos = np.stack([r, col], axis=1)
            out.append({"name": name, "rows": rows, "cols": cols, "order": order, "pos": pos})
    return out


def neighbour_pairs(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (a < b) of values one step apart along a row or a column."""
    at = {(int(r), int(c)): i for i, (r, c) in enumerate(np.asarray(pos).tolist())}
    a, b = [], []
    for (r, c), i in at.items():
        for j in (at.get((r, c + 1)), at.get((r + 1, c))):
            if j is not None:
                a.append(min(i, j))
                b.append(max(i, j))
    return np.array(a, dtype=int), np.array(b, dtype=int)


def prepare(grids: np.ndarray) -> np.ndarray:
    """log1p of (reading - zero), negatives as 0: counts span four orders of magnitude."""
    return np.log1p(np.clip(np.asarray(grids, dtype=np.float64), 0.0, None))


def agreement(v: np.ndarray, pairs: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Per row of v: the mean product over the pairs over the mean square; NaN if it reads nothing."""
    a, b = pairs
    num = (v[:, a] * v[:, b]).mean(axis=1)
    den = (v**2).mean(axis=1)
    out = np.full(len(v), np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _side_mean(per: np.ndarray, sides: np.ndarray, side: str) -> float | None:
    pick = sides == side
    return float(per[pick].mean()) if pick.any() else None


def score(
    grids: np.ndarray,
    groups: np.ndarray,
    sides: np.ndarray,
    *,
    resamples: int = 1000,
    seed: int = 0,
    chance_draws: int = 200,
    max_aspect: float | None = MAX_ASPECT,
) -> dict:
    """Each fold's score over the grids, best first, and its share of wins over resampled groups.

    groups: each grid's episode (resampled as a whole); sides: "left" or "right".
    chance: the best fold's score with each grid's values in a random order.
    """
    v = prepare(grids)
    keep = v.sum(axis=1) > 0
    v, groups, sides = v[keep], np.asarray(groups)[keep], np.asarray(sides)[keep]
    lays = layouts(v.shape[1], max_aspect)
    per = np.stack([agreement(v, neighbour_pairs(lay["pos"])) for lay in lays])
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    wins = np.zeros(len(lays))
    for _ in range(resamples):
        drawn = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        wins[int(np.argmax(per[:, drawn].mean(axis=1)))] += 1
    order = np.argsort(-per.mean(axis=1), kind="stable")
    best = neighbour_pairs(lays[order[0]]["pos"])
    shuffled = [
        agreement(v[:, rng.permutation(v.shape[1])], best).mean() for _ in range(chance_draws)
    ]
    rows = []
    for k in order:
        lay = lays[k]
        rows.append(
            {
                **{key: lay[key] for key in ("name", "rows", "cols", "order")},
                "both": float(per[k].mean()),
                "left": _side_mean(per[k], sides, "left"),
                "right": _side_mean(per[k], sides, "right"),
                "wins": float(wins[k] / max(resamples, 1)),
            }
        )
    return {
        "grids": int(len(v)),
        "skipped": int((~keep).sum()),
        "episodes": len(members),
        "sides": {s: int((sides == s).sum()) for s in SIDES},
        "resamples": resamples,
        "max_aspect": max_aspect,
        "chance": float(np.mean(shuffled)),
        "layouts": rows,
    }


def read_grids(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each pad's 72 values at each episode's latch click, with its episode and side."""
    report = json.loads(Path(path).read_text())
    grids, groups, sides = [], [], []
    for ep in report.get("episodes", []):
        for side in SIDES:
            grid = ((ep.get("press") or {}).get(side) or {}).get("grid_at_click")
            if grid is not None:
                grids.append(np.asarray(grid, dtype=np.float64).reshape(-1))
                groups.append(int(ep["episode"]))
                sides.append(side)
    if not grids:
        raise ValueError(
            f"{path}: no press with grids; give the JSON latch_presses.py --json wrote"
        )
    return np.stack(grids), np.array(groups), np.array(sides)


def _num(x: float | None) -> str:
    return f"{'-':>8}" if x is None else f"{x:>8.3f}"


def _fold(row: dict) -> str:
    """The fold in words, with the reading the other way that is the same fold."""
    if row["order"] == "rows":
        return f"{row['name']}, row by row (the same as {row['cols']} x {row['rows']} column by column)"
    return f"{row['name']} (every other row runs back)"


def verdict(result: dict) -> list[str]:
    """The winner against the fold the code assumes, and whether the resamples and pads agree."""
    rows = result["layouts"]
    best = rows[0]
    assumed = next((r for r in rows if r["name"] == ASSUMED), None)
    if assumed is best:
        lines = [f"best: {ASSUMED}: the values are stored row by row as the code assumes"]
    else:
        against = (
            ""
            if assumed is None
            else f", {best['both']:.3f} against {assumed['both']:.3f} for {ASSUMED}"
        )
        lines = [f"best: {_fold(best)}{against}"]
    lines.append(
        f"it wins in {best['wins'] * 100:.1f} % of {result['resamples']} resamples of the episodes"
    )
    if best["wins"] < FIRM:
        lines.append(f"not firm: under {FIRM * 100:.0f} % of the resamples agree")
    by_side = {}
    for side in SIDES:
        scored = [r for r in rows if r[side] is not None]
        if scored:
            by_side[side] = max(scored, key=lambda r: r[side])["name"]
    if len(set(by_side.values())) > 1:
        lines.append("the pads disagree: " + ", ".join(f"{s} {n}" for s, n in by_side.items()))
    return lines


def describe(result: dict, top: int = 8) -> str:
    """The folds best first (the one the code assumes always shown), chance, the verdict."""
    s, aspect = result["sides"], result.get("max_aspect")
    shapes = "every fold" if aspect is None else f"folds at most {aspect:g} times as long as wide"
    lines = [
        f"pad layout from the 72 values at {result['grids']} clicks (left {s['left']}, right "
        f"{s['right']}) in {result['episodes']} episodes; {result['skipped']} that read nothing left out",
        f"{shapes} ({len(result['layouts'])}), each row by row and snake (every other row runs back)",
        "score: how alike neighbouring taxels read (mean product over pairs one step apart along a "
        "row or a column / mean square, log1p counts; 1 all alike, 0 never together)",
        "wins: the share of resamples of the episodes in which the fold scores highest",
        f"{'rows x columns':<18}{'both':>8}{'left':>8}{'right':>8}{'wins':>9}",
    ]
    rows = result["layouts"]
    for r in rows[:top] + [r for r in rows[top:] if r["name"] == ASSUMED]:
        mark = "  <- what the code assumes" if r["name"] == ASSUMED else ""
        lines.append(
            f"{r['name']:<18}{_num(r['both'])}{_num(r['left'])}{_num(r['right'])}"
            f"{r['wins'] * 100:>8.1f}%{mark}"
        )
    lines.append(f"the best fold with each click's values in random order: {result['chance']:.3f}")
    return "\n".join(lines + verdict(result))


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("report", type=Path, help="the JSON latch_presses.py wrote with --json")
    p.add_argument("--top", type=int, default=8, help="folds to print, best first (8)")
    p.add_argument("--resamples", type=int, default=1000, help="resamples of the episodes (1000)")
    p.add_argument("--seed", type=int, default=0, help="for the resamples (0)")
    p.add_argument(
        "--every-fold",
        action="store_true",
        help="score every fold, 2 x 36 to 36 x 2, not only those a fingertip pad could have",
    )
    p.add_argument("--json", type=Path, help="write every score here")
    return p


def main(argv: list[str] | None = None) -> int:
    """Print the folds and the verdict; write the scores to --json if given."""
    args = build_parser().parse_args(argv)
    grids, groups, sides = read_grids(args.report)
    aspect = None if args.every_fold else MAX_ASPECT
    result = score(
        grids, groups, sides, resamples=args.resamples, seed=args.seed, max_aspect=aspect
    )
    print(describe(result, args.top))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
