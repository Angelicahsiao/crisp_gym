"""Press events on two tactile pads: the numbers RUN_SHEETS sheet 26 defines for a press.

What it is: pure functions on the pads' readings once they sit on one time
grid (`tactile_raw.windows` holds each stream causally): each taxel's zero
and noise, contact stretches, the snap and the click, the taxels lit and the
centroid at an instant, a press's trace, which contact is the press; and,
on the arm's frames, its presses, the skins' contact that goes with one, and
the rules that pick, of the tries at the latch, the one that worked.
Runs on: any machine (GPU PC, robot PC, CI).
Imports: numpy only.
Tested by: tests/test_press_events.py. Used by crisp_gym/scripts/latch_presses.py.

Definitions, the same on the robot (sheet 26) and offline (sheet 27):

  * zero, per taxel: the median over a stretch with nothing touching; noise:
    the standard deviation there.
  * pad sum S: the sum over the pad's taxels of (reading - zero); Both = S left
    + S right.
  * snap: the largest fall of Both within `window_s` (0.2 s), between touch
    and release, after which Both settles above `end_frac` (30 %) of the
    press's peak: the lowest point of the fall is above it, and the median of
    the `settle_s` (0.1 s) that follow is not lower than that point. A release
    keeps falling, so it is never a snap. In % of Both where the fall starts;
    under 5 %: no visible snap. Click = the start of the snap; with no snap,
    the peak.
  * lit taxel: reading - zero above 5 x its noise and above 1 count.
  * centroid: the mean row and column weighted by (reading - zero), negatives
    as 0, with row = index // columns and column = index % columns (the real
    pads: 6 rows x 12 columns, row by row as stored; RUN_SHEETS sheet 27 step 7
    ruled out the 8 x 9 first assumed).
  * arm press: frames with the gripper closed and the arm feeling contact
    whose push along the fingertips is at least `low_n`, stretched as contacts
    are, that reach `high_n`. A try: an arm press pushing hardest near the
    latch; the skins saw it if one of their contacts overlaps it, give or take
    `merge_s` (the one with the largest peak). Teleop retries, so the try that
    worked is the owner's mark or a rule's pick (`pick_try`).
"""

from __future__ import annotations

import numpy as np

COLUMNS = 12  # the skins store 6 rows of 12, row by row (sheet 27 step 7)


def zero_and_noise(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-taxel zero (median) and noise (standard deviation) of untouched rows [M, T]."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or len(rows) == 0:
        raise ValueError("need at least one untouched row")
    return np.median(rows, axis=0), rows.std(axis=0)


def stretches(
    active: np.ndarray, rate_hz: float, *, merge_s: float, min_s: float
) -> list[tuple[int, int]]:
    """Half-open [start, end) index ranges of the True runs of `active`, a grid at `rate_hz`.

    Runs less than `merge_s` apart become one; runs shorter than `min_s`, after
    merging, are dropped.
    """
    a = np.asarray(active, dtype=bool).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.r_[0, a, 0]))
    merged: list[tuple[int, int]] = []
    for s, e in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):
        if merged and (s - merged[-1][1]) < merge_s * rate_hz:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if (e - s) >= min_s * rate_hz - 1e-9]


def snap(
    both: np.ndarray,
    start: int,
    end: int,
    rate_hz: float,
    *,
    window_s: float = 0.2,
    settle_s: float = 0.1,
    end_frac: float = 0.3,
    min_pct: float = 5.0,
) -> dict:
    """Peak, snap and click of one press, Both[start:end] (see the module docstring).

    Returns {"peak_i", "peak", "snap_pct", "snap_i" (None under `min_pct`),
    "click_i"}; the indices count from the start of `both`.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    seg = np.asarray(both[start:end], dtype=np.float64)
    if len(seg) == 0:
        raise ValueError("empty press")
    k = int(np.argmax(seg))
    peak = float(seg[k])
    w = max(1, int(round(window_s * rate_hz)))
    h = max(1, int(round(settle_s * rate_hz)))
    # past the release there is nothing to settle on: -inf makes such a fall invalid
    padded = np.r_[seg, np.full(w + h, -np.inf)]
    low = sliding_window_view(padded[1:], w)[: len(seg)].min(axis=1)
    after = np.median(sliding_window_view(padded[1 + w :], h)[: len(seg)], axis=1)
    valid = (low >= end_frac * peak) & (after >= low)
    fall = np.where(valid, seg - low, -np.inf)
    i = int(np.argmax(fall))
    pct = float(fall[i] / seg[i] * 100.0) if fall[i] > 0 and seg[i] > 0 else 0.0
    snapped = pct >= min_pct
    return {
        "peak_i": start + k,
        "peak": peak,
        "snap_pct": pct,
        "snap_i": start + i if snapped else None,
        "click_i": start + i if snapped else start + k,
    }


def lit(delta: np.ndarray, noise: np.ndarray, *, k: float = 5.0, floor: float = 1.0) -> np.ndarray:
    """Taxels whose reading - zero is above `k` x their noise and above `floor` counts."""
    d = np.asarray(delta, dtype=np.float64)
    return (d > k * np.asarray(noise, dtype=np.float64)) & (d > floor)


def centroid(delta: np.ndarray, columns: int = COLUMNS) -> tuple[float, float] | None:
    """Mean (row, column) weighted by reading - zero, negatives as 0; None with no weight."""
    w = np.clip(np.asarray(delta, dtype=np.float64), 0.0, None)
    total = w.sum()
    if not total > 0:
        return None
    idx = np.arange(len(w))
    return float((w * (idx // columns)).sum() / total), float((w * (idx % columns)).sum() / total)


def trace(
    t_s: np.ndarray, values: np.ndarray, start_s: float, end_s: float, period_s: float
) -> list[float | None]:
    """The median of `values` over each `period_s` bin from start_s to end_s; None where empty."""
    t = np.asarray(t_s, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    bins = int(np.ceil((end_s - start_s) / period_s - 1e-9))
    out: list[float | None] = []
    for b in range(bins):
        lo = start_s + b * period_s
        inside = (t >= lo) & (t < lo + period_s)
        out.append(float(np.median(v[inside])) if inside.any() else None)
    return out


def pick_press(candidates: list[dict]) -> int | None:
    """Index of the first contact with the gripper closed at its touch and the arm feeling it.

    Each candidate has "closed_at_touch" and "arm_feels": True, False, or None
    when the dataset cannot tell (no gripper, no joint torques); None does not
    exclude.
    """
    for k, c in enumerate(candidates):
        if c["closed_at_touch"] is not False and c["arm_feels"] is not False:
            return k
    return None


def arm_presses(
    felt: np.ndarray,
    push: np.ndarray,
    rate_hz: float,
    *,
    low_n: float,
    high_n: float,
    merge_s: float,
    min_s: float,
) -> list[tuple[int, int]]:
    """[start, end) frame ranges where the arm presses along the fingertips.

    `felt`: the frames with the gripper closed and the arm feeling contact;
    `push`: the push along TCP z, N (positive: where the fingertips point).
    A press is a stretch of felt frames pushing at least `low_n` (`stretches`
    merges and drops them) that reaches `high_n` on a felt frame: a lower bump,
    such as the torque model's bias away from home, is not a press.
    """
    felt = np.asarray(felt, dtype=bool)
    push = np.nan_to_num(np.asarray(push, dtype=float), nan=-np.inf)
    spans = stretches(felt & (push >= low_n), rate_hz, merge_s=merge_s, min_s=min_s)
    return [(s, e) for s, e in spans if np.any(felt[s:e] & (push[s:e] >= high_n))]


def link(
    start: float, end: float, spans: list[tuple[float, float, float]], margin: float
) -> int | None:
    """Of `spans` (start, end, peak), the one with the largest peak overlapping [start, end].

    The window is widened by `margin` on each side: a contact the skins had up to
    `margin` before or after the arm's press is the same event.
    """
    best = None
    for k, (s, e, peak) in enumerate(spans):
        if s <= end + margin and e >= start - margin and (best is None or peak > spans[best][2]):
            best = k
    return best


RULES = ("last_before_pull", "last", "first", "hardest", "snap")


def pick_try(tries: list[dict], pull_s: float | None, rule: str) -> int | None:
    """Index of the try `rule` takes for the one that worked, of tries in time order.

    Each try has "start_s", "largest_push_z" and "snap_pct" (None: the skins
    missed it). last_before_pull: the last try starting before the door's pull
    (the last of all with no pull); last; first; hardest: the largest push;
    snap: the largest snap the skins saw (None if they saw no try).
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if not tries:
        return None
    if rule == "last_before_pull":
        before = [k for k, x in enumerate(tries) if pull_s is None or x["start_s"] < pull_s]
        return before[-1] if before else len(tries) - 1
    if rule in ("last", "first"):
        return len(tries) - 1 if rule == "last" else 0
    if rule == "hardest":
        return int(np.argmax([x["largest_push_z"] for x in tries]))
    snaps = [-1.0 if x["snap_pct"] is None else x["snap_pct"] for x in tries]
    return int(np.argmax(snaps)) if max(snaps) >= 0 else None
