"""The stages of opening the latch: what the recordings say, and how the add-on follows them live.

What it is: the stage side of train_addon.py (beside it; ROADMAP F8; no command
line). The add-on on top of GR00T has to know where in the task it is: on the
way, at the latch, or with the handle out. On the robot it reads that from the
wrist picture (addon_picture.py). Here is what the picture model learns from,
and the switch that turns its readings into the stage the add-on acts on; what
it does in each stage is in addon_live.py.
Runs on: any machine.
Imports: numpy only.
Tested by: tests/test_addon_stages.py.

From the recordings (the JSON latch_presses.py wrote, with the owner's marks):
at the latch is within `near_mm` of where a try began, a missed one too; before
that and between tries the arm is on the way; the handle is out once the try
that worked is over. It comes out somewhere between that try's start and its
let-go, often before its hardest push (three of the four presses looked at in
the pictures, sheet 36), so there no stage is claimed; nor for `settle` frames
after it (the pictures lag the poses by 160 ms, sheet 34), nor in the belt just
outside `near_mm`.

Live, the handle counts as out only after SURE_FRAMES sure readings in a row,
and then until the episode ends. In simulation a "released" that came with the
touch cost nearly every release, one that came half a second late none (Notion,
back-off results log): so it is made to come late, never early.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

AWAY, AT, OUT, UNKNOWN = 0, 1, 2, -1
NAMES = ("on the way", "at the latch", "handle out")
BELT = 1.5  # from near_mm to this many times it a frame is neither on the way nor at the latch
SURE, SURE_FRAMES = 0.8, 5  # a third of a second at 15 fps
LATE_S = 2.0  # so long after the let-go is worth a look: a wrong mark, or a hidden handle


def _tries(report: dict, data: dict) -> Iterator[tuple[int, np.ndarray, list[np.ndarray]]]:
    """Per episode with a try that worked: its number, its rows, its tries up to that one.

    A try: where in those rows it starts, pushes hardest and lets go. A push
    after the one that worked, with the handle out, is none.
    """
    for ep in report["episodes"]:
        rows = np.flatnonzero(data["episode"] == ep["episode"])
        if not len(rows):
            raise SystemExit(f"the report is of another dataset: no episode {ep['episode']} here")
        tried = ep["attempts"] or {"tries": [], "success_of": None}
        if tried["success_of"] is None:
            continue
        spans = {
            i: np.searchsorted(data["frame"][rows], ep["arm_presses"][i]["frames"])
            for i in tried["tries"]
        }
        last = spans[tried["success_of"]][0]
        until = [span for span in spans.values() if span[0] <= last]
        yield ep["episode"], rows, sorted(until, key=lambda span: span[0])


def label(report: dict, data: dict, near_mm: float, settle: int) -> tuple[np.ndarray, list[dict]]:
    """(each frame's stage, UNKNOWN where none is claimed; the presses that opened the latch).

    data: `episode`, `frame` and `pos_mm` (the TCP) per row. The presses give
    the rows of their start, their hardest push and their let-go, and how many
    tries missed before; an episode without a try that worked has none, and no
    stages.
    """
    stage, opened = np.full(len(data["episode"]), UNKNOWN), []
    for episode, rows, spans in _tries(report, data):
        at = data["pos_mm"][rows]
        off = np.min([np.linalg.norm(at - at[start], axis=1) for start, _, _ in spans], axis=0)
        now = np.where(off <= near_mm, AT, np.where(off <= BELT * near_mm, UNKNOWN, AWAY))
        start, _, let_go = spans[-1]
        now[start + 1 : let_go + 1 + settle] = UNKNOWN
        now[let_go + 1 + settle :] = OUT
        stage[rows] = now
        press = dict(zip(("start", "hardest", "let_go"), rows[spans[-1]].tolist(), strict=True))
        opened.append({"episode": episode, **press, "misses": len(spans) - 1})
    return stage, opened


def rising(report: dict, data: dict, margin: int) -> np.ndarray:
    """Per row the try it is in, up to that try's hardest push: a running number; -1 outside.

    With the touching frames at most `margin` before the arm's press.
    """
    which, n = np.full(len(data["episode"]), -1), 0
    for _, rows, spans in _tries(report, data):
        over = 0  # where the try before it ended
        for start, hardest, end in spans:
            before = np.arange(max(over, start - margin), start)
            which[rows[before[data["touch"][rows[before]]]]] = n
            which[rows[start : hardest + 1]] = n
            over, n = end + 1, n + 1
    return which


def farthest(which: np.ndarray, lead: np.ndarray) -> np.ndarray:
    """How far `lead` went in the try each row is in (`rising`); NaN outside the tries."""
    most = np.full(which.max() + 2, -np.inf)
    np.maximum.at(most, which, lead)
    return np.where(which >= 0, most[which], np.nan)


def _spread(rows: np.ndarray, n: int) -> np.ndarray:
    """At most n of the rows, evenly over them, the first and the last among them."""
    if len(rows) <= n:
        return rows
    return rows[np.linspace(0, len(rows) - 1, n).round().astype(int)]


def pick(stage: np.ndarray, episode: np.ndarray, opened: list[dict], most: int) -> np.ndarray:
    """The rows to learn from: at most `most` of each stage in each episode.

    Half of them evenly over the stage, half from the `most` frames of it next
    to the hardest push: that is where the switch has to tell one from another,
    with the fingertips still at the latch and the handle just out.
    """
    out = []
    for press in opened:
        for s in (AWAY, AT, OUT):
            rows = np.flatnonzero((episode == press["episode"]) & (stage == s))
            if len(rows) > most:
                nearest = np.argsort(np.abs(rows - press["hardest"]), kind="stable")[:most]
                near = _spread(np.sort(rows[nearest]), most // 2)
                rows = np.union1d(near, _spread(rows, most - most // 2))
            out.append(rows)
    return np.sort(np.concatenate(out))


class Follower:
    """The stage from one reading after the other; the same code in training and on the robot."""

    def __init__(self) -> None:
        """Start with the handle in."""
        self.reset()

    def reset(self) -> None:
        """A new episode: the handle is in."""
        self.run, self.out = 0, False

    def step(self, p: np.ndarray) -> tuple[bool, bool]:
        """(at the latch, handle out), after the reading p (one share per stage)."""
        self.run = self.run + 1 if p[OUT] >= SURE else 0
        self.out = self.out or self.run >= SURE_FRAMES
        return bool(not self.out and p[AT] > max(p[AWAY], p[OUT])), self.out


def follow(prob: np.ndarray, episode: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(at the latch, handle out) per row, each episode followed from its start.

    A frame without a reading (NaN) is not at the latch, and breaks a run of sure ones.
    """
    at, out = np.zeros(len(prob), dtype=bool), np.zeros(len(prob), dtype=bool)
    live, last = Follower(), None
    for i, p in enumerate(prob):
        if episode[i] != last:
            live.reset()
            last = episode[i]
        at[i], out[i] = live.step(p)
    return at, out


def seen_out(prob: np.ndarray, data: dict, opened: list[dict]) -> dict[int, int]:
    """Per episode the row of the first of the sure readings that switched to "handle out"."""
    out, first = follow(prob, data["episode"])[1], {}
    for press in opened:
        on = np.flatnonzero(out & (data["episode"] == press["episode"]))
        if len(on):
            first[press["episode"]] = int(on[0]) - (SURE_FRAMES - 1)
    return first


def judge(prob: np.ndarray, stage: np.ndarray, opened: list[dict], data: dict, fps: float) -> dict:
    """How right the readings are, over the rows that have one (NaN: not read).

    `right`: per stage the share of its frames read so. `early`: the episodes
    where the readings that switched to "handle out" began before the press
    that worked, when the handle was still in. `late_s`: elsewhere, how long
    after the let-go the switch came (minus: while still pressing). `never`:
    where it did not come at all. `missed_first`: the episodes with a miss
    before the try that worked, the likeliest to be read wrong.
    """
    has = ~np.isnan(prob[:, 0])
    said, first = np.where(has, prob.argmax(axis=1), UNKNOWN), seen_out(prob, data, opened)
    right, early, late, never, missed, read = {}, [], {}, [], [], 0
    for s, name in enumerate(NAMES):
        rows = has & (stage == s)
        right[name] = float((said[rows] == s).mean()) if rows.any() else None
    for press in opened:
        ep, rows = press["episode"], np.flatnonzero(data["episode"] == press["episode"])
        if not has[rows].any():
            continue
        read += 1
        if press["misses"]:
            missed.append(ep)
        if first.get(ep, press["start"]) < press["start"]:
            early.append(ep)
        elif ep in first:
            switched = data["frame"][first[ep] + SURE_FRAMES - 1]
            late[ep] = float((switched - data["frame"][press["let_go"]]) / fps)
        elif (stage[rows] == OUT).any():
            never.append(ep)
    told = {"episodes": read, "right": right, "early": early, "late_s": late, "never": never}
    return {**told, "missed_first": missed}


def listed(episodes: list[int]) -> str:
    """The episodes in brackets, or nothing."""
    if not episodes:
        return ""
    return f" (episode{'s' if len(episodes) > 1 else ''} {', '.join(map(str, episodes))})"


def describe(j: dict) -> list[str]:
    """The lines of the report on `judge`."""
    shares = ", ".join(
        f"{name} {'-' if share is None else f'{100 * share:.0f} %'}"
        for name, share in j["right"].items()
    )
    early, missed = j["early"], j["missed_first"]
    lines = [f"  frames read right: {shares}"]
    lines.append(
        f'  "handle out" too early in {len(early)} of {j["episodes"]} episodes{listed(early)},'
        f" {len(set(early) & set(missed))} of the {len(missed)} that missed first;"
        f" never in {len(j['never'])}{listed(j['never'])}"
    )
    if j["late_s"]:
        s = np.array(list(j["late_s"].values()))
        low, mid, high = np.percentile(s, [10, 50, 90])
        slow = sorted(ep for ep, x in j["late_s"].items() if x > LATE_S)
        lines += [
            f"  else it came {mid:.1f} s after the let-go (median; 10 to 90 %: {low:.1f} to"
            f" {high:.1f}),",
            f"    in {(s < 0).sum()} while still pressing, over {LATE_S:g} s after it in"
            f" {len(slow)}{listed(slow)}",
        ]
    return lines
