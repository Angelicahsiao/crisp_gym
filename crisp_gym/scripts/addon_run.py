"""The add-on for GR00T as the robot runs it: read from disk, then asked once per frame.

What it is: the run-time side of ROADMAP F8 (no command line), without ROS.
`save` and `restore` are the add-on on disk: both networks, the live rule, and
how the skins are read. `Run` takes, frame after frame, the wrist picture, both
skins, the arm's pose, GR00T's next targets and the command sent last, and says
what to send. It prepares them as train_addon.py did for the training, one
frame at a time, and leaves what to do to addon_live.Live.
policy/addon_policy.py calls it on the robot.
Runs on: the robot PC, on its CPU (torch, torchvision), and any other machine.
Imports: numpy; beside this file addon_live.py, addon_picture.py,
addon_stages.py and tactile_corrector.py; crisp_gym/util/press_events.py;
torch only to read, ask or save a network.
Tested by: tests/test_addon_run.py.
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import argparse
    from collections.abc import Mapping, Sequence

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import addon_live as lv  # noqa: E402 - beside this file
import addon_picture as pic  # noqa: E402 - beside this file
import addon_stages as st  # noqa: E402 - beside this file
import tactile_corrector as tc  # noqa: E402 - beside this file

from crisp_gym.util import press_events as pe  # noqa: E402

TAXELS = 72  # readings of one skin
SETTINGS = ("camera", "shrink", "zero_s", "min_counts", "noise_k", "near_mm")  # of the training


# ---- on disk ----


def save(
    out: Path, push: Any, eyes: Any, data: dict, rule: lv.Rule, args: argparse.Namespace
) -> None:
    """Both models and all the robot needs to run them as in training, in a new directory."""
    import torch

    meta = {
        "what": "add-on for GR00T (train_addon.py): what addon_live.Live asks it, mm, TCP frame",
        "dataset": data["dataset"],
        "episodes": len(np.unique(data["episode"])),
        "rule": asdict(rule),
        "stages": list(st.NAMES),
        "switch": {"sure": st.SURE, "frames": st.SURE_FRAMES},
        "picture": [int(n) for n in data["picture"]],  # height and width, before `shrink`
        **{k: getattr(args, k) for k in SETTINGS},
    }
    tc.save(push, out, meta)
    torch.save(eyes.state(), out / "stage_reader.pt")


def restore(
    path: Path, device: str | None = None, threads: int | None = None
) -> tuple[Any, Any, lv.Rule, dict]:
    """(the push network, the stage reader, the live rule, the settings) that `save` wrote.

    device: the stage reader's (None: a GPU if there is one); the push network
    is on the CPU. threads: how many CPU threads torch takes in this program.
    """
    path = Path(path)
    if not (path / "corrector.json").exists():
        raise ValueError(
            f"no add-on in {path}: the folder train_addon.py --output wrote goes there"
        )
    push, meta = tc.load_model(path)
    if "rule" not in meta or "picture" not in meta:
        raise ValueError(
            f"{path} is an add-on from before the robot could run one; train it again with"
            " today's train_addon.py (RUN_SHEETS sheet 38)"
        )
    import torch

    if threads is not None:
        torch.set_num_threads(threads)
    state = torch.load(path / "stage_reader.pt", map_location="cpu", weights_only=True)
    return push, pic.StageReader.restored(state, device), lv.Rule(**meta["rule"]), meta


# ---- one frame after the other ----


class Touch:
    """press_encoder.touched one frame at a time: do the skins feel anything?

    Each taxel's zero and the noise are those of an episode's first `zero_s`,
    with nothing touching: nobody knows before.
    """

    def __init__(self, fps: float, settings: Mapping[str, Any]) -> None:
        """settings: `zero_s`, `min_counts` and `noise_k`, as in training."""
        self.first = max(1, int(round(settings["zero_s"] * fps)))
        self.least, self.noise_k = settings["min_counts"], settings["noise_k"]
        self.reset()

    def reset(self) -> None:
        """A new episode: a new zero."""
        self._rows: list[np.ndarray] = []
        self._zero: np.ndarray | None = None
        self.over = 0.0  # both skins' reading above their zero, counts
        self.needs = 0.0  # a touch is more than this

    def step(self, left: np.ndarray, right: np.ndarray) -> bool | None:
        """Is anything touched now? None until the zero is known."""
        now = np.nan_to_num(np.concatenate([np.ravel(left), np.ravel(right)]).astype(float))
        if self._zero is None:
            self._rows.append(now)
            if len(self._rows) < self.first:
                return None
            rows = np.array(self._rows)
            self._zero, _ = pe.zero_and_noise(rows)
            noise = float((rows - self._zero).sum(axis=1).std())
            self.needs = max(self.least, self.noise_k * noise)
        self.over = float((now - self._zero).sum())
        return self.over > self.needs


def _at(kept: list[np.ndarray], k: int) -> np.ndarray:
    """What was kept k frames ago (k <= 0), the first one before the episode's start."""
    return kept[max(len(kept) - 1 + k, 0)]


class Run:
    """The add-on, one `step` per frame; `reset` between episodes. Places in m, base frame."""

    def __init__(self, push: Any, eyes: Any, rule: lv.Rule, meta: Mapping[str, Any]) -> None:
        """What `restore` returns."""
        self.push, self.eyes, self.rule, self.meta = push, eyes, rule, meta
        self.live, self.touch = lv.Live(rule), Touch(rule.fps, meta)
        self.reset()

    def reset(self) -> None:
        """A new episode: the handle is in, nothing is known of the past or of the skins' zero."""
        self.live.reset()
        self.touch.reset()
        self._pos: list[np.ndarray] = []  # the last frames' places and skins, oldest first
        self._pads: list[list[np.ndarray]] = []

    def check(self, picture: np.ndarray, skins: Sequence[np.ndarray]) -> None:
        """Refuse a camera or skins it did not learn from; then ask both networks once.

        The first answer of a network takes longest: so it is over before the arm moves.
        """
        h, w = self.meta["picture"]
        if picture.shape != (h, w, 3):
            size = " x ".join(map(str, picture.shape[:2]))
            raise ValueError(
                f"the wrist camera gives {size} pictures, the add-on learned from {h} x {w}:"
                f" set the camera's resolution to [{h}, {w}] in the env config"
            )
        for pad in skins:
            if np.size(pad) != TAXELS:
                raise ValueError(f"a skin gives {np.size(pad)} taxels, the add-on reads {TAXELS}")
        pos, rot = np.zeros(3), np.eye(3)
        self.eyes.predict(pic.shrink(picture, self.meta["shrink"])[None])
        self._keep(pos, skins)
        self._says(lv.PUSH, pos, rot, np.zeros((len(tc.PLAN), 3)))
        self.reset()

    def step(
        self,
        picture: np.ndarray,
        skins: Sequence[np.ndarray],
        pos: np.ndarray,
        rot: np.ndarray,
        plan: np.ndarray,
        last: np.ndarray,
    ) -> dict:
        """What to send now, `command` [3], and how it came to it (for the log).

        picture: the wrist camera's [h, w, 3], RGB. skins: left and right, raw.
        pos [3], rot [3, 3]: the TCP as measured, its axes as columns. plan:
        GR00T's targets for this frame and the next ones (tactile_corrector.PLAN).
        last: the command sent last. In the result `plan`, `said` (the push
        network) and `lead` (the command) are mm, seen from the fingertips.
        """
        p = self.eyes.predict(pic.shrink(picture, self.meta["shrink"])[None])[0]
        touch = self.touch.step(*skins)
        self._keep(pos, skins)
        act = self.live.act(p, bool(touch), 1e3 * pos)
        said = np.zeros(3)
        if act in (lv.PUSH, lv.PULL):
            said = self._says(act, pos, rot, plan)
        target, before = (1e3 * rot.T @ (x - pos) for x in (plan[0], last))
        lead = self.live.command(act, target, said, before)
        return {
            "act": act,
            "stage": p,
            "out": self.live.stage.out,
            "rests": self.live.rests,
            "touch": touch,
            "felt": self.touch.over,
            "needs": self.touch.needs,
            "plan": target,
            "said": said,
            "lead": lead,
            "command": pos + rot @ lead / 1e3,
        }

    def alone(self, pos: np.ndarray, rot: np.ndarray, target: np.ndarray) -> np.ndarray:
        """GR00T's own target, its lead over the fingertips held to the cap: nothing added."""
        seen = 1e3 * rot.T @ (target - pos)
        nothing = lv.leads(np.array([lv.NOTHING]), seen[None], np.zeros((1, 3)), self.rule)[0]
        return pos + rot @ nothing / 1e3

    def _keep(self, pos: np.ndarray, skins: Sequence[np.ndarray]) -> None:
        """Remember this frame as the push network reads it."""
        pads = [np.log1p(np.clip(np.nan_to_num(np.ravel(x)), 0, None)) for x in skins]
        self._pos = [*self._pos, np.array(pos, dtype=float)][tc.PAST[0] - 1 :]
        self._pads = [*self._pads, pads][-tc.SKIN_FRAMES :]

    def _says(self, act: int, pos: np.ndarray, rot: np.ndarray, plan: np.ndarray) -> np.ndarray:
        """What the push network says now: [3], mm, TCP frame."""
        past = np.stack([_at(self._pos, k) for k in tc.PAST])
        back = range(1 - tc.SKIN_FRAMES, 1)
        skins = (np.stack([_at(self._pads, k)[side] for k in back]) for side in (0, 1))
        x = tc.features(pos[None], rot[None], past[None], plan[None], *(s[None] for s in skins))
        x["motion"] = lv.reads(x["motion"], np.array([act == lv.PULL]))
        return self.push.predict(x)[0]
