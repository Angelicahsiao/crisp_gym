r"""Two recordings' skins side by side, e.g. the Franka (teleop) and the UMI (handheld) (F8).

Runs on the GPU PC (numpy, pandas, scipy; torch for part 6). Imports
inspect_tactile.py, command_correction.py and, through them,
audit_command_residual.py beside it, and crisp_gym.util.rot6d from the clone.
Read-only. Tests: tests/test_compare_tactile.py. The page: compare_tactile_page.py.

The correction model of ROADMAP F8 is fitted on robot data and labels handheld
data, so it only carries over if the two skins read alike in like situations.
The skins are separate units of the same model (owner). On contact frames of
each skin (`extra.tactile.left/right` > 0, readings clipped at 0) this writes a
summary of six parts, the same bins for both recordings:

  1. where: per taxel, how often it reads and its median reading (rows × cols);
  2. how hard: the summed reading, the taxels lit, the reading per lit taxel.
     On average (geometric means) sum = taxels lit × reading per lit taxel, so
     "reads 4× harder" splits exactly into "more taxels" × "harder each";
  3. how long and how fast: contact durations, the TCP speed in contact;
  4. grip or push: contact frames by gripper opening (each recording's own
     range scaled to 0 closed .. 1 open);
  5. a typical press: the summed reading from 0.5 s before to 1 s after onset;
  6. overlap: (a) a linear classifier, cross-fitted by episode, tells the
     recordings apart from the skins alone (balanced accuracy: 0.5 = alike);
     (b) an encoder fitted on the first recording's arm force (FR3 joint
     torques, as score_tactile_force.py) predicts the force on the second
     one's contacts, as recorded and with its readings scaled to the first's
     level per lit taxel.

    python crisp_gym/crisp_gym/scripts/compare_tactile.py \
        /workspace/datasets/franka_electricbox/lerobot \
        /workspace/datasets/umi_electricbox/lerobot --tactile-shape 6 12 \
        --json compare.json --html compare.html
    python crisp_gym/crisp_gym/scripts/compare_tactile.py --render compare.json --html page.html
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a script: make `crisp_gym` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import command_correction as cc  # noqa: E402  (beside this file)
import compare_tactile_page as page  # noqa: E402
import inspect_tactile as it  # noqa: E402

from crisp_gym.util.rot6d import rot6d_to_mat  # noqa: E402

SIDES = ("left", "right")
PER_DECADE = 5  # log-scale histogram bins per factor of 10
LIT_EDGES = (1, 2, 3, 4, 5, 6, 9, 13, 19, 28, 41, 73)  # taxels lit: bins [a, b)
GRIP_BINS = 10
ONSET_S = (-0.5, 1.0)
QUANTILES = (10, 25, 50, 75, 90)
SPEED_FLOOR_MM_S = 0.1


def _r(x: float) -> float:
    """Four significant digits: keeps the pasted summary short."""
    return float(f"{float(x):.4g}")


def _q(values: np.ndarray) -> list | None:
    return [_r(v) for v in np.percentile(values, QUANTILES)] if len(values) else None


def _gmean(values: np.ndarray) -> float | None:
    return _r(np.exp(np.log(values).mean())) if len(values) else None


def load(root: Path | str) -> dict:
    """The columns this compares, from a dataset root (meta/ and data/)."""
    root = Path(root)
    info, cols = it.read(root)
    missing = [k for k in (it.POSE_KEY, *it.SKINS.values()) if k not in cols]
    if missing:
        raise ValueError(f"{root}: no {', '.join(missing)}")
    pose = cols[it.POSE_KEY]
    grip = cols.get(it.GRIPPER_KEY)
    return {
        "name": root.parent.name if root.name == "lerobot" else root.name,
        "fps": float(info.get("fps", 15)),
        "episode": cols["episode"],
        "pos": pose[:, :3],
        "rot": rot6d_to_mat(pose[:, 3:9]),
        "skins": {s: np.clip(cols[it.SKINS[s]], 0, None) for s in SIDES},
        "gripper": None if grip is None or not np.ptp(grip[:, 0]) > 0 else grip[:, 0],
        "cols": cols,
    }


def _log_hist(arrays: list, floor: float = 0.0) -> dict:
    """Counts of each array in the same log10 bins, PER_DECADE a decade."""
    arrays = [np.maximum(np.asarray(a, dtype=float), floor) for a in arrays]
    pos = np.concatenate([a[a > 0] for a in arrays] + [np.ones(1)])
    lo, hi = np.floor(np.log10(pos.min())), np.ceil(np.log10(pos.max()))
    edges = 10 ** np.arange(lo, hi + 1e-9, 1.0 / PER_DECADE)
    if len(edges) < 2:
        edges = 10 ** np.array([lo, lo + 1.0 / PER_DECADE])
    return {
        "log10_start": float(lo),
        "per_decade": PER_DECADE,
        "counts": [np.histogram(a[a > 0], edges)[0].tolist() for a in arrays],
    }


def _taxel_map(taxels: np.ndarray) -> dict:
    on = taxels.sum(1) > 0
    lit = taxels[on] > 0
    median = np.zeros(taxels.shape[1])
    for j in np.flatnonzero(lit.any(0)):
        median[j] = np.median(taxels[on][lit[:, j], j])
    return {
        "read_share": [_r(v) for v in (lit.mean(0) if on.any() else np.zeros(taxels.shape[1]))],
        "median_reading": [_r(v) for v in median],
        "dead": [int(j) for j in np.flatnonzero(~(taxels > 0).any(0))],
    }


def _onset(total: np.ndarray, episode: np.ndarray, fps: float) -> dict:
    """Part 5: quartiles of the summed reading around each contact onset, within the episode."""
    k0, k1 = round(ONSET_S[0] * fps), round(ONSET_S[1] * fps)
    rows = [
        total[s + k0 : s + k1 + 1]
        for s, _ in it._segments(total > 0, episode)
        if s + k0 >= 0
        and s + k1 < len(total)
        and (episode[s + k0 : s + k1 + 1] == episode[s]).all()
    ]
    out = {"t_s": [_r(k / fps) for k in range(k0, k1 + 1)], "n": len(rows)}
    if rows:
        q = np.percentile(np.array(rows), (25, 50, 75), axis=0)
        out.update({f"q{p}": [_r(v) for v in row] for p, row in zip((25, 50, 75), q, strict=True)})
    return out


def _skin_part(datasets: list, side: str) -> dict:
    """Parts 1, 2 and 5 of one skin, both recordings."""
    taxels = [d["skins"][side] for d in datasets]
    on = [t.sum(1) > 0 for t in taxels]
    sums = [t[m].sum(1) for t, m in zip(taxels, on, strict=True)]
    lit = [(t[m] > 0).sum(1) for t, m in zip(taxels, on, strict=True)]
    per_lit = [s / np.maximum(n, 1) for s, n in zip(sums, lit, strict=True)]
    pairs = list(zip(taxels, datasets, strict=True))
    return {
        "contact_share": [_r(m.mean()) for m in on],
        "contact_frames": [int(m.sum()) for m in on],
        "map": [_taxel_map(t) for t in taxels],
        "sum": {"q": [_q(s) for s in sums], "gmean": [_gmean(s) for s in sums], **_log_hist(sums)},
        "lit": {
            "edges": list(LIT_EDGES),
            "counts": [np.histogram(n, LIT_EDGES)[0].tolist() for n in lit],
            "q": [_q(n) for n in lit],
            "gmean": [_gmean(n) for n in lit],
        },
        "per_lit": {
            "q": [_q(p) for p in per_lit],
            "gmean": [_gmean(p) for p in per_lit],
            **_log_hist(per_lit),
        },
        "onset": [_onset(t.sum(1), d["episode"], d["fps"]) for t, d in pairs],
    }


def _ratios(part: dict) -> dict:
    """Second recording ÷ first: medians, and the exact split of the geometric means."""

    def ratio(stat: dict) -> float | None:
        a, b = stat["q"]
        return None if a is None or b is None or not a[2] else _r(b[2] / a[2])

    def gratio(stat: dict) -> float | None:
        a, b = stat["gmean"]
        return None if a is None or b is None else _r(b / a)

    return {
        "sum_median": ratio(part["sum"]),
        "sum_gmean": gratio(part["sum"]),
        "lit_gmean": gratio(part["lit"]),
        "per_lit_gmean": gratio(part["per_lit"]),
    }


def _either(d: dict) -> np.ndarray:
    return (d["skins"]["left"].sum(1) > 0) | (d["skins"]["right"].sum(1) > 0)


def _contact_part(datasets: list) -> dict:
    """Part 3: contacts (either skin), their duration and the TCP speed in contact."""
    durations, speeds, per_episode = [], [], []
    for d in datasets:
        on = _either(d)
        segments = it._segments(on, d["episode"])
        durations.append(np.array([(e - s) / d["fps"] for s, e in segments]))
        vel = it._velocity(d["pos"], d["episode"], d["fps"])
        speeds.append(np.linalg.norm(vel[on], axis=1) * 1000.0)
        per_episode.append(_r(len(segments) / max(1, len(np.unique(d["episode"])))))
    return {
        "per_episode": per_episode,
        "duration_s": {"q": [_q(x) for x in durations], **_log_hist(durations)},
        "speed_mm_s": {"q": [_q(x) for x in speeds], **_log_hist(speeds, SPEED_FLOOR_MM_S)},
    }


def _grip_part(datasets: list) -> list:
    """Part 4: frames by gripper opening, scaled to each recording's own range (0 closed)."""
    out = []
    for d in datasets:
        g = d["gripper"]
        if g is None:
            out.append(None)
            continue
        idx = np.clip(((g - g.min()) / np.ptp(g) * GRIP_BINS).astype(int), 0, GRIP_BINS - 1)
        closed = it._closed(g)
        masks = {"all": np.ones(len(g), dtype=bool)} | {s: d["skins"][s].sum(1) > 0 for s in SIDES}
        out.append(
            {
                "range": [_r(g.min()), _r(g.max())],
                "counts": {
                    k: np.bincount(idx[m], minlength=GRIP_BINS).tolist() for k, m in masks.items()
                },
                "closed_share": {
                    k: _r(closed[m].mean()) if m.any() else None for k, m in masks.items()
                },
            }
        )
    return out


FEATURES = ("sums", "where", "pattern", "pattern_level_matched")


def _features(d: dict, mask: np.ndarray, kind: str, level: list) -> np.ndarray:
    raw = [d["skins"][s][mask] for s in SIDES]
    if kind == "sums":
        return np.log1p(np.stack([r.sum(1) for r in raw], axis=1))
    if kind == "where":
        return np.hstack([r > 0 for r in raw]).astype(float)
    if kind == "pattern_level_matched":  # each skin divided by its own level per lit taxel
        raw = [r / lv for r, lv in zip(raw, level, strict=True)]
    return np.log1p(np.hstack(raw))


def _linear_classifier(x: np.ndarray, y: np.ndarray, ridge: float = 1.0) -> tuple:
    """Least squares on ±1 labels, each class weighted equally; returns (mean, scale, weights)."""
    mean, scale = x.mean(0), x.std(0) + 1e-9
    a = np.c_[(x - mean) / scale, np.ones(len(x))]
    w = np.where(y > 0, 0.5 / (y > 0).sum(), 0.5 / (y < 0).sum())
    reg = ridge * np.eye(a.shape[1]) / len(x)
    reg[-1, -1] = 0.0
    return mean, scale, np.linalg.solve(a.T @ (a * w[:, None]) + reg, a.T @ (w * y))


def _classify(datasets: list, levels: list, folds: int) -> dict:
    """Part 6a: can a linear classifier tell the recordings apart from the skins alone?"""
    masks = [_either(d) for d in datasets]
    fold = np.concatenate(
        [cc.episode_folds(d["episode"][m], folds) for d, m in zip(datasets, masks, strict=True)]
    )
    y = np.concatenate([np.full(int(m.sum()), c) for m, c in zip(masks, (-1.0, 1.0), strict=True)])
    out = {}
    for kind in FEATURES:
        x = np.vstack(
            [_features(d, m, kind, lv) for d, m, lv in zip(datasets, masks, levels, strict=True)]
        )
        pred = np.zeros(len(y))
        for f in range(folds):
            train, test = fold != f, fold == f
            mean, scale, w = _linear_classifier(x[train], y[train])
            pred[test] = np.c_[(x[test] - mean) / scale, np.ones(int(test.sum()))] @ w
        said = np.where(pred > 0, 1.0, -1.0)  # a tie says "the first": no edge on alike data
        out[kind] = _r(np.mean([(said[y == c] == c).mean() for c in (-1.0, 1.0)]))
    return {"balanced_accuracy": out, "frames": [int(m.sum()) for m in masks], "folds": folds}


def _inputs(d: dict, scale: tuple = (1.0, 1.0)) -> dict:
    left, right = (np.log1p(d["skins"][s] * k) for s, k in zip(SIDES, scale, strict=True))
    return cc.build_inputs(d["pos"], d["rot"], d["episode"], left, right)


def _transfer(
    datasets: list, shape: tuple, folds: int, epochs: int, seed: int, scale: list
) -> dict:
    """Part 6b: an encoder fitted on the first recording's arm force, applied to the second."""
    a, b = datasets
    try:
        import torch  # noqa: F401
    except ImportError:
        return {"present": False, "why": "no_torch"}
    force = it.arm_force(a["cols"])
    if not force["present"]:
        return {"present": False, "why": "no_arm_force"}
    keep = force["good"]
    xa = {k: v[keep] for k, v in _inputs(a).items()}
    target, fold = force["push_tcp"][keep], cc.episode_folds(a["episode"][keep], folds)
    xb, xb_matched = _inputs(b), _inputs(b, tuple(scale))
    pred_a, pred_b, pred_bm = np.zeros_like(target), 0.0, 0.0
    for f in range(folds):
        train = fold != f
        model = cc.TactileEncoder(grid_shape=shape, epochs=epochs, seed=seed)
        model.fit({k: v[train] for k, v in xa.items()}, target[train])
        pred_a[~train] = model.predict({k: v[~train] for k, v in xa.items()})
        pred_b = pred_b + model.predict(xb) / folds
        pred_bm = pred_bm + model.predict(xb_matched) / folds
    on_a, on_b = _either(a)[keep], _either(b)
    rows = {
        "a_measured": target[on_a],
        "a_predicted": pred_a[on_a],
        "b_predicted": pred_b[on_b],
        "b_predicted_level_matched": pred_bm[on_b],
        "a_measured_free": target[~on_a],
        "b_predicted_free": pred_b[~on_b],
    }
    norms = {k: np.linalg.norm(v, axis=1) for k, v in rows.items()}
    return {
        "present": True,
        "scale": [_r(s) for s in scale],
        "rows": {k: {"n": len(v), "q": _q(v)} for k, v in norms.items()},
    }


def compare(
    roots: list,
    labels: tuple = ("Franka", "UMI"),
    shape: tuple = (6, 12),
    folds: int = 2,
    epochs: int = 40,
    seed: int = 0,
    transfer: bool = True,
) -> dict:
    """The six-part summary of two recordings, the robot one first. Raises ValueError."""
    datasets = [load(r) for r in roots]
    for d in datasets:
        for s in SIDES:
            if d["skins"][s].shape[1] != shape[0] * shape[1]:
                n = d["skins"][s].shape[1]
                raise ValueError(
                    f"{d['name']}: {s} skin has {n} taxels, not {shape[0]} x {shape[1]}"
                )
    skins = {s: _skin_part(datasets, s) for s in SIDES}
    levels = [[skins[s]["per_lit"]["gmean"][i] or 1.0 for s in SIDES] for i in range(2)]
    scale = [levels[0][j] / levels[1][j] for j in range(2)]
    return {
        "version": 1,
        "shape": [int(v) for v in shape],
        "datasets": [
            {
                "label": label,
                "name": d["name"],
                "episodes": int(len(np.unique(d["episode"]))),
                "frames": int(len(d["episode"])),
                "fps": d["fps"],
            }
            for label, d in zip(labels, datasets, strict=True)
        ],
        "skins": skins,
        "ratios": {s: _ratios(skins[s]) for s in SIDES},
        "contacts": _contact_part(datasets),
        "gripper": _grip_part(datasets),
        "overlap": {
            "classifier": _classify(datasets, levels, folds),
            "transfer": _transfer(datasets, shape, folds, epochs, seed, scale)
            if transfer
            else {"present": False, "why": "skipped"},
        },
    }


def _x(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}x"


def _med(stat: dict, i: int, fmt: str = "{:.0f}") -> str:
    q = stat["q"][i]
    return "-" if q is None else fmt.format(q[2])


def describe(r: dict) -> str:
    """The summary's headline numbers as text (the page shows all of it)."""
    (a, b), sk = r["datasets"], r["skins"]
    la, lb = a["label"], b["label"]
    lines = [
        f"== {la} ({a['name']}: {a['episodes']} episodes, {a['frames']} frames) vs "
        f"{lb} ({b['name']}: {b['episodes']} episodes, {b['frames']} frames)",
        f"   on each skin's contact frames, {la} / {lb}; {lb} / {la} as x",
        f"   {'skin':6s}{'reads on':>16s}{'summed, median':>18s}{'ratio':>8s}"
        f"   geometric means: taxels lit x per lit taxel = summed",
    ]
    for s in SIDES:
        p, x = sk[s], r["ratios"][s]
        share = f"{p['contact_share'][0]:.1%} / {p['contact_share'][1]:.1%}"
        lines.append(
            f"   {s:6s}{share:>16s}{_med(p['sum'], 0) + ' / ' + _med(p['sum'], 1):>18s}"
            f"{_x(x['sum_median']):>8s}   {_x(x['lit_gmean'])} x {_x(x['per_lit_gmean'])}"
            f" = {_x(x['sum_gmean'])}"
        )
    dead = ", ".join(
        f"{s} {len(sk[s]['map'][0]['dead'])} / {len(sk[s]['map'][1]['dead'])}" for s in SIDES
    )
    c = r["contacts"]
    lines += [
        f"   taxels that never read: {dead}",
        f"   contacts per episode {c['per_episode'][0]} / {c['per_episode'][1]}; duration median "
        f"{_med(c['duration_s'], 0, '{:.2f}')} / {_med(c['duration_s'], 1, '{:.2f}')} s; "
        f"TCP speed in contact {_med(c['speed_mm_s'], 0)} / {_med(c['speed_mm_s'], 1)} mm/s",
    ]
    grip = r["gripper"]
    if all(grip):
        closed = ", ".join(
            f"{s} {grip[0]['closed_share'][s]:.0%} / {grip[1]['closed_share'][s]:.0%}"
            for s in SIDES
        )
        lines.append(f"   contact frames with the gripper closed: {closed}")
    acc = r["overlap"]["classifier"]["balanced_accuracy"]
    lines.append(
        "   told apart from the skins alone (balanced accuracy, 0.5 = alike): "
        + ", ".join(f"{k} {v:.2f}" for k, v in acc.items())
    )
    t = r["overlap"]["transfer"]
    if t["present"]:
        med = {k: v["q"][2] if v["q"] else float("nan") for k, v in t["rows"].items()}
        lines.append(
            f"   {la}-fitted encoder, |force| median on skin contact: {la} measured "
            f"{med['a_measured']:.1f} N, predicted {med['a_predicted']:.1f} N; {lb} predicted "
            f"{med['b_predicted']:.1f} N, level-matched {med['b_predicted_level_matched']:.1f} N"
        )
    else:
        lines.append(f"   {la}-fitted encoder on {lb}: not run ({t['why']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command line: see the module docstring."""
    p = argparse.ArgumentParser(
        description="Two recordings' skins side by side (where, how hard, how long, grip, "
        "a typical press, overlap), the robot recording first (ROADMAP F8)."
    )
    p.add_argument("roots", nargs="*", help="two dataset roots, the robot (FR3) recording first")
    p.add_argument("--labels", nargs=2, default=["Franka", "UMI"], help="no spaces")
    p.add_argument("--tactile-shape", nargs=2, type=int, default=[6, 12], help="rows cols")
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40, help="training epochs of the encoder")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-transfer", action="store_true", help="skip part 6b (the encoder)")
    p.add_argument("--json", default=None, help="write the summary here (paste it back)")
    p.add_argument("--html", default=None, help="write the page here")
    p.add_argument("--render", default=None, help="only turn a summary JSON into --html")
    p.add_argument("--fragment", action="store_true", help="the page without <html> (artifact)")
    args = p.parse_args(argv)
    if args.render:
        if not args.html:
            p.error("--render needs --html")
        summary = page.load_summary(Path(args.render).read_text())
        Path(args.html).write_text(page.render(summary, standalone=not args.fragment))
        print(f"wrote {args.html}")
        return 0
    if len(args.roots) != 2 or any(" " in s for s in args.labels):
        p.error("give two dataset roots, and labels without spaces")
    try:
        summary = compare(
            args.roots,
            labels=tuple(args.labels),
            shape=tuple(args.tactile_shape),
            folds=args.folds,
            epochs=args.epochs,
            seed=args.seed,
            transfer=not args.no_transfer,
        )
    except ValueError as e:
        print(f"compare_tactile: {e}", file=sys.stderr)
        return 2
    print(describe(summary))
    for path, text in ((args.json, page.dumps(summary)), (args.html, None)):
        if path:
            Path(path).write_text(text if text is not None else page.render(summary))
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
