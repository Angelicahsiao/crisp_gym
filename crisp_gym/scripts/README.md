# Training & deployment scripts

Reference for the training, dataset-preprocessing, and deployment scripts in
this directory. They run on the **GPU/training PC** (lerobot + torch, no ROS)
except `deploy_policy.py`, which runs on the **robot PC** (crisp_gym + ROS).

All are crisp-import-free where they run on the GPU PC, so you can copy a single
file to the training machine — with one exception: `scripts/train_groot.sh` is a
launcher that resolves two siblings by path and needs them beside it (see
[below](#copying-it-to-a-training-server)). lerobot 0.4.x and ≥0.5 (verified 0.4.4 / 0.6.1)
are both supported — each launcher patches whichever dataset factory that
version exposes and **raises** rather than silently training unwrapped.

---

## Pipeline at a glance

```
record  ──►  (optional preprocess)  ──►  train  ──►  deploy
             swap_action_offline.py       one of:      deploy_policy.py
                                          lerobot_relative_pose.py      + policy config:
                                          train_absolute_next_pose.py     relative_lerobot_policy   (relative ckpt)
                                          train_action_from_target_...    absolute_lerobot_policy   (absolute ckpt)
```

| checkpoint outputs | train with | deploy policy config |
|---|---|---|
| **relative** pose (`T_rel`) | `lerobot_relative_pose.py` | `relative_lerobot_policy` |
| **absolute** next pose | `train_absolute_next_pose.py` | `absolute_lerobot_policy` |
| absolute **commanded** pose | swap offline → `train_absolute_next_pose.py` | `absolute_lerobot_policy` |
| **GR00T N1.7** (dataset stays absolute) | `scripts/train_groot.sh` (flags) or `scripts/train_groot_server.sh` (env vars) | `groot_lerobot_policy` |

---

## Common lerobot-train flags

Every launcher forwards all native `lerobot-train` args to draccus. The ones you
almost always need:

| flag | meaning |
|---|---|
| `--dataset.repo_id=<name>` | dataset identifier (a label when `--dataset.root` is set) |
| `--dataset.root=<dir>` | **load a LOCAL dataset** — the directory holding `meta/info.json`. Without it lerobot goes to the Hugging Face Hub and 404s on a local-only dataset. |
| `--policy.type=diffusion` | policy architecture |
| `--policy.push_to_hub=false` | don't push the trained policy to the Hub (otherwise lerobot demands a hub repo_id and aborts) |
| `--output_dir=<dir>` | where checkpoints + provenance JSON are written |
| `--batch_size` / `--steps` | training size; smoke-test with `--steps=100` first |
| `--num_workers=0` | fallback if DataLoader workers crash decoding video |
| `--dataset.video_backend=pyav` | alternative video decoder (same fallback) |

---

## Training scripts

### `lerobot_relative_pose.py` — relative-pose training (UMI)

Re-expresses every pose (obs history + action horizon) **relative to the current
TCP frame** at dataloader level; the dataset on disk stays absolute. Recomputes
normalization stats on the relative values and stamps `pose_repr.json` next to
the checkpoint so deployment knows the convention.

```bash
python lerobot_relative_pose.py \
    --dataset.repo_id=franka_electricbox \
    --dataset.root=datasets/franka_electricbox/lerobot \
    --policy.type=diffusion --policy.push_to_hub=false \
    --output_dir=outputs/train/rel --batch_size=64 --steps=200000
```

**Script-specific flag:**

| flag | meaning |
|---|---|
| `--wrt-start` (default) | append `rot_wrt_start` → **16-D UMI-parity** `observation.state`. Deploy with `state_input: relative_wrt_start`. |
| `--no-wrt-start` | plain **10-D relative** state (pose9 + gripper), no wrt-start. Deploy with `state_input: relative`. |
| `--in-memory` | a dataset **without cameras**: read it into memory once (`memory_dataset.py`, beside this script) instead of from disk per item, ~10x faster with the same items. Refused for a dataset with cameras. The DiT launcher's `IN_MEMORY=1`. |

Deploy: `relative_lerobot_policy` (see below). The `state_input` in that config
must match the flag you trained with.

### `train_absolute_next_pose.py` — absolute-pose baseline

Trains on the dataset **as recorded**: no obs/action transform. The policy
predicts the absolute next TCP pose (`action` column). Stamps
`action_repr.json` (absolute). Same flags as above **minus** `--wrt-start`.

```bash
python train_absolute_next_pose.py \
    --dataset.repo_id=franka_electricbox \
    --dataset.root=datasets/franka_electricbox/lerobot \
    --policy.type=diffusion --policy.push_to_hub=false \
    --output_dir=outputs/train/abs --batch_size=64 --steps=200000
```

Deploy: `absolute_lerobot_policy`.

### `train_action_from_target_cartesian.py` — commanded-pose ablation (online)

Replaces the **arm** dims of `action` with `extra.target_cartesian` (the pose
commanded to the CIC), keeping the gripper — the policy learns the command
stream, not the achieved trajectory. Only valid for **Cartesian-driven** data;
refuses on FACTR/JIC data where `target_cartesian` is constant.

```bash
python train_action_from_target_cartesian.py \
    --dataset.repo_id=franka_electricbox \
    --dataset.root=datasets/franka_electricbox/lerobot \
    --policy.type=diffusion --policy.push_to_hub=false \
    --output_dir=outputs/train/cmd --batch_size=64 --steps=200000
```

If it raises `… window (H,10) and … window (9,) disagree`, your lerobot won't
window a non-policy key at load time — use the **offline** path instead:

### `swap_action_offline.py` — commanded-pose ablation (offline preprocess)

Writes a **copy** of the dataset whose `action` arm dims are
`extra.target_cartesian` (gripper kept). Videos are copied byte-for-byte; only
the `action` column + its stats are rewritten. Then train the copy with
`train_absolute_next_pose.py`. This is also the way to get a **relative
commanded-pose** model: swap offline (command → `action`), then run
`lerobot_relative_pose.py` on the copy.

```bash
python swap_action_offline.py \
    --input  datasets/franka_electricbox/lerobot \
    --output datasets/franka_electricbox_cmd/lerobot
```

| flag | meaning |
|---|---|
| `--input` / `--output` | source dataset root / destination (must not exist) |
| `--atol` | per-episode spread below which `target_cartesian` is "constant" → refuse (default 1e-4) |
| `--dry-run` | validate + variance-check only, write nothing |
| `--source` | the 9-D pose column to put into `action` (default `extra.target_cartesian`; `extra.command_relabelled` for a copy made by `relabel_command.py`) |

### `inspect_tactile.py` — skins and motion of a dataset, robot or handheld (read-only)

Compares recordings before the correction model is fitted on real data. Per
dataset: how often each skin reads and, on those frames only, how hard and how
many taxels; dead taxels; readings taken with the gripper closed (self-contact,
F9); contacts per episode and their length; TCP speed and the approach
direction in the TCP frame before each contact; for robot data, the command gap
on contact against free frames, its direction, and its rank correlation with
the reading. With FR3 joint torques (`extra.joints`, `extra.ext_torque`) it
also compares the skins with the TCP force from the torques (the audit's step
C, imported from `audit_command_residual.py`). Reads only the 72-taxel columns, never their `.sync_*` /
`.source_stamp_ns` bookkeeping.

```bash
python inspect_tactile.py datasets/franka_electricbox/lerobot \
    datasets/umi_electricbox/lerobot --json tactile_report.json
```

### `score_tactile_force.py` — do the skins carry the load? (FR3 data, read-only)

Cross-fits, by episode, models that predict the push at the TCP (from the joint
torques, `inspect_tactile.arm_force`) out of the motion alone, plus each skin's
summed reading (ridge), plus the grids through a small convolution, or plus
the raw taxels through a dense layer (no layout assumed), and scores them on
held-out episodes per kind of frame: skin and arm both in contact, skin only,
arm only, neither. Readings on a log scale unless `--no-log`. `motion_net`
is the control for `encoder`: the same network with the skins blanked; `none`
predicts nothing. The real skins need `--tactile-shape 6 12` (6 rows of 12, row
by row: RUN_SHEETS sheet 27 step 7; default 12 × 6, the simulation's). With `--target command [--stiffness K]` the models predict
K × (command − measured) instead, the target of `relabel_command.py`, also in
mm (RMSE / K): how close a label predicted without the command comes to it
(RUN_SHEETS sheet 23).

```bash
python score_tactile_force.py datasets/franka_electricbox/lerobot --tactile-shape 6 12 \
    --json scores.json
python score_tactile_force.py datasets/franka_electricbox/lerobot --tactile-shape 6 12 \
    --target command --stiffness 400
```

### `rest_offset.py` — where the arm sits against its command at rest (robot data, read-only)

Command minus measured position in the robot base frame, on the frames where
the TCP and the command have both been still (under `--still-mm-s` 5 and
`--still-deg-s` 5, for `--settle-s` 0.5 s) out of contact (the joint torques'
flag and the skins, where recorded): what the controller leaves when nothing
moves, without the lag that the audit's step I mixes in. Per axis the median,
p10 / p90 and newtons at `--stiffness`, and each episode's median (a constant
error has one sign in every episode). Rests before the command first moves are
reported apart (RUN_SHEETS sheet 23, Part C).

```bash
python rest_offset.py datasets/franka_electricbox/lerobot --json rest_offset.json
```

### `rest_offset_live.py` — the same on the robot: hold the command, nudge and pull (robot PC)

Homes the arm to the env config's `open_pose` (`--home none`: stays where it
is) and calls `env.reset()`, which sets the command at the arm's measured pose
and switches on the Cartesian impedance controller, as every recorded episode
starts. After that it only reads. It prints command − measured (base frame,
mm, `rest_offset.py`'s sign) over the first seconds after the switch, with the
external joint torques hands off. Then nothing is typed while the arm is held;
`rest_offset_readings.py`, beside it, takes the readings: a nudge once the arm
has been 3 mm away and rested again for 1.5 s, named after where it came back
from (`+x`); a hand on the arm (a torque change over 2 Nm) makes it wait, and
it says so. For scale pulls the forces are typed first (`5 10 15`) and each is
read as it is held further out; a note is read 3 s after Enter. At the end
(`q` or Ctrl-C), from `rest_offset_summary.py`: per axis every hands-off rest,
lowest first, and the band the lowest and highest bound (the steady part is
their midpoint); per pull direction, the stiffness; per axis pulled both ways,
the steady force and the friction in N. `--record DIR` keeps each run in a new
folder under DIR (`log.txt`, `report.json`, `samples.csv` with every sample),
written as it goes. It moves the arm only to home it. Needs ROS and crisp_py;
`--help` works without them (RUN_SHEETS sheet 24).

```bash
python -u rest_offset_live.py --follower-config dric_oakcam_franka_umi --record outputs/sheet24
```

### `log_skins.py` — the fingertip skins' messages, as they come (robot PC, only listens)

Writes every message of the topics given to a CSV file per topic in a new
folder: a row per message, every number in it a column named by its path
(`data[0]`, `header.stamp.sec`), raw. Any message type will do; it is looked up
in the ROS graph. Rows carry the clock of `rest_offset_live.py`'s `samples.csv`
(`t_s`), so the skins and the arm are put side by side by time. Once a second
it prints each topic's messages and the sum of its longest array, the taxels;
at the end (`--seconds`, Ctrl-C or `kill`) the rate and the longest gap, also
in `summary.json`. Needs ROS; `--help` works without it (RUN_SHEETS sheet 25).

```bash
python -u log_skins.py --topics /LEFT /RIGHT --out outputs/sheet25/skins_zero_start --seconds 60
```

### `latch_presses.py` — the latch press in every episode, from the raw skins (read-only)

A Franka recording with `tactile_raw/` beside it (`franka_electricbox`): the
frames' times (`episode_<N>_frames.csv`) and the skins' rows
(`receive_monotonic_ns`) on one clock, checked by value (each frame's skins a
row received before it). Per episode: the skins' zero and noise over the first
`--zero-s`; contacts (Both over `--min-counts`); the tries at the latch, found
by the arm (its pushes along the fingertips with the gripper closed that reach
`--press-n`, pushing hardest within `--near-mm` of the latch position from the
arm; `latch_attempts.py` beside it); the latch press, the try that worked (your
mark, `--success`, else `--rule`: by default the last try before the door's
pull), and the skins' contact then, if they saw it (without joint torques:
their first contact with the gripper closed); with sheet 26's
definitions (`crisp_gym/util/press_events.py`) its touch, click, snap and
release, both
pads at the click (sum, lit taxels, centroid, the 6 × 12 grids), the command
lead and the push from the joint torques there, the travel from touch to click,
where the fingertips point, and the TCP at the touch. Over all episodes:
how often the skins saw the arm's press, spreads, the latch position per block
of episodes recorded without a long pause (median and robust spread), the
skins against the push, the push against the command lead (the torques' sign). `latch_summary.py` beside it pools and
prints (RUN_SHEETS sheet 27).

```bash
python latch_presses.py datasets/franka_electricbox/lerobot --show 72 --json latch_presses.json
```

### `latch_frames.py` — the wrist camera at every try at the latch, to mark (read-only)

From the JSON `latch_presses.py --json` wrote: 20 episodes (`--count`), spread
over those with more than one try first, each drawn as one picture with a row
per try (the wrist camera 0.5 s before it, at its hardest push, 0.5 s and 2 s
after it ends), and `attempts.csv` with one line per try: put 1 in `success`
on the try after which the handle is out, then pass the file to
`latch_presses.py --success`. Neither shows which try a rule picks. It never
overwrites a CSV and skips episodes already in one. PyAV decodes the video
(v3.0 or v2.1 layout), as lerobot does (RUN_SHEETS sheet 27).

```bash
python latch_frames.py outputs/latch_presses.json --count 20
```

### `compare_tactile.py` — two recordings' skins side by side (read-only)

The robot recording first, then the handheld one. Six parts on each skin's
contact frames, the same bins for both: where (per-taxel maps), how hard
(summed reading, taxels lit, reading per lit taxel, the ratio split exactly),
how long and how fast, grip or push (gripper opening), a typical press (around
onsets), overlap (a linear classifier, and an encoder fitted on the robot's arm
force applied to the handheld contacts; torch). Writes a compact summary JSON
to paste back and a self-contained HTML page drawn from it
(`compare_tactile_page.py` + `compare_tactile_page.html` beside it).

| flag | meaning |
|---|---|
| `--labels A B` | the two names on the page (default `Franka UMI`, no spaces) |
| `--tactile-shape` | rows × columns (default 8 9, the real skins) |
| `--folds`, `--epochs`, `--seed` | the classifier's and the encoder's cross-fitting |
| `--no-transfer` | skip the encoder (part 6b) |
| `--json`, `--html` | where the summary and the page go |
| `--render JSON --html OUT [--fragment]` | only turn a summary into the page (`--fragment`: no `<html>`, for an artifact) |

```bash
python compare_tactile.py datasets/franka_electricbox/lerobot \
    datasets/umi_electricbox/lerobot --json compare.json --html compare.html
```

### `relabel_command.py` — a predicted command column (ROADMAP F8)

Writes a **copy** with `extra.command_relabelled`: the command predicted from
the measured motion and both skins by a correction model fitted, cross-fitted,
on the dataset's own known command (`command_correction.py` beside it).
`action` is untouched; `meta/command_relabel.json` records the model and its
held-out scores. Then `swap_action_offline.py --source extra.command_relabelled`.
USAGE §15, RUN_SHEETS sheet 8.

```bash
python relabel_command.py --input datasets/sim_button_k400/lerobot \
    --output datasets/sim_button_k400_relabelled/lerobot --stiffness 400
```

| flag | meaning |
|---|---|
| `--stiffness` | the controller stiffness the data was recorded with, N/m (turns the gap into force and back) |
| `--model` | `linear`, `encoder` (torch) or `best` (default: both, the lower contact-frame error writes the label) |
| `--folds` | cross-fitting folds (default 2) |
| `--tactile-keys`, `--tactile-shape` | the two skin columns and their grid, rows × columns (default the simulation's 12 × 6) |
| `--log-readings` | real skins: the readings clipped at 0 and put on a log scale (log1p) before the models see them |
| `--epochs`, `--seed` | the encoder's training |
| `--fit-on` | fit on THIS dataset (command known, e.g. robot teleoperation) and label `--input`, whose command is never read (handheld data). Use `--model linear` there: it carries over better (USAGE §15) |
| `--true-force-key` | simulation only: also score the labels of `--input` against this true contact force column, on contact frames |

---

### `scripts/train_groot.sh` — GR00T N1.7 fine-tuning (launcher)

In the **repo-root** `scripts/`, not this directory. Wraps `lerobot-train` for
`--policy.type=groot --policy.embodiment_tag=new_embodiment` and pins three
lerobot defaults that are wrong for a rot6d pose dataset and each fail
**silently**:

| lerobot default | what it does to a rot6d dataset | pinned to |
|---|---|---|
| `use_relative_actions=false` | the base N1.7 checkpoint declares `use_relative_action=true` in its `processor_kwargs`, so the DECODE step relativizes while the relative STATISTICS are computed only when this config flag is set — the model decodes relative actions against absolute stats | `true` |
| `relative_exclude_joints=[]` | every action dim is treated as relative, the gripper included | `["gripper"]` |
| `push_to_hub=true` | a local run with no `repo_id` fails **after** the dataset has loaded | `false` |

Two gates run before anything launches, so a bad run costs seconds instead of
GPU-hours: `groot_preflight.py` on the dataset, then a Hub reachability check on
**both** repos GR00T pulls — `nvidia/GR00T-N1.7-3B` and its
`nvidia/Cosmos-Reason2-2B` backbone, which is **gated** (a 401 there is an
unaccepted licence or a missing `HF_TOKEN`, not a network fault).

It also **refuses a relative-converted dataset**: GR00T builds its own relative
actions from absolute ones, so feeding it a `lerobot_relative_pose.py` output
makes it learn deltas of deltas, and nothing errors.

```bash
bash scripts/train_groot.sh \
    --dataset datasets/franka_electricbox/lerobot \
    --output  outputs/groot_electricbox
```

#### Copying it to a training server

Unlike every other script here, this one is **not** self-contained. It locates
itself and then reaches for two siblings by path:

```bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
...
"$REPO/crisp_gym/scripts/groot_preflight.py"        # the preflight gate
"$REPO/crisp_gym/scripts/lerobot_relative_pose.py"  # --se3 only
```

So `train_groot.sh` must sit in a directory called `scripts/`, and the two
python files must sit at `../crisp_gym/scripts/` relative to it. Four files in
two directories are enough — no git clone, no installed `crisp_gym` package,
no `PYTHONPATH`:

```
<anywhere>/
├── scripts/
│   ├── train_groot.sh            # the launcher
│   └── check_trained_groot.sh    # optional; standalone, run it after
└── crisp_gym/scripts/
    ├── groot_preflight.py        # needed unless --skip-preflight
    └── lerobot_relative_pose.py  # needed only for --se3
```

Both python files are import-clean by design — `groot_preflight.py` uses numpy
and pandas, `lerobot_relative_pose.py` numpy, torch and lerobot. Neither
imports `crisp_gym`; `lerobot_relative_pose.py` carries its own copy of the
rot6d helpers for exactly this reason (its header says to keep them identical
to `crisp_gym/util/rot6d.py`).

Copy the launcher on its own and it fails in two different ways:

| missing | symptom |
|---|---|
| `groot_preflight.py` | `python3: can't open file '.../groot_preflight.py'`, then **`Preflight FAILED — not starting training. Fix the dataset`** — exit 1. The advice is wrong: the dataset is fine, the gate script is absent |
| `lerobot_relative_pose.py` (with `--se3`) | `--se3 needs <path>, which is missing.` — exit 2 |

`check_gpu_groot.sh` and `check_trained_groot.sh` really are single files and
can be scp'd anywhere on their own.

| flag | meaning |
|---|---|
| `--dataset DIR` | dataset root holding `meta/` and `data/` — **required** |
| `--output DIR` | training output directory — **required** |
| `--repo-id ID` | dataset repo id; default = the last two path components of `--dataset` |
| `--batch-size N` | default 32. An H200 has room; a 32 GB card does not |
| `--steps N` | default 100000. Smoke-test with `--steps=2000` first |
| `--save-freq N` | default 20000 |
| `--num-workers N` | default 8 |
| `--job-name NAME` | default: the output directory's name |
| `--se3` | cross-embodiment mode — see below |
| `--no-wrt-start` | with `--se3`: 10-D relative state instead of the 16-D UMI-parity `[rel_pose9, gripper1, wrt_start6]` |
| `--augment MODE` | image augmentation on training frames: `noaffine` (default; colour and sharpness jitter), `all` (also rotate/shift) or `0` (none). The same as the DiT launcher's `AUGMENT`; what it costs and why GR00T needs only the colour part: USAGE §8, "Image augmentation" |
| `--skip-preflight` | launch without gating on `groot_preflight.py` |
| `--dry-run` | print the command and exit |
| `--` | everything after this is appended to the lerobot command |
| `SKIP_HUB_CHECK=1` | environment variable, not a flag: skips the Hub gate (a fully cached offline node) |

**Two modes.** By default GR00T relativizes the **action** itself and the
observation stays absolute — and for a fine-tune that conversion is
componentwise subtraction, not SE(3): the synthesized `new_embodiment` action
config is hardcoded `NON_EEF`/`DEFAULT`, and `relative_eef_to_absolute` runs
only for `eef` + `xyz+rot6d`. With `--se3`, training instead goes through
`lerobot_relative_pose.py`, which re-expresses the **observation** relative to
the current frame (`T_base⁻¹ @ T`). Neither GR00T path does that — in lerobot
and Isaac-GR00T alike the state is only ever a reference, never transformed —
and an absolute TCP pose is in the robot's own base frame, so the same motion is
different numbers on a Franka and a UR. GR00T's own relative conversion is
switched off in that mode so the action is not relativized twice. **The dataset
on disk stays absolute either way**, so the preflight applies unchanged.

**Artefacts.** `train.log` and `launch_command.txt` end up inside the output
directory. They are written *beside* it first and moved in afterwards, because
lerobot refuses to start when `output_dir` already exists
(`configs/train.py:259`). A run that dies before its first checkpoint leaves
them at `<output>.log` and `<output>.launch_command.txt` with the traceback —
lerobot only creates the directory when it writes a checkpoint.

**Watch the log for** `using the generic RelativeActionsProcessorStep fallback`.
That step subtracts, which is wrong for rot6d: if it appears, stop, because the
checkpoint is not carrying native relative statistics.

Deploy a default-mode checkpoint with `groot_lerobot_policy` (`action_repr:
absolute`, `state_input: absolute` — GR00T's own postprocessor already decodes
the action back to absolute) and an `--se3` one with `groot_se3_lerobot_policy`,
which inverts both.

---

### `scripts/train_groot_server.sh` — the same run, driven by environment

The env-var sibling of `train_groot.sh`. Same gates, same pinned flags; it
differs in how you drive it and where it puts things.

| | `train_groot.sh` | `train_groot_server.sh` |
|---|---|---|
| driven by | flags (`--dataset`, `--output`, `--se3`) | environment (`DATASET_NAME`, `OUT`, `SE3=1`) |
| paths | you pass both, every run | defaults off the script's **own** directory |
| output name | exactly your `--output` | `groot[_se3]_<name>_<timestamp>` |
| `HOME` | untouched | redirected into the bind mount |
| extra flags | — | `--policy.device=cuda`, `--wandb.enable=false` |
| missing preflight script | hard fail | warns and continues |

Use the flag one when you choose paths per run; use this one on a training box
where the script sits in a bind mount and the platform picks the cwd.

**Layout.** Everything defaults off `WORKDIR`, the directory holding the
script:

```
$WORKDIR/
├── train_groot_server.sh
├── crisp_gym/                            a CLONE of this repo
│   ├── scripts/check_trained_groot.sh
│   └── crisp_gym/scripts/
│       ├── groot_preflight.py            the gate (warns + continues if absent)
│       └── lerobot_relative_pose.py      SE3=1 only (exit 2 if absent)
├── datasets/<DATASET_NAME>/              meta/ + data/, or .../lerobot/meta
├── output/train/                         runs land here; created for you
└── .home/.cache/huggingface/             ~10 GB base checkpoint; warns below 20 GB free
```

Note the doubled `crisp_gym/crisp_gym/` — the clone directory, then the package
directory inside it. `DATASET=/full/path` and `OUT=/full/path` escape the
layout entirely, e.g. onto an NFS mount.

**Export the token, don't rely on a login.** This script sets
`HOME="$WORKDIR/.home"` so the ~10 GB download survives container restarts —
and `huggingface-cli` writes its token to `$HF_HOME/token`, so a login done
under your *real* home becomes invisible the moment `HF_HOME` moves, and the
gated backbone answers 401 anonymously:

```bash
export HF_TOKEN=hf_...
```

`HF_TOKEN` is read before `HF_HOME`, so it sidesteps the redirect. Only
`nvidia/Cosmos-Reason2-2B` is gated; accept its terms with the same account.

```bash
./train_groot_server.sh                       # defaults
SE3=1 ./train_groot_server.sh                 # cross-embodiment, 16-D state
SE3=1 WRT_START=0 ./train_groot_server.sh     # ... 10-D plain relative state
STEPS=2000 ./train_groot_server.sh            # smoke test
```

| variable | default | meaning |
|---|---|---|
| `DATASET_NAME` | `open_electribox_sum` | selects `$WORKDIR/datasets/<name>` |
| `DATASET` | that path | a dataset anywhere; descends into `lerobot/` if `meta/` isn't directly there |
| `OUT` | `$WORKDIR/output/train/groot[_se3]_<name>_<timestamp>` | the run directory |
| `SE3` | `0` | `1` = cross-embodiment mode (see `--se3` above) |
| `WRT_START` | `1` | with `SE3=1`: `0` gives the 10-D state instead of 16-D |
| `STEPS` | `100000` | |
| `BATCH_SIZE` | `32` | |
| `SAVE_FREQ` | `20000` | |
| `NUM_WORKERS` | `8` | |
| `AUGMENT` | `noaffine` | image augmentation, the same as `--augment` above |
| `SKIP_PREFLIGHT` | `0` | `1` bypasses the dataset gate |
| `SKIP_HUB_CHECK` | `0` | `1` bypasses the hub gate (fully cached offline) |
| `DRY_RUN` | `0` | `1` prints the command and launches nothing |

Anything on the command line is appended to the lerobot command. On success it
prints the exact `state_input` / `action_repr` / `compose_mode` to deploy with,
which differ between the two modes — read that rather than guessing.

---

## GR00T N1.7 checks

Three standalone checkers bracket a run. `groot_preflight.py` and
`check_trained_groot.sh` need no torch, no lerobot and no GPU, so they run on a
laptop; `check_gpu_groot.sh` is the one that wants the training or deploy
machine.

| script | when | answers |
|---|---|---|
| `scripts/check_gpu_groot.sh` | before anything | does this machine's torch drive the card, and are GR00T's run-time packages installed? |
| `groot_preflight.py` (this directory) | before training | is this dataset fit for GR00T at all? |
| `scripts/check_trained_groot.sh` | after training | did the flags you passed survive into the saved config? |

### `scripts/check_gpu_groot.sh` — machine readiness

```bash
pixi run -e humble-lerobot bash scripts/check_gpu_groot.sh [gpu_check.log]
```

Two stages. **GPU**: the torch build's architecture list against each visible
card's compute capability, VRAM, and a real timed bf16 matmul per device.
**lerobot / GR00T**: that `GrootPolicy` imports, that the packages GR00T needs
at run time are present, and the config defaults that matter for a rot6d
dataset. Skipped cleanly when lerobot is absent, so the same file is useful on a
deploy machine that only has torch.

The run-time package stage exists because a clean `GrootPolicy` import proves
almost nothing: lerobot guards those packages with `require_package()` at the
point of use, and `dm-tree`'s sits inside `GR00TN17.prepare_input` — it fires on
the **first `get_action`**, long after the checkpoint has loaded and the robot
has homed.

| exit | meaning |
|---|---|
| 0 | GO — every visible GPU ran the bf16 matmul |
| 2 | torch missing or not importable |
| 3 | no usable CUDA device |
| 4 | a GPU failed the matmul — this torch build cannot drive it |
| 5 | GPU is fine but `GrootPolicy` will not import |
| 6 | `GrootPolicy` imports but a run-time package is missing |

VRAM shortfalls are WARN, not failure: bf16 inference needs far less than
fine-tuning, so a card too small to train on may still deploy.

### `groot_preflight.py` — is the dataset fit?

```bash
python groot_preflight.py <dataset_root>
python groot_preflight.py <dataset_root> --exclude gripper --chunk-size 40
```

Reads parquet and `info.json` only. `<dataset_root>` is the directory holding
`meta/` and `data/`. Six groups of checks:

| check | catches |
|---|---|
| **G1** action names | an `action` feature with no per-**dimension** `names`. lerobot's `_infer_n1_7_action_groups()` returns `[]` when they are absent, so `--policy.relative_exclude_joints='["gripper"]'` silently does nothing and the gripper trains as a delta. crisp_gym writes them; a hand-built, migrated or aggregated dataset may not |
| **G2** absolute actions | a dataset already converted to relative (median \|xyz\| near zero, rot6d clustered on identity), plus whether `action[t] == state[t+1]` |
| **G3** pose layout | a pose block that is not xyz(3) + rot6d(6) — Euler and quaternion do not map |
| **G4** cameras | no `observation.images.*` features |
| **G5** task / language | a missing or empty task string |
| **G6** scale & chunk period | episodes shorter than the action chunk, and dataset size against the chunk |

`--exclude gripper --chunk-size 40` is what `train_groot.sh` passes on your
behalf. Exit 0 = fit (warnings possible), 1 = a check FAILED, 2 = the dataset
could not be read.

### `scripts/check_trained_groot.sh` — did the flags survive?

```bash
bash scripts/check_trained_groot.sh <output_dir>
bash scripts/check_trained_groot.sh <output_dir>/checkpoints/020000/pretrained_model
```

Given a training `output_dir` it finds the newest
`checkpoints/*/pretrained_model/` itself. It compares what you **asked** for
(`train_config.json`) against what the policy **saved** (`config.json`),
resolving keys at any depth, and reports the image geometry the checkpoint will
apply — `image_target_size`, `image_crop_size` and the `crop_fraction` the
runtime derives from their ratio — which live in the processor sidecars, not
`config.json`.

It exists because the two flags that matter have no runtime symptom. A run that
silently kept `use_relative_actions=false` decodes relative actions against
absolute statistics; one that lost `relative_exclude_joints` trains the gripper
as a delta. Both produce a checkpoint that loads, deploys, and behaves badly.
Exit 0 = the flags survived, 1 = one was lost or disagrees, 2 = no `config.json`
found.

---

## Dataset inspection (any machine, read-only)

### `inspect_dataset.py` — what is in this dataset folder?

Prints fps, episode and frame counts, every feature with shape and dtype, and
the files next to the dataset: how many tactile CSVs there are (and how many are
only DVC pointers), field count, first/last columns and row count of one
episode's CSVs, and the start of `tactile_raw/edit_report.json`. Standard
library only.

```bash
python crisp_gym/scripts/inspect_dataset.py datasets/umi_electricbox/lerobot
```

| flag | meaning |
|---|---|
| `--episode N` | episode whose CSVs are described (default 0) |
| `--raw-dir NAME` | folder of the high-rate CSVs (default `tactile_raw`) |
| `--report-chars N` | characters of `edit_report.json` to print; 0 = only say it is there |

### `check_tactile_sync.py` — do the 15 Hz tactile columns match the high-rate CSV?

For one episode and each sensor: the declared dtypes of the tactile column and
its sync columns, the CSV's rate and gaps, whether each frame's
`source_stamp_ns` is found in the CSV exactly and the taxels there are equal,
CSV rows per frame, and the `sync_valid` / offset / error figures. Its first
line shows the command-vs-measured gap and joint motion, which tells robot from
handheld data. numpy + pandas + pyarrow.

```bash
python crisp_gym/scripts/check_tactile_sync.py datasets/umi_electricbox/lerobot --episode 0
```

| flag | meaning |
|---|---|
| `--episode N` | which episode (default 0) |
| `--sides ...` | sensors to check (default `left right`) |
| `--key-prefix P` | tactile column is `<P>.<side>` (default `extra.tactile`) |
| `--raw-dir NAME` | folder of the high-rate CSVs (default `tactile_raw`) |
| `--pose-key`, `--target-key`, `--joints-key` | columns for the first line |

How to read the join line: `exact 100%` and `taxels equal 100%` mean every frame
is a row of the CSV. A `float32` stamp shows `exact 0%` — that column cannot be
joined. A missing stamp column or an unpulled CSV is reported, not fatal. For
every episode at once, use `audit_command_residual.py --tactile-only` instead.

---

## Deployment

### `deploy_policy.py` (robot PC, ROS)

Loads a checkpoint, runs the control loop, optionally records the rollout.
Select the policy behavior with `--policy-config`.

```bash
python -m crisp_gym.scripts.deploy_policy \
    --env-config dric_franka_oakw_deploy_umi \
    --policy-config <relative_lerobot_policy | absolute_lerobot_policy> \
    --path outputs/train/<run>/checkpoints/<step>/pretrained_model
```

| flag | meaning |
|---|---|
| `--env-config` | deploy env (must be `rotation_6d` + `use_relative_actions: false`) |
| `--policy-config` | `relative_lerobot_policy` or `absolute_lerobot_policy` |
| `--path` | checkpoint `pretrained_model` dir (prompts if omitted) |
| `--num-inference-steps` | diffusion denoising steps (lower = faster loop) |
| `--n-action-steps` | chunk steps executed before re-planning |
| `--scheduler ddim\|ddpm` | sampler override (use `ddim` + low steps to speed a DDPM checkpoint) |
| `--evaluate` | prompt success/failure per episode, write a CSV |

**Policy configs** (`crisp_gym/config/policy/`):

- `relative_lerobot_policy.yaml` — composes `T_cmd = T_base @ T_rel`. Set
  `state_input` to match training (`relative` for `--no-wrt-start`,
  `relative_wrt_start` for the default).
- `absolute_lerobot_policy.yaml` — same class with `action_repr: absolute`;
  sends the model pose to the CIC directly. Auto-detects "absolute" from
  `action_repr.json` next to the checkpoint.
- `groot_lerobot_policy.yaml` — a GR00T N1.7 checkpoint from the **default**
  training mode. `action_repr: absolute`, because GR00T decodes the action back
  to absolute itself. `auto` is WRONG here: no launcher stamps
  `action_repr.json` for a GR00T run, so it would fall back to relative and
  compose a second time.
- `groot_se3_lerobot_policy.yaml` — a GR00T checkpoint from **cross-embodiment**
  mode (`--se3` / `SE3=1`). `action_repr: relative` and
  `state_input: relative_wrt_start` (set it to `relative` if you trained
  `--no-wrt-start`), because that mode turns GR00T's own action conversion off
  and the UMI wrapper's relative action reaches the wrapper untouched.

All require `device_max_width` (0.085 for the Robotiq 2F-85) and
`reference_width` (0.09) to match the record config's gripper scaling.

> **Gripper convention (both configs):** one convention everywhere — the device
> value, `0=closed / 1=open`. The env observation, the record source
> `gripper.width_normalized`, and the command path all agree, so no inversion
> happens at deploy. Keep `invert_gripper: false`; it exists only for legacy
> datasets whose *action* gripper was stored inverted.

### `check_policy_openloop.py` (GPU PC, no robot)

Open-loop diagnostic that runs on the **training PC**: feeds the policy the
exact training-time observations (via the same `RelativePoseDataset` wrapper +
the policy's `delta_timestamps` window) and compares the predicted action to the
**recorded** action, frame by frame. Answers "did the model learn the task?"
before you touch the robot:

- **low** error → the policy reproduces the demos; a drifting real rollout is a
  deploy problem (images OOD, control rate ≪ training fps, timing).
- **high** error → retrain; no deploy tweak will help.

```bash
python3 check_policy_openloop.py \
    --path outputs/train/<run>/checkpoints/<step>/pretrained_model \
    --repo-id datasets/franka_electricbox/lerobot \
    --episodes 0 1 2 --stride 5 --max-frames 200
```

It expects a local copy of `lerobot_relative_pose.py` in the same folder and is
oriented to the relative pipeline.
