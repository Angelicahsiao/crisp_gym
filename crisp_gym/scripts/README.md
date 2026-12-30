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

Models that also predict point tracks (track dims in the action) add steps before training and
an alignment before deploying: see the flow chart under [Point-track labels](#point-track-labels).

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

## Deployment

### `deploy_policy.py` (robot PC, ROS)

Loads a checkpoint, runs the control loop, optionally records the rollout.
Select the policy behavior with `--policy-config`.

```bash
python -m crisp_gym.scripts.deploy_policy \
    --env-config dric_dual_rscam_franka_deploy_umi \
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

**Chunk smoothness** (every run, no extra model calls): after the verdict, a
table measures the position path of each chunk's executed steps the way the
rollout hesitation check measures an episode: *path* (how fast the target
moves), *progress* (how fast it gets somewhere, over ~1 s windows) and
*reversals* (share of consecutive moves that turn back), predicted next to
recorded, with the reversals split over the start, middle and end of the
chunk. `ZIGZAG` (predicted reversals above 20 %; the Franka demos are at
0–1 %) means the model's own chunks go back and forth, so a rollout's zigzag
starts in the prediction, not in the deploy loop. Run it on the training data
and on a rollout dataset (`--repo-id` at the rollout recording): there,
*recorded* is what the robot was commanded.

**Checkpoints trained with point tracks** (multi_task_dit or GR00T SE3=1 on a
`build_track_dataset.py` copy): the pose table is unchanged (it reads dims 0–8
and the gripper). With `--repo-id` set to the **track copy**, a track section
follows it: per step and per point, the pixel error against the tracker, the
error of "the point stays where it is now" (so err/move reads like the pose
table's), and how often the predicted visibility matches the tracker's.
`--track-sheets DIR` also draws them: one PNG per episode (`--track-sheet-frames`
evenly spread frames, default 8) and one MP4 of all evaluated frames. Solid line
= recorded path, light circles on a dashed line = predicted, ring = where the
point is now, squares = the re-observe step, grey × = a step predicted hidden.

```bash
python3 check_policy_openloop.py \
    --path outputs/train/<run>/checkpoints/<step>/pretrained_model \
    --repo-id datasets/franka_electricbox_tracks/lerobot \
    --episodes 0 1 2 --stride 5 --max-frames 200 \
    --track-sheets outputs/openloop_tracks
```

On a dataset **without** recorded tracks (for example UMI data for a
Franka-trained track model) there is nothing to compare against: the report
says how often the model predicts each point visible, and `--track-sheets`
draws the predicted paths alone, so you can see where the model puts the points
in the new images.

A checkpoint without tracks runs exactly as before; `--track-sheets` is then
ignored with a warning.

**Which parts of the image the model uses** (`--occlusion DIR`, any policy
type, offline, no robot). For `--occlusion-frames` frames per episode (default
4) the script covers one cell of a grid (`--occlusion-grid`, default 8 × 6) at a
time with the frame's mean colour, re-runs the model with the same random seed,
and measures how far the prediction moves:

- **motion** — the predicted gripper path over the executed steps, in mm;
- **points** — for a track model, the predicted point positions, in pixels.

Each frame gets one PNG (the frame, the motion map, the point map) and all maps
go to `occlusion_maps.npz`. Each frame is also run again unchanged ("repeat")
and with another seed ("other seed"): a cell well above "repeat" is a part of
the image the model relies on; a cell below "other seed" moves the prediction
less than the model's own sampling randomness. Cost: grid cells + 3 model runs
per frame.

```bash
python3 check_policy_openloop.py \
    --path outputs/train/<run>/checkpoints/<step>/pretrained_model \
    --repo-id datasets/rollout_franka_groot/lerobot \
    --episodes 0 --stride 5 --max-frames 200 \
    --occlusion outputs/occlusion --occlusion-frames 6
```

### Checking a track model in a new scene

A model trained with point tracks predicts where the points (button, door) are.
If those predictions go wrong in a new scene — a new background, distractors,
lighting, another device — its perception does not carry over, and the actions
are unlikely to. That makes the points a cheap first check before running the
robot. It checks **perception only**: a scene can pass and still fail for
other reasons (a start pose the training data never had, contact, timing).

Record 2–3 short episodes in the new scene (teleoperate an approach to the
button, or use a rollout), then use either route — or both.

**1. The score — no tracker, one command** (`--track-score`, works with or
without recorded tracks):

```bash
python3 check_policy_openloop.py \
    --path outputs/train/<run>/checkpoints/<step>/pretrained_model \
    --repo-id datasets/new_scene/lerobot \
    --episodes 0 1 2 --stride 5 --max-frames 1000 \
    --track-score --track-score-json outputs/scene_checks/new_scene.json \
    --track-sheets outputs/scene_checks/new_scene_sheets
```

Per point it reports:

| measure | what it is | a confused model |
|---|---|---|
| self-consistency | two chunks predicted d frames apart both say where the point is in the **same** image; the distance between them (median and 90th percentile) | disagrees with itself: large |
| seed spread | how far the next-image position moves across `--track-score-seeds` random seeds (on `--track-score-frames` frames) | large |
| vis flips | share of consecutive evaluated frames whose predicted visibility changes | flickers: high (a real appearance/disappearance is one flip) |

Run the **same command on the training data** for the reference: similar
numbers mean the model places the points as steadily as where it was trained.

**2. The tracker route — a measured error** (`scripts/scene_track_check.sh`):
RoboTracker labels the new episodes (starting points carried over from your
clicked reference dataset, no clicking), and the model is compared with it.

```bash
DATASET=/workspace/datasets/new_scene/lerobot \
CKPT=/workspace/team/anglica/outputs/train/<run>/checkpoints/last/pretrained_model \
REF_DATASET=/workspace/datasets/franka_electricbox/lerobot \
REF_QUERIES=/workspace/datasets/franka_electricbox/track_queries.json \
ROBOTRACK=/workspace/team/anglica/robotrack \
    bash scripts/scene_track_check.sh
```

It runs `prefill_track_points.py` → `track_points.py` → `build_track_dataset.py`
→ `check_policy_openloop.py` (with `--track-score`) into `OUT` (default: beside
the dataset folder, `<scene>_scene_check`; never inside it), skipping every step
whose output exists. Look at `OUT/tracks/preview_*.png` first — the comparison
is only as good as the starting points.

**With your own clicks** (a scene the reference's points do not carry over to,
or to be exact): click the scene with `click_track_points.py` (same point names
and order as the model; click one episode by hand, then `prefill_track_points.py`
with that scene as its own reference fills in the rest), and pass the file as
`QUERIES` instead of `REF_DATASET` / `REF_QUERIES` — the pre-fill step is then
skipped:

```bash
DATASET=/workspace/datasets/new_scene/lerobot \
CKPT=/workspace/team/anglica/outputs/train/<run>/checkpoints/last/pretrained_model \
QUERIES=/workspace/datasets/new_scene_scene_check/clicks.json \
ROBOTRACK=/workspace/team/anglica/robotrack \
    bash scripts/scene_track_check.sh
```

The script records which starting points its tracks were made from
(`OUT/starting_points.sha256`). If you re-click, or switch between the
reference and your clicks, it refuses to reuse the old tracks and track copy
and prints the `rm -rf` that clears them — so old and new starting points are
never mixed. Then `OUT/score.json`
holds, per point, the score **and** the error against RoboTracker
(`err_step0_px`: where the model puts the point in the next image; compare with
the training data's, e.g. 7 px for the Franka GR00T model). `OCCLUSION=1` adds
occlusion maps; `DRY_RUN=1` prints the commands; extra arguments go to the
check (e.g. `--num-inference-steps 10`). Needs a GPU (RoboTracker and the model).

**Setting limits.** Keep one `score.json` per scene together with the robot's
result (worked / failed). With a few scenes of each, the numbers that separate
them become your limits. Two reference points so far for the Franka GR00T track
model: its training scene (step-0 error 7 px, actions good) and the UMI data
(59 px, actions failed).

### `align_to_demo.py` — start where the demonstrations did (RoboTracker + keyboard)

A policy trained from one start region does best when it starts where the
demonstrations did, **relative to the object**. This tool shows live, in the
wrist camera, where a demonstration frame's points are now (filled dots) and
where they were in that frame (hollow circles), with the error in pixels and
what the points still have to do ("right 18 px, size ×1.12 (closer), …"). You
jog the arm with the keyboard until they match. Each key press moves the
**Cartesian impedance controller's target** one step in the TCP frame; the arm
moves only on your keys. RoboTracker matches the points with a two-image clip
[demo frame, live frame] in a background thread (its time per match is shown).

1. **Export a target** (workstation, where the dataset and its tracks are).
   `--frame 0` is the start; a frame just before the press lets you align
   later in the task.

```bash
python crisp_gym/scripts/align_to_demo.py export \
    --root /workspace/datasets/franka_electricbox/lerobot \
    --tracks /workspace/datasets/franka_electricbox/tracks \
    --episode 0 --frame 0 --out /workspace/team/anglica/align/franka_ep0_start.npz
```

   Copy the `.npz` to the robot PC (a `.png` preview is written beside it).

2. **Align** (robot PC with a GPU and a robotrack clone). Standalone — the arm
   stays where you leave it:

```bash
python crisp_gym/scripts/align_to_demo.py run --target franka_ep0_start.npz \
    --env-config dric_oakcam_franka_deploy_groot_notactile --robotrack-repo ~/robotrack
```

   Or **before every policy episode** with `deploy_policy_align.py` — a copy of
   `deploy_policy.py` (same options) that opens the alignment view after homing,
   before each episode; Enter in the window starts the episode from the aligned
   pose. (`deploy_policy.py` itself is unchanged: it homes before each episode,
   which would undo an alignment made beforehand.)

```bash
python -m crisp_gym.scripts.deploy_policy_align --env-config ... --policy-config ... --path ... \
    --align-target franka_ep0_start.npz --align-robotrack-repo ~/robotrack \
    --align-log-dir ~/align_logs --align-record-repo-id local/franka_align
```

| key | |
|---|---|
| `w` / `s` | forward / back along TCP +z / −z (the approach axis) |
| `a` / `d`, `r` / `f` | along TCP −y / +y, +x / −x |
| `j` / `l`, `i` / `k`, `u` / `o` | turn about TCP x, y, z |
| `1`–`4` | step 1 mm 0.5° / 2 mm 1° / 5 mm 2° (default) / 10 mm 5° |
| `t` | set the target to where the arm is (after a contact, say) |
| `h`, then `y` | home |
| Enter | log the pose and error (deploy: start the episode) |
| `q`, Esc | quit (deploy: start the episode without further alignment) |

**Recording the alignment** (both optional; in `deploy_policy_align.py` as `--align-log-dir` and
`--align-record-repo-id`):

- `--log-dir DIR` — an analysis log per session in `DIR/<time>[_episode_N]/`:
  `log.jsonl` (one JSON line per event: the session settings and target, every
  tracker update with the points, errors, fit and the measured and commanded
  pose, every key press, saved/dropped episodes, the end), `frames/*.jpg` (the
  camera frames the tracker matched) and `view.mp4` (the window as you saw it).
  Deploy names each folder after its episode number, so the start error can be
  matched with the rollout's result. Read it with
  `pandas.read_json("log.jsonl", lines=True)`.
- `--record-repo-id REPO` — the alignment phase as **LeRobot episodes**, written
  by crisp_gym's own dataset writer (same features and video encoding as the
  rollouts; under `HF_LEROBOT_HOME`, appended if `REPO` exists). The action
  follows the recording contract of the training data (`action[t]` = pose and
  gripper at t+1), sampled at the env's control rate. An episode runs from the
  session start (and from each Enter or homing) and is **kept only when Enter
  confirms the alignment**; quitting or homing drops it.

Safety: one step per press; presses closer than `--min-step-interval` (0.12 s)
are ignored; the target may not run more than `--max-lead-mm` (30) /
`--max-lead-deg` (10) ahead of the measured pose, nor leave `--max-offset-mm`
(300) / `--max-rot-deg` (45) around where the session started; the env's
safety box clips it as well. A wrong match is possible (occlusion, plain
surfaces) — read the points, not only the numbers, and keep the emergency stop
at hand. The window needs a display on the robot PC (OpenCV).

**Without a window** (over ssh, in a container without a display): `run --terminal`,
`deploy_policy_align.py --align-terminal`, or `ALIGN_TERMINAL=1` in the environment.
The same keys are typed in the terminal, without Enter (they are not echoed), and
every second a line says the error per point and where the points must move in the
image; after a jog key it also says what that key did, so the key-to-image mapping
is learned on the spot:

```
[align] error 23 px (button_a 20, button_b 22, frame_a 27) | points must move: right 18 px, down 5 px, size x1.12 (closer), turn 3.0 deg clockwise | after 'a': points moved right 9 px, error 31 -> 23 px
```

With `--log-dir` the view is still written to `view.mp4` for a look afterwards. In
`deploy_policy_align.py` the recording manager's own key reader is paused while
aligning, so a jog key (`r`) is not also taken as a recording command.

## Dataset checks

### `check_dataset_timing.py` (GPU PC or wherever the dataset is; no GPU)

Timing problems the training loader does not notice, in three checks:

| check | episodes | what it looks for |
|---|---|---|
| `stamps` | all, no video decoding | `timestamp` starts at 0 and steps by 1/fps, `frame_index` runs 0..n-1, the episode's stretch of video is as long as its rows |
| `ends` | all (or `--episodes`) | rows at an episode's end showing the **next** episode's image, or no image |
| `lag` | 8 evenly spaced (or `--episodes` / `--all-episodes`) | how many frames the camera is ahead of (+) or behind (−) the pose, for the whole episode and each third; stretches where the image froze while the hand moved |

```bash
python crisp_gym/scripts/check_dataset_timing.py /workspace/datasets/umi_electricbox/lerobot \
    --camera observation.images.oakw_cam

# the lag along chosen episodes, in 6 s windows, with a picture each
python crisp_gym/scripts/check_dataset_timing.py /workspace/datasets/umi_electricbox/lerobot \
    --checks lag --episodes 41 96 69 27 --windows --out /workspace/team/anglica/lag_check
```

- LeRobot writes `timestamp` as `frame_index / fps`, so `stamps` checks the bookkeeping;
  when the frames were really captured is what `lag` measures (or the recorder's
  `--timing-csv-dir`).
- The lag is the shift at which the image change between rows lines up best with the
  pose speed, with `r` = how well. A steady value near 0 everywhere (e.g. +0.5) is a
  constant offset under a frame. It needs the picture to change when the hand moves:
  low `r`, or values jumping back and forth, mean it cannot tell, as in
  umi_electricbox's door-pull phase, where the door moves with the camera. Look at the
  picture (`--out`) before trimming data over a lag.
- `--drop-last N` only changes how many bad end rows are counted as used for training
  (diffusion's `drop_n_last_frames`).
- Exit status 1 when `stamps` or `ends` find a problem; the lag is information only.

### `check_gripper_width.py` (wherever the dataset and the tracks are; no GPU)

Does the recorded gripper width follow the fingers seen by the camera? For a width that
comes from a sensor, such as the distance sensor of a handheld UMI: it shows where the
sensor froze, spiked, jumped or reported late. No calibration, no millimetres, only the
trend; the dataset is only read.

Track one point on each finger first, with the tools of the next section. Click **one**
episode, on its first frame, on a spot that stays in view with the gripper open and closed
(a screw hole is good); `prefill_track_points.py` finds the same two spots in every other
episode, and `track_points.py` takes its output as it is.

```bash
python crisp_gym/scripts/click_track_points.py \
    --root /workspace/datasets/umi_electricbox/lerobot \
    --camera observation.images.oakw_cam --points left_hole right_hole \
    --out /workspace/datasets/umi_electricbox/finger_queries.json

python crisp_gym/scripts/prefill_track_points.py \
    --root /workspace/datasets/umi_electricbox/lerobot \
    --reference-root /workspace/datasets/umi_electricbox/lerobot \
    --reference-queries /workspace/datasets/umi_electricbox/finger_queries.json \
    --robotrack-repo /workspace/team/anglica/robotrack \
    --out /workspace/datasets/umi_electricbox/finger_suggestions.json

python crisp_gym/scripts/track_points.py \
    --root /workspace/datasets/umi_electricbox/lerobot \
    --queries /workspace/datasets/umi_electricbox/finger_suggestions.json \
    --robotrack-repo /workspace/team/anglica/robotrack \
    --out /workspace/datasets/umi_electricbox/finger_tracks --preview 0 1 2

python crisp_gym/scripts/check_gripper_width.py \
    --root /workspace/datasets/umi_electricbox/lerobot \
    --tracks /workspace/datasets/umi_electricbox/finger_tracks \
    --out /workspace/datasets/umi_electricbox/gripper_check
```

- `episode_NNNNNN.png`: the sensor and the finger distance on one scale; frames where they
  differ are shaded red.
- `all_episodes.png`: sensor against finger distance, every frame. A healthy sensor gives
  one rising band. Look at it too: a fault that is the same in every episode is taken
  as normal and is only visible here.
- `summary.csv` and the terminal: per episode the correlation `r`, the `lag` in frames
  (+ = the sensor is late), the frames that differ, and `ok` or `CHECK` with the reason.
- `CHECK` means the two disagree, not that the sensor is the wrong one: look at those
  frames in the tracking preview first (`track_points.py ... --episodes 7 50 --preview 7 50`
  draws them). Where a point sits on the wrong spot, or was not found ("tracked in only
  0%"), click that episode yourself into `finger_queries.json` and track it again from
  there: `--queries .../finger_queries.json --episodes 7 --overwrite`.
- `--gripper COLUMN` when the width is not in `observation.state.gripper` or named in
  `observation.state`; `--points A B` when the tracks hold more than two points;
  `--tolerance` (default 0.1 of the sensor's range) and `--slack` (default 2 frames) set
  how much difference is allowed.
- Exit status 1 when an episode needs a look. Keep it in one folder with
  `check_dataset_timing.py`, whose helpers it uses.

## Point-track labels

![Point-track pipeline: from demonstrations to an aligned deploy](../../docs/diagrams/track_pipeline.png)

The order of the scripts below, and the files passed between them. Source:
[`docs/diagrams/track_pipeline.drawio`](../../docs/diagrams/track_pipeline.drawio); open it in
draw.io (app.diagrams.net, or the draw.io extension of VS Code), and after an edit export it
as PNG over `track_pipeline.png`.

### `click_track_points.py` (GPU PC, where the dataset is)

Records, for every episode, where a fixed set of named points is (for example
two on the button and two on the door) and on which frame. These are the
query points a point tracker such as RoboTracker follows; the tracker itself
does not find objects. The tool serves a page on the GPU machine; open it from
your own computer through an SSH tunnel (forward port 8899).

```bash
python crisp_gym/scripts/click_track_points.py \
    --root /workspace/datasets/umi_electricbox/lerobot \
    --camera observation.images.oakw_cam \
    --points button_a button_b door_a door_b \
    --out /workspace/datasets/umi_electricbox/track_queries.json
```

Click each point (X = not visible in this episode), Enter saves and opens the
next unlabelled episode; arrow keys step frames. Each saved episode is written
to `--out` at once, and a restart continues where you stopped. The output
format is in the script's docstring. It needs lerobot (to decode the video)
and reuses `check_policy_openloop.py`'s episode lookup, so keep both scripts
in the same folder.

### `prefill_track_points.py` (GPU PC, CUDA) — optional, before clicking

Carries one clicked episode's points into every episode of a dataset (the
reference may be from another dataset of the same task, e.g. the UMI clicks
for a robot dataset). Each suggestion comes from RoboTracker on a two-image
clip [reference frame, episode frame 0]; a point the tracker does not find
(visibility < 0.6) gets no suggestion.

```bash
python crisp_gym/scripts/prefill_track_points.py \
    --root /workspace/datasets/franka_electricbox/lerobot \
    --reference-root /workspace/datasets/umi_electricbox/lerobot \
    --reference-queries /workspace/datasets/umi_electricbox/track_queries.json \
    --reference-episode 0 \
    --robotrack-repo /workspace/team/anglica/robotrack \
    --out /workspace/datasets/franka_electricbox/track_suggestions.json
```

Then add `--suggestions /workspace/datasets/franka_electricbox/track_suggestions.json`
to `click_track_points.py`: unsaved episodes open with the suggested points
placed (dashed, "?"). Enter accepts them; "redo" next to a point re-clicks it.

### `track_points.py` (GPU PC, CUDA)

Runs RoboTracker from the clicks and writes, per episode, every point's
position and visibility in every frame (`episode_NNNNNN.npz`), a
`summary.csv` (share of frames visible after the click, suspicious jumps),
and MP4 + PNG previews for the episodes given to `--preview`. It does not
change the dataset. Needs a CUDA GPU and a robotrack clone; the weights
download on first use.

```bash
python crisp_gym/scripts/track_points.py \
    --root /workspace/datasets/umi_electricbox/lerobot \
    --queries /workspace/datasets/umi_electricbox/track_queries.json \
    --robotrack-repo /workspace/team/anglica/robotrack \
    --out /workspace/datasets/umi_electricbox/tracks \
    --preview 0 10 40
```

Look at the previews and the flagged episodes before building anything on the
tracks. A rerun skips episodes already tracked (`--overwrite` to redo them).

**Long episodes** (rollouts of minutes): RoboTracker keeps the whole tracked
stretch on the GPU, so a long episode can run out of memory (about 1500 frames fit
in 32 GB). `--max-frames N` tracks only the first N frames of each episode and
stores the rest as untracked (`tracked_frames` in the `.npz` and in `summary.csv`).
`build_track_dataset.py` records it in the copy's stamp and warns; the open-loop
check then evaluates only frames whose action chunk stays inside the tracked
stretch. Use it for a scene check, not for a training copy. In
`scripts/scene_track_check.sh` the same is `TRACK_FRAMES=N`; long rollouts also need
a larger `MAX_FRAMES` (a total over all episodes) or `STRIDE`.

### `build_track_dataset.py` (GPU PC) — step 3: the training copy

Writes a NEW dataset (the source is not changed) whose action is
`[pose 9, (x, y, visible) per point, gripper]`, with the track values
normalized to the image (`x / (W-1)`, `y / (H-1)`), shifted one row like the
pose, and held at the last visible position while a point is hidden. It also
hides a point for a few frames around each flagged jump, and where two points
on one object (`button_a`/`button_b`) suddenly change their distance. Videos
are copied unchanged; statistics are recomputed; `meta/track_targets.json`
describes the layout.

```bash
python crisp_gym/scripts/build_track_dataset.py \
    --root /workspace/datasets/franka_electricbox/lerobot \
    --tracks /workspace/datasets/franka_electricbox/tracks \
    --queries /workspace/datasets/franka_electricbox/track_queries.json \
    --out /workspace/datasets/franka_electricbox_tracks/lerobot
```

`--points` keeps only some of the tracked points, in the order given. A
button-only copy from tracks that also have the frame (or door) points:

```bash
python crisp_gym/scripts/build_track_dataset.py \
    --root /workspace/datasets/franka_electricbox/lerobot \
    --tracks /workspace/datasets/franka_electricbox/tracks \
    --queries /workspace/datasets/franka_electricbox/track_queries.json \
    --points button_a button_b \
    --out /workspace/datasets/franka_electricbox_tracks_2pt/lerobot
```

The action is then 9 + 3·2 + 1 = 16 values. No re-tracking is needed:
RoboTracker follows every point on its own, so the kept tracks are the ones
those points would get if tracked alone. The rigidity check still pairs
`button_a`/`button_b`; a `--rigid-groups` entry must name kept points. For a
scene check of such a model (`scene_track_check.sh`), give clicks with the same
two points (`REF_QUERIES`/`QUERIES`): the scene copy must have the model's points.

On the training server, `scripts/train_tracks_server.sh` does this build and
then the training in one go, through `train_multi_task_dit_server.sh` (copy
both beside the crisp_gym clone; only `DATASET` is required):

```bash
DATASET=/workspace/datasets/franka_electricbox/lerobot ./train_tracks_server.sh
```

Or train on it with `lerobot_relative_pose.py` directly (`--dataset.root` = the
new folder, `--policy.type=multi_task_dit`). For a dataset with
`meta/track_targets.json`, and only then, the multi_task_dit loss weights the
track dims by `--track-loss-weight` (default 0.25; pose and gripper keep 1)
and leaves hidden points' positions out; `--no-track-loss-patch` weights every
dim equally instead. Any other dataset trains exactly as before. Deployment
is unchanged: the pose is read from dims 0–8 and the gripper from the last.

GR00T N1.7 trains on the same copy, in `SE3=1` mode only
(`train_groot_server.sh`: `SE3=1 DATASET=... TRACK_LOSS_WEIGHT=0.25`;
`train_groot.sh`: `--se3 --track-loss-weight 0.25`). GR00T's own relative mode
pairs each action dim with the state dim at the same index, which the track
dims do not have, so both scripts refuse a track dataset without SE3. In SE3
mode the wrapper recomputes GR00T's loss from the element-wise error its
action head returns, with the same weights and hidden-point mask. Compare
against SE3 on the source dataset, not against GR00T's default mode. For image
augmentation use `AUGMENT=noaffine` (`--augment noaffine`): colour and
sharpness jitter only, as in `train_multi_task_dit_server.sh`; `all` adds a
random rotate/shift that moves the image but not the track targets.

![Training with point tracks (GR00T), the short version](../../docs/diagrams/track_groot_simple.png)

The short version, with sample frames: the clicked points, RoboTracker's tracks, the 22-value action,
GR00T's normalization and settings, and what the robot uses. Source:
[`docs/diagrams/track_groot_simple.drawio`](../../docs/diagrams/track_groot_simple.drawio) (the pictures
are embedded in it). The full version, with the training internals:

![How point tracks get into GR00T: an extra output, not an input](../../docs/diagrams/track_groot_model.png)

How the track values travel through GR00T N1.7. The points are never an
input: the model gets the same image, task text and state as without tracks,
and the tracks only lengthen the action chunk it learns to predict (22 values
per step for 4 points instead of 10). At deploy the extra dims are predicted
and dropped; only the open-loop check reads them. Source:
[`docs/diagrams/track_groot_model.drawio`](../../docs/diagrams/track_groot_model.drawio)
(edit and export as for the pipeline chart above).

## Object targets (SAM3): where the target is, and a close-up of it

Object-centric conditioning in the sense of SlotFlow (arXiv 2609.24155): the
policy is *given* each target's image position and a crop around one target,
found by SAM3 from a text prompt, instead of having to find the target in the
whole frame among distractors. Built for policies that read `observation.state`
directly and take several cameras (multi_task_dit). Three steps, one shared
module (`object_targets.py`), so the dataset copy and the robot compute the same
values.

### `segment_objects.py` (GPU PC) — step 1: SAM3 on every frame, with previews

```bash
python crisp_gym/scripts/segment_objects.py \
    --root /workspace/datasets/franka_electricbox/lerobot \
    --targets button="red button" handle="door handle" \
    --crop-target button \
    --out /workspace/datasets/franka_electricbox/objects \
    --episodes 0 24 48 --preview 0 24 48
```

Per frame and target SAM3's best instance above `--threshold` (0.5): mask, box,
score. Writes `episode_*.npz` (score, box, centre, area per frame and target),
`summary.csv` (share of frames found, mean score, jumps) and, for `--preview`
episodes, `preview_episode_*.png` (8 frames) and `.mp4` (all frames): each
target's mask, box, centre and score ("not found" when SAM3 has none), the crop
box as white dashes, and beside each frame the crop the policy will be given.
Try prompts on a few episodes first, then run without `--episodes` (finished
episodes are kept; a different set of targets, camera or threshold into the same
`--out` is refused).

When a prompt also lands on a look-alike (on the electric box, "red button"
picks the emergency stop on the side once the door opens), name the look-alike
with `--distractors estop="emergency stop button"`. SAM3 is asked for it too,
and a target instance lying mostly inside a higher-scoring distractor instance
is skipped: the target's next-best instance is taken, or none. Distractors add
no state values; previews show them as thin grey dashed boxes ("not estop"),
`summary.csv` as `estop (distractor)` rows, and the deploy worker asks the same
prompts (one more SAM3 prompt per frame).

A distractor only helps where SAM3 recognizes the look-alike; seen edge-on, the
emergency stop is just a red knob and is not found as one. The sturdier rule
ties a target to the part it sits on: `--inside button="white latch"` counts a
"red button" instance only when it lies mostly inside a "white latch" instance
(grown by `--inside-margin`, default 0.25 of its size, on each side). No latch
in the frame means no button, so the button's found share can only drop by the
frames where the latch is missed. Several `--inside` prompts for one target
accept any of them. Previews show the container as a light-blue dashed box
("in white latch"), `summary.csv` adds `white latch (container)` rows, and the
deploy worker asks the same prompts.

Needs SAM3 in the Python that has lerobot, a GPU, and the gated checkpoint
(request access on huggingface.co/facebook/sam3, then `hf auth login`). Install
SAM3 **without its dependencies**: its package pins `numpy<2`, and a plain
`pip install -e sam3` downgrades the numpy lerobot 0.6.1 needs (`>=2.0`), which
breaks scipy and every lerobot import (`module 'numpy' has no attribute 'long'`):

```bash
git clone https://github.com/facebookresearch/sam3
pip install --no-deps -e sam3
pip install 'timm>=1.0.17' ftfy==6.1.1 regex iopath pycocotools
```

The script stops with this fix when it finds numpy older than 2. `--sam3-checkpoint PATH` uses local weights, `--sam3-version
sam3.1` the newer ones. The first episode logs the time per frame and an
estimate for the whole run.

### `build_object_dataset.py` (GPU PC) — step 2: the training copy

```bash
python crisp_gym/scripts/build_object_dataset.py \
    --root /workspace/datasets/franka_electricbox/lerobot \
    --objects /workspace/datasets/franka_electricbox/objects \
    --out /workspace/datasets/franka_electricbox_objects/lerobot
```

The copy keeps every column and video and adds:

| Key | Content |
| --- | --- |
| `observation.state.objects` | per target `x / (W-1)`, `y / (H-1)` of the mask centre and `visible`; `(0.5, 0.5, 0)` in a frame where SAM3 found nothing |
| `observation.state` | the same values appended at its end; the relative-pose wrapper passes them through and appends wrt-start after them |
| `observation.images.<camera>_crop` | a crop with the camera's aspect ratio around the crop target (box grown by 50 % each side, at least 25 % of the width; a centred half-width crop when not found), resized to the camera resolution, as a normal video stream |

Statistics (stats.json and per episode) are updated; `meta/object_targets.json`
describes the layout. The crop settings come from the detections' `objects.json`,
so the crop in the copy is the one in the previews. Every episode needs complete
detections (no `--max-frames`). Folders outside `data/`, `meta/`, `videos/`
(e.g. `tactile_raw`) are not copied.

### Train and deploy

Train on the copy as on any dataset (e.g. `train_multi_task_dit_server.sh` with
`DATASET=` the copy): multi_task_dit sees the wrist image and the crop as two
cameras and the objects block inside `observation.state`. The training wrapper
copies `object_targets.json` into the checkpoint's `pose_repr.json`.

At deploy nothing needs configuring: the inference worker (`relative_lerobot_policy`,
also behind `policy_server.py`) reads that record, loads the same SAM3 weights,
and for every window it sends to the policy runs SAM3 on each frame, appends the
objects block to `observation.state` before wrt-start (as in training) and adds
the crop camera. The first inference logs the values and the SAM3 time. SAM3
must be installed where the worker runs. A checkpoint path from the GPU PC that
does not exist on the robot PC: copy the weights and set
`CRISP_SAM3_CHECKPOINT=/path/to/them`. With `n_obs_steps = 2` each inference runs
SAM3 on two frames, so the pause before each chunk grows by about two SAM3 calls.

## Fixed crops: a close-up of each fingertip, no detection

During contact the useful view is where the fingers touch the object, and the
fingertips hide what is under them (SAM3 loses the latch button there). A
wrist camera sees each fingertip at nearly the same pixels in every frame, so a
fixed region per fingertip is a close-up of whatever that finger touches, with
nothing to detect. `build_fixed_crop_dataset.py` adds one camera per region;
multi_task_dit then sees the full wrist image and each close-up.

### 1. Choose the regions (previews only; nothing is written to a dataset)

```bash
python crisp_gym/scripts/build_fixed_crop_dataset.py \
    --root /workspace/datasets/franka_electricbox/lerobot \
    --crops left_tip=0.25,0.55,0.50,1.0 right_tip=0.45,0.55,0.70,1.0 \
    --preview 0 24 48 \
    --preview-dir /workspace/datasets/franka_electricbox/fixed_crop_preview
```

Boxes are fractions of the image, `NAME=x0,y0,x1,y1`, (0, 0) the top-left
corner. `preview_episode_*.png` shows 8 frames with a 10 % grid to read the
fractions off, the boxes, and each crop beside the frame; the `.mp4` shows every
frame. Check that each fingertip stays inside its box when the gripper opens
and closes, and that the box also covers what the finger touches. Each crop is
resized to the camera resolution (all cameras of a policy share one shape); a
box with the camera's aspect ratio (4:3 in pixels for 640x480) is not
stretched.

### 2. Build the copy and train

```bash
python crisp_gym/scripts/build_fixed_crop_dataset.py \
    --root /workspace/datasets/franka_electricbox/lerobot \
    --crops left_tip=0.25,0.55,0.50,1.0 right_tip=0.45,0.55,0.70,1.0 \
    --out /workspace/datasets/franka_electricbox_tips/lerobot
```

| Key | Content |
| --- | --- |
| `observation.images.<camera>_<name>` | that region of every frame, resized to the camera resolution, encoded like the source camera |

Everything else is the source dataset unchanged (state included). Statistics
and video metadata are updated; `meta/fixed_crops.json` records the boxes and
the training wrapper copies it into the checkpoint's `pose_repr.json`. Folders
outside `data/`, `meta/`, `videos/` (e.g. `tactile_raw`) are not copied.

### Deploy

Nothing to configure and no new model: the inference worker reads the record
and cuts the same pixel regions from each frame it feeds the policy (the first
inference logs `CHECK first fixed crops`). The robot provides only the original
camera; the client does not expect the crop cameras, and `policy_server.py`
leaves them (and SAM3's object values) out of the contract a client must meet.
The boxes are fractions, so they also fit a camera of another resolution, but
the fingertips must be where they were in training: same camera mount and
gripper.

The SAM3 copy and this one compose: build the fingertip copy, then run
`build_object_dataset.py --root` on it to get both.

## Start poses: does a failing start lie outside the demonstrations?

`check_start_poses.py` maps where each episode starts (its first `observation.state`
pose: x, y, z and rot6d, absolute in the base frame) and checks other starts
against that range: another dataset recorded on the same robot (rollouts), or
positions read off the robot where it failed.

```bash
python crisp_gym/scripts/check_start_poses.py \
    --root /workspace/datasets/franka_electricbox/lerobot \
    --compare rollouts=/workspace/datasets/franka_electricbox_rollouts/lerobot \
    --mark fail1=0.452,0.105,0.312 \
    --out /workspace/datasets/franka_electricbox/start_poses.png
```

It prints the spread of the training starts (per axis, in mm; orientation as
tilt about the mean start's tool x and y and spin about its tool z, in
degrees), the typical gap between neighbouring starts, and for each compared
start or mark its nearest training start and the axes on which it lies outside
the training range. The PNG shows top and side views of the positions with the
outline of the training starts, and the orientations; `start_poses.csv` has
one row per start. A failing start outside the range is a data-coverage
problem: record demonstrations from around it. Failing starts inside it point
elsewhere (perception, distractors, timing). Only compare datasets recorded in
the same base frame (not Franka against UR). Needs pandas/pyarrow, numpy,
scipy, matplotlib; not lerobot.
