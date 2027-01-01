# Usage Guide — Recording, Post-Processing, Training, Deployment

Step-by-step guides for every supported workflow. Read `HANDOFF.md` first for
the data conventions (rot6d, absolute-on-disk / relative-at-train). All
commands run inside the ROS 2 container/environment unless noted otherwise.

Contents:
1. [Record with the UMI handheld gripper (OptiTrack)](#1-record-with-the-umi-handheld-gripper-optitrack)
2. [Record with a robot arm + leader teleop (UMI contract)](#2-record-with-a-robot-arm--leader-teleop-umi-contract)
3. [Record with a FACTR leader arm (joint teleop, UMI contract)](#3-record-with-a-factr-leader-arm-joint-teleop-umi-contract)
4. [Classic teleop recording (delta-pose commands)](#4-classic-teleop-recording-delta-pose-commands)
5. [Record all robot states (full-state recording)](#5-record-all-robot-states-full-state-recording)
6. [Post-process: align and merge datasets](#6-post-process-align-and-merge-datasets)
7. [Post-process: promote extra states to policy inputs](#7-post-process-promote-extra-states-to-policy-inputs)
8. [Train (UMI-style relative pose)](#8-train-umi-style-relative-pose)
9. [Deploy a trained policy](#9-deploy-a-trained-policy)
10. [Write your own record config](#10-write-your-own-record-config)
11. [Migrate legacy Euler + delta-command data to rot6d](#11-migrate-legacy-euler--delta-command-data-to-rot6d)
12. [Diagnose a dropped control rate (loop timing)](#12-diagnose-a-dropped-control-rate-loop-timing)
13. [Recording at high resolution without stalling teleop](#13-recording-at-high-resolution-without-stalling-teleop)
14. [Audit the command-minus-measured residual (contact / tactile work)](#14-audit-the-command-minus-measured-residual-contact--tactile-work)
15. [Simulated press-button data (MuJoCo, no robot)](#15-simulated-press-button-data-mujoco-no-robot)

The keyboard recording manager is the same everywhere:
**r** start/stop episode · **s** save episode · **d** delete episode · **q** quit
(type the key, then **ENTER** — plain stdin, no extra key-capture dependency).

---

## 1. Record with the UMI handheld gripper (OptiTrack)

No robot required. Pose comes from OptiTrack, gripper width from a ROS 2 topic.

**Prerequisites**
- OptiTrack streaming via `mocap4ros2_optitrack`, plus a relay node publishing
  the rigid body as `geometry_msgs/PoseStamped` on `/optitrack/umi_gripper/pose`
  (RigidBodies → PoseStamped relay is outside this repo).
- Gripper width in meters as `std_msgs/Float32` on `/umi/gripper_width`.
- Wrist camera publishing (name `primary` in the env config).
- In Motive, define the rigid body so its axes match the robot TCP convention
  (z = approach through fingertips, y = jaw axis) or set `tx_body_tcp` in
  `crisp_gym/config/envs/umi_handheld.yaml`. This transform does NOT cancel in
  training — see HANDOFF.md §1.4.

**Run**
```bash
python crisp_gym/scripts/record_umi_handheld.py \
    --repo-id my_org/umi_handheld_demo \
    --tasks "pick the lego block" \
    --num-episodes 50 --fps 15
```
Uses `config/envs/umi_handheld.yaml` (env: topics, transforms, rot6d) and
`config/recording/umi_handheld_record.yaml` (data contract) by default;
override with `--env-config` / `--record-config`.

**Output**: LeRobot dataset; obs = absolute 9D rot6d TCP pose + gripper +
image; action = 10D absolute measured pose[t+1] + gripper. The contract is
stamped to `meta/record_config.json`.

**Sanity check after one episode**
```python
import pandas as pd, numpy as np
a = np.array(pd.read_parquet(".../episode_000000.parquet")["action"].iloc[0])
assert a.shape == (10,)
r1, r2 = a[3:6], a[6:9]      # rot6d rows: unit norm, orthogonal
print(np.linalg.norm(r1), np.linalg.norm(r2), np.dot(r1, r2))
```

---

## 2. Record with a robot arm + leader teleop (UMI contract)

The leader arm drives the follower; the dataset stores the follower's
**measured** TCP pose (action = pose[t+1]) — byte-compatible with handheld data.

**Prerequisites**
- Robot bringup with `cartesian_impedance_controller` and
  `joint_trajectory_controller` loaded (any crisp_controllers bringup).
- Wrist-mounted camera comparable to the handheld GoPro (same key `primary`).
- Set `device_max_width` in `config/recording/umi_robot_record.yaml` to YOUR
  gripper (0.140 Robotiq 2F-140, 0.08 Franka Hand).
- UR only: `URConfig.target_frame` defaults to `tool0` (the flange). Override
  it to a fingertip TCP frame, or absorb the offset into the handheld's
  `tx_body_tcp` — see the note in `config/envs/ur7e_robotiq.yaml`.

**Run**
```bash
python crisp_gym/scripts/record_lerobot_format_leader_follower.py \
    --record-config crisp_gym/config/recording/umi_robot_record.yaml \
    --follower-config <your_env> --follower-namespace <ns> \
    --leader-config <leader> --leader-namespace <ns> \
    --repo-id my_org/umi_robot_demo --fps 15
```
`--fps` must equal the record config's `rate_hz` (both 15 by default).

---

## 3. Record with a FACTR leader arm (joint teleop, UMI contract)

FACTR drives the follower in joint space; the dataset still stores measured
TCP poses (the FACTR stream itself is never recorded).

**Prerequisites**: UR bringup with Robotiq attached; FACTR node publishing
`/factr_teleop/{name}/cmd_arm_pos` and `/factr_teleop/{name}/cmd_gripper_pos`.

**Run**
```bash
python crisp_gym/scripts/record_lerobot_format_leader_follower.py \
    --use-factr --factr-name right --joint-control \
    --follower-config ur7e_robotiq \
    --record-config crisp_gym/config/recording/umi_robot_record.yaml \
    --repo-id my_org/umi_ur7e_factr --fps 15
```
`--use-factr` requires `--joint-control` and `--record-config`. Note the
teleop runs at the recording rate (15 Hz), slightly laggier than the 50 Hz
live example (`examples/09_factr_ur7e_teleop.py`).

**Homing between episodes.** The follower homes after every episode. The pose
is resolved per robot, in this order:

1. `named_home_configs` in the env YAML — the consistent way to define the
   named poses for YOUR robot, e.g. for the UR7e:
   ```yaml
   named_home_configs:
     close_to_table: [...]   # 6 joint values, radians
     open_pose:      [...]
   ```
2. the legacy Franka `HomeConfig` enum poses — used only when the joint count
   matches (i.e. 7-joint arms);
3. the robot's own `home_config` from the crisp_py robot config.

A wrong-size pose now raises immediately. (Previously the 7-joint Franka pose
was sent to the 6-joint UR and silently rejected — the robot never homed.)

**FACTR leader follow mode.** Homing is coordinated with a single topic:

```
/factr_teleop/{name}/follow_mode   std_msgs/Bool
```

In follow mode the leader TRACKS the follower instead of commanding it. The
recorder publishes `true` after each episode (and at shutdown), while the
follower homes; the leader follows it there, so both arms converge on the same
configuration without crisp_gym having to send the pose. `false` is published
when the next episode starts and teleoperation resumes.

| when | published |
|---|---|
| episode ends / shutdown (`on_end`) | `data: true` |
| next episode starts (`on_start`) | `data: false` |

This matters because `--home-config-noise` randomizes the follower's home every
episode — having the leader follow removes the need to communicate that pose at
all.

It is only a MESSAGE: the FACTR leader node must subscribe and implement the
mode switch itself. If it doesn't subscribe, a warning is logged and the leader
stays as it is. Example subscriber:

```python
node.create_subscription(
    Bool, f"/factr_teleop/{name}/follow_mode",
    lambda msg: factr.set_follow_mode(msg.data), 10)
```

Test it by hand with:

```bash
ros2 topic pub --once /factr_teleop/right/follow_mode std_msgs/msg/Bool "{data: true}"
```

No state is latched on the crisp_gym side — nothing is published unless
`set_follow_mode()` is called, so a FACTR node that starts late will not see a
retained value and should default to follow mode off.

---

## 4. Classic teleop recording (delta-pose commands)

The original crisp_gym behavior: action = the delta command sent to the robot.
**NOT mixable** with UMI-contract datasets (the alignment script will refuse).

```bash
python crisp_gym/scripts/record_lerobot_format_leader_follower.py \
    --follower-config <env> --leader-config <leader> \
    --repo-id my_org/classic_demo --fps 15
    # no --record-config = legacy path; or pass
    # config/recording/teleop_classic_record.yaml to stamp the contract
```

Already have data recorded this way (Euler pose + delta-command action) and
want to train the UMI rot6d + relative policy on it? Convert it once with the
migration script in [§11](#11-migrate-legacy-euler--delta-command-data-to-rot6d).

---

## 5. Record all robot states (full-state recording)

Same UMI contract plus joint positions/velocities/efforts, target pose and raw
gripper — saved as `extra.*` columns that policies ignore (LeRobot treats every
`observation.*` key as a policy input, so extras deliberately live outside
that prefix).

```bash
python crisp_gym/scripts/record_lerobot_format_leader_follower.py \
    --record-config crisp_gym/config/recording/umi_robot_full_record.yaml \
    ... (as in usage 2 or 3)
```
Adjust the joint `shape:` entries (6 = UR, 7 = Franka) and `device_max_width`
in `umi_robot_full_record.yaml`. Joint efforts need `has_effort_feedback: true`
in the robot config.

Recommended default for robot recording: storage is cheap, re-recording isn't.

**External joint effort (contact signal).** Gravity-free joint effort
(`tau_ext = tau_measured - g(q)`) is estimated ROBOT-SIDE by the
`external_effort_node` in `crisp_controllers_robot_demos` (it needs Pinocchio;
crisp_gym does not, which keeps its dependency stack clean). Run it and record
its topic as a plain sensor:

```bash
# on the robot:
ros2 launch crisp_controllers_robot_demos external_effort.launch.py \
    joint_names:="['shoulder_pan_joint','shoulder_lift_joint','elbow_joint',\
'wrist_1_joint','wrist_2_joint','wrist_3_joint']"
```
Add a matching sensor to the env config and record it as an extra:
```yaml
# env config sensor_configs:
- sensor_type: "float32_array"
  name: "ext_effort"
  shape: [6]
  data_topic: "/external_joint_effort"
```
then use `config/recording/umi_robot_ext_effort_record.yaml` (which pulls it via
`source: robot.sensor`, `name: ext_effort`). This is the JOINT-space signal,
complementary to the Cartesian `/force_torque_sensor_broadcaster` wrench.

### Streamed teleop (phone / VR) with full-state recording

`--use-streamed-teleop` replaces the leader **arm** with a pose stream, so you
can drive the follower from a phone or VR controller and still record the full
UMI contract plus the `extra.*` columns above:

```bash
python crisp_gym/scripts/record_lerobot_format_leader_follower.py \
    --record-config crisp_gym/config/recording/umi_robot_full_record.yaml \
    --follower-config <your_env> --follower-namespace <ns> \
    --use-streamed-teleop \
    --repo-id my_org/umi_stream_full --fps 15
```

**No leader flags.** `--leader-config` and `--leader-namespace` are skipped —
the script only prompts for them when neither `--use-streamed-teleop` nor
`--use-factr` is set. Passing them does nothing.

**Two topics**, subscribed with sensor-data QoS. The script constructs the
streamer with no namespace, so there is no prefix:

| topic | type | meaning |
|---|---|---|
| `/phone_pose` | `geometry_msgs/PoseStamped` | the leader pose |
| `/phone_gripper` | `std_msgs/Float32` | gripper command, device convention (0 = closed, 1 = open) |

**Cartesian control only.** The script raises

```
ValueError: Streamed teleop is only compatible with Cartesian control.
            Please disable joint control.
```

if the env's control type is anything else — checked before recording starts,
not mid-episode.

**It drives on deltas.** `make_streamer_drive_fn` commands
`pose[t] - pose[t-1]` from the stream each tick, plus the raw gripper value. It
returns `None` until two poses have arrived, so the first ticks after start are
no-ops while it seeds — if the arm does not move at all, check the stream is
actually publishing (`ros2 topic hz /phone_pose`) before suspecting the env.

What lands in the dataset is unchanged by the driving mode: the follower's
**measured** TCP pose, exactly as in §2 and §3. The stream itself is never
recorded. The flag combines with any record config — `umi_robot_full_record.yaml`
here for the full-state extras, `umi_robot_record.yaml` for the plain UMI
contract.

---

## 6. Post-process: align and merge datasets

Merging datasets that were not recorded identically takes three steps.
LeRobot's `aggregate_datasets` applies four independent compatibility gates and
stops at the first one that fails — and two of them fail LATE, one only in
`finalize_aggregation` after every video has already been copied. Work through
the steps in order and re-check between them.

Runs on any machine with lerobot: `pip install crisp_gym[postprocess]`
(pandas + pyarrow). Neither script needs ROS, and neither needs crisp_gym
installed — running them straight out of a checkout works.

### What blocks a merge, and what fixes it

| gate | where it fires | fixed by |
|---|---|---|
| `fps`, `robot_type` | `validate_all_metadata`, before a single feature is read | `--robot-type` (§6.1) |
| feature key set, dtype, shape (incl. the `video_info` block) | `features_equal_for_merge` | the align script (§6.1) |
| video codec / pix_fmt / size / fps | `features_equal_for_merge`, then `concatenate_video_files` — which concatenates by STREAM COPY, so the codecs must already match | `reencode_dataset_videos.py` (§6.2) |
| statistics shapes | `aggregate_stats` inside `finalize_aggregation` — the LAST step of the merge | the align script (§6.1) |

Check at any point with:

```bash
python crisp_gym/scripts/reencode_dataset_videos.py --inspect \
    --repo-id <dataset A> --repo-id <dataset B>
```

`--inspect` walks the first three gates in the order lerobot applies them and
names every blocker in one pass, rather than revealing the next only after you
have fixed the previous. It accepts a repo id or an absolute path. It does NOT
simulate the statistics gate.

### 6.1 Align the schemas

Makes datasets schema-identical: verifies the stamped record contracts, then
drops every column that is not common to all of them. Originals are never
modified — each dataset gets an `_aligned` copy.

```bash
python crisp_gym/scripts/postprocess_align_datasets.py \
    --datasets ~/.cache/huggingface/lerobot/my_org/umi_ur7e_full \
               ~/.cache/huggingface/lerobot/my_org/umi_handheld_demo \
    [--dry-run]
# -> umi_ur7e_full_aligned + umi_handheld_demo_aligned (extra.* stripped)
```

A column is dropped when it is missing from some dataset **or** when its
dtype/shape differs across them. The second case is why a 6-DOF UR and a 7-DOF
Franka can be mixed at all: `extra.joints` exists on both but at `(6,)` and
`(7,)`, and LeRobot compares whole feature dicts. Padding one to the other
would fabricate data, so both are dropped. Everything the policy actually
consumes — `action`, `observation.state`, `observation.state.cartesian`,
gripper, images — is arm-agnostic under the UMI contract and survives.

Dropping a column also removes its statistics, from `meta/stats.json` **and**
from the `stats/<key>/<stat>` columns in `meta/episodes/*.parquet`. Leaving
them behind is what makes `aggregate_stats` die with "all input arrays must
have the same shape" at the very end of a merge.

| flag | when you need it |
|---|---|
| `--robot-type LABEL` | Mixing two arms. `validate_all_metadata` requires an identical `robot_type` and refuses before reading any feature, so give them one shared label (e.g. `ur+franka`). The original is kept per-dataset in `record_config.json` as `source_robot_type`. |
| `--skip-contract-check` | A dataset has no `meta/record_config.json`. LeRobot's own `aggregate_datasets` writes only `info.json`, `tasks.parquet`, `stats.json` and the episodes parquet, so **a dataset produced by an earlier merge has had its crisp_gym contract stripped**. The flag allows it and warns exactly what went unverified — the action semantics (definition, lookahead, rotation representation) live only in that file. Only use it when you know the datasets share a record config; restoring the file from a source dataset is the honest fix. |
| `--rescale-gripper OLD NEW` | Gripper recorded against the wrong reference width (e.g. `0.08 0.09`). |
| `--dry-run` | Report what would change and write nothing. Always worth one pass — the real run copies the datasets in full, videos included. |

### 6.2 Make the video codecs match

`aggregate_datasets` concatenates videos by **stream copy**, so a dataset
recorded as av1 cannot merge with one recorded as h264 no matter what the
metadata says. Re-encode one side to match the other:

```bash
python crisp_gym/scripts/reencode_dataset_videos.py \
    --repo-id     <the odd one out>_aligned \
    --match       <the reference dataset>_aligned \
    --output-root <somewhere>_aligned_h264 \
    --vcodec h264_nvenc --crf 21
```

`--match` copies the codec AND pix_fmt from the reference so the two cannot
disagree; an explicit `--vcodec` overrides only the codec, which is how you get
NVENC instead of software libx264. NVENC output reads back as `h264` — the
canonical *decoder* name is what lands in the metadata.

LeRobot has its own `lerobot-edit-dataset --operation.type reencode_videos`,
which re-encodes and nothing more. Use the crisp_gym script when you are
re-encoding *in order to merge*: it adds the mergeability report above, the
per-file timeline verification below, the crisp_gym `video_info` reconciliation,
and the NVENC preflight (its presets enable B-frames, so lerobot's `g=2` cannot
open without `bf=0` — applied automatically).

This is the slow step, so do it last, after the schema is settled. Each file is
verified before it is accepted: frame count, resolution, fps, duration within
one frame period, every episode's stored timestamp offsets still resolving
inside the new file, and a sampled frame-content comparison. That matters
because in the v3.0 layout one mp4 holds MANY episodes and
`meta/episodes/*.parquet` locates each by a timestamp offset into it — a
re-encode that drops one frame corrupts every later episode while the dataset
still loads cleanly. A failure stops the run; without `--in-place` the source is
never touched.

### 6.3 Merge

```bash
python -c "
from lerobot.datasets.aggregate import aggregate_datasets
aggregate_datasets(
    ['<A>', '<B>'],
    'my_org/merged',
    roots=['<A>', '<B>'],
    aggr_root='<output>/lerobot',
)"
```

LeRobot also ships a CLI for this. It is the same code path — `merge_datasets`
is documented as "a wrapper around the aggregate_datasets functionality with a
cleaner API" — so it hits exactly the same gates:

```bash
lerobot-edit-dataset --new_repo_id my_org/merged --new_root <output>/lerobot \
    --operation.type merge \
    --operation.repo_ids "['<A>','<B>']" --operation.roots "['<A>','<B>']"
```

Then confirm the result reads back — decoding a frame from the last episode is
the real test, because its video offsets were shifted by the merge:

```bash
python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('my_org/merged', root='<output>/lerobot')
print(ds.num_episodes, ds.num_frames, ds.meta.robot_type, ds.fps)
for i in (0, ds.num_frames // 2, ds.num_frames - 1):
    print(i, {k: tuple(v.shape) for k, v in ds[i].items() if hasattr(v, 'shape')})"
```

### 6.4 What a merge costs you

Two things are gone afterwards and cannot be recovered from the merged dataset:

- **`meta/record_config.json` and `meta/crisp_meta.json`.** `aggregate_datasets`
  does not copy them. Anything downstream that reads the crisp_gym contract sees
  a merged dataset as un-contracted, and a later align needs
  `--skip-contract-check`. Copy them back from a source dataset if you care.
- **Which episode came from which source.** With `--robot-type` the arms share
  one label. `aggregate_datasets` offsets `episode_index` by the running total,
  so episodes `0 .. N-1` are the first source where `N` is its `total_episodes`
  — **write that number down before merging**; nothing else distinguishes them.

---

### 6.5 If the datasets are DVC-tracked, commit before you sync

Every script in this section rewrites files IN PLACE. On a DVC-tracked dataset
that leaves the workspace and the recorded hashes describing different data, and
the failure is silent until training:

    CastError: Couldn't cast ... because column names don't match

That error means the parquet carries columns `meta/info.json` does not declare —
typically because `meta/` moved through **git** (the `.dvc` pointers and
`info.json`) while `data/` never moved through **DVC**. Git and DVC advance
independently; only `dvc checkout` brings the bytes in line after ANY git
operation that touches `.dvc` files (checkout, pull, merge, rebase).

Rules that prevent it:

- `dvc status` clean BEFORE aligning, re-encoding or repairing anything.
- `dvc add` / `dvc commit` immediately AFTER, before pushing or syncing.
- `dvc push` BEFORE `git push` — otherwise a commit lands referencing content
  nobody can fetch.
- After every `git checkout` / `pull` / `rebase`: `dvc checkout`.
- `dvc install` once per dataset repo. It installs a `post-checkout` hook that
  runs `dvc checkout` automatically and deletes the manual step permanently.
- Syncing to a share: `rsync -a --delete --exclude='*.bak'`. Without `--delete`,
  stale files survive and you get a hybrid that loads on one machine and not
  another.

Verify with `scripts/check_schema_drift.py <dataset>/lerobot --videos`: it
compares parquet columns against `info.json` features and resolves every
episode's video reference. Run it after any in-place edit and after any sync.

Prefer a NON-EMPTY `--output-suffix` so align/re-encode write a fresh directory
and leave the DVC-tracked one untouched; then `dvc add` the result.

---

## 7. Post-process: promote extra states to policy inputs

To let a model SEE joint torque, force or tactile, the values must be in a
column the policy actually reads. Checked in the lerobot source (2026-11):

| policy | low-dimensional inputs it reads |
|---|---|
| `diffusion`, `act` | `observation.state` and `observation.environment_state` |
| `multi_task_dit` | `observation.state` only (plus images and the task text) |

Every other column — `extra.*`, and also `observation.state.<name>` — is loaded
and normalised but never enters the network.

**Decided 2026-11-17: extra inputs go into `observation.state` itself, after
the gripper**, so one route serves diffusion, `multi_task_dit` and GR00T, and
the robot side needs only the recording env's sensor entry in the deploy env.
For a NEW recording, give the column the key `observation.state.<name>` and
`include_in_state: true` in the record YAML. For EXISTING data the tool is
not finished: `--promote` (§7.2) renames the column but does not yet add it
to the joined `observation.state`. Steps and traps: ROADMAP F2. §7.1 below is
the alternative that works today for diffusion and ACT, for training only.

### 7.1 `add_environment_state.py` (diffusion, ACT)

Writes a COPY of the dataset in which the chosen columns, joined in the order
given, form the new column `observation.environment_state`. `observation.state`,
`action` and the videos are untouched, so the relative-pose wrapper and every
existing check work as before.

Look first, write nothing:

```bash
python crisp_gym/scripts/add_environment_state.py \
    --input ../../datasets/franka_electricbox/lerobot \
    --output ../../datasets/franka_electricbox_torque/lerobot \
    --columns extra.ext_torque --dry-run
```

Then the same without `--dry-run`. Several columns are joined in the order
given, e.g. `--columns extra.ext_torque extra.tactile.left extra.tactile.right`.

It refuses, before writing anything: a column the dataset does not have, an
image column, a NaN or infinite value, a dataset that already has the key, and
a column that never changes. The last one is what the handheld datasets hold in
their robot-only columns (all zeros); `--allow-constant` overrides it.
`meta/environment_state.json` in the result records which column went into
which slice.

Train the result with the same launcher as before; with `--policy.type=diffusion`
lerobot takes the new key as an input by itself. Three things to know:

- **Confirm the model took it.** After the first checkpoint, the key must be
  listed in the checkpoint's `config.json`:

```bash
python -c "import json,sys; print(list(json.load(open(sys.argv[1]))['input_features']))" \
    outputs/train/RUN/checkpoints/last/pretrained_model/config.json
```

- **A finetune from `--policy.path` keeps the old inputs**: the input list comes
  from the checkpoint, not the dataset. Train from scratch, or the new column is
  ignored.
- **It cannot be deployed yet.** `relative_lerobot_policy` does not produce
  `observation.environment_state` on the robot (GUIDANCE WP-10, second half).
  Training and `check_policy_openloop.py` are what this is for today. Not run
  with a real lerobot training yet.

Mixing with handheld data needs the same column in both datasets;
`postprocess_align_datasets.py` drops a column that one of them lacks.

### 7.2 `--promote` (a rename; does not feed any of the three policies)

`postprocess_align_datasets.py --promote extra.foo` renames the column to
`observation.state.foo`. It is then windowed and gets statistics like a state
input, but none of the policies in the table reads it (CODE_REVIEW C11). Kept
for data that was prepared this way; use §7.1 for a model input.

```bash
python crisp_gym/scripts/postprocess_align_datasets.py \
    --datasets .../umi_ur7e_full --output-suffix _promoted \
    --promote extra.joints extra.joint_efforts
```

Promotion is refused if any dataset in the mix lacks the column.

---

## 8. Train (UMI-style relative pose)

On the GPU PC (no ROS needed): copy `crisp_gym/scripts/lerobot_relative_pose.py`
(self-contained: lerobot + torch + numpy only) and run it exactly like
`lerobot-train`. To schedule by epochs, copy `crisp_gym/util/epoch_steps.py`
into the same folder too (see
[Schedule by epochs](#schedule-by-epochs-instead-of-steps---epochs)):

**Version support.** The wrapper runs on lerobot **0.4.x and >=0.5**, verified
against 0.4.4 and 0.6.1. It patches whichever dataset factory that version
exposes (`make_train_eval_datasets` on >=0.5, `make_dataset` on 0.4.x) and
**raises** rather than silently training unwrapped, so a version it cannot seam
into fails loudly. `scripts/setup_lerobot.sh` clones **v0.6.1** by default.

```bash
python lerobot_relative_pose.py \
    --dataset.repo_id=my_org/umi_handheld_demo_aligned \
    --policy.type=diffusion \
    --output_dir=outputs/train/umi \
    --num_workers=8 \
    --batch_size=64 --steps=200000
```

Uses the default `torchcodec` video backend at full worker parallelism — no
special flags needed.

> The `RuntimeError: Could not push packet to decoder` crash at step 0 was
> FORK-only, i.e. lerobot 0.4.x: the stats pass opened torchcodec decoders in
> the main process and they broke in forked DataLoader workers. It is fixed in
> `lerobot_relative_pose.py` (the stats pass no longer decodes video), and
> >=0.5 spawns its workers so it cannot happen there at all. Fallbacks if you
> ever see it: `--dataset.video_backend=pyav` or `--num_workers=0`.

What it does at load time (disk data stays absolute):
- converts obs window + 16-step action horizon to poses **relative to the
  current TCP frame** (UMI's `pose_rep='relative'`);
- adds `observation.state.rot_wrt_start` (rotation-only, noised start pose) —
  declare it as a policy input feature in the policy config if you use it;
- recomputes normalization stats on the relative values.

Smoke-test with `--steps=100` first and check the
"Recomputed relative-pose stats" log lines appear.

Any native `lerobot-train` argument works unchanged (the script only patches
`make_dataset` then calls `lerobot_train.main()`), e.g. `--policy.device=cuda`,
`--policy.push_to_hub=false`, `--wandb.enable=false`, `--num_workers=8`.

### Full example (dual-camera diffusion, the params used for the UR/franka runs)

```bash
python lerobot_relative_pose.py \
    --dataset.repo_id=/path/to/franka_dual_open_panel_..._rot6d \
    --policy.type=diffusion \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --policy.use_separate_rgb_encoder_per_camera=true \
    --policy.spatial_softmax_num_keypoints=64 \
    --policy.horizon=16 \
    --policy.n_action_steps=8 \
    --num_workers=8 \
    --output_dir=outputs/train/franka_dual_open_panel_..._rot6d_diffusion \
    --batch_size=64 --steps=500000 \
    --save_freq=2000 --log_freq=10000 --wandb.enable=false
```

Parameter notes:
- `--policy.use_separate_rgb_encoder_per_camera=true` — one ResNet encoder per
  camera instead of a shared one. Use for **multi-camera** setups (env_cam +
  wrist_cam) so each view learns its own features; costs more params/VRAM.
  The default flipped (False on lerobot 0.4.4, True on 0.6.1) — keep the flag so
  the behaviour does not depend on the installed version.
- `--policy.spatial_softmax_num_keypoints=64` — spatial-softmax keypoints per
  camera feature map (diffusion default 32). 64 gives the vision head more
  spatial detail; must be a plain integer (a stray char, e.g. `64ls`, makes
  draccus raise `invalid literal for int()`).
- `--policy.horizon=16 --policy.n_action_steps=8` — predict 16 steps, execute 8
  before re-observing (the lerobot 0.4.4 defaults this pipeline was built
  around). **Always pass them on lerobot 0.6.1**: its defaults are 64 / 32, so
  leaving them out silently makes every chunk run 32 steps open-loop (4× longer
  between observations, and relative actions drift for the whole stretch).
  `horizon` must be a multiple of `2**len(down_dims)` (8 by default). Check what
  an existing checkpoint used in `pretrained_model/config.json`.
- `--batch_size=64 --steps=500000` — full run; smoke-test with `--steps=100`
  first. Diffusion often converges well before 500k, so a mid checkpoint may
  suffice. Bigger `batch_size` = more VRAM + peak GPU power; total training seen
  ≈ `batch_size × steps`. To compare runs on datasets of different size,
  schedule by passes over the data instead: `--epochs`, below.
- `--num_workers` = dataloader processes (raise to feed the GPU; check
  `nvidia-smi` GPU-Util). torchcodec runs fine at `>0` now.
- `--log_freq` = loss-print interval; `--save_freq` = checkpoint interval (first
  checkpoint at step `save_freq`, under `<output_dir>/checkpoints/`). The
  default is 20000 — set it lower (e.g. 2000) so a usable model is written early
  and survives interruptions. With `--epochs` the interval is recomputed (below).
- `--output_dir` is resolved **relative to the launch cwd**, and LeRobot appends
  the job name (`_diffusion`); pass an absolute path to place it exactly.
- Resume an interrupted run with `--resume=true` and the same `--output_dir`.

### Schedule by epochs instead of steps (`--epochs`)

`--steps` fixes the number of optimizer steps, not the number of passes over
the data, so it does not compare across datasets: at the same `--steps` and
batch size, a dataset of shorter episodes is traversed more times and overfits
first. With 50 episodes at 15 Hz, batch 64 and 100k steps, 12 s episodes get
711 passes and 30 s episodes get 284. `--epochs N` schedules by passes instead.
It works the same on all three launchers: `lerobot_relative_pose.py`,
`train_absolute_next_pose.py` and `train_action_from_target_cartesian.py`.

```bash
python lerobot_relative_pose.py --epochs 120 \
    --dataset.repo_id=my_org/umi_handheld_demo_aligned \
    --policy.type=diffusion --output_dir=outputs/train/umi --batch_size=64
```

The step count is worked out once the dataset is loaded
(`epochs × samples / batch_size`), and the checkpoints are laid out around it:

- one checkpoint lands exactly on the N-epoch target. If the steps don't divide
  evenly the target moves up by a few steps, so N epochs are always covered;
- training then runs **2 more checkpoint intervals past the target**, so the run
  is longer than N epochs and shows whether more training helps or overfits;
- the number of checkpoints up to the target is `--steps / --save_freq` (5 with
  lerobot's defaults), and no interval is longer than 20,000 steps; more
  checkpoints are added when one would be.

The `[epochs]` lines at the start of the log list every checkpoint and mark the
target. For 9,000 samples, batch 64 and `--epochs 120`:

```text
[epochs]       16875    120.00  <- epoch target
[epochs]       20250    144.00  <- extra
[epochs]       23625    168.00  <- extra
```

Things to know:

- **`--epochs` wins over `--steps`** for the run length; `--steps` and
  `--save_freq` then only set the checkpoint count. Leave them at lerobot's
  defaults unless you want a different count. If `--steps` equals
  `--save_freq` there is one checkpoint before the target, so each extra
  interval is a full N epochs and the run is 3× the target.
- `--eval_freq` is rescaled along with `--save_freq`; `--log_freq` is unchanged.
- Without `--epochs` the schedule is untouched, but the run's epoch count is
  still logged.
- The resolved schedule is saved under `"schedule"` in `pose_repr.json`.
- **The target checkpoint is not the same model as a run that stops at N
  epochs.** lerobot sizes its learning-rate schedule to the whole run, so at the
  target it has not finished decaying. Compare runs scheduled the same way.
- **Choosing N:** UMI's configs use 120 for a UNet diffusion denoiser and 200
  for a transformer one. Those are for training from scratch.
- **On the GPU PC**, `--epochs` needs `epoch_steps.py` in the same folder as the
  launcher. Without it the launcher still trains on `--steps`, and refuses
  `--epochs` with a message saying what to copy.

The full arithmetic and the upstream reference counts are in
[crisp_gym/util/epoch_steps.py](crisp_gym/util/epoch_steps.py).

### Verify the relative-pose representation

After migrating/training, confirm the relative conversion is invertible and
deploy-consistent (identity + round-trip + magnitude checks):

```bash
python crisp_gym/scripts/check_relative_pose.py /path/to/dataset_rot6d
# expect: identity err ~1e-16, round-trip err ~1e-8, small |Δpos|, PASS
```

### Inspect what the vision encoder learned (diffusion)

`viz_encoder_attention.py` reads the spatial-softmax heat maps (one per
keypoint, per camera) straight out of a diffusion checkpoint and overlays them
on dataset frames. Standalone like `check_policy_openloop.py` — GPU PC, needs
only lerobot + torch + matplotlib; works for relative and absolute checkpoints.

```bash
python3 crisp_gym/scripts/viz_encoder_attention.py \
    --path outputs/train/<run>/checkpoints/<step>/pretrained_model \
    --repo-id /path/to/dataset --episodes 0 3 --stride 10 --max-frames 30 \
    --occlusion --out-dir viz_out
# or on loose images, e.g. a robot-camera frame vs a handheld one:
#   --image-files robot.png handheld.png --camera observation.images.wrist
```

Per frame and camera it writes a PNG (the eval crop, the max over all keypoint
maps with each keypoint marked, the occlusion map, and the most informative
individual keypoints) plus `keypoint_stats_<camera>.csv` (sharpness, entropy,
motion, and a heuristic tracking/static/diffuse label). What to look for:
- keypoints on the object and gripper that move with them through the episode;
- static env-camera keypoints are usually background; static wrist-camera
  keypoints are often the fingers (useful — they encode gripper opening);
- many diffuse keypoints, or few distinct peak cells, means K is being wasted;
- the marker is the softmax's *expected* position, so a two-peaked map puts it
  between the peaks.

Point `--repo-id` at a `deploy_policy.py` rollout dataset to compare successful
and failed episodes.

### Train ABSOLUTE (no relative conversion)

For the plain absolute-pose baseline — the policy predicts the next absolute TCP
pose, exactly the recorded `action` — use `train_absolute_next_pose.py` instead
of `lerobot_relative_pose.py`. It runs `lerobot-train` with NO obs/action
transform, stamping `action_repr.json` (absolute) next to the checkpoint:

```bash
python crisp_gym/scripts/train_absolute_next_pose.py \
    --dataset.repo_id=delta/vive \
    --policy.type=diffusion \
    --output_dir=outputs/train/vive_absolute \
    --batch_size=64 --steps=200000
```

`--epochs N` works here exactly as in
[Schedule by epochs](#schedule-by-epochs-instead-of-steps---epochs), and on
`train_action_from_target_cartesian.py` below.

### Train with the COMMANDED pose as the action (ablation)

`train_action_from_target_cartesian.py` swaps the arm dims of `action` for
`extra.target_cartesian` (the pose commanded to the CIC), keeping the gripper —
so the policy learns the command stream, not the achieved trajectory. Same args
as above. **Only valid for Cartesian-driven data** (streamed pose → CIC, e.g.
`dric_franka_oakw_umi`): on FACTR/JIC joint-space data `target_cartesian`
is constant per episode, and the script REFUSES with a message rather than
training a constant. Recomputes the action stats and stamps
`action_repr.json` (source `extra.target_cartesian`).

```bash
python crisp_gym/scripts/train_action_from_target_cartesian.py \
    --dataset.repo_id=franka_electricbox \
    --dataset.root=datasets/franka_electricbox/lerobot \
    --policy.type=diffusion --policy.push_to_hub=false \
    --output_dir=outputs/train/target_cmd \
    --batch_size=64 --steps=200000
```

`--dataset.root=<local dir>` loads a local dataset (the dir holding
`meta/info.json`) instead of the Hub; `--policy.push_to_hub=false` skips the hub
push. Both apply to `train_absolute_next_pose.py` too.

**If it raises `… window (H,10) and … window (9,) disagree`:** your lerobot fixes
its windowed-key set at dataset construction from the policy's features, so the
online wrapper cannot get `extra.target_cartesian` windowed. Use the OFFLINE path
— rewrite the action column on disk once, then train the copy with the plain
absolute launcher:

```bash
python crisp_gym/scripts/swap_action_offline.py \
    --input datasets/franka_electricbox/lerobot \
    --output datasets/franka_electricbox_targetcmd/lerobot
python crisp_gym/scripts/train_absolute_next_pose.py \
    --dataset.repo_id=franka_electricbox_targetcmd \
    --dataset.root=datasets/franka_electricbox_targetcmd/lerobot \
    --policy.type=diffusion --policy.push_to_hub=false \
    --output_dir=outputs/train/target_cmd --batch_size=64 --steps=200000
```

The offline script copies videos byte-for-byte, rewrites only the `action`
column (arm ← `extra.target_cartesian`, gripper kept), recomputes the action
stats, and refuses on FACTR/JIC data (constant `target_cartesian`). Same-frame
swap — identical training target to the online wrapper.

### Train GR00T N1.7

GR00T goes through a launcher rather than `lerobot-train` directly, because
three of lerobot's GR00T defaults are wrong for a rot6d pose dataset and each
one fails **silently**: `use_relative_actions=false` decodes relative actions
against absolute statistics, `relative_exclude_joints=[]` trains the gripper as
a delta, and `push_to_hub=true` aborts a local run after the dataset has
loaded. The launcher pins all three and gates on the dataset and on Hugging
Face access first, so a bad run costs seconds instead of GPU-hours.

**Feed it the dataset as recorded.** GR00T builds its own relative actions from
absolute ones, so a `lerobot_relative_pose.py` output makes it learn deltas of
deltas — the launcher refuses one. For a fine-tune that conversion is
componentwise subtraction, not SE(3): the synthesized `new_embodiment` action
config is hardcoded `NON_EEF`/`DEFAULT`.

**Export the token first.** GR00T pulls `nvidia/GR00T-N1.7-3B` *and*
`nvidia/Cosmos-Reason2-2B`; only the second is **gated**, which is why the hub
check can look half-working. Accept its terms with the account whose token you
use:

```bash
export HF_TOKEN=hf_...
```

`HF_TOKEN` is read before `HF_HOME`, which matters on a box where a launcher
redirects `HOME`: `huggingface-cli login` writes to `$HF_HOME/token`, so a
login under your real home goes invisible and the gated repo answers 401.

Then the four steps — datasets at `datasets/<name>/lerobot`, runs at
`outputs/train/<run>`, as everywhere else here:

```bash
bash scripts/check_gpu_groot.sh                       # 1. is this machine ready?
python crisp_gym/scripts/groot_preflight.py \
    datasets/franka_electricbox/lerobot               # 2. is the dataset fit?
bash scripts/train_groot.sh \
    --dataset datasets/franka_electricbox/lerobot \
    --output  outputs/train/groot_electricbox         # 3. train (runs 2 itself)
bash scripts/check_trained_groot.sh \
    outputs/train/groot_electricbox                   # 4. did the flags survive?
```

`--dataset` is absolutised by the launcher, so a relative path is safe;
`--output` is passed through verbatim, so it is relative to your cwd.

**Schedule by epochs** with `--epochs N` (or `EPOCHS=N` on the server launcher
below) for the same schedule as
[§8](#schedule-by-epochs-instead-of-steps---epochs): a checkpoint on the
N-epoch target and 2 more past it. In the default mode this runs
`crisp_gym/util/epoch_steps.py`, which is plain `lerobot-train` plus the
schedule, so GR00T's data and pinned flags are unchanged. In cross-embodiment
mode `lerobot_relative_pose.py` takes the flag itself. The 120/200 reference
counts are for diffusion trained from scratch and don't carry over to
fine-tuning a pretrained 3B model: start low and use the 2 extra checkpoints to
see whether more training helps.

```bash
bash scripts/train_groot.sh \
    --dataset datasets/franka_electricbox/lerobot \
    --output  outputs/train/groot_electricbox --epochs 10
```

A value-taking flag given without a value (`--epochs` as the last argument, or
followed by another flag) exits with `<flag> needs a value`.

**Two launchers, same gates and same pinned flags.** `scripts/train_groot.sh`
takes flags, as above. `scripts/train_groot_server.sh` is driven by the
environment and defaults every path off its own directory — datasets at
`$WORKDIR/datasets/<name>`, runs at `$WORKDIR/output/train/`, the Hugging Face
cache at `$WORKDIR/.home` so the ~10 GB download survives a container restart —
which is what you want on a training box with a bind mount:

```bash
SE3=1 ./train_groot_server.sh                 # cross-embodiment, 16-D state
SE3=1 WRT_START=0 ./train_groot_server.sh     # ... 10-D plain relative state
STEPS=2000 ./train_groot_server.sh            # smoke test
EPOCHS=10 ./train_groot_server.sh             # schedule by epochs (either mode)
```

**The two flag forms are not interchangeable**, and both fail quietly: `SE3=1`
on the flag launcher is ignored (it assigns `SE3=0` before parsing flags) and
trains the default mode; `--se3` on the env launcher is passed through to
lerobot, which rejects it.

**Cross-embodiment mode** (`--se3` / `SE3=1`) is the one that relativizes the
**observation**. GR00T never does — in lerobot and Isaac-GR00T alike the state
is only ever a reference, never transformed — and an absolute TCP pose lives in
the robot's own base frame, so the same motion is different numbers on a Franka
and a UR. It routes training through `lerobot_relative_pose.py` (§8 above) and
switches GR00T's own action conversion off so nothing is converted twice. The
dataset on disk stays absolute either way.

**Neither launcher is self-contained**: both resolve `groot_preflight.py`, for
cross-embodiment mode `lerobot_relative_pose.py`, and with epochs
`crisp_gym/util/epoch_steps.py`, all by path. Every flag,
every environment variable, the file layout each one needs, and the three
checkers are in
[crisp_gym/scripts/README.md](crisp_gym/scripts/README.md#scriptstrain_grootsh--gr00t-n17-fine-tuning-launcher).

---

### Image augmentation (the `multi_task_dit` and GR00T launchers)

The three launchers share one setting:

| launcher | setting | default |
|---|---|---|
| `scripts/train_multi_task_dit_server.sh` | `AUGMENT=` | `noaffine` |
| `scripts/train_groot_server.sh` | `AUGMENT=` | `noaffine` (no augmentation before 2026-11-24) |
| `scripts/train_groot.sh` | `--augment` | `noaffine` (no augmentation before 2026-11-25) |

- `noaffine`: lerobot's colour and sharpness jitter (brightness, contrast,
  saturation, hue, sharpness; up to three of them per frame).
- `all`: lerobot's full default set, which adds a random rotate and shift.
- `0`: none.

It applies to training frames only, never at deploy. Anything appended to the
command overrides it, e.g. `--dataset.image_transforms.max_num_transforms=2`.

```bash
AUGMENT=0 ./train_groot_server.sh
```

```bash
bash scripts/train_groot.sh --dataset DIR --output DIR --augment all
```

**GR00T already crops.** lerobot's GR00T applies the base checkpoint's
train-time random crop (95 %, from `processor_config.json` of
`nvidia/GR00T-N1.7-3B`) but never its colour jitter: that file sets
`color_jitter_params`, and lerobot 0.6.1's `processor_groot.py` does not read
it. So `noaffine` adds only the missing colour part; `all` adds lerobot's
rotate and shift on top of GR00T's crop.

**It costs CPU, not GPU.** lerobot augments in the data-loading workers, on the
CPU, at the STORED resolution, before the model shrinks the image. Measured on
one CPU core (a cloud session, 2026-11-25): about 200 ms for one 800x1280
frame, 300 ms for the two frames of a `multi_task_dit` sample, and 16 ms for
those two frames at 256x410. The DiT launcher's default batch is 320 samples of
2 frames, 640 frames a step; GR00T's is 32 samples of 1 frame. A DiT step can
therefore wait on data far longer than a GR00T step, although the model is
much smaller. `reencode_dataset_videos.py` records ~27 s of waiting for data
against ~1 s of GPU work for a `multi_task_dit` run on an 8-core H200 node.

Check a run in lerobot's log line: `data_s` is the time spent waiting for data,
`updt_s` the GPU step. When `data_s` is the larger, the CPU is the limit:

- train on a smaller stored copy: `reencode_dataset_videos.py --resize 320 512`
  (§6.2's tool; it keeps the aspect ratio and the full view, and both models
  shrink further anyway, the DiT to 236x236, GR00T to 256 on the short side).
  Recording stays at 800x1280 (HANDOFF §4b); this is a training copy.
- more `NUM_WORKERS`, if the machine has the cores;
- `AUGMENT=0` (or `--augment 0`) once, to see how much of the wait is the
  augmentation and how much the video decoding;
- a dataset WITHOUT cameras (the simulated press-button data, §15): `IN_MEMORY=1`
  on the DiT launcher (relative mode). lerobot reads every item's
  delta-timestamp windows from disk, about 11 ms an item; held in memory
  (`crisp_gym/scripts/memory_dataset.py`) the same item takes 0.27 ms, 1.1 ms
  with the relative-pose conversion (measured 2026-11-27 on the 20,111-frame
  simulated set). Sheet 5's DiT runs waited 0.7 s for data per 0.06 s step.
  A dataset with cameras is refused: there the decoding is the slow part.

## 9. Deploy a trained policy

The policy outputs **relative** rot6d poses. At each step compose with the
robot's current TCP pose (captured at OBSERVATION time, not receive time):

```
T_cmd = T_base_tcp_current @ T_rel      # then send to the CIC
```
No OptiTrack-to-robot calibration is needed (the world frame cancels in the
relative representation); what must match is the TCP frame convention and the
gripper `reference_width` (0.09 m) used at recording.

Canonical mode: REMOTE serving — training and rollout live on the GPU
machine (any lerobot version), crisp_gym is only the websocket client. See
**REMOTE_INFERENCE.md** (incl. the version policy) and the contract config
`crisp_gym/config/policy/remote_policy_example.yaml`.
Local in-process deployment (`crisp_gym/scripts/deploy_policy.py`) is legacy:
valid only for a checkpoint trained with the SAME lerobot version the robot
machine itself runs. Do not point it at a checkpoint from a newer lerobot.

### Before the first rollout

Three things are prerequisites, not defaults:

- `device_max_width` in the policy config must be YOUR end-effector (0.085 for
  a Robotiq 2F-85, 0.140 for a 2F-140) and `reference_width` the recording
  value (0.09).
- The deploy env's `primary` camera must point at the **topics you recorded
  with** — a policy fed a different viewpoint is out of distribution and will
  drift no matter how well it trained.
- The deploy env must keep `orientation_representation: rotation_6d` and
  `use_relative_actions: false` (see `config/envs/ur7e_robotiq_deploy_umi.yaml`
  for why).

### Checkpoint generations — what `observation.state` was trained on

Training stamps `pose_repr.json` next to the checkpoints, recording the pose
conventions and, critically, what the policy's `observation.state` input was.
Three generations exist:

| generation | `observation.state` | produced by |
|---|---|---|
| gen 1 — ABSOLUTE 10-D | absolute pose9 + gripper | checkpoints from before the wrapper converted the concatenated state, **including any checkpoint with no stamp at all** |
| gen 2 — RELATIVE 10-D | `[rel_pose9, gripper1]` | `lerobot_relative_pose.py --no-wrt-start` |
| gen 3 — RELATIVE 16-D | `[rel_pose9, gripper1, rot_wrt_start6]` — UMI parity | `lerobot_relative_pose.py` (default `--wrt-start`) |

Deployment auto-detects the generation from the stamp (`state_input: auto`) —
do not set it by hand. Remote-inference contract templates per generation:
`config/policy/remote_umi_absolute_state.yaml` (gen 1) and
`config/policy/remote_umi_relative_state.yaml` (gen 3). The training flag that
selects gen 2 vs gen 3 is documented in
[crisp_gym/scripts/README.md](crisp_gym/scripts/README.md#lerobot_relative_posepy--relative-pose-training-umi).

At startup the local worker logs the checkpoint's input features, and on the
first inference the exact `observation.state` it fed the policy together with an
absolute/relative heuristic — use it to sanity-check what a checkpoint was
trained on.

### Safety limits on the commanded pose

Three settings in the env YAML guard every Cartesian command, from a policy or
a teleop device (joint control has `max_joint_speed` instead):

```yaml
# workspace box for the commanded TCP position, metres, robot base frame;
# leave out (or null) for no bound. Any of min_x, min_y, min_z, max_x, max_y, max_z.
min_z: -0.20

# how far a new target may move from the previous one per env.step;
# null = no limit. At 15 Hz: 0.45 m/s and 75 deg/s.
max_target_step_m: 0.03
max_target_step_deg: 5.0

# how far a target may lead the MEASURED TCP along the fingertips, metres;
# null = no cap; under impedance control that lead pushes. Deploy envs only.
max_push_lead_m: 0.020
```

- **No floor by default.** A robot on a mobile base or at a table edge can
  reach below z = 0, so set the box per rig. (Before 2026-11 a bound of exactly
  0.0 was silently ignored; it is a real bound now.)
- **The step limit** is on by default only in the deploy envs
  (`dric_franka_oakw_deploy_umi`, `dric_franka_oakw_deploy_groot`,
  `ur7e_robotiq_deploy_umi`). A longer step keeps its direction and is cut to
  the limit; the first cut of each episode logs `Target step limit acted`.
  Several cuts per episode mean the arm is being slowed on purpose — check the
  model before raising the limit. It is measured target-to-target, so it does
  not cap the target-minus-measured gap that carries the contact force.
- **The push cap** (since 2026-12-28) is off by default, and 0.020 m in the
  two Franka deploy envs (owner, 2027-01-01). That is for a controller at
  400 N/m without friction compensation: held still it pushes 10 to 14 N, up
  to 21.5 N after a pull back (RUN_SHEETS sheet 32; why 20 mm: sheet 37). At
  680 N/m the same lead pushes 21 to 27 N. Set it in deploy envs only, so
  recordings stay uncapped. A target that leads the measured fingertips by
  more than the cap is pulled back along them; sideways and backwards stay as
  asked. The first cut of an episode logs
  `Push cap acted`; the next `reset` logs
  `Push cap acted in N of M steps of the last episode`. It compares with the
  measured pose on purpose (that lead is what pushes), and caps neither the
  impact at the touch, nor twisting, nor the gripper's squeeze.
- Order inside `step`: step limit, push cap, workspace box last, so the box
  always holds.

### Deploy an ABSOLUTE checkpoint (train_absolute_next_pose.py)

A checkpoint from `train_absolute_next_pose.py` (or the target-cartesian swap)
outputs the **absolute** next TCP pose — it must NOT be composed with the
current pose. Use the `absolute_lerobot_policy` config, which is the same
`relative_lerobot_policy` class with `action_repr: absolute` (auto-detected from
the `action_repr.json` stamped next to the checkpoint):

```bash
python -m crisp_gym.scripts.deploy_policy \
    --env-config dric_franka_oakw_deploy_umi \
    --policy-config absolute_lerobot_policy \
    --path outputs/train/<run>/checkpoints/<step>/pretrained_model
```

The deploy env still needs `rotation_6d` + `use_relative_actions: false` (the
policy always sends absolute commands to the CIC; the difference is only whether
it composes first). Gripper: set the config's `device_max_width` to your
end-effector (0.085 for the 2F-85) and `reference_width` to the recording value
(0.09).

> Gripper convention (relative and absolute alike): one convention everywhere —
> the device value, `0.0 = closed, 1.0 = open`. The env observation
> (`_get_obs`), the record source `gripper.width_normalized`, the command side,
> and `UmiHandheldEnv` all use it, so `build_obs_frame` consumes the obs as-is
> (no inversion) and only rescales by `device_max_width`/`reference_width`.
> `invert_gripper` stays `false`; it exists only for legacy datasets whose
> *action* gripper was stored inverted.

### Deploy a GR00T checkpoint

```bash
python -m crisp_gym.scripts.deploy_policy \
    --env-config    dric_franka_oakw_deploy_groot \
    --policy-config groot_lerobot_policy \
    --path outputs/train/<run>/checkpoints/<step>/pretrained_model \
    --task 'open the electric box' --n-action-steps 32
```

**Pick the policy config that matches how the checkpoint was trained**, because
getting it wrong is silent — a mismatched `action_repr` either composes an
already-absolute pose or sends a relative one straight to the controller, and
nothing raises:

| trained with | policy config | `state_input` | `action_repr` |
|---|---|---|---|
| default mode | `groot_lerobot_policy` | `absolute` | `absolute` |
| `--se3` / `SE3=1` | `groot_se3_lerobot_policy` | `relative_wrt_start` | `relative` |
| `--se3 --no-wrt-start` / `SE3=1 WRT_START=0` | `groot_se3_lerobot_policy`, with `state_input: relative` | `relative` | `relative` |

**The env config is the same for all three.** Cross-embodiment mode changes
nothing about what the robot produces — the env still emits the 10-D state, and
the inference worker appends the 6 wrt-start dims itself.

Why the two modes invert: in the default mode GR00T's own postprocessor decodes
the action back to absolute, so composing again would double-apply. `--se3`
passes `--policy.use_relative_actions=false`, and `GrootN17ActionDecodeStep`
gates its reference-state addback on exactly that flag — with it false the
model emits the relative pose the UMI wrapper trained it on, so the deploy side
must compose `T_cmd = T_base @ T_rel` (`compose_mode: coupled`, inert in the
default mode and live here).

Both configs pin `state_input` and `action_repr` rather than using `auto`.
`auto` resolves correctly for a cross-embodiment checkpoint and **incorrectly**
for a default-mode one — it falls back to relative when no `action_repr.json`
is present, and a GR00T checkpoint never has one — so the two must not look
interchangeable. Both launchers also print the right values at the end of a
successful run.

**Install the `groot` extra before the first rollout.** `pixi.toml`'s `lerobot`
dependency needs `extras = ["dataset", "groot"]`. Without it the policy class
imports, the checkpoint loads and the processors build — but `dm-tree` is
demanded inside `GR00TN17.prepare_input`, which runs on the **first
`get_action`**, so the rollout dies on its first frame with the robot already
homed. `bash scripts/check_gpu_groot.sh` on the deploy machine catches this.

**Give it the camera's native frame.** GR00T resizes and crops internally
(`image_target_size` then `image_crop_size` from the checkpoint's processor
sidecars — typically 256² then a 230² centre crop, ~90% of the field of view
retained). Downscaling to a square yourself would crop ~37% before GR00T ever
sees it, so the deploy env keeps the camera's own resolution:
`config/envs/dric_franka_oakw_deploy_groot.yaml` sets `resolution: [800, 1280]`.
`bash scripts/check_trained_groot.sh <run>` prints the geometry a checkpoint
will apply.

### Deploy GR00T with the add-on

The policy `addon_policy` runs the add-on that `train_addon.py` saved (§15) on
top of GR00T. GR00T drives as above and never gets the skins. 15 times a second
the add-on reads the wrist picture, both skins and GR00T's next targets, and may
change the place of GR00T's target, never its turning or the gripper. Tested on
fakes, not run on the robot; RUN_SHEETS sheet 39 has the steps for the robot PC.

| policy config | who drives |
|---|---|
| `groot_addon_watch_policy` | GR00T alone; the add-on logs what it would do. Run it first |
| `groot_addon_policy` | GR00T, with the add-on's help at the latch |

- **It needs** the folder `train_addon.py --output` wrote (`addon:`; from
  RUN_SHEETS sheet 38 on), and an env with that camera at that size and both
  skins as sensors (`skins:`, 72 taxels each). GR00T's state stays the pose and
  the gripper: only these two in the env's `observations_to_include_to_state`,
  and `has_effort_feedback: false`.
- **The controller** has to be as the cap was measured: 400 N/m and
  `use_friction: false` (`controller:`). Both are read before every episode; if
  they differ the run ends there, the arm having only homed.
- **The cap** is the add-on's own, 20 mm. It holds whoever drives, whatever
  the env's `max_push_lead_m` says.
- **If the add-on fails**, or the camera or a skin brings nothing new for 0.3 s,
  GR00T drives alone, under the same cap.
- **The rest of the config is GR00T's**, as in `groot_se3_lerobot_policy`. For
  a default-mode checkpoint put the values of `groot_lerobot_policy` there; for
  a policy server add `server`.

Every run makes a folder in `outputs/addon_runs` with a CSV per episode, a row
per frame. This prints the newest run: the loop's rate, when the picture showed
the latch and the handle out, every slow move and push, and how each ended.

```bash
python crisp_gym/scripts/addon_log.py outputs/addon_runs
```

---

## 10. Write your own record config

The record config is the dataset's data contract, independent of how the
robot is driven. Every parameter is documented in
`crisp_gym/config/recording/record_config_example.yaml`. Rules of thumb:

- `action.definition: next_tcp_pose` for anything that should mix with
  handheld data; `command` only for classic teleop datasets.
- Policy inputs live under `observation.*`; debug/analysis extras MUST use the
  `extra.` prefix with `include_in_state: false` (validated at load).
- `reference_width` must be identical across every device recording for the
  same policy; `device_max_width` is per-device.
- `rate_hz` must equal the recording `--fps`; changing it creates a different,
  non-mixable contract.
- `robot_type` (optional) is the label stamped into the dataset's
  `info.json`. Set it per rig so the dataset is labelled correctly without
  having to remember a CLI flag — `--robot-type` still overrides it, and the
  script's fallback (`franka`, or `umi_handheld` for the handheld recorder)
  applies when neither is set. It is NOT part of the mixability contract: a UR
  and a Franka recorded to the same TCP-space contract still train together
  (`postprocess_align_datasets.py --robot-type` owns the label after a merge).
  The label cannot be derived from the env — crisp_py pops `robot_type` when
  building a `RobotConfig`, keeping only the config class.

Use it via `--record-config path/to/your.yaml` on either recording script, or
programmatically:

```python
from crisp_gym.record.record_config import RecordConfig
from crisp_gym.record.record_functions import make_record_fn

cfg = RecordConfig.from_yaml("my_record.yaml")
fn = make_record_fn(env, cfg, drive_fn=...)   # drive_fn None = passive
```

---

## 11. Migrate legacy Euler + delta-command data to rot6d

Datasets recorded with the **old** collection scripts store the orientation as
Euler and the action as a **delta-pose command** (from the teleop `stream_fn`).
The rot6d + relative-pose trainer ([§8](#8-train-umi-style-relative-pose))
requires the UMI convention instead:

| | Legacy data | Needed for training |
|---|---|---|
| `observation.state.cartesian` | `[x,y,z,roll,pitch,yaw]` (6d) | `[x,y,z,rot6d(6)]` (9d) |
| `action` | delta pose command (relative) | absolute `next_tcp_pose` (`pos+rot6d[+grip]`) |

Feeding the legacy data straight into `lerobot_relative_pose.py` would misread
the Euler angles as rot6d and double-relativise the already-delta action.
Convert it **once** with the migration script, then train normally:

`--input`/`--output` are dataset **root directories** (each with `data/` and
`meta/`), not repo ids. The script does *file surgery*: it copies the dataset
directory and rewrites only the low-dim Parquet columns + `meta` — the camera
**videos are copied byte-for-byte (no AV1 re-encode)**, so they never corrupt.

```bash
# In the lerobot environment; no ROS needed.
# Inspect the planned schema change first:
python crisp_gym/scripts/migrate_euler_delta_to_rot6d.py \
    --input  /path/to/old_euler_delta_demo \
    --output /path/to/old_euler_delta_demo_rot6d \
    --dry-run

# Then run it for real (output must not already exist):
python crisp_gym/scripts/migrate_euler_delta_to_rot6d.py \
    --input  /path/to/old_euler_delta_demo \
    --output /path/to/old_euler_delta_demo_rot6d
```

What it does, per frame:
- converts `observation.state.cartesian` Euler(6) → rot6d(9) using the repo's
  `from_euler("xyz")` → first-two-rows convention;
- rebuilds the concatenated `observation.state`;
- **discards the delta action** and sets `action[t] = absolute measured TCP at
  t+1` (`next_tcp_pose`, lookahead 1) from the converted pose, with the gripper
  taken from `observation.state.gripper` at `t+1` (the last frame of each
  episode repeats its own pose). Pass `--no-action-gripper` for a pose-only
  (9d) action.

Videos, sensors and every other column/file are copied through unchanged, and
stats for the three rewritten keys are recomputed. The result is a standard
absolute-on-disk rot6d dataset — train it with
`lerobot_relative_pose.py` exactly as in [§8](#8-train-umi-style-relative-pose),
and (if needed) mix it with other UMI-contract datasets via the alignment
script ([§6](#6-post-process-align-and-merge-datasets)).

---

## 12. Diagnose a dropped control rate (loop timing)

`RecordingManager.record_episode` is a single thread that calls the teleop
`drive_fn`, steps the env, collects the observation, hands the frame to the
dataset-writer process and sleeps to hold the rate. **The teleop command rate
is therefore identical to this loop's rate** — and `deploy_policy.py` runs the
same loop with `policy.make_data_fn()`, so the same stall degrades policy
control.

When the rate drops, the time went to exactly one of three places, and the loop
now says which:

| phase | meaning |
|---|---|
| `data` | producer work — `drive_fn` + `env.step` + observation collection |
| `put`  | **back-pressure** — the bounded queue to the writer is full, so `queue.put()` blocks until the writer drains a slot |
| `sleep`| healthy idling to hold the rate |

Nothing needs enabling; every episode ends with a summary (`timing_report: true`
in `config/recording/default_recording.yaml`):

```
[timing] episode_0003: 412 frames (2 skipped) in 31.2 s -> 13.20 FPS (target 15.00, budget 66.7 ms/frame)
[timing]   phase        mean     p50     p95     max    share
[timing]   data             8.1     7.9    11.2    24.3   10.7%
[timing]     drive          0.4     0.4     0.6     1.9    0.5%
[timing]     step           3.6     3.5     4.8    12.1    4.8%
[timing]     collect        4.0     3.9     5.6    11.7    5.3%
[timing]   put             41.7     0.1    68.0    91.4   55.1%
[timing]   sleep           16.4    18.2    31.0    41.3   21.7%
[timing]   writer queue depth: mean 51.3 max 64/64 — full on 388/412 frames (94%)
[timing]   late frames: 301/412 (73%), total overrun 12.4 s
[timing]   VERDICT: WRITER-BOUND — ...
[timing]   writer: alive
[timing/writer] episode with 412 frames — per-frame (build + add_frame) mean 71.2 / p50 68.9 / p95 96.0 / max 180.3 ms (budget 66.7 ms) -> can sustain 14.0 FPS; idle waiting for frames 3% (OVER BUDGET by 4.5 ms — cannot sustain 15.0 FPS, the loop WILL block)
[timing/writer] save_episode took 8.42 s (...)
```

How to read it:

- **`put` dominant + queue depth pinned at capacity** → writer-bound. The loop
  runs at the writer's throughput, not at `fps`. The writer's own line names the
  cost: `per-frame` is the synchronous PNG encode per camera inside
  `dataset.add_frame`, `save_episode` is the episode's stats + video encode.
- **`data` dominant + queue depth ~0** → producer-bound. The `drive` / `step` /
  `collect` sub-rows say whether it is the leader read, `env.step`, or reading
  the cameras.
- **`RATE MISS`** → every frame fit its budget and the queue never filled, yet
  the delivered FPS is still below target. Read the indented `oversleep` row:
  it is how late `time.sleep()` came back, i.e. how long the loop thread waited
  to get the CPU again. Cause is contention, not the writer — the ROS executor
  threads in this process (one node per camera / robot / gripper, each with its
  own spin thread) plus whatever else is saturating the cores.
- **Writer per-frame cost vs budget is the number that matters**, not the idle
  share: a writer that idles 44% but spends 62 ms of a 66.7 ms budget has 4.4 ms
  of slack and is reported `TIGHT` — it will block the loop on the first hiccup.
  `OVER BUDGET` means it cannot sustain the rate at all.
- **`can sustain N FPS` is a CEILING (`1 / mean per-frame cost`), not a
  measured rate.** It says what the writer could hold if frames arrived
  back-to-back, so compare it against `fps`: `can sustain 1,250.0 FPS` at a
  target of 15 means the writer is nowhere near the constraint. It is
  deliberately not frames/(frames + idle) — that would just re-report the
  producer's arrival rate. `idle waiting for frames` counts only waits that
  ended in a frame; the operator's pauses before `r` and before `s`/`d` are
  excluded, since they describe the operator, not the writer.
- **A gradual slide within one episode** with the queue depth climbing means the
  writer is only *marginally* slower than `fps`: the queue absorbs the
  difference until it is full (`queue_size / fps` seconds of slack), after which
  the loop locks to the writer's rate.
- **A multi-second `queue.put` right after a `save_episode` line** is the next
  episode's frames waiting behind the previous episode's video encode. The two
  share one writer thread, and `save_episode` is not bounded by `queue_size`.

### Image size is the dominant term

The writer PNG-encodes every camera frame synchronously (lerobot only writes
images asynchronously when `LeRobotDataset.create` is given
`image_writer_processes` / `image_writer_threads`, which crisp_gym does not
pass). Cost scales with pixel count, so the recorded image size sets the whole
pipeline's ceiling. Measured with PIL at lerobot's `compress_level=1`, per
camera per frame:

| stored size | flat scene | textured scene |
|---|---|---|
| 224x224 | 0.9 ms | 6.8 ms |
| 256x256 | 1.0 ms | 8.6 ms |
| 480x640 | 4.5 ms | 40.6 ms |
| 800x1280 | ~15 ms | ~135 ms |

At 15 FPS the whole per-frame budget is 66.7 ms. Recording 800x1280 leaves no
room; `save_episode` (SVT-AV1 over the same frames) grows the same way — a
748-frame 800x1280 episode took 42 s to encode, during which the next episode's
recording blocked for 14 s once the 64-frame queue filled.

The stored size is `resolution` in the env config (crisp_py resizes to it on
receipt) and `shape` on the record config's image entries. Keep them equal to
each other and to the size you will actually train on (224 or 256 for the UMI
pipeline) — recording larger and downscaling at train time costs rate, disk and
encode time for nothing.

The individual late-frame warnings now name the dominant phase and the queue
depth the frame met, instead of only "consider decreasing the FPS".

For a per-frame trace (one CSV per episode: `data_ms`, `put_ms`, `sleep_ms`,
`queue_depth`, plus the sub-phases), pass `--timing-csv-dir`:

```bash
python -m crisp_gym.scripts.record_lerobot_format_leader_follower \
    ... \
    --timing-csv-dir ~/loop_timing
```

The flag exists on `record_lerobot_format_leader_follower.py`,
`record_umi_handheld.py` and `deploy_policy.py`. Set `timing_report: false` in
the recording config to silence the summaries.

This is instrumentation only — it changes nothing about what is recorded.

---

## 13. Recording at high resolution without stalling teleop

Defaults live in `config/recording/default_recording.yaml`; every knob is a
`RecordingManagerConfig` field, so a per-run override works too.

**Writer throughput.** lerobot PNG-encodes every camera frame synchronously
inside `add_frame` unless it is given writer threads. PIL releases the GIL
during PNG encode, so threads scale nearly linearly — measured 4.6x at 4
threads on 800x1280, taking a 62 ms/frame writer to ~14 ms against a 66.7 ms
budget at 15 FPS:

```yaml
image_writer_processes: 0   # threads-only; avoids pickling multi-MB images
image_writer_threads: 4
```

**Video encoding.** `save_episode` (video encode + stats + parquet) runs on the
same single writer thread as the frames and is NOT bounded by the queue, so a
long encode stalls the next episode. `vcodec: "auto"` picks the first hardware
encoder PyAV exposes and falls back to `libsvtav1` with a warning. Check what
yours has — lerobot probes through PyAV, so the wheel's bundled ffmpeg must
carry the encoder; owning the GPU is not enough:

```bash
python -c "from lerobot.datasets import detect_available_encoders_pyav as d;            print(d(['h264_nvenc','hevc_nvenc','h264_vaapi','h264_qsv']))"
```

```yaml
vcodec: "auto"      # -> h264_nvenc on NVIDIA
video_crf: 21
video_gop: null     # keep lerobot's g=2
```

`video_crf` is **codec-specific**: lerobot passes it to libsvtav1 as CRF but to
NVENC as constant QP (`rc=0, qp=crf`). Its default of 30 is a good AV1 point
and a visibly lossy h264 one, so set it explicitly whenever you change
`vcodec` — this is training data, and the quality drop is silent. `video_gop`
should stay null: lerobot's `g=2` is what keeps random-access seeking fast in
the training dataloader, and hardware encoders handle it easily.

**NVENC needs `bf=0`, and gets it automatically.** NVENC requires
`gop_size > b_frames + 1` and its presets enable B-frames, so lerobot's `g=2`
cannot open at all — it fails with *"Gop Length should be greater than number
of B frames + 1"*. `bf: 0` is applied for you whenever the resolved codec is an
NVENC one and the GOP is small; `video_extra_options` overrides it. Disabling
B-frames is the right trade here: raising the GOP instead would cost the
dataloader's seek performance, and B-frames buy nothing at `g=2`.

**The encoder is preflighted at startup.** It used to be opened first inside
`save_episode` — i.e. after a whole episode had been teleoperated and saved,
and part-way through a write that had already committed the parquet rows,
leaving the dataset inconsistent. It is now opened once when the dataset is
created, at the image size your record config declares, and recording is
refused with an actionable message if it will not open. There is deliberately
no automatic fallback to another codec: the codec is stamped into the dataset
and constrains later merges, so a silent substitution would be worse.

Note the encoder availability probe (`detect_available_encoders_pyav`, which
`vcodec: "auto"` uses) only checks the encoder is COMPILED INTO your FFmpeg —
not that it can be opened with a given set of options. The preflight is what
covers the second half.

`video_preset` is codec-specific (`ultrafast`..`veryslow` for libx264,
`p1`..`p7` for NVENC). lerobot only defaults it for libsvtav1, so software
h264 otherwise runs at its "medium" default.

**Streaming encoding removes the PNG round-trip.** By default lerobot writes
every camera frame to disk as a PNG during recording, then reads them all back
and decodes them at `save_episode`. Measured at 800x1280, one camera, 15 fps:

| | PNG path | streaming |
|---|---|---|
| disk moved per episode | ~1.3 GB | none |
| `save_episode` | ~3.5 s + 49 ms/frame (22-45 s) | roughly the fixed cost |
| loop rate | 13.2-13.5 FPS after the first save | — |

Hardware encoding barely dented the PNG path: `h264_nvenc` cut the per-frame
save cost from 56.6 ms to 49.1 ms, because the encode was only ~13% of it. The
same disk churn also cost the loop ~11% of its rate — the episode recorded
before the first `save_episode` held 14.4 FPS, every one after it sat at
13.2-13.5 — and that rate error goes straight into the dataset, since LeRobot
stamps frames at exactly `1/fps` regardless of when they were captured.

```yaml
streaming_encoding: true
encoder_queue_seconds: 4.0   # ~3.1 MB per buffered frame per camera
```

**The guard is not optional.** `StreamingVideoEncoder.feed_frame` DROPS a frame
when its queue is full and only logs a warning, while `add_frame` has already
appended the parquet row — so a drop silently desynchronises rows from video
frames and mislabels every later frame of the episode. crisp_gym inspects the
encoder's dropped-frame counters after every `save_episode` and fails the
recording if any are non-zero. It also fails if it cannot read the counters at
all (they are private to lerobot): a guard that quietly stops guarding is worse
than no guard. If you hit it, the episode is corrupt — delete it, then raise
`encoder_queue_seconds` or use a faster codec.

With streaming on, `image_writer_threads` no longer applies to video keys
(nothing writes PNGs); it still matters if you turn streaming off.

**Queue slack.** Size it to cover one `save_episode`, since the loop blocks on
anything longer. Each queued frame holds its raw uint8 images (~3.1 MB for one
800x1280 RGB camera), so the RAM cost is real:

```yaml
queue_seconds: 6.0   # wins over queue_size; 6 s at 15 fps = 90 frames ~ 276 MB
```

**The writer runs under `spawn`, not `fork`.** This process has ROS2/DDS threads
and, through lerobot/torch, an initialised CUDA context — neither survives
`fork()`. A CUDA-initialised parent that forks makes `h264_nvenc` fail with a
bare `AVERROR_UNKNOWN` (that is what made hardware encoding look broken), and
forking a live multithreaded DDS parent can deadlock the child on an inherited
lock. The cost is a few seconds of writer startup while the child re-imports
lerobot and torch, covered by `writer_startup_timeout` (180 s) rather than the
10 s `writer_timeout`. Set `writer_start_method: "fork"` only to reproduce the
old behaviour.

**Shutdown.** `shutdown_drain_timeout` (default 300 s) is how long shutdown
waits for the writer to drain, finish its last `save_episode` and call
`finalize()`. That last call writes the parquet footer — terminating before it
leaves the dataset unreadable — so keep this above one `save_episode`.
`writer_timeout` now only covers an idle writer exiting.

**GC pauses were the residual rate loss — measured, not inferred.** Per-frame
traces (`--timing-csv-dir`) showed a 95-161 ms stall every ~17-20 frames, on
top of a ~5 ms floor. The floor is exactly `sys.getswitchinterval()` — the loop
thread waiting to get the GIL back — which identifies the mechanism: the loop
is not doing work on those frames (`data_fn` is 1-2 ms, `queue.put` is 0.0 ms),
it is waiting. The big stalls are generational collections, which hold the GIL
whichever thread triggers them. A 1 Hz ROS diagnostics timer was ruled out: the
interval is 1.27-1.43 s, not 1.0 s, and it tracks allocations rather than wall
time.

Deadline pacing absorbs the 5 ms floor (the next sleep is shortened), but a
stall longer than one frame period is real time gone from the episode — and
LeRobot stamps `timestamp = frame_index / fps` regardless, so it becomes an
error in the dataset's time base.

```yaml
reduce_gc_pauses: true   # gc.freeze() + higher thresholds during an episode
```

`gc.freeze()` takes the settled heap (env, ROS nodes, lerobot) out of every
future collection; raised thresholds make a pass ~70x rarer. It changes only
WHEN reference cycles are reclaimed, never whether — refcounting still frees
the per-frame arrays immediately, and the collector runs once between episodes
where a pause is free.

### The measured result — settled, do not re-run

One flag, everything else identical, streaming encoding on in both arms:

| | `reduce_gc_pauses: true` | `--no-reduce-gc-pauses` |
|---|---|---|
| ep0 / ep1 rate | 14.84 / **14.88** FPS | 14.09 / **13.87** FPS |
| oversleep mean | 7.6 / 5.9 ms | 10.4 / 12.3 ms |
| oversleep MAX | 51.2 / 50.2 ms | **150.2 / 152.9 ms** |
| pacing resyncs | 1 / 1 | **14 / 27** |
| time-base error | **0.8%** | 7.5% |
| verdict | HEALTHY | RATE MISS |

The ~150 ms stalls come straight back with stock GC and vanish under
`gc.freeze()`. Everything else matched across the arms (data 1.7 ms, put
0.0 ms, queue max 1/90, `late frames: 0`, writer 0.8 ms/frame).

**The stock-GC arm degrades as a session runs.** Its resyncs went 14 -> 27 and
oversleep mean 10.4 -> 12.3 ms between two consecutive episodes, because
collection cost scales with live heap and the heap grows monotonically while
recording. The tuned arm stayed at 1 resync. Over a 100-episode session that
gap widens; leave `reduce_gc_pauses` on.

Splitting the total recovery, on post-save episodes:

| configuration | rate |
|---|---|
| PNG round-trip + stock GC (original) | ~13.2-13.5 FPS |
| streaming + stock GC | 13.87 FPS |
| streaming + GC tuned | 14.88 FPS |

Streaming bought ~+0.5 FPS of rate, GC tuning ~+1.0 FPS. Streaming's real prize
was `save_episode`: 26.94 s -> ~1.2 s.

### Re-running it on different hardware

`--reduce-gc-pauses` / `--no-reduce-gc-pauses` override the config per run, so
nothing has to be edited between arms:

```bash
python -m crisp_gym.scripts.record_lerobot_format_leader_follower ... \
    --timing-csv-dir ~/loop_timing --reduce-gc-pauses        # arm A
python -m crisp_gym.scripts.record_lerobot_format_leader_follower ... \
    --timing-csv-dir ~/loop_timing --no-reduce-gc-pauses     # arm B
```

Both arms announce themselves at episode start (`GC tuned for the control
loop: ...` or `GC left at stock settings ...`) and every episode summary ends
with `gc_tuned=True|False`, so an arm cannot be mixed up after the fact.

**Change one thing at a time.** Keep `streaming_encoding` identical across the
two arms — verify it works on its own first, then hold it fixed while flipping
GC. The first episode of a run behaves differently from later ones, so compare
like with like: episode 0 against episode 0, episode 1 against episode 1.

**Rate integrity.** The loop paces to absolute deadlines, so a late wake
shortens the next sleep instead of shifting the schedule forever. This matters
because LeRobot stamps `timestamp = frame_index / fps` and cannot be told the
real capture time: a loop drifting to 12.3 FPS writes a dataset claiming 15,
a 22% error in the time base that `action[t] = pose[t+1]` is measured against.
Falling more than a whole period behind rebases instead of firing a catch-up
burst, and the episode summary reports how often that happened. **Check every
episode's summary reads ~15.00 FPS** — anything lower means the time base is
off by that ratio.

## 14. Audit the command-minus-measured residual (contact / tactile work)

Under Cartesian impedance control a contact force lives in the gap between the
COMMANDED and the MEASURED pose (`force ≈ stiffness × gap`), not in the measured
trajectory that `next_tcp_pose` records. `audit_command_residual.py` measures
that gap on data you already have, before any model is built. Read-only; needs
numpy + pandas + pyarrow (+ pyyaml for `--control-config`); no ROS, no lerobot.

Record with `umi_robot_full_record.yaml` on a CARTESIAN-driven env (streamed
teleop → CIC): it stores the command (`extra.target_cartesian`,
`extra.gripper_target`), the joints and the external joint torques. The script
refuses, and says which case it is, when there is no command to audit:
HANDHELD data (the robot columns are zero placeholders) and FACTR/JIC data (the
Cartesian command is a constant). Use `--tactile-only` on those (below).

```bash
python crisp_gym/scripts/audit_command_residual.py /path/to/dataset \
    --control-config /path/to/crisp_controllers_robot_demos/config/fr3/controllers.yaml \
    --out audit.json --dump-npz audit_frames.npz
```

It reports:

| Step | Question | Needs |
|---|---|---|
| A | How big is the residual in contact vs free motion (mm, deg)? | command + pose |
| B | How much of the free-motion residual is tracking lag (`residual ≈ τ·velocity`)? | command + pose |
| C | What stiffness/damping does the controller actually deliver? (`F_ext = −K r + D v`) | `extra.joints` + `extra.ext_torque`, Franka FR3 |
| D | Can tactile predict the residual on HELD-OUT episodes (linear, single frame)? | tactile columns |
| E | The same residual for the gripper channel | `extra.gripper_target` |
| F | How different are the two action labels — command vs the measured pose `L` frames ahead — in free motion and in contact? | command + pose (`action` only to mark the recorded lookahead) |
| G | How long is one step of the command and of the measured pose, and how often would the deploy envs' 30 mm / 5 deg step limit cut it? | command + pose |
| H | Does the force grow with the gap? Median force per gap band and a static stiffness fit, slow frames only. A ratio that falls at large gaps = a capped controller error | `extra.joints` + `extra.ext_torque`, Franka FR3 |
| I | Command minus measured position in the robot base frame, per axis: a constant offset (sag, frame offset) or motion? | command + pose |

Things to know when reading it:

- **Nominal gains.** The simplest way is `--env-config <the env YAML you
  recorded with>`: the gains are read from the control file its
  `cartesian_control_param_config` names, looked up the way the env looks it up
  (`CRISP_CONFIG_PATH`, crisp_py's and crisp_gym's config dirs; add the robot
  PC's directory with `--config-path` if it is elsewhere). The report prints
  which file was used and warns when a second copy of that name was shadowed.
  ```bash
  python crisp_gym/scripts/audit_command_residual.py /path/to/dataset \
      --env-config crisp_gym/config/envs/ur7e_robotiq.yaml      # -> 200 N/m, 60 Nm/rad
  ```
  When the env sets that field to `null` — every dric Franka env does — the
  controller keeps the gains of the robot bring-up (`controllers.yaml`,
  `cartesian_impedance_controller`: 400 / 30), NOT those in
  `config/control/default_cartesian_impedance.yaml`. The script says so and
  uses no gains; pass the bring-up file with `--control-config`, or
  `--k-pos/--k-rot`. Priority: `--k-pos/--k-rot`, then `--control-config`, then
  `--env-config`. Gains are deliberately not stored in the dataset. Step C tells
  you what the arm delivered either way.
- **Tactile columns** are found without a flag: `extra.tactile.left` /
  `.right` (the handheld recorder's layout), else `left_tactile` /
  `right_tactile`. `--tactile-keys` overrides; a bare name matches a unique
  dotted suffix (`extra.left_tactile`). Any shape works — the values are
  flattened. `--tactile-shape 6 12` only checks the stored size. The zero is the
  mean of the first `--baseline-frames` frames of each episode, so an episode
  that starts in contact hides that contact. Frames whose
  `<tactile>.sync_valid` is false are left out of steps C and D.
- **Contact flag** comes from tactile when present, else from the external
  joint torques: a frame is contact when any joint is more than
  `--torque-threshold` (default 2 Nm) away from its resting level, the median
  of the episode's first `--baseline-frames` frames. Joint space on purpose: on
  the FR3 the resting torques (about −1.3 Nm on joint 1, smaller on others)
  become ~3.7 N at the gripper, which flagged 99 % of frames as contact against
  the old 3 N force threshold. `--contact-from wrench --force-threshold N` still
  uses the TCP force. The "torque only" percentage is contact the arm felt and
  the skin did not see.
- **Step D is a lower bound**: one 15 Hz frame, linear. A velocity-only row and
  (with torques) a wrench row are printed next to it as the floor and the
  reference.
- **Step C** uses built-in Franka FR3/Panda kinematics with the Jacobian taken
  at the recorded TCP position, so no tool model is needed. It is skipped, with
  a note, if the recorded TCP is not rigid w.r.t. the computed flange.

**The offset at rest (step I without the lag).** Step I's offsets are taken
over every free frame, so the tracking lag is in them. `rest_offset.py` keeps
only the frames where the TCP and the command have both been still (under
5 mm/s and 5 deg/s for 0.5 s) out of contact (the joint-torque flag above, and
the skins where recorded), and reports command − measured per base axis there,
in mm and in N at `--stiffness`, with each episode's median: what the
controller leaves when nothing moves (gravity or payload model, friction, a
frame offset). Rests before the command first moves are reported apart.

```bash
python crisp_gym/scripts/rest_offset.py /path/to/dataset --json rest_offset.json
```

**The same on the robot.** `rest_offset_live.py` homes the arm (`--home
none`: stays where it is), sets the command where the arm is and switches on
the impedance controller, as each recorded episode starts, then only reads.
It shows whether the arm moves off that command in the first seconds. After
that nothing is typed while the arm is held (`rest_offset_readings.py` beside
it): a nudge is read once the arm rests again and named after where it came
back from, `+x` / `-x`, and with the external joint torques a hand still on
the arm makes it wait. At the end (`rest_offset_summary.py`) every hands-off
rest is listed per axis; the lowest and the highest bound the friction band,
their midpoint is the steady part. For pulls with a scale the forces are typed
first (`5 10 15`, or `+x 5 10 15`), each read as it is held (a line through
force against displacement gives the stiffness; pulled both ways, the steady
force and the friction in N). `--record DIR` keeps each run in a new folder
under DIR: the log, the report and every sample (`samples.csv`), written as
they come, Ctrl-C included; `--follower-config` is the env config you record
with. RUN_SHEETS sheet 24 is the protocol.

```bash
python -u crisp_gym/scripts/rest_offset_live.py --follower-config dric_oakcam_franka_umi --record outputs/sheet24
```

**The skins beside it.** `log_skins.py`, in a second terminal, writes every
message of the skins' topics to CSV (any message type, raw, one file per topic
in a new folder) with the same clock as `samples.csv`, so known forces on the
fingertips give counts per newton and the arm's stiffness at once. It only
listens. RUN_SHEETS sheet 25 is the protocol.

```bash
python -u crisp_gym/scripts/log_skins.py --topics /LEFT /RIGHT --out outputs/sheet25/skins_zero_start --seconds 60
```

**The latch presses already recorded.** `latch_presses.py` reads a Franka
recording with its raw skins (`tactile_raw/`: `episode_<N>_frames.csv` and the
skins at about 220 Hz, on the recording PC's monotonic clock) and measures the
press on the latch in every episode with sheet 26's definitions. The arm
finds the tries at the latch (its pushes along the fingertips with the gripper
closed, over `--push-n` and reaching `--press-n`, within `--near-mm` of the
latch position from the arm). The recordings are teleoperated and hold
retries, so the press measured is the try that worked: your mark from the
wrist camera (`--success`), else `--rule` (by default the last try before the
door's pull). The report scores every rule against your marks, sets the tries
that worked against those that failed, and says how often the skins saw the
press. Then:
the join of the frames' skins to the raw rows, each taxel's zero and noise,
touch, click, snap and release, both pads at the click (sum, lit taxels,
centroid, the 6 × 12 grids), the command lead and the push from the joint
torques there, the travel from touch to click, where the fingertips point, the
latch position per block of episodes (median and robust spread), and the push
against the command lead (the torques' sign check). Read-only, numpy + pandas. `--show` prints episodes in
full, `--per-episode` a line each, `--json` keeps every number. RUN_SHEETS
sheet 27.

```bash
python crisp_gym/scripts/latch_presses.py /path/to/datasets/franka_electricbox/lerobot --show 72 --json latch_presses.json
```

`latch_frames.py` draws the wrist camera at each try (0.5 s before it, its
hardest push, 0.5 s and 2 s after it ends) for 20 episodes, spread over those
with retries, and writes `latch_frames/attempts.csv` beside the JSON: put 1 in
`success` on the try after which the handle is out. It never overwrites a CSV
and skips episodes already in one, so running it again draws 20 more.

```bash
python crisp_gym/scripts/latch_frames.py latch_presses.json --count 20
```

```bash
python crisp_gym/scripts/latch_presses.py /path/to/datasets/franka_electricbox/lerobot --success latch_frames/attempts.csv
```

`latch_backoff.py` asks how the operators backed off, from the marks: each try
labelled from `attempts.csv` (worked, failed before it, after it; an unmarked
episode's single try worked), its longest stretch over 18 N, the time from its
hardest push to its end, how far the TCP went back before the next try and
when that try began; then the rule "pull back once the push reaches F N while
the TCP has moved under D mm" scored on the failed tries and those that
worked, with F and D chosen on the other episodes for each episode left out.
Read-only, numpy and pandas; it needs the joint torques. RUN_SHEETS sheet 30.

```bash
python crisp_gym/scripts/latch_backoff.py /path/to/datasets/franka_electricbox/lerobot --success latch_frames/attempts.csv --show 64 --json latch_backoff.json
```

`push_cap_check.py` says which lead gives which push on the arm and what a
push cap (`max_push_lead_m`) would have touched in the recording: the push
against the command's lead along the fingertips on the tries' frames (a line,
the lead it gives for 15 to 25 N, the push per 10 mm band of lead), and per
cap lead from 10 to 100 mm the frames with no contact and with other contact
whose lead went over it and the tries (worked, failed: sheet 30's labels)
whose lead went over it before their hardest push. Read-only, numpy and
pandas; it needs the joint torques and the command. RUN_SHEETS sheet 31.

```bash
python crisp_gym/scripts/push_cap_check.py /path/to/datasets/franka_electricbox/lerobot --success latch_frames/attempts.csv --json push_cap_check.json
```

**The push cap on the robot.** `push_cap_live.py` homes the arm, sets the
command where the arm is (an episode's start) and holds it through what the
deploy env does to a target: the step limit, the push cap (`--cap-mm`, 0 for
none) and the workspace box. Pull the gripper back along the fingertips with a
scale and hold it still: each hold is read by itself (`push_cap_readings.py`
beside it), and the number typed next (N, or with kg) is the scale's reading
for it. The summary gives the line of scale against lead under the cap (N/m,
N at no lead, and its force at 20, 30 and 40 mm), the level the scale held
past the cap, and how far the push from the joint torques read from the
scale. `--record DIR` as `rest_offset_live.py`. RUN_SHEETS sheet 32 is the
protocol.

```bash
python -u crisp_gym/scripts/push_cap_live.py --follower-config dric_oakcam_franka_umi --cap-mm 20 --record outputs/sheet32/cap20
```

`pad_layout.py` checks how each pad's 72 values fold into rows and columns,
from the JSON: it scores the shapes a fingertip pad could have (6 × 12, 8 × 9,
9 × 8, 12 × 6, row by row or snake) by how alike neighbouring taxels read at
the clicks, best first, and resamples the episodes to show how firm the
winner is. `--every-fold` scores 2 × 36 to 36 × 2 as well. Read-only, numpy.
RUN_SHEETS sheet 27 step 7.

```bash
python crisp_gym/scripts/pad_layout.py latch_presses.json
```

`press_encoder.py` asks whether a small model tells, from the skins alone,
when the fingertips press. It labels each frame from the arm (inside an arm
press as above: press; else no press) and fits four models on the frame's two
skins as stored, log counts (`crisp_gym/util/press_models.py`: the summed
counts, logistic regression, a dense network, a convolution on each 6 × 12
pad). It scores each on episodes it never saw: 5 folds of episodes, and the
last 30 % of the episodes (`--test-from`). One pooled table per split.
`--save` fits the best again (or `--models NAME` alone) on every episode and
writes it as JSON with its weights. numpy and pandas, no torch. RUN_SHEETS
sheet 28.

```bash
python crisp_gym/scripts/press_encoder.py /path/to/datasets/franka_electricbox/lerobot \
    --json press_encoder_report.json --save press_encoder.json
```

Reading a saved model, on any machine with numpy (the robot PC too):

```python
from crisp_gym.util import press_models as pm

model = pm.load("press_encoder.json")
p_press = model.prob(pm.features(left_72_counts, right_72_counts))  # one value per frame
```

`skin_frame_mean.py` asks how far each frame's skins, the newest raw row of each
pad, are from the mean of the rows the pad sent during the frame (the 1/fps
before it was gathered), which is what the tactile corrector was trained on in
simulation. Pooled over all episodes: the rows per frame, the ages of the row
and of the mean, and |one row − mean| untouched, in contact, and split into
steady and changing frames. Read-only, numpy and pandas. RUN_SHEETS sheet 29.

```bash
python crisp_gym/scripts/skin_frame_mean.py /path/to/datasets/franka_electricbox/lerobot --json skin_frame_mean.json
```

`latch_camera_check.py` asks whether the wrist camera can tell where the latch
is. It trains a small image model (`latch_finder.py`) on every picture before
an episode's first try, whose answer is known afterwards from the skins' touch
(`latch_approaches.py`; it needs `latch_presses.py --json`, best with
`--success`). It then says by how many mm one reading per unseen episode
misses the touch, beside two guesses that need no camera, and how far it leans
toward where the arm was heading. Read-only; torch, torchvision, PyAV and a
GPU. RUN_SHEETS sheet 34.

```bash
python crisp_gym/scripts/latch_camera_check.py latch_presses_marked.json --test-from 70 --json latch_camera.json
```

### Measured-pose action vs command action: running the comparison

Two policies, identical in everything except what the arm action is:

| | arm action | dataset |
|---|---|---|
| **M** (measured) | the pose the arm reached one frame later (`next_tcp_pose`, the recorded `action`) | the dataset as recorded |
| **C** (command) | the pose that was commanded (`extra.target_cartesian`) | a copy made by `swap_action_offline.py` |

Both are trained RELATIVE with the same launcher, so only the action source
differs, and both deploy with the same `relative_lerobot_policy` config.

**How much data.** Both models train on the SAME recordings (the command copy
is derived), so the comparison costs one data collection, not two.

| stage | episodes | what it is for |
|---|---|---|
| pilot | 10–20 | run the audit: is the command far enough from the measured pose in contact to matter (step F), and what stiffness does the arm deliver (step C)? No training. |
| first pair of models | 50 | enough to see whether each policy does the task at all, with the box in roughly one place |
| the comparison proper | 100–200 | reference point: the Adaptive Compliance Policy paper used about 200–230 demonstrations per contact-rich task |

Keep the scene narrow at first (box position within a few centimetres, one
lighting): variation is what multiplies the data a policy needs, and it would
hit both models alike without telling them apart.

Rollout trials decide how small a difference you can see. Chance of detecting a
true difference in success rate (two-sided Fisher exact test, 5 %):

| true success rates | 10 trials each | 20 each | 30 each | 50 each |
|---|---|---|---|---|
| 90 % vs 30 % | 67 % | 98 % | 100 % | 100 % |
| 90 % vs 50 % | 30 % | 74 % | 91 % | 99 % |
| 80 % vs 50 % | 13 % | 41 % | 60 % | 85 % |
| 90 % vs 70 % | 6 % | 24 % | 37 % | 64 % |

So 10 trials each only show a very large gap; plan 20–30 each, and lean on the
continuous measurements from recorded rollouts (contact gap in audit step A,
time to finish), which separate two policies with far fewer trials than a
success count does.

**The Franka needs no force-torque sensor for any of this.** Training uses only
poses and the command. The audit's stiffness step reads the external JOINT
torques (`extra.ext_torque`, recorded by `dric_franka_oakw_umi.yaml` from
the Franka state broadcaster) and turns them into a TCP force with built-in
Franka kinematics.

**0. Look at the labels first (no training).** Step F of the audit prints the
gap between the command and the measured pose `L` frames ahead. The row marked
"the recorded `action`" is what the two training targets differ by. If the gap
nearly closes at some `L` in free motion AND in contact, a longer action
lookahead would do the same job as the command; what stays open in contact is
what only the command carries.

**1. Make the command copy** (videos are copied, only `action` is rewritten):

```bash
python crisp_gym/scripts/swap_action_offline.py \
    --input datasets/ROBOT/lerobot --output datasets/ROBOT_cmd/lerobot
```

**2. Train both with the same settings** (same policy, steps, batch size, seed):

```bash
python crisp_gym/scripts/lerobot_relative_pose.py \
    --dataset.repo_id=ROBOT --dataset.root=datasets/ROBOT/lerobot \
    --policy.type=diffusion --policy.push_to_hub=false --seed=1000 \
    --output_dir=outputs/train/cmp_measured --batch_size=64 --steps=200000
python crisp_gym/scripts/lerobot_relative_pose.py \
    --dataset.repo_id=ROBOT_cmd --dataset.root=datasets/ROBOT_cmd/lerobot \
    --policy.type=diffusion --policy.push_to_hub=false --seed=1000 \
    --output_dir=outputs/train/cmp_command --batch_size=64 --steps=200000
```

Each checkpoint records which action it was trained on: `pose_repr.json` next
to the checkpoints gets `action.source` (`kind: measured` or `command`), read
from the dataset's own metadata. The deploy log prints it at start-up ("The
served checkpoint's arm action is the COMMANDED pose ...", also through a
policy server), so a mixed-up directory shows before the arm moves. Still name
the two output directories clearly.

**3. Check each model learned its own target** (GPU PC, no robot):

```bash
python crisp_gym/scripts/check_policy_openloop.py \
    --path outputs/train/cmp_measured/checkpoints/last/pretrained_model \
    --repo-id datasets/ROBOT/lerobot --episodes 0 1 2
python crisp_gym/scripts/check_policy_openloop.py \
    --path outputs/train/cmp_command/checkpoints/last/pretrained_model \
    --repo-id datasets/ROBOT_cmd/lerobot --episodes 0 1 2
```

Each is compared against ITS OWN dataset. The two errors are not comparable
with each other (the command moves more than the pose does); this step only
rules out a model that failed to train. Given the wrong dataset — the command
model against the recorded one, or the reverse — the script still runs, and
prints `ACTION SOURCE MISMATCH` where it notices and again after the numbers.

**4. Roll out both on the robot**, same deploy env, same policy YAML, same
controller gains as the recording:

- the same start poses and object placements for both, trials alternated
  (M, C, C, M, ...) so drift in the setup hits both alike;
- at least 10 trials each; note success, time to finish and any stall in contact;
- RECORD the rollouts with the same record config, then run the audit on each
  set. Step A on the rollouts shows whether the policy reproduces the contact
  gap of the demonstrations (C should, M should show a gap near zero in
  contact, i.e. it does not press).

What to expect, and what would falsify it: M sends the reached pose as a
command, so the arm should trail it by the tracking lag (step B) and press with
little force in contact; C should move at the demonstrated speed and press as
demonstrated. If M and C succeed equally often, the command action is not
worth its extra data requirement on this task.

### Tactile signal alone (`--tactile-only`) — handheld data too

```bash
python crisp_gym/scripts/audit_command_residual.py /path/to/dataset --tactile-only --out tactile.json
```

Needs no command and no robot. Per sensor, in the sensor's own units: taxel
count, dead taxels, raw level, noise at rest, how much the zero drifts between
episodes, the share of frames in contact (overall and per episode), and how
strong and how wide a contact is (norm, strongest taxel, number of active
taxels). When the contact frames show a clear grid, a **layout hint** gives the
row width of a skin stored row by row (the taxel below taxel `i` is `i + width`,
so that index offset correlates best); confirm it by pressing one corner.
**Run it on the handheld dataset and on the robot dataset and put the
two reports side by side**: a tactile model trained on one only carries over to
the other if noise, contact strength and active-taxel counts agree.

When `<dataset>/tactile_raw/` exists (or `--tactile-raw-dir` points to it), the
high-rate CSVs are checked as well: mean rate, interval median / p99 / max, the
share of time spent inside gaps, and whether every dataset frame is found in
its CSV by `source_stamp_ns` with identical taxel values. A CSV that was not
pulled (only its `.dvc` pointer is there) is counted as missing, not fatal.

To USE the CSVs, `crisp_gym/util/tactile_raw.py` (numpy + pandas, no ROS):

```python
from crisp_gym.util import tactile_raw as tr

stamps, taxels = tr.load_csv(tr.csv_path(root / "tactile_raw", episode, "left"))
# frame_stamps: the episode's extra.tactile.left.source_stamp_ns, as int64
values, age_ms = tr.windows(stamps, taxels, frame_stamps, length=32, rate_hz=200.0)
# values [frames, 32, taxels]: the last column is the frame's own sample.
# age_ms [frames, 32]: large = a gap in the stream, negative = before its start.
```

The window is a causal hold on a time grid (never a later sample), because the
stream has gaps and a model run online can only see the past.

---

## 15. Simulated press-button data (MuJoCo, no robot)

`crisp_gym/sim/button_task.py` simulates the press-button task: the closed
gripper's two fingertips, each with a 6 x 12 skin, held by a 3-D spring of
stiffness K the way the Cartesian impedance controller holds the TCP. A
scripted demonstrator approaches a spring button, presses until it clicks,
holds, lifts clear, slides on the panel beside the button and lifts. Each
episode varies the button (5–15 N to click, 2–4 mm travel), the start, the aim
and the speeds. The simulator knows the true contact force, so the tools and
the label comparison (§14) can be checked against a known answer.

No ROS. Previewing needs `mujoco` (`pip install mujoco`); writing a dataset
also needs lerobot, so do it on the GPU PC (RUN_SHEETS sheet 4 has every step,
with a dry run before installing). One episode takes about a second on one CPU
core.

One episode, printed (writes nothing):

```bash
python crisp_gym/sim/button_dataset.py --preview --stiffness 400
```

A dataset, one per stiffness. The same `--seed` gives the same demonstrations
at every stiffness; a demonstration that does not click is skipped and
replaced. The folder must not exist yet.

```bash
python crisp_gym/sim/button_dataset.py --root /path/to/datasets/sim_button_k400/lerobot \
    --stiffness 400 --episodes 200 --seed 0
```

What a dataset holds (15 Hz, no videos):

| column | meaning |
|---|---|
| `observation.state.cartesian` | measured TCP pose, 9-D rot6d, as on the robot; the rotation is constant (TCP z down into the panel) |
| `observation.state.gripper` | constant: a closed, position-controlled gripper |
| `observation.state.button_in_tcp` | the button's top centre in the TCP frame, m: what a camera would show |
| `observation.state` | the three above joined, 13-D (the extra input after the gripper, D-10) |
| `observation.environment_state` | the button again; lerobot's diffusion refuses to train with neither an image nor this |
| `action` | the measured pose of the next frame plus the gripper, 10-D (`next_tcp_pose`, lookahead 1) |
| `extra.target_cartesian` | the command, 9-D |
| `extra.tactile.left`, `.right` | normal force per taxel, N, 72 each (12 rows of 6), averaged over the frame |
| `extra.contact_force` | true force on the fingertips, world frame, N, averaged over the frame; the robot cannot record this |
| `extra.button_depth`, `extra.button_pressed` | how far the button is pushed in (m), and 1 once it is past its click point |

`meta/record_config.json` is the recorder's own contract (the same action
definition as a Franka recording, so checkpoints are stamped `measured`), and
`meta/sim_config.json` holds the stiffness, the seed and every episode's
parameters, enough to regenerate the dataset.

Then the robot-data tools run on it as they are:

- the audit (§14) with `--k-pos <the stiffness>`. Steps C and H skip
  themselves (no joints). Step B's lag must come out as 2·√(2 kg / K): 141 ms
  at 400 N/m.
- `swap_action_offline.py` for the command copy, and the training commands of
  §8 and §14 for the two models.
- The `multi_task_dit` launcher needs `SKIP_PREFLIGHT=1`: its dataset gate
  fails on "no cameras", which is expected here and its only failure.
- Train the DiT here with `IN_MEMORY=1 WARMUP_STEPS=500` and
  `--policy.optimizer_lr=3e-4` (RUN_SHEETS sheet 7). lerobot's default for this
  policy, 2e-5, is set for its image encoder; on these state-only inputs it
  left both models underfit after 200 epochs (sheet 5), and 3e-4 fits them.

Simulated datasets are not mixable with robot data on purpose: their state
inputs differ, and `RecordConfig.contracts_compatible` says so.

From Python:

```python
import numpy as np
from crisp_gym.sim import button_task as bt

cfg = bt.ButtonTaskConfig(stiffness=400.0)
episode = bt.run_episode(cfg, bt.sample_params(np.random.default_rng(0)))
episode.clicked               # True
episode.columns["action"]     # [frames, 10] float32, the dataset's columns
episode.phases                # the demonstrator's phase at each frame
```

**Roll a trained checkpoint out in the simulation.** `button_rollout.py` plays
each checkpoint, closed loop, on new button setups (seed 2) and prints a table:
how often the fingertips touch the cap, how often the button clicks, how often it clicks and then slides on the panel,
time to the click, how hard it pushes after the click against what the button
needs, the peak force, and simulation artefacts. The scripted demonstrator on
the same setups is the reference row. The model side is the deploy worker of
`relative_lerobot_policy.py`, so the frames, the relative-pose conversion, the
composition against the pose at observation time and the 30 mm step limit are
the robot's. Needs lerobot, torch and mujoco (the GPU PC); RUN_SHEETS sheet 6
has the commands. The deploy path passes `observation.state`, the task and
images, never `observation.environment_state`, so this serves
`multi_task_dit` and GR00T, not diffusion trained on that input.

```bash
python crisp_gym/sim/button_rollout.py \
    --checkpoint outputs/train/sim_dit_k400_measured/checkpoints/<step>/pretrained_model \
    --checkpoint outputs/train/sim_dit_k400_command/checkpoints/<step>/pretrained_model \
    --out outputs/sim_rollouts_k400.json
```

**Watch it.** `button_view.py` plays the same setups one at a time: the
scripted demonstrator, then each `--checkpoint` on the same button, stepped by
the same code as the numbers. At a screen it opens a MuJoCo window; `--video
FILE` draws the same picture on the GPU into a video file instead, without a
screen (`.webm` for VS Code's player; needs PyAV, which lerobot brings). A
diffusion model samples, so a playback is one draw; the rollout table is the
measure. RUN_SHEETS sheet 17.

```bash
python crisp_gym/sim/button_view.py --stiffness 400 --video outputs/button_demo.webm
python crisp_gym/sim/button_view.py --setup 3 --slowdown 3 \
    --checkpoint outputs/train/sim_dit_k400_command/checkpoints/<step>/pretrained_model
```

**On the FR3.** `--robot fr3`, in `button_rollout.py` and `button_view.py`,
puts MuJoCo Menagerie's FR3 and Franka Hand under a Cartesian impedance
controller with the crisp_controllers settings in place of the spring-held
fingertips (`crisp_gym/sim/fr3_button_task.py`). The panel, the button, the
skins and the frames are the same, so the models trained on the spring
datasets play on the arm unchanged. From Python:
`bt.run_episode(cfg, params, make_sim=FR3Sim)`. Needs Menagerie's
`franka_fr3` and `franka_emika_panda` in `mujoco_menagerie` beside the clone,
or at `$MUJOCO_MENAGERIE`; the error message says how to clone them. On 50
setups the demonstrator matches the spring, and sheet 7's command model
clicks 74 % (70 % on the spring) but pushes harder after the click (RUN_SHEETS
sheet 17).

```bash
python crisp_gym/sim/button_rollout.py --robot fr3 \
    --checkpoint outputs/train/sim_dit_k400_command/checkpoints/<step>/pretrained_model
python crisp_gym/sim/button_view.py --robot fr3 --video outputs/button_fr3.webm
```

Not modelled: rotation, a soft skin, sensor noise, joint friction (the FR3
compensates its own; `--robot fr3` adds the arm's inertia, damping and
coupling), the real stack's timing, and a camera. Compare variants with it
(measured against command label, stiffness against stiffness); do not carry
its numbers to the robot.

**Pick and place on the FR3.** `crisp_gym/sim/fr3_pick_place.py` puts one box
on a table (30–56 × 30–60 × 40–80 mm, 50–500 g, friction 0.5–1.0, varied
per setup) with a green target square, and a scripted demonstrator picks it
up with the Franka Hand, lifts it 8 cm, carries it and sets it down on the
target. The arm and its controller are the button task's
(`crisp_gym/sim/fr3_arm.py`); here gravity is on, and MuJoCo cancels it on
the arm and hand as the FR3 does in torque mode. Each finger carries two
6 x 12 skins, one on the inner face and one on the tip. `--grip-force` is
the force per finger (default 20 N), `--stiffness` the controller's K.
`--video` writes the episodes to a file, with the hand's opening, the force
on each inner skin and the box's height on screen; there is no live window.
On 50 setups at 200, 400 and 800 N/m every box is placed within 1 mm and
untilted. The tip skins read nothing in this task: the hand grips the box
by its sides. Needs Menagerie, as above.

```bash
python crisp_gym/sim/fr3_pick_place.py --stiffness 400 --count 3 \
    --video outputs/pick_place_k400.webm
```

**Pick and place: the UMI-style label against the command.**
`crisp_gym/sim/pick_place_dataset.py` writes the demonstrations as a LeRobot
dataset with the Franka recording's columns, UMI-style: the action is the pose
and the opening MEASURED one frame later (gripper = width / 0.09). The
commanded pose and opening are kept in `extra.target_cartesian` and
`extra.gripper_target`; `swap_action_offline.py --gripper-source
extra.gripper_target` makes the command copy, arm and hand. No camera: the
box's centre and size and the target's centre, in the TCP frame, follow the
gripper in `observation.state`. `--preview` prints one episode and writes
nothing. `crisp_gym/sim/pick_place_rollout.py` runs checkpoints closed loop on
50 new setups through the deploy worker, the model driving the hand as well,
with the demonstrator as reference; `--replay measured` / `--replay command`
play each setup's demonstration label back in place of a model; `--video`
draws the first two setups of each.

```bash
python crisp_gym/sim/pick_place_dataset.py --root /path/to/datasets/sim_pick_place_k400/lerobot \
    --stiffness 400 --episodes 200
python crisp_gym/scripts/swap_action_offline.py --input /path/to/datasets/sim_pick_place_k400/lerobot \
    --output /path/to/datasets/sim_pick_place_k400_cmd/lerobot --gripper-source extra.gripper_target
python crisp_gym/sim/pick_place_rollout.py --replay measured --replay command \
    --checkpoint outputs/train/sim_pp_dit_k400_measured/checkpoints/<step>/pretrained_model \
    --checkpoint outputs/train/sim_pp_dit_k400_command/checkpoints/<step>/pretrained_model \
    --video outputs/sim_pp_rollouts_k400.webm
```

At 400 N/m, with sheet 7's training settings (RUN_SHEETS sheet 18): the model
trained on the command label grasps, lifts and places every box once; the
one trained on the measured label places none. Both follow their own label
on held-out data. While the hand holds a box, the measured opening is the
box's width, and a model taught it closes to that width and grips with
almost nothing. A model does not stop once the box is placed (the
demonstrations end there): the table counts the first placement and the
state at the end apart, and "touched again" counts a model coming back for
the box.

**Predict the command for handheld-style data (ROADMAP F8).** Handheld data
records only the measured pose, and a policy trained on it does not push
(HANDOFF §7). `relabel_command.py` fits a correction model on a dataset whose
command is known: the contact force K × (command − measured), in the TCP frame,
from the measured motion around each frame (2 frames back, 4 ahead: it is
offline) and the two skins. It writes a COPY with the new column
`extra.command_relabelled` = measured + predicted force / K, with the measured
rotation. The fit is cross-fitted: half the episodes are labelled by a model
fitted on the other half, so no label comes from a model that saw its own
command. `--model best` (default) fits a ridge regression on the summed skins
and a small convolutional encoder of the 12 × 6 grids (torch, CPU), and writes
the one with the lower error on contact frames. `meta/command_relabel.json`
holds both models' held-out scores and the error of no correction.
`swap_action_offline.py --source extra.command_relabelled` then makes the
training copy (stamped `command`, column `extra.command_relabelled`).
RUN_SHEETS sheet 8 has the whole run.

```bash
python crisp_gym/scripts/relabel_command.py --input /path/to/datasets/sim_button_k400/lerobot \
    --output /path/to/datasets/sim_button_k400_relabelled/lerobot --stiffness 400
```

```bash
python crisp_gym/scripts/swap_action_offline.py --input /path/to/datasets/sim_button_k400_relabelled/lerobot \
    --output /path/to/datasets/sim_button_k400_relabelled_cmd/lerobot --source extra.command_relabelled
```

On the simulated 400 N/m set (200 demonstrations, a cloud session, 20 s on a
CPU) the predicted command was 0.7 mm from the true one on contact frames
(encoder, R² 0.99), 2.0 mm with the linear model (R² 0.96), against 15.9 mm
with no correction; in free motion 0.5, 1.0 and 7.8 mm. On robot data the
inputs stay the skins and the motion: joint torque would fit better, but a
handheld device has none.

**Before fitting on real data: compare the recordings.** `inspect_tactile.py`
reports, per dataset, how often each skin reads and how hard ON contact frames
(percentiles over all frames mostly measure how often a skin touches), dead
taxels, readings with the gripper closed (self-contact, ROADMAP F9), contacts
and their length, TCP speed and the approach direction in the TCP frame, and
for robot data how the command gap grows with the reading. On FR3 data with
`extra.joints` and `extra.ext_torque` it also checks the skins against the force
the arm feels (the audit's TCP force from the joint torques, each episode's
resting torque removed): whether skin and arm agree on contact, whether skin
readings the arm does not feel come with the gripper closed (self-contact),
and whether the reading rises with the force. If the robot and
handheld data approach along different TCP axes, or their skins read on
different scales in contact, a model fitted on one will not carry over.

```bash
python crisp_gym/scripts/inspect_tactile.py /path/to/datasets/franka_electricbox/lerobot \
    /path/to/datasets/umi_electricbox/lerobot --json tactile_report.json
```

**Do the skins carry the load? (FR3 data.)** `score_tactile_force.py` predicts
the push at the TCP that the joint torques give, cross-fitted by episode, from
the motion alone and from the motion plus the skins (summed, as grids through a
small convolution, or as raw taxels with no layout), and scores each on held-out
episodes for frames where skin and arm both feel contact, skin only, arm only
and neither. If the skins add clearly to the motion on the `both` frames and
predict little load on the `skin only` frames, a correction model can use them.
`motion_net` is the control for `encoder`: the same network with the skins
blanked, so a gain from the encoder's non-linear use of the motion is not
counted as the skins'. The real skins are 6 rows × 12 columns, row by row
(`--tactile-shape 6 12`, RUN_SHEETS sheet 27 step 7; the default 12 × 6 is the
button simulation's, another order).

```bash
python crisp_gym/scripts/score_tactile_force.py /path/to/datasets/franka_electricbox/lerobot \
    --tactile-shape 6 12 --json scores.json
```

The same models on the command instead (`--target command --stiffness K`):
they predict K × (command − measured), the push the recorded command asked
for, which `relabel_command.py` fits; `none` (the measured pose as the label)
is the error to beat, also in mm. This is ROADMAP F8 step 2 on real robot data
(RUN_SHEETS sheet 23). For a labelled copy from real skins, give
`relabel_command.py` `--log-readings --tactile-shape 6 12`.

```bash
python crisp_gym/scripts/score_tactile_force.py /path/to/datasets/franka_electricbox/lerobot \
    --tactile-shape 6 12 --target command --stiffness 400
```

**Two recordings' skins side by side (`compare_tactile.py`).** The robot
recording first (Franka teleop), then the handheld one (UMI). On each skin's
contact frames, with the same bins for both: (1) where each taxel reads and how
hard; (2) the summed reading, the taxels lit and the reading per lit taxel,
with the ratio split exactly (geometric means: summed = taxels lit × reading
per lit taxel), so "reads 4× harder" shows as more taxels and/or harder each;
(3) contact durations and the TCP speed in contact; (4) contact frames by
gripper opening; (5) the summed reading around contact onsets; (6) whether a
linear classifier tells the recordings apart from the skins alone, and the
force an encoder fitted on the robot's arm force (FR3 joint torques) predicts
on the handheld contacts, as recorded and level matched. It writes a compact
summary JSON (about 10 KB, made to be pasted back from a terminal) and a
self-contained HTML page that draws every chart from it; `--render` turns a
summary into the page again (`--fragment` for an artifact). Read-only; part 6
needs torch (`--no-transfer` skips it).

```bash
python crisp_gym/scripts/compare_tactile.py /path/to/datasets/franka_electricbox/lerobot \
    /path/to/datasets/umi_electricbox/lerobot --json compare.json --html compare.html
```

**Fit on robot data, label other data (`--fit-on`).** The real use: robot
teleoperation (command known) teaches the model, handheld data (no command) is
labelled. `--fit-on ROBOT_DATASET --input OTHER_DATASET` fits on the first, on
all of it after a cross-validated score on its held-out episodes, and labels
the second from its motion and skins only; the second's own command column, if
it has one, is never read. In simulation, `--true-force-key extra.contact_force`
also scores the labels against the true contact force, on contact frames (in
free motion the robot's push is its lag, which a contact force does not hold).
RUN_SHEETS sheet 9 does it with demonstrations held by a 2000 N/m "hand".

```bash
python crisp_gym/scripts/relabel_command.py --fit-on /path/to/datasets/sim_button_k400/lerobot \
    --input /path/to/datasets/sim_button_hand2000/lerobot \
    --output /path/to/datasets/sim_button_hand2000_relabelled/lerobot \
    --stiffness 400 --model linear --true-force-key extra.contact_force
```

There (cloud session, 2026-12-01), fitted on the 400 N/m robot set: the linear
model's label was 2.9 mm from what the true contact force asks of the robot
(R² 0.90), the encoder's 4.5 mm (R² 0.75), no correction's 15.8 mm. The encoder
is the better one on held-out ROBOT episodes (0.7 against 2.0 mm) but carries
less over to data held differently; shorter training or keeping the motion out
of its network (R² 0.88) did not close the gap. Use `--model linear` for data
that a different holder produced; `best` picks by the robot data's score alone.

**A tactile corrector on top of a UMI-style policy (`tactile_corrector.py`).**
The online alternative to relabelling: keep the policy trained on the measured
label and add, every frame, the push a second, small model predicts from both
skins (this frame and the two before), the measured position of the two frames
before and the policy's next targets (no task state): the command becomes the
policy's target + R f̂ / K. It is fitted on a dataset whose command is known,
on the push one frame ahead, K R^T (command[t+1] − label[t]); the dataset must
be the one as written (its `action` is the label), not a command copy. It
writes `corrector.json` and `model.pt`, and prints its error on contact and
free-motion frames against no correction and against holding the present push.
`button_rollout.py --corrector DIR` puts it on top of every source; `--replay
measured` / `--replay command` play each setup's own demonstration label
instead of a model. RUN_SHEETS sheet 19 has the run.

```bash
python crisp_gym/scripts/tactile_corrector.py --dataset /path/to/datasets/sim_button_k400/lerobot \
    --heldout /path/to/datasets/sim_button_k400_heldout/lerobot --stiffness 400 \
    --output /path/to/correctors/button_k400
```

```bash
python crisp_gym/sim/button_rollout.py --replay measured --corrector /path/to/correctors/button_k400 \
    --checkpoint /path/to/train/sim_dit_k400_measured/checkpoints/012570/pretrained_model
```

On the simulated button at 400 N/m (2026-12-13): with the corrector the
measured label, replayed, clicks 86 % (0 % alone) at the force the button
needs; the measured-label DiT clicks 22–40 % over two draws on the spring and
the FR3 (0 % alone, the command DiT 72–74 %): the corrector pushes, but the DiT
leaves the button on its own timing, before most clicks.

**A wrong button position (`--button-offset-mm`).** `button_rollout.py
--button-offset-mm DX DY DZ` moves the button position the models read by that
much (mm, world frame: x along the jaw axis, y along the fingertips, z up), the
simulation's stand-in for a camera that places it wrongly. The button itself,
the scoring and the reference keep the true position; a corrector fitted with
`--button` reads the moved position, as the models do (one fitted without it
reads no button); replays read no observation, so it does not reach them. The table's "touched" column
counts rollouts whose fingertips pushed on the cap. RUN_SHEETS sheet 20 has the
sweep.

```bash
python crisp_gym/sim/button_rollout.py --button-offset-mm 0 0 -5 \
    --checkpoint /path/to/train/sim_dit_k400_measured/checkpoints/012570/pretrained_model \
    --corrector /path/to/correctors/button_k400 --no-reference
```

On the simulated button at 400 N/m (2026-12-13): with the button believed 2–10
mm lower the measured DiT with the corrector clicks 92–100 % but pushes 2–10 ×
what the button needs (median; up to 261 N): the corrector has no ceiling.
Believed 2–5 mm higher it clicks 0–4 %, and sideways it pushes less. The
command DiT holds the higher and sideways offsets (to 12 mm) and fails the lower
ones (4 % at −5 mm).

**A corrector that sees the button, fitted on shifted plans, with a ceiling.**
`tactile_corrector.py --button` also reads the button position the policy reads
(`observation.state.button_in_tcp`); `--shift-height-mm LO HI` also fits on
`--shift-copies` (default 4) copies whose plan and button reading are moved by
one height per episode in [LO, HI] mm, the target dropping by the push the moved
plan already makes; `--score-shift-mm LO HI` scores the held-out data shifted
too. corrector.json records `largest_push_n`, the largest push of the data;
`button_rollout.py --push-ceiling-n N` holds the corrector's push to N.
RUN_SHEETS sheet 21 has the runs.

```bash
python crisp_gym/scripts/tactile_corrector.py --button --shift-height-mm -10 5 \
    --dataset /path/to/datasets/sim_button_k400/lerobot \
    --heldout /path/to/datasets/sim_button_k400_heldout/lerobot --stiffness 400 \
    --output /path/to/correctors/button_k400_B_button_shift
python crisp_gym/sim/button_rollout.py --button-offset-mm 0 0 -5 --push-ceiling-n 15.2 \
    --checkpoint /path/to/train/sim_dit_k400_measured/checkpoints/012570/pretrained_model \
    --corrector /path/to/correctors/button_k400_B_button_shift --no-reference
```

On the simulated button at 400 N/m (2026-12-13), the measured DiT with that
corrector and a 15.2 N ceiling clicks 50–80 % with the button believed 10 mm
lower to 5 mm higher (74 % without an offset; the command DiT 4–86 %), at about
the force the button needs; reading the button without the shifts does not
help, and sideways no corrector helps.

**Past the training range.** `tactile_corrector.py --force-excess LO HI` also
fits on `--excess-copies` (default 1) copies of the contact frames whose skins
are scaled so that their total at t lands in [LO, HI] times the largest total
of `--dataset` (1 <= LO <= HI), the target kept: it learns to push less than it
feels where it feels more than the data ever held. Only frames whose total is
at least a quarter of the largest are copied. The held-out data is scored the
same way.

```bash
python crisp_gym/scripts/tactile_corrector.py --button --shift-height-mm -10 5 \
    --force-excess 1.1 4 --dataset /path/to/datasets/sim_button_k400/lerobot \
    --heldout /path/to/datasets/sim_button_k400_heldout/lerobot --stiffness 400 \
    --output /path/to/correctors/button_k400_BE
```

**The corrector refitted on a Franka recording (`refit_corrector.py`).**
Offline and read-only: it fits the same network on recordings whose command is
known and says how close its command comes to the operators' at the latch, on
episodes it never saw, beside the same network without skins and two simple
rules (push at the push cap while the skins touch). It needs the JSON that
`latch_presses.py --json` wrote, and torch; it runs on the CPU and writes no
model. RUN_SHEETS sheet 35 runs it and says how to read the report.

```bash
python crisp_gym/scripts/refit_corrector.py latch_presses_marked.json --json refit_corrector.json
```

**The add-on for GR00T, trained to know the stage (`train_addon.py`).** The
same recordings and JSON, plus the wrist camera's videos, on the GPU PC. A
small image model reads the stage from one picture (on the way, at the latch,
handle out), and the stage decides what the command does over GR00T's targets
(`addon_live.py`): it goes on slowly in front of the latch until the skins
touch, pushes and holds until the handle is out, and goes sideways and back in
the door's pull. `--side-mm` holds what is added sideways and back, `--near-mm`
says how near the latch it starts, `--cap-mm` is the robot's push cap (20). The
dataset is only read; `--output` saves the add-on in a new folder, which the
policy `addon_policy` runs on the robot (§9 "Deploy GR00T with the add-on").
RUN_SHEETS sheet 38 runs the training and says how to read the report.

```bash
python crisp_gym/scripts/train_addon.py latch_presses_marked2.json --json addon3.json --output addon3
```
