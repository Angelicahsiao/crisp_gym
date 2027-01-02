# Development Handoff Notes — crisp_gym / crisp_py UMI pipeline

**Start with `GUIDANCE.md`.** It says which sections of this file matter for
which task, lists what must never break with the test that pins each item, and
holds the clean-up packages. `ROADMAP.md` lists the unfinished and untested
features and how to finish each. This file is the detail behind both.

Instructions for future AI-assisted development sessions on these repos.
Read this FULLY before changing anything related to the UMI handheld pipeline,
pose representations, or model serving. These notes capture decisions that are
easy to get subtly wrong.

Repos involved (same owner, branch conventions apply to all):
- `crisp_gym` — envs, recording, training wrapper, (future) inference client
- `crisp_py` — robot/gripper/camera/sensor ROS2 clients, `OrientationRepresentation`
- `universal_manipulation_interface` — reference only, DO NOT modify; we mirror
  its conventions (rot6d, relative pose, wrt_start observation)

---

## 1. Non-negotiable conventions (breaking any of these silently corrupts data/training)

### 1.1 Pose layout (rot6d, UMI convention)
- Cartesian obs: `[x, y, z, r00, r01, r02, r10, r11, r12]` — 9D.
  The 6 rotation numbers are the **first two ROWS** of the 3x3 rotation matrix,
  flattened row-major (UMI / pytorch3d convention — NOT columns).
- Action: the same 9D pose + 1 gripper = 10D.
- Identity rotation in rot6d = `[1,0,0, 0,1,0]`. Identity pose = `[0,0,0, 1,0,0, 0,1,0]`.
- Decoding uses Gram-Schmidt (`rot6d_to_mat` in
  `crisp_gym/scripts/lerobot_relative_pose.py`) — network outputs are not
  perfectly orthonormal.
- Set via `orientation_representation: "rotation_6d"` (enum member `ROTATION_6D`
  in `crisp_py/utils/geometry.py`). Do not switch representations without
  re-recording or migrating existing datasets.


- Canonical in-package implementation: `crisp_gym/util/rot6d.py`. The two
  standalone scripts keep local copies by design (no crisp imports).
- DEPLOY INVARIANT: every action of a relative-action chunk is composed
  against the pose captured at the chunk's OBSERVATION time
  (`RemotePolicy._chunk_base`), never the live execution-time pose —
  per-step composition re-adds executed motion and compounds within the
  chunk. Regression-tested in tests/test_pose_math.py.

### 1.2 What is stored on disk vs what the model sees
- **On disk (Parquet, LeRobot format): ABSOLUTE poses.** Never store relative
  poses in the dataset. `observation.state.cartesian` = absolute TCP pose in
  the recording world frame; `action[t]` = absolute TCP pose at t+1
  (1-step lookahead, see `make_record_fn` in
  `crisp_gym/record/record_functions.py`).
- **At training time**: `crisp_gym/scripts/lerobot_relative_pose.py`
  (`RelativePoseDataset`) converts to relative inside `__getitem__`, AFTER
  LeRobot's `delta_timestamps` temporal stacking:
  `T_rel = T_current^-1 @ T_target` with the base = LAST frame of the obs
  window (the current frame). This mirrors UMI `umi_dataset.py`
  (`base_pose_mat = pose_mat[-1]`, `pose_rep='relative'`).
- The wrapper converts `observation.state.cartesian`, `action`, AND the
  CONCATENATED `observation.state` (pose dims only; gripper/extras pass
  through), then APPENDS the wrt-start rot6d to `observation.state` — final
  model input `[rel_pose9, gripper1(, extras...), rot_wrt_start6]` = UMI's
  16-D low-dim state (position-wrt-start deliberately excluded, as in UMI).
  `observation.state` is what lerobot-0.4.4 policies actually consume
  (OBS_STATE queue); the wrapper also widens its `meta.features` entry so the
  policy input layer is sized correctly. THREE checkpoint generations exist:
    1. absolute (pre-conversion wrapper; no pose_repr.json) — ABSOLUTE 10-D
       state input (relative actions were always correct);
    2. relative 10-D (state converted, no wrt-start appended);
    3. relative_wrt_start 16-D (current — `state_includes_wrt_start: true`
       in pose_repr.json).
  Deployment (`relative_lerobot_policy`, and later the remote server) keys
  its obs conversion off the stamp (`state_input: auto`) — never deploy a
  checkpoint with another generation's obs semantics. Deploy-side wrt-start:
  computed from ABSOLUTE poses FIRST (episode start = first obs after reset,
  NOISE OFF), then the relative conversion rewrites dims 0-8 only.
- Consequences the next developer must preserve:
  - Current obs frame becomes identity (pos zeros + rot6d [1,0,0,0,1,0]) — this
    is CORRECT, not a bug. Information lives in the t-1 frame and images.
  - Relative conversion CANNOT be pre-baked into Parquet per-row: obs[t-1] must
    be relative to obs[t], which depends on which frames the sampler pairs.
  - Normalization stats MUST be recomputed on relative values
    (`recompute_relative_stats`) — LeRobot's stats are computed on the absolute
    disk values and are wrong for the converted tensors.

### 1.3 wrt_start observation
- `observation.state.rot_wrt_start` (rot6d of each obs frame relative to the
  episode-start pose) is generated BY THE WRAPPER at load time, rotation-only,
  with additive noise scale 0.05 on the start pose (UMI's HACK in
  umi_dataset.py:314). It is NOT in `dataset.meta.features`; policy configs
  must declare it explicitly as an input feature.
- UMI records the full start pose but feeds only rotation to the policy
  (position-wrt-start is deliberately commented out in UMI — do not "fix" this
  by adding position; it would break spatial generalization).
- Since the 16-D state change (§1.2), the wrt-start rot6d ALSO gets appended
  into `observation.state` — that is how it actually reaches a lerobot-0.4.4
  policy (the standalone `rot_wrt_start` key is not consumable there). The
  standalone key is still emitted for stats/debugging.

### 1.4 Frames and calibration
- `T_tcp = tx_world_correction @ T_optitrack_body @ tx_body_tcp`
  (left = world-side correction, right = tool-side offset; see
  `UmiHandheldEnv._pose_msg_to_array`). Both currently identity.
- Because training uses relative pose, the WORLD frame cancels — no
  OptiTrack-to-robot-base calibration is needed, and this was verified
  numerically (world-frame invariance test).
- What does NOT cancel: `tx_body_tcp` (an axis/origin error here conjugates
  every relative motion: T_rel = E^-1 T^-1 T' E). The handheld TCP frame must
  match the robot URDF TCP convention (for Franka `fr3_hand_tcp`: z = approach
  through fingertips, y = jaw axis; origin between fingertips).
- Deployment composition: `T_cmd = T_current_robot_tcp @ T_rel`, using the TCP
  pose captured AT OBSERVATION TIME (not at action-receive time).

### 1.5 Gripper
- Stored normalized to [0,1] via `max_gripper_width` (0.09 m default) — same
  scaling must be used for handheld recording AND robot deployment.
- Gripper dim passes through all pose conversions untouched.

### 1.6 torchcodec + forked DataLoader workers — TRAINING GOTCHA (SOLVED in-script)
- Symptom: training via `lerobot_relative_pose.py` with the default
  `torchcodec` backend dies at step 0 in a DataLoader **worker** with
  `RuntimeError: Could not push packet to decoder: Invalid data found`.
- ROOT CAUSE (verified): NOT the videos and NOT a seek bug. The videos decode
  fine — plain `lerobot-train` works, and `--num_workers=0` works. The wrapper's
  `recompute_relative_stats` ran in the MAIN process and opened torchcodec
  decoders; the DataLoader then FORKS workers, which inherit that torchcodec
  state broken and crash. torchcodec decoders are not fork-safe.
- FIX (in `lerobot_relative_pose.py`, `recompute_relative_stats`): the stats
  keys are all low-dim poses, so the pass temporarily no-ops the dataset's
  `_query_videos` — no decoder is opened in the main process, workers make
  fresh ones, torchcodec runs at full `--num_workers`. DO NOT reintroduce video
  decoding into that pass.
- Fallbacks if a future change breaks this: `--dataset.video_backend=pyav`
  (correct, slower) or `--num_workers=0` (no fork, slow).
- lerobot >=0.5 / 0.6.1 (SPAWN DataLoader): the crash is FORK-only — spawn
  workers start fresh and never inherit the main process's decoders, so the
  no-op is unnecessary there. 0.6.1 REMOVED the video-query method entirely
  (`lerobot_dataset.py` has no `_query_videos`; decode goes through
  `_video_backend` / `get_safe_default_video_backend`), so `_disable_video_query`
  finds nothing and logs INFO that the guard was skipped harmlessly. VERIFIED:
  full relative training runs to completion on 0.6.1 + torchcodec + num_workers=4
  with no decoder crash. If you ever force
  `--dataloader.multiprocessing_context=fork` on 0.6.1, find the new decode entry
  point and add it to `_VIDEO_QUERY_ATTRS`, or the fork crash returns. The no-op
  stays essential on 0.4.x (fork).

### 1.7 Joint torques (`extra.ext_torque`, FR3)
- The torque the ROBOT exerts, per joint, not the one the world puts on it:
  pinv(Jᵀ) τ is the force the fingertips put on the world.
  `inspect_tactile.arm_force` returns it as `push_tcp`; positive along TCP z
  is a press where the fingertips point. Read the other way, every latch
  press on `franka_electricbox` was a pull that fell as the command led
  further (2026-12-22). `latch_presses.py` prints the check: the push against
  the command lead along TCP z must rise (Spearman > 0, a slope near the
  stiffness). On all 100 episodes: Spearman +0.89, 260 N/m (sheet 27). The
  slope converts no force into a lead: the push is not one line (§7, sheet
  31).

---

## 2. File map (UMI pipeline; the `claude/vigilant-tesla-VZJT6` work is merged)

| File | Role |
|---|---|
| `crisp_gym/envs/umi_handheld_env.py` | Recording env: subscribes OptiTrack PoseStamped + Float32 gripper width; no robot. `_HandheldRobotStub` satisfies `get_features()`. |
| `crisp_gym/config/envs/umi_handheld.yaml` | Topics, rot6d, identity transforms, `max_gripper_width`. |
| `crisp_gym/record/record_functions.py::make_record_fn` | Config-driven recorder; 1-step lookahead pairing done per RecordConfig. |
| `crisp_gym/scripts/record_umi_handheld.py` | Recording entry point (KeyboardRecordingManager: r/s/d/q). |
| `crisp_gym/scripts/lerobot_relative_pose.py` | Training-side dataset wrapper + `lerobot-train` launcher (patches `make_dataset`). Converts `observation.state.cartesian`, `action`, AND the CONCATENATED `observation.state` (§1.2); recomputes relative stats; stamps `pose_repr.json` into the output dir. Runs on the GPU PC, needs only lerobot/torch/numpy — NO crisp imports, keep it that way. |
| `crisp_gym/scripts/score_tactile_force.py` | Read-only, FR3 data: held-out scores (cross-fitted by episode) of models predicting the push at the TCP from the joint torques out of the motion alone, the same with the encoder's network (`motion_net`, the control), + summed skins (ridge), + grids (conv, layout assumed), + raw taxels (dense, no layout), per kind of frame (both / skin only / arm only / neither); log1p readings by default; `none` predicts nothing. Answers whether the skins carry the load before F8 uses them. `--target command --stiffness K`: the same models on K × (command − measured), relabel_command's target, also in mm (RUN_SHEETS sheet 23). `tests/test_score_tactile_force.py`. |
| `crisp_gym/scripts/compare_tactile.py` | Read-only: two recordings' skins side by side, robot first (Franka teleop, UMI handheld): per-taxel maps, summed reading / taxels lit / reading per lit taxel with the ratio split exactly (geometric means), contact durations and TCP speed, gripper opening, the reading around onsets, a linear classifier telling them apart, and an encoder fitted on the robot's arm force applied to the other (torch). Writes a compact summary JSON (paste-back) and a self-contained page (`compare_tactile_page.py` + `.html`; `--render`, `--fragment` for an artifact). `tests/test_compare_tactile.py`. |
| `crisp_gym/scripts/rest_offset.py` | Read-only, robot data with a command: command − measured in the base frame on frames where the TCP and the command have both been still (5 mm/s, 5 deg/s, 0.5 s) out of contact (`audit_command_residual.torque_contact`, the skins): what the controller leaves at rest, without step I's lag. Per axis median, p10 / p90, N at `--stiffness`, each episode's median; rests before the command first moves apart. The simulation needs the arm within about 0.4 N of its command at rest (RUN_SHEETS sheet 23, Part C). `tests/test_rest_offset.py`. |
| `crisp_gym/scripts/rest_offset_live.py` | On the robot (ROS, crisp_py): homes to the env's `open_pose` (`--home none`: stays where the arm is, e.g. where a press starts), then `env.reset()` sets the command at the arm's pose and switches on the impedance controller, as every recorded episode starts; after that it only reads. Prints command − measured over the first seconds with the external joint torques hands off, then the readings `rest_offset_readings.py` takes, then `rest_offset_summary.py`'s summary. `--record DIR` keeps each run in a new folder under DIR: `log.txt`, `report.json` (readings, each typed line with its time, summary, settings) and `samples.csv` (every sample: time, TCP, command, gap, joint angles, external torques), each written as it goes and never overwritten; Ctrl-C loses nothing. RUN_SHEETS sheet 24. `tests/test_rest_offset_live.py` (fake env; `main` with ROS faked). |
| `crisp_gym/scripts/rest_offset_readings.py` | numpy only, imported by `rest_offset_live.py` beside it: readings with nothing typed while the arm is held. A nudge is read once the arm rests again (still 1.5 s, no hand on) and named after where it came back from, the far end of its last excursion (not the largest push since the last rest: the second robot run); a hand is a change over 2 Nm of the external joint torques from their hands-off level (rests differ by up to 1.1 Nm), and a rest it holds is reported once (without torques a hold reads as a rest); pulls take forces typed first, each read when held still further along the pull with the torques over 0.5 Nm off their level when the forces were typed; notes are read after a countdown. Each reading keeps the joint angles and torques. `tests/test_rest_offset_readings.py` (fake arm on a timeline). |
| `crisp_gym/scripts/rest_offset_summary.py` | numpy only, imported by `rest_offset_live.py`: the first seconds (sampled, at fixed marks, the TCP's slide), the rests per axis (every hands-off rest, the start included, lowest first; the band their lowest and highest bound from inside, since a fast return overshoots into it), the pulls (a line per direction, both ways the steady force and friction in N). `tests/test_rest_offset_summary.py`. |
| `crisp_gym/scripts/log_skins.py` | On the robot (ROS, no crisp_py), only listens: every message of the topics given (the skins'; any other, e.g. `/current_pose`) to a CSV per topic in a new folder, a row as it comes, plus `summary.json` (messages, taxels, rate, longest gap). The skins' topics and message types are the owner's and not in this repository, so the type is looked up in the ROS graph and every number of the message becomes a column named by its path (`data[0]`), raw. Rows carry `time.monotonic()`, the clock of `rest_offset_live.py`'s `samples.csv`, so skins and arm are joined by `t_s`. Ctrl-C and `kill` both end with the summary. RUN_SHEETS sheets 25 and 26. `tests/test_log_skins.py` (ROS faked; also run once against ROS 2 Humble in a container, made-up skins, 2026-12-21). |
| `crisp_gym/scripts/inspect_tactile.py` | Read-only report comparing datasets before F8 on real data (with FR3 joint torques also: the skins against the TCP force from `audit_command_residual.py`'s step C, resting torque removed: agreement on contact, skin-only readings with the gripper closed, reading vs force): per skin the contact share and, on contact frames only, the summed reading and taxels lit, dead taxels, readings with the gripper closed (self-contact, F9); contacts and their length; TCP speed and the approach direction in the TCP frame; for robot data the command gap on contact vs free frames, its TCP direction and its rank correlation with the reading. Reads only the 72-taxel columns. `tests/test_inspect_tactile.py`. |
| `crisp_gym/scripts/latch_presses.py` | Read-only, GPU PC (numpy, pandas, pyarrow): the latch press in every episode of a Franka recording with `tactile_raw/` (`franka_electricbox`). Frames and skins on the recording PC's monotonic clock, the join checked by value; per pad the zero and noise; the press found by the arm: of its tries at the latch (pushes along the fingertips with the gripper closed, reaching 5 N, near the latch position from the arm), the one that worked, by the owner's marks (`--success`) or `--rule` (`latch_attempts.py` beside it), measured on the skins' contact then if they saw it (without torques: their first closed contact) with sheet 26's definitions; the command lead and the joint-torque push (`inspect_tactile.arm_force`) at the click; the travel; where the fingertips point; the latch position per block (median, robust spread); the push against the command lead (the sign check). `latch_summary.py` beside it pools and prints. RUN_SHEETS sheet 27. `tests/test_latch_presses.py`. |
| `crisp_gym/scripts/latch_attempts.py` | Imported by `latch_presses.py`: the arm's presses with their dataset frames, the tries at the latch, the door's pull, the try that worked (the owner's mark, else `--rule`), every rule scored against the marks, the tries that worked against those that failed before them. `tests/test_latch_attempts.py`. |
| `crisp_gym/scripts/latch_frames.py` | Read-only, GPU PC (PyAV, Pillow): from `latch_presses.py --json`, one picture per episode with the wrist camera at each try, and `attempts.csv` to mark the try after which the handle is out; never overwrites a CSV. RUN_SHEETS sheet 27. `tests/test_latch_frames.py`. |
| `crisp_gym/scripts/latch_camera_check.py` | Read-only, GPU PC (torch, torchvision, PyAV): can the wrist camera tell where the latch is? Trains `latch_finder.py` on the recordings' approaches and scores one reading per unseen episode, in mm, against the touch and beside two guesses with no camera; how far it leans toward where the arm was heading (first tries beside the latch); the least it can be off (two models that share no episode). RUN_SHEETS sheet 34. `tests/test_latch_camera_check.py` (numpy model). |
| `crisp_gym/scripts/latch_approaches.py` | Imported by `latch_camera_check.py` (and by `train_addon.py` to read the videos): from `latch_presses.py --json`, each picture before an episode's first try with the latch in the TCP frame as its label; measures how long the pictures lag the poses. Same test. |
| `crisp_gym/scripts/latch_finder.py` | Imported by `latch_camera_check.py` (and by `addon_picture.py` for the weights and the changes of light): one wrist picture to x, y, z in mm (ResNet-18 from ImageNet weights, 32 keypoints). Not the simulation's finder (`camera_sim/finder.py`, outside git). `tests/test_latch_finder.py` (needs torch). |
| `crisp_gym/scripts/latch_backoff.py` | Read-only, any machine (numpy, pandas, pyarrow): from a Franka recording with joint torques and the owner's marks (`attempts.csv`), how the operators backed off: each try (`latch_attempts.py`, sheet 27's settings) labelled worked, failed before it or after it; its longest stretch over 18 N, the time from its hardest push to its end, the pull back and the time to the next try; the rule "push reaches F N with under D mm moved" scored on the failed and the worked tries, each episode left out. RUN_SHEETS sheet 30. `tests/test_latch_backoff.py`. |
| `crisp_gym/scripts/push_cap_check.py` | Read-only, any machine (numpy, pandas, pyarrow): from a Franka recording with joint torques, the command and the owner's marks, which lead gives which push and what a push cap (`max_push_lead_m`) would have touched: the push against the command's lead along the fingertips on the tries' frames (a line, the lead for a force, the push per band of lead), and per cap lead the frames with no contact or other contact over it and the tries (worked, failed; sheet 30's) over it before their hardest push. RUN_SHEETS sheet 31. `tests/test_push_cap_check.py`. |
| `crisp_gym/scripts/push_cap_live.py` | On the robot (ROS, crisp_py): homes to `open_pose`, `env.reset()`, then holds that command at 15 Hz through the deploy env's step limit, push cap (`--cap-mm`) and workspace box, calling those functions, not `env.step`, while a scale pulls the gripper back along the fingertips. Each hold is read by itself and paired with the reading typed next; the summary gives the line of scale against lead under the cap, the level past it and the joint torques against the scale. `--record DIR` as `rest_offset_live.py`. RUN_SHEETS sheet 32. `tests/test_push_cap_live.py` (fake FR3 at home, 400 N/m; `main` with ROS faked). |
| `crisp_gym/scripts/push_cap_readings.py` | numpy only, imported by `push_cap_live.py`: back and lead along the measured fingertips, the push from the joint torques less their level at rest (`audit_command_residual.py`'s Jacobian), holds (still 1.5 s, 3 mm from rest) read once, typed readings (N or kg) to the last hold, the summary. `tests/test_push_cap_live.py`. |
| `crisp_gym/scripts/pad_layout.py` | Read-only, any machine (numpy): from `latch_presses.py --json`, which way of folding each pad's 72 values into rows and columns makes the clicks' readings one patch (pad shapes only: 6 × 12, 8 × 9, 9 × 8, 12 × 6, row by row or snake); resamples the episodes. RUN_SHEETS sheet 27 step 7. `tests/test_pad_layout.py`. |
| `crisp_gym/scripts/press_encoder.py` | Read-only, any machine (numpy, pandas; no torch): press or no press from the two skins alone, labels from the arm's presses (as `latch_presses.py`), each model scored only on episodes it never saw (5 folds; the last 30 %), one pooled table per split; `--save` writes the chosen model. RUN_SHEETS sheet 28. `tests/test_press_encoder.py`. |
| `crisp_gym/scripts/skin_frame_mean.py` | Read-only, any machine (numpy, pandas): each frame's skins (the newest raw row of each pad) against the mean of the raw rows the pad sent in the frame's period, which the tactile corrector was trained on in simulation; untouched, in contact, steady and changing frames, pooled over the episodes. RUN_SHEETS sheet 29. `tests/test_skin_frame_mean.py`. |
| `crisp_gym/scripts/relabel_command.py` | ROADMAP F8: writes a COPY of a dataset with `extra.command_relabelled`, the command PREDICTED from the measured motion and both skins (never from the command itself). The model (`command_correction.py` beside it: ridge on the summed skins, or a small conv encoder of the 12 × 6 grids, torch) is fitted on the dataset's own `extra.target_cartesian`, cross-fitted by episode so no label comes from a model that saw that episode. Target K × (command − measured) in the TCP frame; label = measured + R f̂ / K, measured rotation. `action` untouched; `meta/command_relabel.json` holds the scores. `--fit-on ROBOT_DATASET` fits on another dataset and labels `--input` without reading its command (handheld); `--true-force-key` scores against a simulated true force; `--log-readings` puts real skins' raw counts on a log scale (log1p, clipped at 0). `swap_action_offline.py --source extra.command_relabelled` makes the training copy. Tests: `tests/test_command_correction.py`, `tests/test_relabel_command.py`. |
| `crisp_gym/scripts/tactile_corrector.py` | ROADMAP F8 online: a small tactile model run EVERY FRAME on top of a policy trained on the measured (UMI-style) label, adding the push that policy never asks for: command = the policy's target + R f̂ / K. Inputs, causal only: both skins at t-2..t (`command_correction.TactileEncoder` with `skin_frames=3`), the measured position at t-2 and t-1, and the policy's plan (its chunk's targets for t..t+3; in training the dataset's label, `action`) — no task state. Target K R_t^T (command[t+1] − label[t]): the push one frame ahead, which LEADS the push already there while pressing (the offline relabeller's target does not, and online it would only hold the force: ROADMAP F8's trap). Fitted on a dataset whose command is known (refuses a command copy, whose `action` is not the label); writes corrector.json + model.pt; its table scores it against no correction and against holding the push of this frame read without error. `button_rollout.py --corrector DIR` runs it (`Corrector`: keeps its own past, `reset` per episode). NO CEILING by default: fitted under a plan that never enters the surface, it adds its push on top of whatever force the policy's own target makes, every frame; with the button position the DiT reads 2–10 mm low it reached 261 N (sheet 20). `Corrector(..., max_push_n=N)` / `button_rollout.py --push-ceiling-n N` hold the size of f̂ to N (direction kept); corrector.json records `largest_push_n`, the largest push of the recorded data. `--button` adds the button position the policy reads at t (`observation.state.button_in_tcp`, appended to the motion block; at run time `Corrector.force(..., button)`, required then). `--shift-height-mm LO HI` (+ `--shift-copies`, default 4) also fits on copies whose label and button reading are moved by one height d per episode (world z), the target computed from the moved label so it drops by K R^T d; the skins and the past stay as recorded. `--score-shift-mm` scores the held-out data shifted too. `--force-excess LO HI` (+ `--excess-copies`) also fits on copies of the contact frames whose skins total LO..HI × the largest total, target kept (back-off). A corrector.json with `felt_totals: {largest_skin_total: L}` reads also the felt total of both skins at t-2, t-1, t over L, ending the motion block (`with_felt_totals`, added at run time by `Corrector.force`): 1 at the largest total of its training data, more past it. This file does not fit such models; the back-off prototypes do (outside the repo). RUN_SHEETS sheets 19–21. Tests: `tests/test_tactile_corrector.py`, `tests/test_sim_button_rollout.py`. |
| `crisp_gym/scripts/refit_corrector.py` | Read-only, any machine with torch (CPU): the corrector's network fitted on a Franka recording, from `latch_presses.py --json`, and scored at the latch on episodes it never saw, beside the same network without skins and two simple rules (push at the push cap while touching). It reads both skins (log counts, 6 × 12), the last positions and the planner's next targets, and learns how far the command leads the arm, in mm, held at the cap. Writes no model. RUN_SHEETS sheet 35. `tests/test_refit_corrector.py`. |
| `crisp_gym/scripts/train_addon.py` | Read-only for the dataset, GPU PC (torch, torchvision, PyAV): trains the add-on that sits on GR00T, from `latch_presses.py --json` with the owner's marks: a stage reader (one wrist picture) and `refit_corrector.py`'s network, which learns how far the command went in each press and what it added in the door's pull; scores both on episodes they never saw, put through the live rule; `--output` saves them with the rule and the pictures' size (`addon_run.save`). ROADMAP F8 step 3, RUN_SHEETS sheet 38. `tests/test_train_addon.py`. |
| `crisp_gym/scripts/compare_skin_rates.py` | Read-only, any machine with torch (CPU): `train_addon.py`'s push network fitted on 1 reading of each skin a frame, on the mean of the frame's 15 and on all 15 (from `tactile_raw/`, cut by time, none later than the frame), scored on episodes it never saw. Saves no model. ROADMAP F8, RUN_SHEETS sheet 40. `tests/test_compare_skin_rates.py`. |
| `crisp_gym/scripts/addon_live.py` | numpy only: what the add-on commands, once per step (`Live`, with its settings `Rule`: 20 mm cap, the slow move after 1 s; owner, 2027-01-01): the slow forward move in front of the latch, the push that holds, the door's pull. `train_addon.py` runs the same code over the recordings, `addon_run.py` on the robot. `tests/test_addon_live.py`. |
| `crisp_gym/scripts/addon_run.py` | The add-on one frame at a time, without ROS (torch to read and ask the networks): `save` and `restore` (the folder on disk; `restore` refuses one from before sheet 38), `Touch` (the skins' zero and touch) and `Run`. On a recording it does in every frame what `train_addon.py`'s replay does. `tests/test_addon_run.py`. |
| `crisp_gym/policy/addon_policy.py` | The policy `addon_policy`, robot PC: GR00T drives through `relative_lerobot_policy.py` and gets no sensor; `addon_run.py` may change the place of its target, never the turning or the gripper. Configs: `groot_addon_policy.yaml`, and `groot_addon_watch_policy.yaml`, where GR00T drives alone and the add-on only logs. Whoever drives, the command leads the fingertips by the add-on's cap at most. Refuses another camera or other skins at the start, other controller settings before each episode. ROADMAP F8 step 4, RUN_SHEETS sheet 39. `tests/test_addon_policy.py`. |
| `crisp_gym/scripts/addon_log.py` | numpy only: a CSV per episode of what the add-on saw and did, and the command that prints a run from it (rate, stages, every slow move and push, the push in newtons). `tests/test_addon_log.py`. |
| `crisp_gym/scripts/addon_stages.py` | numpy only, imported by `train_addon.py`, `addon_run.py` and `addon_live.py`: the stage labels (none between a press's start and its let-go) and `Follower`, the live switch (handle out after 5 sure readings, then for good). `tests/test_addon_stages.py`. |
| `crisp_gym/scripts/addon_replay.py` | numpy only, imported by `train_addon.py`: the live rule run over the recordings: when it would push or go on, and how far the operators' command had gone until the picture saw the handle out. `tests/test_addon_replay.py`. |
| `crisp_gym/scripts/addon_picture.py` | Imported by `train_addon.py` and `addon_run.py`: `shrink` (the picture by block means, for the videos and the live camera alike) and `StageReader` (ResNet-18: on the way, at the latch, handle out). `tests/test_addon_picture.py` (part needs torch). |
| `crisp_gym/scripts/addon_report.py` | numpy only, imported by `train_addon.py`: its printed report. `tests/test_train_addon.py`. |
| `crisp_gym/scripts/memory_dataset.py` | `--in-memory` for `lerobot_relative_pose.py` (DiT launcher `IN_MEMORY=1`): reads a dataset WITHOUT cameras into tensors once and returns exactly LeRobotDataset's items (windows clamped to the episode, `_is_pad`, task), ~40x faster per item. Refuses a dataset with cameras. Imported by the trainer as a sibling module; torch only. `tests/test_memory_dataset.py` compares it item by item with the real LeRobotDataset. |
| `crisp_gym/policy/relative_lerobot_policy.py` | LOCAL deployment of a relative-pose rot6d checkpoint. VERIFIED on lerobot **0.6.1** (2026-09, `scripts/deploy_preflight.py`): `TrainPipelineConfig`, `get_policy_class`, `make_pre_post_processors` and `populate_queues` all still resolve, and `scripts/lerobot_relative_pose.py`'s own docstring says 0.4.4 AND 0.6.1. The former "robot lerobot == training lerobot == 0.4.4" claim was stale. Mirrors the REMOTE_INFERENCE.md division of labor: client (main proc) = obs history, obs-time chunk base, T_cmd composition, gripper unit conversion; worker (subprocess) = checkpoint + processors, window→queues→`predict_action_chunk`, and the server-side obs conversion `convert_window_state_to_relative` for relative-state checkpoints. Auto-detects the checkpoint generation from `pose_repr.json` (`state_input: auto`; missing stamp => absolute). Logs the first `observation.state` fed to the policy (absolute/relative eyeball check). Config: `config/policy/relative_lerobot_policy.yaml` (`device_max_width` REQUIRED); deploy env: `config/envs/ur7e_robotiq_deploy_umi.yaml` (rotation_6d + use_relative_actions:false + `primary` camera). ALSO deploys ABSOLUTE checkpoints via `action_repr` (auto\|relative\|absolute): absolute sends the model pose to the CIC directly (no T_base@T_rel), auto-detected from `action_repr.json` next to the checkpoint; config `config/policy/absolute_lerobot_policy.yaml`. GRIPPER OBS (UNIFIED): one convention everywhere — the crisp_py device value, `0=closed / 1=open`. `env._get_obs`, the record source `gripper.width_normalized`, the command side (`_set_gripper_action`), and `UmiHandheldEnv._get_obs` all use it, so `build_obs_frame` consumes the obs as-is (`g_dev = obs`) and only reference-rescales. (Historically `manipulator_env._get_obs` alone returned `1 - value`, forcing an un-invert here; that lone inversion was removed so all sites agree and deploy-recorded episodes are training-compatible.) Existing record-source datasets/checkpoints are unaffected — removing the `_get_obs` inversion and the `build_obs_frame` un-invert cancels to the same `device_to_ref(value)` fed before. `invert_gripper` still exists for the ACTION side of legacy migrated demos (default false for UMI). OPT-IN `async_inference` (default false = classic sync loop): prefetches the next chunk `prefetch_lead` steps early and collects it without blocking so the loop never stalls on inference (keep full denoising steps at rate); the swap indexes the prefetched chunk by the elapsed offset (`_pending_offset`) so it never re-commands passed poses. DEPLOY-ENV CONTRACT (must equal the training dataset's info.json): `observation.state` components/order via `observations_to_include_to_state` + `has_effort_feedback:false` + `sensor_configs:[]` (sensors are force-added to state), image keys via `camera_name`, and image `resolution` (crisp_py resizes to it — 224 for UMI). |
| `tests/test_relative_deploy.py` | Deploy math vs training reference on synthetic SE(3): composition inverts `make_relative`, obs-time chunk base, gripper ref<->device scaling parity with the record source, obs frame layout, training `observation.state` conversion, worker window conversion == training conversion. Numpy-only (torch stubbed). |
| `crisp_gym/scripts/migrate_euler_delta_to_rot6d.py` | One-time migration of LEGACY datasets (Euler pose + delta-command action from the old `stream_fn` recorder) to the UMI absolute rot6d schema. File surgery: copies the dataset (videos byte-identical, NO re-encode), rewrites only low-dim parquet columns (cartesian Euler(6)→rot6d(9), rebuilt `observation.state`, reconstructed `next_tcp_pose` action) + `info.json` + stats. Handles BOTH v2.x (`episode_*.parquet`) and v3.0 (`data/file-*.parquet` multi-episode + `meta/episodes/*.parquet` stats) layouts. USAGE.md §11. |
| `crisp_gym/scripts/postprocess_align_datasets.py` | Make datasets schema-identical so `aggregate_datasets` accepts them. Drops columns that are missing from some dataset OR whose dtype/shape differs (a 6-DOF `extra.joints` beside a 7-DOF one blocks the merge just as surely as a missing column; padding would fabricate data), prunes their stats from `meta/stats.json` AND the `stats/<key>/<stat>` columns in `meta/episodes/*.parquet`, reconciles the crisp_gym `video_info` block, and can unify `robot_type` (`--robot-type`, required to mix two arms). `--skip-contract-check` for a dataset whose `record_config.json` an earlier merge stripped. USAGE.md §6.1. |
| `crisp_gym/scripts/reencode_dataset_videos.py` | Re-encode a dataset's videos so a mixed-codec pair can merge (`aggregate_datasets` concatenates by STREAM COPY). `--inspect` walks all three metadata gates in lerobot's own order and names every blocker in one pass; it reimplements `features_equal_for_merge` rather than sampling keys, because a partial check reports a merge as fine that lerobot then refuses. Verifies every re-encoded file against the v3.0 many-episodes-per-mp4 layout: frame count, duration, each episode's stored timestamp offsets, sampled frame content. USAGE.md §6.2. |
| `crisp_gym/scripts/check_schema_drift.py` | Parquet columns vs `meta/info.json` features, plus (`--videos`) every episode's video reference resolved against the files present. Catches the DVC/git split-brain that produces `CastError: ... column names don't match` at TRAIN time — no merge-time gate looks at parquet columns. `--repair` drops orphan columns from data parquets AND both stats locations. USAGE.md §6.5. |
| `crisp_gym/scripts/fix_dataset_task.py` | Inspect/repair a dataset's task strings. They live in FOUR places that must agree (`meta/tasks.parquet`, `info.json` `total_tasks` — a COUNT, not the strings — the `tasks` column in `meta/episodes/*.parquet`, and `task_index` on every frame). `--rename` preserves `task_index` so frame data is untouched; `--set-all` rewrites it. The task is a MODEL INPUT for a VLA, so a stale label trains an unusable mapping. |
| `crisp_gym/scripts/deploy_preflight.py` | Pre-rollout checks against a real checkpoint: lerobot version + the four APIs the deploy wrapper calls; `pose_repr.json`/`action_repr.json` discovery with the wrapper's own walk-up; image keys and `observation.state` width vs the dataset (expected width derived from the pose_repr MODE, +6 for `relative_wrt_start`); and whether `batch["task"]` needs a list wrap (lerobot 0.6.1: it does NOT — a bare str tokenizes identically). Probes the NORMALIZER for the true state width rather than trusting `input_features`. HANDOFF §4c. |
| `crisp_gym/scripts/check_relative_pose.py` | Verify a rot6d dataset's relative-pose conversion: identity (current frame → identity), round-trip (`T_current ∘ T_rel` recovers the on-disk absolute `next_tcp_pose` — deploy parity), Δpos magnitude, gripper pass-through. Runs `RelativePoseDataset` with no start-pose noise. USAGE.md §8. |
| `crisp_gym/scripts/viz_encoder_attention.py` | What a DiffusionPolicy's vision encoder learned: reads the K spatial-softmax heat maps out of each camera's `rgb_encoder.pool` via a forward hook (keypoints re-derived from the maps and asserted equal to the module's output, so the maps are exact), optional occlusion-sensitivity maps, and a per-keypoint CSV (sharpness, entropy, motion → heuristic tracking/static/diffuse label). Input: dataset episodes (e.g. a `deploy_policy.py` rollout dataset, to compare successes vs failures) or loose `--image-files` (e.g. handheld vs robot camera). Image path only — independent of pose repr, so it works for relative and absolute checkpoints alike. GPU-PC, crisp-import-free. Verified on lerobot 0.4.4 and 0.6.1 (image + video datasets, separate + shared encoders) with synthetic fixtures — not yet on a trained checkpoint. USAGE.md §8. |
| `crisp_gym/util/lerobot_features.py` | LEGACY feature schema (no---record-config path only; config-driven recording uses `RecordConfig.to_features`). Rotation-rep-aware dims/names AND v0.4.x/v0.5.x lerobot compatibility + fps parameter — both aspects must survive future edits. ROS-free at import time. |
| `crisp_gym/util/rot6d.py` | CANONICAL in-package rot6d/pose9d helpers (used by remote_policy, umi_handheld_env). `lerobot_relative_pose.py` and `migrate_euler_delta_to_rot6d.py` keep local copies BY DESIGN (must stay crisp-import-free); tests/test_pose_math.py pins the convention. |
| `crisp_py/utils/geometry.py` | `OrientationRepresentation.ROTATION_6D` lives here. |
| `tests/test_lerobot_record.py` | Stubs crisp_py/ROS at import; its `_OrientationRepresentation` stub MUST mirror the real enum (already includes ROTATION_6D). |
| `tests/test_pose_math.py` | HANDOFF §3 invariants as real tests (rot6d round-trip, identity, matrix round-trip, world-frame invariance, gripper pass-through, RemotePolicy obs-time chunk base). Runs without torch (stubbed). |
| `tests/test_migration_euler_delta.py` | Migration round-trip on synthetic v2.x/v3.0 datasets (rotations, state rebuild, lookahead episode boundaries, stats incl. quantiles, byte-identical videos, guards). |
| `tests/test_target_joint_source.py` | `robot.target_joint` source (float32 cast, explicit-shape requirement) + `umi_robot_full_record.yaml` carrying BOTH commanded targets with neither leaking into `observation.state`. Numpy-only. |
| `crisp_gym/scripts/train_absolute_next_pose.py` | ABSOLUTE-pose training launcher: runs `lerobot-train` with NO obs/action transform (action = recorded `next_tcp_pose`), stamping `action_repr.json` (absolute). Counterpart to `lerobot_relative_pose.py`. GPU-PC, crisp-import-free. |
| `crisp_gym/scripts/train_action_from_target_cartesian.py` | Training launcher that swaps the ARM dims of `action` for `extra.target_cartesian` (commanded pose), keeping the gripper; injects the target into `delta_indices` so it windows like `action`, recomputes action stats (no-video guard), stamps `action_repr.json`. REFUSES when `target_cartesian` is constant per episode (FACTR/JIC dead-column). GPU-PC, crisp-import-free. |
| `tests/test_action_swap.py` | Action-swap wrapper: arm←target / gripper kept, `delta_indices` injection (incl. lazy-populate re-query), constant-column refusal, window-shape-mismatch guard, action-stats recompute. torch stubbed, numpy-only. |
| `crisp_gym/scripts/swap_action_offline.py` | OFFLINE fallback for the action swap: rewrites the on-disk `action` column (arm ← `extra.target_cartesian`, gripper kept, same-frame), copies videos byte-identical, recomputes action stats (reuses migrate's stats helpers), refuses on constant `target_cartesian`. `--gripper-source extra.gripper_target` also replaces the gripper with the COMMANDED opening (needed for grasping: the measured width stops at the object; the default keeps the recorded gripper). For lerobot versions that fix the windowed-key set at dataset construction, where the online wrapper cannot window a non-policy key. Train the copy with `train_absolute_next_pose.py`. |
| `tests/test_swap_action_offline.py` | Offline swap core: `swap_arm` (arm←target, gripper kept, or taken from `--gripper-source`; no input mutation) + feature guard. pandas/migrate stubbed, numpy-only. |
| `crisp_gym/util/loop_timing.py` | Phase timing for the record/deploy loop (`LoopTimingRecorder` producer side, `WriterTimingRecorder` consumer side). Attributes a dropped control rate to `data` (producer) vs `put` (writer back-pressure) vs `sleep`. Stdlib only — no ROS/numpy/lerobot, so the writer subprocess can import it. MEASUREMENT ONLY: no control flow depends on it. USAGE.md §12. |
| `tests/test_loop_timing.py` | Pins the attribution in all three regimes against a REAL `mp.JoinableQueue` with a slow consumer, plus `make_record_fn`'s `.timing` publication. Stdlib + numpy; stubs `crisp_py.utils.geometry`. |
| `crisp_gym/scripts/audit_command_residual.py` | READ-ONLY audit of the command-minus-measured residual `T_tcp^-1 @ T_cmd` (TCP frame, world-invariant) on Cartesian-driven data: size in contact vs free, tracking lag, SYSTEM IDENTIFICATION of the delivered stiffness/damping from `extra.ext_torque` (built-in FR3 DH kinematics, Jacobian at the recorded TCP so no tool model; skipped when recorded TCP and DH flange are not rigid), a held-out-EPISODE linear probe of tactile → residual, and the gripper residual. Tactile columns are found by themselves (`extra.tactile.left/right`, else `left_tactile`/`right_tactile`) and may have any shape; frames with `<tactile>.sync_valid` false are left out of C/D. Refuses, BEFORE any pose math and with a `NoCommandError` that says which, a handheld dataset (placeholder all-zero command, joints never move), a frozen command (FACTR/JIC), and a mix of both. `--tactile-only` needs no command: per-sensor noise, dead taxels, baseline drift, contact share/strength, and for `<dataset>/tactile_raw/` the stream rate, gaps and the stamp join — run it on the handheld AND the robot dataset and compare. GPU-PC, crisp-import-free. USAGE.md §14, HANDOFF §7. |
| `CODE_REVIEW.md` | Review of the whole package (2026-11-16, commit `afb4a18`): architecture map, contract files, and a prioritised backlog with file:line evidence — safety (workspace box ignores 0.0 bounds; no per-tick jump limit), silent misconfiguration, duplication, packaging, CI, docs. Records findings only; each fix still needs the owner's approval. Start there before planning refactors. |
| `GUIDANCE.md` | Entry point for any change: rules, where each thing is decided, the invariants with their tests, work packages WP-01 … WP-18, open owner decisions. Keep its status and decision tables current. |
| `ROADMAP.md` | The unfinished and untested features (F1 … F12): what each is for, what is proven (built / on fakes / for real), the order to finish it in, how to know it works, and a first-run checklist per machine. Keep its level column current. |
| `RUN_SHEETS.md` | Commands for the owner to run on the GPU PC and the robot PC (tests on each, the comparison smoke run), with expected output, what to paste back, and a Result line per sheet. |
| `crisp_gym/scripts/add_environment_state.py` | Offline, ROS-free: copies a dataset and joins chosen columns into `observation.environment_state`, the second low-dimensional input diffusion and ACT read (`multi_task_dit` does not). Adds the feature, statistics in all three places, and `meta/environment_state.json`. Refuses missing, constant, NaN and image columns. Tests: `tests/test_add_environment_state.py`. USAGE §7.1. |
| `RESEARCH_FORCE_TACTILE.md` | Force / tactile research plan: questions, prior work by idea, laptop-class simulators, what was executed, staged experiments. |
| `crisp_gym/sim/spring_pad.py` | MuJoCo, CPU, no ROS: a pad of taxels on a spring (position servo) pressed onto a peg, read with the `touch_grid` sensor. Shows stiffness x (command - measured) = summed taxel force. `pip install mujoco`. Tests: `tests/test_sim_spring_pad.py`. |
| `crisp_gym/sim/button_rollout.py` | Closed-loop rollouts of trained checkpoints in the press-button simulation through the deploy worker of `relative_lerobot_policy.py`; clicks, slides, forces, the scripted demonstrator as reference. `--robot fr3` plays them on the FR3 instead of the spring. `--replay measured|command` plays each setup's own demonstration label (from the spring) instead of a model; `--corrector DIR` puts a `tactile_corrector.py` model on top of every source (rows "… + corrector"). `--push-ceiling-n N` holds the corrector's push to N; a corrector fitted with `--button` gets the button position the models read. `--button-offset-mm DX DY DZ` moves the button position the models read (`observation.state.button_in_tcp`; the simulation's stand-in for a camera that places it wrongly) and nothing else: the simulation, the scoring and the reference keep the true button; a corrector fitted with `--button` reads the moved position, as the models do (one fitted without it reads none); replays read no observation. "touched" = the fingertips pushed ≥ 0.5 N with their faces above the panel's top, which only the cap allows. USAGE §15, RUN_SHEETS sheets 6, 17, 19, 20 and 21. Tests: `tests/test_sim_button_rollout.py`. |
| `crisp_gym/sim/button_task.py`, `crisp_gym/sim/button_dataset.py` | MuJoCo, CPU, no ROS: the press-button task (two 6 x 12 fingertip skins on a 3-D spring K press a spring button, then slide on the panel) with a scripted demonstrator; columns of a Franka recording plus the true contact force. `button_dataset.py` previews an episode or writes a LeRobot dataset (writing needs lerobot). USAGE §15, ROADMAP F7, RUN_SHEETS sheet 4. Tests: `tests/test_sim_button_task.py`, `tests/test_sim_button_dataset.py`. |
| `crisp_gym/sim/button_view.py` | Plays the press-button setups one at a time, the scripted demonstrator and then each checkpoint, in a live MuJoCo window (needs a screen) or with `--video` into an .mp4 / .webm drawn on the GPU (EGL) without one. Stepped by the same code as `button_task.run_episode` and `button_rollout.rollout`; the tests check the per-frame records are equal. The touch-grid's red bars are hidden in the video only. `--robot fr3` for the arm. USAGE §15, RUN_SHEETS sheet 17. Tests: `tests/test_sim_button_view.py`. |
| `crisp_gym/sim/fr3_button_task.py` | The press-button task on MuJoCo Menagerie's FR3 and Franka Hand under a Cartesian impedance controller with the crisp_controllers settings (k_pos = the dataset's K, k_rot 30 Nm/rad, nullspace 2, error clip 0.1 m, 0.5 Nm per step) instead of the spring-held fingertips. Same panel, button, skins and frames, so `run_episode(make_sim=FR3Sim)`, `button_rollout.py --robot fr3` and `button_view.py --robot fr3` run on it. The arm's joint friction is left out (the FR3 compensates it in torque mode; left in, the hand never slid). Needs Menagerie at `$MUJOCO_MENAGERIE` or beside the clone. The arm and its controller are in `fr3_arm.py`. USAGE §15, RUN_SHEETS sheet 17. Tests: `tests/test_sim_fr3_button_task.py`. |
| `crisp_gym/sim/fr3_arm.py` | The FR3 and Franka Hand from MuJoCo Menagerie and the Cartesian impedance controller that `fr3_button_task.py` and `fr3_pick_place.py` share: `attach_fr3(scene)` puts them in a scene, `FR3Arm` steps the controller (k_pos = K, k_rot 30 Nm/rad, nullspace 2, error clip 0.1 m, 0.5 Nm per step, torque limits 87 / 12 Nm). As on the FR3 in torque mode the controller adds neither gravity nor joint friction (libfranka's torques are "without gravity and friction"): MuJoCo's `gravcomp` cancels gravity on the arm and hand bodies, and the joints have no friction. Tested through the two tasks' tests. |
| `crisp_gym/sim/fr3_pick_place.py` | Pick and place on the FR3 and the Franka Hand: one box per setup (30–56 × 30–60 × 40–80 mm, 50–500 g, friction 0.5–1.0) on a table, a target square, a scripted demonstrator that grips it (20 N per finger by default), lifts it 8 cm, waits for the arm to stop swaying, carries it and sets it down on the target. Each finger has two 6 × 12 skins, the inner face and the tip, on their own welded bodies so `cfrc_ext` gives each skin's force. `--video` writes the episodes to a file (PyAV, EGL); no live window. Its dataset writer is `pick_place_dataset.py`, its rollouts `pick_place_rollout.py`. On 50 setups at 200, 400 and 800 N/m every box is placed within 1 mm; the tip skins never touch anything, because the hand grips the box by its sides. USAGE §15. Tests: `tests/test_sim_fr3_pick_place.py`. |
| `crisp_gym/sim/pick_place_dataset.py` | Writes the FR3 pick-and-place demonstrations as a LeRobot dataset with the Franka recording's columns, UMI-style: the action is the pose and opening MEASURED one frame later; the commanded pose and opening are in `extra.target_cartesian` and `extra.gripper_target`, so `swap_action_offline.py --gripper-source extra.gripper_target` makes the command copy. No camera: the box's centre and size and the target's centre, in the TCP frame, follow the gripper in `observation.state` (D-10). Gripper = width / 0.09 (the Franka Hand's `device_max_width` 0.08). The inner skins are `extra.tactile.left` / `.right`; the tip skins, the force on each skin and the box's pose are extras. Failed demonstrations are skipped and listed in `meta/sim_config.json`. USAGE §15, RUN_SHEETS sheet 18. Tests: `tests/test_sim_pick_place_dataset.py`. |
| `crisp_gym/sim/pick_place_rollout.py` | Closed-loop rollouts on the pick-and-place task through the deploy worker of `relative_lerobot_policy.py`, as `button_rollout.py` (whose `PolicyClient` it uses), with the model also driving the hand (`gripper_ref_to_device`, Franka Hand 0.08 m). Scores grasped, lifted, placed once and placed at the end, placement error, grip while carried, in-hand slip, time to the first placement and whether the box was touched again after it, with the demonstrator as reference (a model does not stop when the box is placed; the demonstrations end there). `--replay measured|command` plays each setup's demonstration label back instead of a model: what a perfectly learned label commands. `--video` draws the first setups of every source. USAGE §15, RUN_SHEETS sheet 18. Tests: `tests/test_sim_pick_place_rollout.py`. |
| `tests/test_cli_help.py` | Starts every ROS-free script with `--help`; fails when a script is added to `crisp_gym/scripts` without being listed there or excluded with a reason. |
| `GUIDE_REMOTE_SERVER_AND_TACTILE.md` | USER-FACING how-to for the policy server and the tactile scripts. Keep it in step with `scripts/policy_server.py` options, the `server:` YAML block and the audit's flags. |
| `crisp_gym/scripts/inspect_dataset.py` | READ-ONLY layout of a dataset folder: info.json counts + every feature (shape, dtype), tactile_raw CSVs (count, DVC pointers not pulled, one episode's fields and rows), edit_report.json. Standard library only. Was an inline command given to the owner. |
| `crisp_gym/scripts/check_tactile_sync.py` | READ-ONLY, one episode: tactile column dtypes, CSV rate/gaps, exact int64 stamp join + equal taxels, rows per frame, sync_valid/offset/error; first line = command gap + joint motion (robot vs handheld). Same output as the inline check it replaces on complete data; reports missing columns/CSVs instead of raising. Tests: `tests/test_dataset_inspection.py`. |
| `scripts/code_metrics.py` | Longest functions/files (the numbers behind CODE_REVIEW.md A4). Standard library only. |
| `crisp_gym/util/safety.py` | `workspace_box` (min/max x/y/z; 0.0 is a real bound — it used to be dropped by `value or inf`), `limit_target_step` (cut a target that moves more than `max_target_step_m` / `max_target_step_deg` from the PREVIOUS TARGET, keeping its direction) and the push cap, `limit_push_lead` / `PushLeadCap` (`max_push_lead_m`: pull a target back that leads the MEASURED TCP by more than this along the fingertips; a count and a warning per episode). Used by `ManipulatorEnvConfig` and `ManipulatorBaseEnv`; the Cartesian `step` applies the step limit, then the push cap, the box last. Default: no box, no step limit, no push cap; the deploy envs set 0.03 m / 5 deg, the two Franka ones also a push cap of 0.020 m (ROADMAP F3). Tests: `tests/test_safety_limits.py`. |
| `crisp_gym/config/envs/dric_franka_oakw_*.yaml`, `factr_dric_franka_oakw.yaml` | The Franka rig, ONE camera (OAK-W on the wrist, `oakw_cam`, 800x1280, `/wrist/oakw_cam/rgb/*`): `dric_franka_oakw_umi` (streamed-teleop recording, ext_torque sensor), `factr_dric_franka_oakw` (FACTR recording), `dric_franka_oakw_deploy_umi` (relative-pose deploy), `dric_franka_oakw_deploy_groot`. Replace the `dric_dual_rscam_*` / `factr_dric_dual_rscam_*` files, deleted 2026-11 with every other dual-camera config (owner). `umi_robot_full_record.yaml` now records `observation.images.oakw_cam` [800, 1280, 3], the handheld datasets' key and size. Pinned by `tests/test_franka_oakw_configs.py`. |
| `crisp_gym/util/tactile_raw.py` | Loader for the high-rate tactile CSVs (`tactile_raw/episode_<NNNNNN>_<side>.csv`): `load_csv`, `match_frames` (exact int64 stamp join to the dataset's `source_stamp_ns`), `windows` (fixed-length CAUSAL zero-order-hold windows on a time grid ending at each frame, plus the age of every held sample), `interval_stats`. The Franka recordings keep no stamp in the dataset: `load_csv(path, stamp_column=RECEIVE_COLUMN)` reads their rows on the recording PC's monotonic clock, `load_frames_csv` each frame's time on it (`episode_<N>_frames.csv`), `match_by_value` the last row received before a frame that equals its taxels. numpy + pandas only; the audit loads it by path. |
| `crisp_gym/util/press_events.py` | numpy only: sheet 26's numbers for a press on two pads held on one time grid: zero and noise per taxel, contact stretches, the snap (the largest fall within 0.2 s after which Both settles above 30 % of the peak, so a release never counts), the click, lit taxels, the centroid in the 6 × 12 layout (row by row, RUN_SHEETS sheet 27 step 7), a trace, which contact is the press; the arm's presses (over a low push, reaching the press force), the skins' contact linked to one, the rules that pick the try that worked (`pick_try`). `tests/test_press_events.py`. |
| `crisp_gym/util/press_models.py` | numpy only (runs on the robot PC too): small press / no-press models on one frame's two skins, log1p of the counts: the summed counts against a threshold, logistic regression, a dense network, a convolution on each 6 × 12 pad; press and no press weigh alike, the networks train with a random gain per pad; JSON save and load. `tests/test_press_models.py`. |
| `tests/test_audit_command_residual.py` | The audit against a simulated impedance episode with CHOSEN gains: residual recovery + world-frame invariance, Jacobian vs finite differences, DH table vs Franka's zero and home poses, recovered K/D, lag time constant, held-out-group scoring (an episode-id feature must not look predictive), frozen-command, handheld-placeholder and mixed-dataset refusals (no NaN warning may escape), kinematics-mismatch refusal, the per-sensor tactile report against known answers, `sync_valid` exclusion, parquet end-to-end (nested 8x10 tactile) and `--tactile-only` end-to-end on a handheld-shaped dataset with CSVs (missing CSV, float32 stamps). Numpy-only except the end-to-end ones (pandas + pyarrow, skipped without). |
| `tests/test_tactile_raw.py` | The CSV loader on hand-built streams: windows are a causal hold (never a later sample), gaps show as age and pre-stream padding as negative age, the last window column is the frame's own sample, the stamp join is exact in int64 and rejects float32-rounded stamps, rows/taxel columns are sorted; the Franka layout (`taxel_00`) on its receive clock, frame times exact in int64, the value match taking the last equal row received before the frame. |
| `tests/test_gripper_target_source.py` | `gripper.target_width_normalized` record source: same units as the measured gripper (so the two subtract), falls back to the measured value before the first command, REFUSES a handheld env, and `umi_robot_full_record.yaml` carries it as an extra that never enters `observation.state`. Numpy-only. |

LeRobot version target: **0.6.1** — what the owner trains on, what
`scripts/setup_lerobot.sh` clones by default, and what `pixi.toml`'s
`humble-lerobot` env is built for (Python 3.12 + numpy 2). The training
wrappers and the recording path still support **0.4.x** and seam into whichever
API that version exposes; 0.4.4 and 0.6.1 are the two verified points. Stable
across both: module path `lerobot.datasets.lerobot_dataset`, train entry
`lerobot.scripts.lerobot_train`.

**`DiffusionConfig` defaults DIFFER** between them, though (read from the
installed packages, 2026-10):

| default | 0.4.4 | 0.6.1 |
|---|---|---|
| `horizon` | 16 | **64** |
| `n_action_steps` | 8 | **32** |
| `use_separate_rgb_encoder_per_camera` | False | **True** |
| `n_obs_steps` / `spatial_softmax_num_keypoints` / `crop_shape` | 2 / 32 / None | 2 / 32 / None |

So a 0.6.1 run that omits `--policy.horizon` / `--policy.n_action_steps`
executes 32 steps open-loop per chunk — 4x the 0.4.4 behaviour this pipeline
was built around. Pin them explicitly (the USAGE.md §8 example pins 16 / 8); a
checkpoint's actual values are in `pretrained_model/config.json`.

(Two older notes here are wrong and have been removed. One said Humble limits
Python to 3.11 and that this is why inference must be decoupled: the Python
limit is no longer true — robostack-humble resolves against numpy 2 and Python
3.12 once `ros-humble-image-transport-plugins` is dropped, which `pixi.toml`
now does. Decoupled inference is still right, for the version-independence
reason in REMOTE_INFERENCE.md, not for a Python-version one. The other said the
diffusion defaults were stable across both versions; the table above is
measured and supersedes it.)

---

## 3. Verification: how to know a pose-math change is correct

Re-run the wrapper test (recreate if missing — historical copy described here):
synthetic SE(3) trajectory -> `RelativePoseDataset.convert_item` -> assert:
1. rot6d<->matrix round-trip exact on random rotations.
2. Current obs frame -> identity pose.
3. Round-trip `T_base @ T_rel == T_abs` for every obs & action step (compare as
   MATRICES, never as raw 6D/9D vectors — representation wrap hides errors).
4. Gripper dim bit-exact through conversion.
5. World-frame invariance: left-multiply ALL absolute poses by one random
   rigid transform -> relative outputs must be unchanged (this is the property
   that makes handheld->robot transfer work; if this test fails, deployment
   breaks even if everything else passes).
6. wrt_start: shape (n_obs,6), rotation-only, start-pose noise perturbs only
   this key.

A quick recorded-data sanity check: action rows `a[3:6]`,`a[6:9]` must have
norm ~1.0 and dot ~0.0 (they are rows of a real rotation matrix).

---

---

## 4c. Policy choice for RELATIVE rot6d actions (investigated 2026-09; do not re-derive)

A relative-pose finetune of **SmolVLA** underperformed a from-scratch **diffusion**
policy on the same robot. The investigation below is what to read before picking a
model again; every claim was verified against the installed lerobot 0.6.1 rather
than recalled.

### Why SmolVLA fights a relative action space

`lerobot/smolvla_base` is pretrained overwhelmingly on ABSOLUTE joint-space data
(SO-100 / SO-101 community datasets). Finetuning it to emit relative rot6d poses
means the action expert must relearn its output space while its priors pull the
other way. Separately, relative deltas at 15 fps are millimetre-scale, so after
normalization they sit close to noise. UMI uses relative for CROSS-EMBODIMENT
TRANSFER, not because it trains more easily.

### GR00T N1.7 is the architectural match — VERIFIED, not assumed

lerobot 0.6.1 ships GR00T **N1.7** (`nvidia/GR00T-N1.7-3B`, backbone
`nvidia/Cosmos-Reason2-2B`). N1.5 support was REMOVED; a N1.5 checkpoint needs
`lerobot==0.5.1`.

All EIGHT embodiments in the base checkpoint are `*_relative_eef_*` — there is no
absolute-EEF embodiment in it. The model is trained entirely in relative
end-effector space, the exact inverse of SmolVLA's situation.

Its relative decode is OUR math (`policies/groot/utils.py:209`):

    def relative_eef_to_absolute(action, reference_state):
        """Convert relative EEF deltas in xyz+rot6d format to absolute EEF poses."""
        reference = xyz_rot6d_to_homogeneous(reference_state[b])
        relative  = xyz_rot6d_to_homogeneous(action[b, t])
        out[b, t] = homogeneous_to_xyz_rot6d(reference @ relative)

`xyz+rot6d`, composed as `reference @ relative` — homogeneous SE(3), identical to
`compose_mode: "coupled"` (T_cmd = T_base @ T_rel). Our action layout
`[xyz(3), rot6d(6), gripper(1)]` maps straight onto it: `xyz_rot6d_to_homogeneous`
consumes the first 9 dims, and `relative_exclude_joints: ["gripper"]` holds the
tenth absolute — the UMI convention in two config lines.

### THE TRAP: there are TWO relative paths, and only one is correct for rot6d

`lerobot/processor/relative_action_processor.py:40` is the GENERIC one:

    """Convert absolute actions to relative: relative = action - state ..."""
    actions[..., :dims] -= state_offset

ELEMENTWISE SUBTRACTION. Correct for joint space, WRONG for rot6d — a relative
rotation is `T_cur^-1 @ T_tgt`, not a subtraction. It trains fine and moves wrong.

Which path runs is gated at `policies/groot/processor_groot.py:1271`:

    uses_native_relative_actions = bool(checkpoint_assets.use_relative_action)
    if config.use_relative_actions and not uses_native_relative_actions:
        logging.warning("... using the generic RelativeActionsProcessorStep fallback ...")
        input_steps.insert(2, RelativeActionsProcessorStep(...))

The base checkpoint declares `processor_kwargs.use_relative_action = True` (read at
`processor_groot.py:190`), so a run built on it takes the NATIVE path and the
subtraction step is never inserted.

**THAT WARNING IS THE TRIPWIRE.** If it appears during training, you are on the
subtraction path and your rot6d rows are being subtracted instead of composed.
Stop. Verify a FINETUNED checkpoint still carries `use_relative_action: True`;
the warning text also offers `dataset_meta` as a route to native relative stats.

Because GR00T converts INSIDE the policy, a GR00T run is fed the ABSOLUTE dataset
(which is what is on disk under §1.2) and needs none of
`scripts/lerobot_relative_pose.py`, `pose_repr.json`, or `state_input` detection.

### Before committing a GR00T run

- **Measure inference rate first.** 3B + a 2B backbone, native horizon 40 steps =
  2.7 s at 15 fps. A VLA that cannot sustain the control loop makes the convention
  alignment irrelevant.
- Isaac-GR00T is almost certainly NOT a code dependency. The docstrings
  ("delegates to Isaac-GR00T N1.7 components", "the `gr00t` Python package")
  document PROVENANCE, not imports. Verified 2026-09 on the 0.6.1 tree:
  `policies/groot/*.py` contains no `import gr00t` / `from gr00t`, no dynamic
  import (`importlib` / `__import__`), and `pyproject.toml` names neither
  gr00t nor isaac. Weights come from HuggingFace (`nvidia/GR00T-N1.7-3B`).
  Confirm by importing `GrootPolicy` before planning an install.

### The stale-metadata trap in ANY `--policy.path` finetune

A SmolVLA checkpoint finetuned from a base model kept the BASE model's
`input_features` while its normalization STATISTICS were refit on the new data.
Observed on `franka_electricbox_rel_smolvla_20260910`:

| field | declared | reality |
|---|---|---|
| `observation.state` | 6 | 16 (10-D dataset + 6 wrt-start) |
| image size | 256x256 | 800x1280 from the camera |
| image keys | camera1/2/3 + empty_camera_0/1 | ONE real camera (`camera1` via `--rename_map`) |

**The statistics win at runtime; `input_features` is metadata.** Never derive a
deploy contract from it — `scripts/deploy_preflight.py` probes the normalizer
instead. `crisp_gym/policy/relative_lerobot_policy.py` does the same and logs
loudly when the two disagree.

### Ordering when a policy underperforms

1. Is it the MODEL or the DATASET? Train a from-scratch diffusion policy on the
   SAME dataset. One run, and it splits the two explanations.
2. `n_action_steps` — 50 @ 15 fps is 3.3 s open-loop. Drop to 8-16 before blaming
   the architecture.
3. `--policy.empty_cameras` — every declared-but-blank camera still goes through
   the vision encoder. Four blanks for one real camera means 80% of the visual
   token budget is black frames.
4. Only then change model.

A VLA pays for language grounding and multi-task transfer. With ONE task, ONE
instruction and ONE camera you pay every cost and collect none of the benefit;
a from-scratch policy has no priors to unlearn.

---

## 4. Roadmap / pending work (agreed with the owner; do not re-litigate)

1. **WebSocket inference client** (`crisp_gym/policy/remote_policy.py`,
   `@register_policy("remote_policy")`): msgpack-numpy over websocket (openpi-style).
   NO torch/lerobot/rclpy imports in the client. Client sends ABSOLUTE poses +
   images (uint8 HWC) + task string; SERVER does the relative conversion
   (must reuse/verbatim-match `RelativePoseDataset.convert_item`) and
   normalization. Client composes returned relative actions with the TCP pose
   captured at obs time. Chunked: server returns `chunk_size` steps, client
   executes `n_action_steps` then re-queries. Handshake metadata schema was
   specified in session notes — key fields: obs keys/shapes/dtypes, n_obs_steps,
   pose_convention, action layout/pose_repr/chunking/dt, gripper semantics,
   normalization="server_side", reset message support.
   **The server now exists** (owner's request, 2026-11):
   `scripts/policy_server.py` puts protocol v1 in front of the UNMODIFIED
   `inference_worker` from `relative_lerobot_policy.py`, in a subprocess, so
   there is one implementation of loading / relative conversion / image
   scaling / queue handling for local and remote deployment. Do not fork that
   logic into the server. `crisp_gym/policy/remote_worker.py`
   (`RemoteWorkerConnection`) is the pipe-compatible network transport;
   `crisp_gym.policy` imports without ROS, torch or lerobot so the GPU machine
   needs only a clone. DECIDED (owner, 2026-11): the robot side is
   `RelativeLerobotPolicy` with `server:` set — one robot-side implementation
   for local and remote. `_start_worker` is the ONLY place that knows where
   the model runs; the rest of the class sees a `WorkerConnection`
   (`crisp_gym/policy/worker_connection.py`, the interface and message
   vocabulary). Do not add `if remote` elsewhere in the class, and do not
   grow `RemotePolicy` toward lerobot deployment: it stays the minimal client
   for servers that are not `policy_server.py`. See REMOTE_INFERENCE.md §4
   and §4.5; tests in `tests/test_policy_server.py`.
2. **(IMPLEMENTED) `pose_repr.json` stamping**: `lerobot_relative_pose.py`
   writes it into the training output dir (pose layout, relative convention,
   rot6d convention, fps, window sizes, and per-key `observation.state`
   semantics — the field deployment keys its obs conversion off, §1.2).
   Checkpoints WITHOUT the stamp are absolute-state (pre-fix) by definition.
2b. **(IMPLEMENTED) Local deployment for verification**:
   `relative_lerobot_policy` (see file map) runs a 0.4.4 checkpoint in-process
   before the remote path is hardened; deliberately mirrors the remote
   division of labor so route B reuses `convert_window_state_to_relative`
   verbatim as the server-side conversion.
3. **Config-driven recording (IMPLEMENTED)**: `record/record_config.py` +
   `make_record_fn` in `record/record_functions.py`. RecordConfig YAMLs in
   `config/recording/` (`record_config_example.yaml` documents every
   parameter). The resolved config is the dataset's data contract — stamp it
   to `meta/record_config.json` when recording and gate dataset mixing with
   `RecordConfig.contracts_compatible`. UMI robot recording = `umi_robot_record.yaml`
   + any drive_fn (drive_fn computes commands only, never steps the env).
   COMMANDED-TARGET SOURCES: `robot.target_pose` and `robot.target_joint` are
   NOT interchangeable and neither is universally valid — crisp_py writes
   `_target_pose` only from `set_target()`/`move_to()` and `_target_joint` only
   from `set_target_joint()`, so under the mismatched control mode the column is
   a constant (for the pose: the measured pose re-seeded after each `home()`)
   that reads as plausible data. `umi_robot_full_record.yaml` records both so
   one config serves the Cartesian (streamed -> CIC) and joint (FACTR -> JIC)
   rigs; when analyzing a dataset, pick the one matching how it was driven.
   Integration DONE: record_umi_handheld.py uses RecordConfig by default;
   record_lerobot_format_leader_follower.py gains --record-config (legacy
   behavior when omitted); both stamp meta/record_config.json. Legacy fns:
   make_teleop_fn/make_teleop_streamer_fn kept (used by the no-record-config
   path); make_umi_handheld_fn and postprocess_relative_pose.py DELETED;
   ControlType.controller_name() DELETED; unused crisp_gym/config/control/*.py
   client copies DELETED. Robot envs now accept rotation_6d
   (get_rotation_dimension/action_to_rotation/supported_representations).
   End-to-end test against crisp_controllers_demos fake Franka
   (FRANKA_FAKE_HARDWARE=true) was blocked in the cloud env (Docker Hub blob
   CDN forbidden by network policy) — run it on real hardware machine.
4. **(superseded by 3) `make_umi_robot_fn`**: UMI-style recording from a real arm
   (action = robot TCP pose[t+1], absolute) so teleop-recorded UR data matches
   the handheld schema. Standard teleop recording (delta-pose actions) is NOT
   compatible with this pipeline — do not mix the two action semantics in one
   dataset.
4. **Modularization phases** (assessed, not yet implemented):
   - Phase 1: decorator registries for robot configs (crisp_py
     `make_robot_config` if/elif chain), gripper/camera base classes,
     crisp_gym `STRING_TO_CONFIG`, recording-manager factory. Model on the
     existing sensor registry (`crisp_py/sensors/sensor.py`) and policy
     registry (`crisp_gym/policy/policy.py`).
   - FIXED: `util/lerobot_features.py` no longer imports `manipulator_env`
     (TYPE_CHECKING only) — the module is ROS-free at import time.
   - FIXED: controller names + readiness gate are config-driven
     (`controller_names` / `required_controllers` in ManipulatorEnvConfig,
     `controller_name_for()` / `required_controllers` on the env;
     crisp_py `home_controller_name`). `ControlType.controller_name()` is
     legacy — do not reintroduce call sites.

---

## 4b. Recording/deploy loop back-pressure (diagnosed; only Phase 0 landed)

`RecordingManager.record_episode` is ONE thread: `drive_fn` -> `env.step` ->
observation collection -> `queue.put` -> `sleep`. The teleop command rate IS
this loop's rate, and `deploy_policy.py` runs the same loop with
`policy.make_data_fn()`, so any stall degrades teleop recording AND policy
control identically.

`queue.put` (`recording_manager.py`) is the only blocking call in the loop: a
bounded `mp.JoinableQueue(queue_size)` with no timeout, no depth reporting and
no writer-liveness check. Once the writer falls behind, the queue absorbs
`queue_size / fps` seconds (64 frames = 4.3 s at 15 Hz) and then the loop runs
at the WRITER's throughput. Symptom seen in the field: a gradual rate slide
within an episode under FACTR and streamed teleop.

Why the writer falls behind (lerobot 0.6.1): `LeRobotDataset.create()` is called
without `image_writer_processes` / `image_writer_threads` /
`streaming_encoding` / `batch_encoding_size`, so
  * `add_frame` PNG-encodes every camera frame SYNCHRONOUSLY
    (measured with PIL at lerobot's `compress_level=1`: 224² ≈ 0.9–6.8 ms,
    256² ≈ 1.0–8.6 ms, 480×640 ≈ 4.5–40.6 ms depending on texture), and
  * `save_episode` re-decodes ~100 sampled PNGs per camera for
    `compute_episode_stats`, then ffmpeg-encodes, then writes parquet — seconds,
    on the same single writer thread as `FRAME`.

### Field measurement (Franka + FACTR, 2 RealSense, 15 Hz, 800x1280 stored)

First run with the instrumentation, two consecutive episodes:

* ep0: 748 frames in 60.9 s = **12.29 of 15 FPS**, ZERO late frames, queue max
  1/64. All of the loss is `sleep` overshoot: 79.5 ms actual for ~65.0 ms
  requested, **+14.5 ms per frame** (p95 164 ms, max 238 ms). This is CPU/GIL
  contention in the recording process, NOT the writer — a second, independent
  failure mode that the first version of the verdict wrongly called HEALTHY.
* ep0 writer: **62.3 ms per frame against a 66.7 ms budget** — 4.4 ms of slack.
  `save_episode` then took **42.2 s** (SVT-AV1 at 800x1280 + stats + parquet).
* ep1, recorded while that encode was still running: the queue filled, one
  `queue.put` blocked **14.2 s**, and the episode delivered **4.63 FPS**. Writer
  per-frame rose to 93.6 ms — over budget on its own.

Conclusion: the stored image size (800x1280 = 20x a 256x256 frame) is the
dominant term in BOTH failure modes. It puts `add_frame`'s synchronous PNG
encode at ~93% of the frame budget, and the camera-side decode/resize of the
same frames is what starves the loop thread of CPU between sleeps. No shipped
env config uses that size — every bundled one is 224 or 256.

**LANDED (Phase 0, measurement only):** `util/loop_timing.py` + instrumentation
in `record_episode` / `_writer_proc`, `timing_report` / `timing_csv_dir` in
`RecordingManagerConfig`, `--timing-csv-dir` on the three entry points, and
per-phase `.timing` published by `make_record_fn`. USAGE.md §12 explains how to
read the output. Nothing about recorded data changed.

**RESOLUTION DECISION (owner, do not revisit):** recording stays at the
camera's native 800x1280. Downscaling to a SQUARE target would have cost 37% of
the horizontal FOV — crisp_py's `_resize_with_aspect_ratio` scales to cover and
then CENTER-CROPS to reach the target aspect — and an aspect-preserving 320x512
(full FOV, 6.2x fewer pixels) was declined. The pipeline is tuned for
full-resolution recording instead.

**LANDED (Phase 1, this branch):**
1. Writer throughput: `image_writer_processes`/`image_writer_threads` plumbed
   through `RecordingManagerConfig` into BOTH `LeRobotDataset.create` and
   `.resume`, filtered against each callable's signature (`_writer_kwargs`) so
   an older lerobot degrades to a warning instead of a TypeError inside the
   writer subprocess — which surfaces in the parent only as a misleading
   startup timeout. Default 4 threads: PIL releases the GIL during PNG encode,
   measured 4.6x at 4 threads on 800x1280 (62 -> ~14 ms of a 66.7 ms budget).
2. Video encoding: `vcodec`/`video_crf`/`video_gop`/`encoder_threads` build a
   lerobot `RGBEncoderConfig`. Default `vcodec: auto` -> `h264_nvenc` on the
   owner's box (confirmed present in their PyAV — lerobot probes THROUGH PyAV,
   so owning the GPU is not sufficient). `video_crf: 21` is set EXPLICITLY
   because lerobot feeds crf to libsvtav1 as CRF but to NVENC as constant QP
   (`rc=0, qp=crf`): its default 30 is a good AV1 point and a visibly lossy
   h264 one, so a codec switch alone would silently degrade the training
   images. `video_gop` stays null — lerobot's `g=2` is what makes random-access
   seeking fast in the training dataloader, and hardware encoders eat it.
3. `queue_seconds` (default 6.0) supersedes the magic `queue_size: 64`. Sized to
   cover one `save_episode`, which is NOT bounded by the queue. RAM is real:
   ~3.1 MB per queued frame for one 800x1280 camera.
4. Deadline pacing (`util/loop_timing.DeadlinePacer`) replaces
   `sleep(period - work)`. Fixes the 12.29-of-15 FPS drift, which was a DATA
   bug rather than a comfort one: LeRobot stamps `timestamp = frame_index / fps`
   and cannot be told the real capture time. Falling more than one period behind
   rebases rather than firing a catch-up burst; resyncs are reported.
5. Shutdown integrity: the writer now calls `dataset.finalize()` on SHUTDOWN (it
   writes the parquet footer; `DatasetWriter.__del__` is only a net and never
   runs under `terminate()`), and `__exit__` drains under a separate
   `shutdown_drain_timeout` (300 s) instead of the 10 s `writer_timeout`, which
   was shorter than one save_episode.
6. `_put_blocking` replaces the bare `queue.put`: still blocks under
   back-pressure (DATASET FIRST — dropping a frame would silently corrupt the
   fixed-fps timestamps) but RAISES when the writer is gone instead of wedging
   forever, since `writer_error` only covers exceptions the writer CATCHES. On
   the shutdown path it takes `required=False` and only logs — raising there
   would mask the exception being handled and skip the terminate/join cleanup.

**REVERSED: `streaming_encoding` is now ON by default, WITH the guard.** It was
rejected earlier because `StreamingVideoEncoder.feed_frame` drops frames when
its queue fills while `add_frame` still appends a parquet row — a silent
row/video desync, incompatible with DATASET FIRST. The condition stated then
("unless a hard failure on `_dropped_frames` is added first") is now met:
`RecordingManager._check_streaming_drops` runs after every `save_episode`,
fails the recording on any non-zero counter, AND fails if it cannot read the
counters at all — they are private to lerobot, and a guard that quietly stops
guarding is worse than none.

What changed the calculus (measured, 800x1280, one camera, 15 fps, 14 episodes):
* The PNG path costs ~3.5 s + **49 ms/frame** of save time (22-45 s/episode)
  and moves ~1.3 GB per episode.
* `h264_nvenc` cut that only from 56.6 to 49.1 ms/frame — **the encode was ~13%
  of it**, so hardware encoding did not solve the stall, exactly as predicted.
* The disk churn also costs the LOOP ~11% of its rate: episode 0, recorded
  before any save_episode, held 14.41 FPS with p95 oversleep 17 ms; every
  episode after the first save sat at 13.2-13.5 FPS with p95 oversleep
  92-110 ms. That is a dataset error, not a comfort one (§ timestamps).
* `queue_seconds` cannot paper over it: covering a 45 s save needs ~675 queued
  frames ~= 2.1 GB of RAM. One field episode blocked 8.5 s on a full queue when
  the operator restarted 23 s after a 39 s save.

**HARDWARE ENCODING GOTCHA (found on the owner's RTX 5090, driver 575.64):**
`h264_nvenc` opens fine bare but FAILS with lerobot's own options —
`InitializeEncoder failed: invalid param (8): Gop Length should be greater
than number of B frames + 1`. NVENC's presets enable B-frames and it requires
`gop_size > b_frames + 1`, so lerobot's `g=2` is unopenable. Bisected: `g=2`
alone fails; `rc=0` and `qp=21` are each fine; `g=2 + bf=0` opens. crisp_gym
now forces `bf=0` for NVENC at GOP <= `NVENC_BF0_MAX_GOP` (4) rather than
raising the GOP, which would cost the training dataloader's seek performance.
`video_extra_options` overrides it.

Two lessons baked in as code:
* `detect_available_encoders_pyav` (what `vcodec: "auto"` uses) only checks the
  encoder is COMPILED IN, never that it OPENS. Do not treat a positive probe as
  a working encoder.
* `_preflight_encoder` opens the encoder at dataset creation, at the declared
  image size. Before it, the first open happened inside `save_episode` — after
  a full episode of teleop, and after `_save_episode_data` had already written
  the parquet rows but before `meta.save_episode`, leaving the dataset
  inconsistent (rows on disk, no episode in metadata, no video). It refuses
  rather than substituting a codec, because the codec constrains later merges.

Also FIXED here: `RecordConfig.to_features()` hardcoded
`video_info["video.codec"] = "av1"`, which became simply wrong once the codec
was configurable. lerobot reads only `is_depth_map` from that block (the real
codec lands in the feature's `info`, probed from the encoded file), so the key
is no longer declared.

**WRITER NOW USES SPAWN (`writer_start_method`, default "spawn").** Root-caused
on the owner's box, and it is the reason `h264_nvenc` failed only inside the
writer. Isolated with a fork/spawn matrix:

| parent state | fork child | spawn child |
|---|---|---|
| has NOT touched CUDA | opens OK | opens OK |
| CUDA initialised (torch) | **AVERROR_UNKNOWN** | opens OK |

The recording process initialises CUDA through lerobot/torch before it creates
the writer, so the forked child inherited a CUDA context it could not use and
NVENC could not create its own. This also closes the long-standing fork hazard
(forking a live multithreaded ROS2/DDS parent can deadlock the child on an
inherited lock) — `policy/relative_lerobot_policy.py:434` had already gone
spawn for the same reason.

Three things spawn required, all done:
* `RecordingManager.__getstate__`/`__setstate__` — `ctx.Process(target=self.
  _writer_proc)` pickles the manager; the state lock, the Process's own
  self-reference and any subclass listener are dropped (the writer needs none).
  The mp Queue/Event attributes DO cross: ForkingPickler handles them because
  they are reachable from the Process target.
* All mp primitives come from ONE context — mixing a default-context Queue with
  a spawn-context Process is unsupported.
* `writer_startup_timeout` (180 s) separate from `writer_timeout` (10 s): a
  spawned child re-imports lerobot and torch before it can create the dataset,
  which 10 s could not cover. The child also re-establishes logging, which it
  does not inherit under spawn.

**GC PAUSES WERE THE RESIDUAL RATE LOSS — CONFIRMED BY A/B, FIXED**
(`util/gc_tuning.py`, `reduce_gc_pauses`, default on). Do not re-run this
experiment; it is settled.

Mechanism: per-frame traces show a 95-161 ms stall every ~17-20 frames on top
of a ~5 ms floor. The floor is exactly `sys.getswitchinterval()`, which proves
the loop is WAITING FOR THE GIL rather than working (data_fn 1-2 ms, put 0.0 ms
on those frames). The stalls are generational collections — they hold the GIL
whichever thread triggers them. A 1 Hz ROS diagnostics timer is ruled out
(interval 1.27-1.43 s, not 1.0), and the interval tracks ALLOCATIONS: the
episode doing more work per frame had a 12% shorter interval in frames.

Confirmed on the owner's box with one flag as the only difference, streaming
encoding on in both arms (`test3` vs `test4`):

| | `reduce_gc_pauses: true` | `--no-reduce-gc-pauses` |
|---|---|---|
| ep0 / ep1 rate | 14.84 / **14.88** FPS | 14.09 / **13.87** FPS |
| oversleep mean | 7.6 / 5.9 ms | 10.4 / 12.3 ms |
| oversleep MAX | 51.2 / 50.2 ms | **150.2 / 152.9 ms** |
| pacing resyncs | 1 / 1 | **14 / 27** |
| verdict | HEALTHY | RATE MISS |

Everything else was identical across the arms (data 1.7 ms, put 0.0 ms, queue
max 1/90, `late frames: 0`, writer 0.8 ms/frame), so nothing else can account
for it. Two details make the result stronger than the headline: the tuned arm's
episodes were LONGER (561/704 frames vs 424/622) and still faster, so the
confound runs against the result; and the stock-GC arm DEGRADED within the
session (resyncs 14 -> 27, oversleep mean 10.4 -> 12.3 ms between its two
episodes), which is the GC signature exactly — collection cost scales with live
heap, and the heap grows monotonically while recording. A 100-episode session
gets steadily worse under stock GC; under `gc.freeze()` it stays flat.

Attribution of the total recovery, post-save episodes (the fair comparison,
since ep0 has no prior `save_episode`):

| configuration | rate |
|---|---|
| PNG round-trip + stock GC (original) | ~13.2-13.5 FPS |
| streaming + stock GC | 13.87 FPS |
| streaming + GC tuned | 14.88 FPS |

So streaming bought ~+0.5 FPS of RATE and GC tuning ~+1.0 FPS: the earlier
disk-churn theory was not wrong, it was the minority term. Streaming's real
prize was elsewhere — `save_episode` 26.94 s -> ~1.2 s. Residual time-base
error is now 0.8% (was ~11%, and 7.5% under stock GC with streaming on).

**STILL NOT DONE:**
1. Producer waste: `env.step()` builds a full observation
   (`manipulator_env.py:831`/`:1042`) that `make_record_fn` discards before
   `_collect_obs()` re-reads everything; `_resize_image` runs `cv2.resize` per
   camera per frame whenever env `resolution` != record `shape`.
2. `WriterTimingRecorder`'s per-frame number still UNDER-REPORTS on the
   NON-streaming path once `image_writer_threads > 0`: `_save_image` then only
   enqueues, so the PNG encode leaves the measured path (it resurfaces inside
   `save_episode`, which calls `_wait_image_writer`). Under `streaming_encoding:
   true` there is no PNG encode at all, so the 0.8 ms/frame it reports today IS
   the real cost. Queue depth and `put` are trustworthy either way. Measuring
   the AsyncImageWriter queue would close it for the PNG path.
   FIXED here, separately: the recorder folded the operator's save/delete pause
   into `idle` (the wait before a SAVE message, not a FRAME) and derived its
   headline rate from frames/(frames+idle) — the arrival rate, not a capacity.
   A 0.8 ms/frame writer read "sustained 11.90 FPS". It now excludes idle that
   did not end in a FRAME and reports `can sustain 1/mean` (~1250 FPS).
3. Episodes recorded BEFORE this branch, while the `put` warnings were firing,
   have a wrong time base (ep1 of the field run encodes ~3.2x the motion its
   timestamps claim). Drop or re-record them.
4. `data_fn` returns `None` exactly twice per episode (`recording_manager.py`
   `skipped=True` path) — reproducible across every field run. No row is
   written, so no desync. EXPLAINED (2026-11-16) and pinned by
   `tests/test_loop_timing.py` (2 / 1 / 1; not yet confirmed on the robot): `make_record_fn` is built once per episode and returns
   `(None, None)` in two places only — the drive warm-up tick (a relative
   drive function has no previous pose to subtract) and the tick on which the
   lookahead buffer fills (lookahead 1). Expect 2 with a relative drive
   function, 1 with an absolute one (FACTR with `use_relative_actions: false`)
   or none (handheld). GUIDANCE WP-06.

Unrelated landmine noticed while reading: `concatenate_state_features` builds
`observation.state` from `obs` DICT INSERTION ORDER, not the declared feature
order. It matches today only because `_collect_obs` iterates
`record_config.observations` in order.

---

## 5. Process rules for AI sessions on these repos

- Read `GUIDANCE.md` first; its §4 is the step-by-step procedure for a change
  (plan, test first, other copies, run everything, documents, report).
- Follow `CLAUDE.md`: for the first request of a session, present a plan,
  change nothing beyond what is explicitly approved, and ask before proceeding.
- Branch: develop on the designated `claude/...` branch; never push elsewhere
  without explicit permission. The owner merges PRs via the GitHub website.
- Before assessing "what exists", check ALL remote branches
  (`git ls-remote --heads origin`) in BOTH repos — parallel work streams
  (UR7e tuning, lerobot pinning, DG3F gripper) have appeared on side branches
  before and conflicted semantically (e.g. docker-compose DDS settings).
- docker-compose DDS settings are machine-specific and fought over once
  already: keep `ROS_DOMAIN_ID=1`, `NETWORK_INTERFACE=enp0s31f6`, generated
  CycloneDDS config, and the container startup chain
  `gen_cyclone_config.sh -> setup_lerobot.sh -> pixi install`.
- When editing `lerobot_features.py`, preserve BOTH: rotation-rep-aware
  dims/names AND the lerobot v0.4/v0.5 import/version/fps compatibility.
- When touching pose math anywhere, re-run the verification suite in section 3
  before pushing. Compare rotations as matrices.
- The user typically records on a ROS2 Humble/Python 3.11 machine and trains on
  a separate GPU PC with lerobot 0.6.1 (0.4.4 still supported) — keep the
  training/inference files free of crisp/ROS imports.
- **The simulation tests the design; the robot's model is trained on real
  recordings (owner, 2026-12-25).** The simulation checks the model and system
  design (inputs, planner and corrector, the touch-and-retry procedure, the
  back-off). It does not copy the real robot, so its skins need not match the
  real pads (layout, units, the 26 taxels the mechanism keeps from being
  pressed). The model that presses the real latch is trained on the real
  recordings, not taken from the simulation: first `franka_electricbox`, then
  `umi_electricbox` (the same cameras, fingers and skins). Read simulation
  results as what the design is sensitive to, not as limits on that model.
- **Tests and lint (set up 2026-11; keep both green).**
  - Run everything with `python -m pytest` from the repo root (settings in
    `pyproject.toml`; `pip install -r tests/requirements.txt` is enough, no
    ROS; it includes `mujoco` for the `crisp_gym/sim` tests). The "Tests" GitHub job does exactly that on Python 3.11 and 3.12.
  - `tests/conftest.py` isolates test FILES from each other: most files put
    fake `torch` / `rclpy` / `lerobot` / `crisp_py` modules into `sys.modules`
    so they can run alone, and those used to leak into the next file (tests
    passed or failed depending on order). The conftest takes each file's fakes
    and the project modules imported under them out again and restores them
    only while that file runs. Consequences: a test file gets its OWN fresh
    copy of every `crisp_gym` module; real third-party modules are shared and
    never re-imported. `CRISP_TEST_NO_ISOLATION=1` turns it off. NOT yet run in
    the ROS + lerobot pixi environment — if a test behaves differently there
    under pytest than as a script, suspect this first.
  - A test that needs the REAL lerobot/torch or ROS gets `@pytest.mark.lerobot`
    / `@pytest.mark.ros` (or a line in `FILE_MARKERS`); it then skips with a
    reason where they are missing instead of failing on import.
  - `ruff check .` must pass (ruff 0.12.0, the version pre-commit pins; the
    Ruff job installs the same). tests/ and examples/ are exempt from the
    docstring/annotation rules. 25 package files have a per-file, per-rule
    BASELINE in `pyproject.toml` for the docstrings/annotations they lacked —
    shorten that list, never extend it; new files get the full rule set.
  - The repository was formatted once (`ruff format`, commit in
    `.git-blame-ignore-revs`). Format the files you touch; do not reformat
    with a different ruff version.
  - `.github/workflows/pixi_ci.yml` was deleted (owner's decision): it was
    entirely commented out, which GitHub reports as a FAILED run on every
    push. A workflow file with no `on:` is never "off" — delete it or give it
    a real trigger.

---

## 6. Controller config resolution & JIC nullspace gains

### 6.1 Config shadowing (`find_config`)

`CRISP_CONFIG_PATHS` defaults to `[crisp_py/config, crisp_gym/config]` and
`find_config` returns the FIRST match, so a filename present in both packages
resolves to **crisp_py's** copy and crisp_gym's is silently ignored. Note
crisp_py has TWO config trees and only one is packaged:

| tree | packaged? | note |
|---|---|---|
| `crisp_py/config/` (repo root) | NO — `pyproject.toml` `exclude = ["config", ...]` | dev/reference only; edits here have NO runtime effect |
| `crisp_py/crisp_py/config/` | YES — `include = ["crisp_py*"]` | this is what `files("crisp_py")` resolves to |

`find_config` now warns once per filename when a name exists in >1 path,
naming the winner and the ignored copies. Resolution is unchanged (first match).

Setting `CRISP_CONFIG_PATH` **reverses the whole list** (`config/path.py`),
including the two built-in defaults — so the crisp_py/crisp_gym precedence
flips depending on whether an unrelated env var is set. Do not rely on it.

**FIXED (this branch):** `control/joint_control.yaml` existed in both packages
with DIFFERENT joint names — crisp_py's packaged copy uses `right_fr3_joint*`
(upstream dual-arm rig), crisp_gym's uses `fr3_joint*`. crisp_py won, so env
init pushed `nullspace.weights.right_fr3_joint*` at a controller that only
declares `fr3_joint*`, and `set_parameters` raised
`ValueError: One of the passed elements ... does not exist`. crisp_gym's copy
is now `control/fr3_joint_control.yaml` (matching the existing
`ur_joint_control.yaml` convention) so the name cannot collide.

**REMOVED (2026-11, owner: "put duplicated config files all in crisp_py"):**
the five duplicates that were byte-identical in both packages
(`control/clipped_cartesian_impedance`, `control/default_operational_space_controller`,
`control/gravity_compensation`, `control/no_friction_cartesian_impedance`,
`robots/fr3`) now exist in crisp_py only. No behaviour change either way.

**STILL DUPLICATED, WITH DIFFERENT CONTENT — which copy loads depends on
`CRISP_CONFIG_PATH`.** Without it crisp_py's copy wins. `scripts/set_env.sh.example`
(sourced by `pixi shell` once copied to `set_env.sh`) PREPENDS crisp_gym's
config dir, so on a machine set up from that template crisp_gym's copy is the
one in effect. Moving these to crisp_py must keep the copy that is in effect on
the robot PC — check `echo $CRISP_CONFIG_PATH` there first:
- `control/default_cartesian_impedance.yaml` — crisp_gym's copy sets
  `nullspace.projector_type: none`, `nullspace.damping: 0.0`,
  `nullspace.max_tau: 0.0`; crisp_py's lacks all three, so the controller
  defaults apply instead (`kinematic`, `-1.0` → `2√K`, `5.0`). Loaded by
  `factr_franka_robotiq.yaml`. Applying crisp_gym's values would zero the
  nullspace torque in Cartesian mode — verify on hardware before changing.
- `cameras/wrist_camera.yaml` — crisp_py 640×480 / `camera/wrist_camera/...` /
  frame `wrist_link`; crisp_gym 256×256 / `camera/camera/...` / `camera_link`.
- `control/gravity_compensation_on_plane.yaml` — `task.d_*` +1.0 vs −1.0 (sign).
- `control/joint_velocity_control.yaml` — same `right_fr3_*` vs `fr3_*`
  mismatch as joint_control had; currently unreferenced, so dormant, but it
  will fail the same way if anything starts loading it.

### 6.2 How JIC actually works (verified against `learnsyslab/crisp_controllers`)

There is no separate joint-impedance controller — it is `cartesian_controller`
with all task gains set to 0 and `nullspace.projector_type: none`
(`nullspace_projection = Identity`), so `tau_nullspace = tau_secondary` and the
"nullspace" PD IS the entire joint control law.

`nullspace.weights` is a `__map_joints` map keyed by the CONTROLLER's own
`joints` list (default 1.0). The controller reads it as
`weights[i] = ...weights.joints_map.at(params_.joints.at(i)).value` — a key
under any other joint name is never consulted. Weights are a diagonal scaling
on stiffness AND damping, not a weighted pseudo-inverse:

    nullspace_stiffness.diagonal() = nullspace.stiffness * weights
    nullspace_damping.diagonal()   = nullspace.damping   * weights   (if damping > 0)
                                   = 2 * sqrt(stiffness_diag)        (if damping <= 0)
    tau_secondary  = K(q_ref - q) + D(dq_ref - dq)
    tau_nullspace  = clamp(projector * tau_secondary, ±nullspace.max_tau)

With `fr3_joint_control.yaml` (`stiffness 5.0`, `damping 1.0`, `max_tau 5.0`):

| joint | w | K = 5·w | D = 1·w | τ saturates at | D / 2√K |
|---|---|---|---|---|---|
| fr3_joint1/2 | 15 | 75 | 15 | 0.067 rad (3.8°) | 0.87 |
| fr3_joint3/4/5 | 8 | 40 | 8 | 0.125 rad (7.2°) | 0.63 |
| fr3_joint6/7 | 5 | 25 | 5 | 0.200 rad (11.5°) | 0.50 |

Two consequences worth knowing before retuning:

- **`max_tau: 5.0` clips the weights' effect to a narrow error band.** Past
  ~3.8° of error on joint1 every joint delivers the same 5 N·m regardless of
  weight; the 15/8/5 taper only shapes small-error behavior. `max_delta_tau:
  0.5` additionally rate-limits.
- **Because `damping: 1.0 > 0`, damping is scaled by weight, not by `2√K`.**
  Measured against the controller's own critical-damping fallback, the distal
  joints run at roughly half the reference damping (joint7: D=5 vs 2√25=10), so
  they are the oscillatory ones. Setting `nullspace.damping: -1.0` switches all
  seven to the `2√K` rule. NOT DONE — these are tuned teleop values and the
  change alters feel; test on hardware first. (True ζ depends on real joint
  inertia; `2√K` is the controller's unit-inertia heuristic.)

### 6.3 FACTR Franka teleop commands ABSOLUTE joints (not deltas)

`ManipulatorJointEnv.step` now honours `config.use_relative_actions`, mirroring
what `ManipulatorCartesianEnv.step` already did — previously the joint env
ignored the flag and ALWAYS accumulated deltas onto `robot.target_joint`.
Default is still `True`, so examples 01/02/03, `09_factr_ur7e_teleop.py` (left
on deltas deliberately, pending FR3 validation) and the leader/follower record
script are unchanged.

`config/envs/factr_franka_robotiq.yaml` sets `use_relative_actions: false`.
Motivation — two failure modes of the delta scheme:
- **Startup offset frozen in**: `robot._target_joint` is seeded from the
  follower's measured position exactly ONCE (`crisp_py robot.py`, when it is
  still None) and thereafter only ever has leader deltas added. Any
  leader/follower mismatch at t=0 persisted for the whole episode and was never
  re-synced.
- **Wind-up**: a blocked follower did not stop the target integrating, so it
  ran away from the arm and lunged on release. The controller cannot help here
  — `limit_error`/`task.error_clip` are Cartesian-only and `max_tau` bounds
  torque, not target divergence.

Commanding the leader's absolute pose removes both, but makes the leader
authoritative. Two guards, both in `ManipulatorJointEnv`:
- `max_startup_joint_offset` (rad, default 0.15) — on the FIRST step after
  reset in absolute mode, raises if any joint is further than this from the
  measured pose, naming the offending joints. Only the first step is checked;
  afterwards a large difference is a real command, not a startup mismatch.
  `None` disables. Re-armed by `ManipulatorJointEnv.reset`.
- `max_joint_speed` (rad/s, default None = off; 0.5 in the FACTR config) —
  clamps the per-step target change to `max_joint_speed / control_frequency`.
  Applies in BOTH modes. Bounds a leader dropout/reconnect delivering one huge
  jump, and ramps rather than lunges toward a mismatch. Deriving the bound from
  the configured frequency fails safe: a slower loop tightens it, never loosens.

**INVARIANT — the drive_fn convention must match the env.** Feeding deltas to
an absolute-mode env commands near-zero joint angles (a delta of ~0.001 rad read
as an absolute target); the reverse creeps. `make_factr_drive_fn(factr, env)`
therefore reads `env.config.use_relative_actions` and emits the matching
convention; `env=None` keeps the historical delta behaviour. The call site in
`scripts/record_lerobot_format_leader_follower.py` passes `env`. Do not
reintroduce a drive_fn that assumes a convention.

Side effect, in the right direction: under `action.definition: command` the
recorded FACTR action is now ABSOLUTE joint positions, consistent with §1.2
("never store relative poses in the dataset") instead of contradicting it.

ASSUMPTION: the FACTR leader is a joint-for-joint replica of the FR3 (same
joint order, zeros, directions). If a fixed calibration offset exists, it must
be added to the leader positions before stepping — there is currently no config
field for one. NOT YET VALIDATED ON HARDWARE.

### 6.4 `parameters_client.set_parameters` existence guard

The guard works: `get_parameters` maps `PARAMETER_NOT_SET` → `None` via
`parameter_value_to_python`, so `if None in current_parameters` correctly
catches undeclared names and raises before anything is applied. That is what
surfaced the `right_fr3_*` mismatch above rather than failing silently.

---

## 7. Contact forces, the command residual and tactile (direction as of 2026-11)

The owner is adding tactile skins (shape must stay configurable, published at up
to 200 Hz) to BOTH the robot gripper and the handheld device, and wants
ACP-style compliant behaviour (`adaptive_compliance_policy`, UMI-FT). Facts
established so far — verify before contradicting them:

- **What the handheld data really looks like (measured on `umi_electricbox`,
  103 episodes, 2026-11).** Tactile is `extra.tactile.left` / `.right`, **72
  taxels** each (not 8x10), float32, NOT part of `observation.state` (10-D), so
  no policy sees it yet. Each comes with `.source_stamp_ns` (int64 Unix ns),
  `.sync_offset_ms`, `.sync_error_ms`, `.sync_valid`. The robot-only columns
  (`extra.target_cartesian`, `extra.joints`, ...) exist but are ZERO
  placeholders; there is no `extra.gripper_target`. It is written by the
  owner's `umi_data_collection` tool, which is in none of these repos.
- **First audit of the FRANKA data (`franka_electricbox`, open-electrical-box,
  2026-11-16, owner's run):** 293 episodes / 103,040 frames, streamed
  Cartesian teleop (the command moves), one camera `oakw_cam` 800x1280, has
  `extra.ext_torque` and `extra.target_cartesian`, no `extra.gripper_target`,
  no tactile. Bring-up gains 400 N/m / 30 Nm/rad. Findings:
  - The joint torques are clean (owner's plot: three contact phases per
    episode, free motion within ±1.5 Nm), but joint 1 RESTS at about −1.3 Nm;
    with the other joints' resting values that is ~3.7 N at the TCP at the home
    pose, so the old 3 N TCP-force contact threshold flagged 99.4 % of frames.
    Contact detection is now in joint space against each episode's resting
    level (`torque_contact`, default 2 Nm). With a 15 N force threshold, 10.4 %
    of frames were contact; by eye on one episode it is ~25 %.
  - Training targets differ (step F, recorded action = pose 1 frame ahead):
    median 23 mm free / 69 mm strong contact; no lookahead closes the contact
    gap (47 mm left at 0.5 s). Force + velocity explain R2 0.79–0.93 of the
    contact gap (velocity alone 0.21–0.56). The comparison is worth running.
  - Delivered stiffness (step C) 131 / 231 / 267 N/m and 13.9 / 6.4 / 11.0
    Nm/rad: 21–67 % of the bring-up gains. Second run (joint-space contact,
    22.6 % of frames, matching the owner's plot): the STATIC fit on slow frames
    gives the same (147 / 198 / 282 N/m), so it is not lag attenuation; the
    controller frame and the recorded pose are both `fr3_hand_tcp`, so not a
    frame mismatch. Force against gap (slow frames): ~7 N floor below 20 mm,
    then +150 / 200 / 260 N/m per band up to ~10 cm — no capping up to 10 cm
    (the >16 cm band, 63 frames, is too thin to judge). Still open: joint
    friction absorbing part of the spring force, controller-side filters or
    limits, or different gains when recorded. A push test with a scale at a
    fixed target would settle it.
  - A free-motion gap of ~20 mm remains at the best lookahead. Gravity sag of
    an unconfigured gripper load was considered and is UNLIKELY: an
    unconfigured 0.9 kg gripper would show several Nm on joints 2 and 4 at
    rest, and they rest near 0. Step I confirms: in free motion the
    command-minus-measured offset in the base frame is mostly motion (std
    13–22 mm) with small constant parts (x about −7 mm, z about +3 mm). In
    contact the command leads mainly along base −y (median −20 mm) and −x.
  - Step G: command steps exceed the deploy limit (30 mm / 5 deg) in 0.21 %
    of frames (rotation spikes, max 17 deg); the measured pose has single-frame
    jumps up to 138 mm (0.48 % over 30 mm) — possibly dropped frames, see §4b
    item 3. The deploy limit suits both models.
- **A robot dataset with the same tactile columns exists: `ur_electricbox`**
  (10 episodes, 2778 frames, `extra.tactile.left/right` 72 taxels). It is
  recorded by the owner's setup, NOT by anything in this repo — crisp_gym has
  no tactile sensor config and no record source for the stamp or the CSV. It
  lacks `extra.ext_torque` and `extra.gripper_target`, so step C (stiffness)
  and step E (gripper) cannot run on it. It IS a UR arm (owner confirmed):
  6 joints, so the built-in FR3 kinematics of step C do not apply; a recorded
  wrist wrench (`force_torque` sensor -> `robot.sensor`) would be the way in,
  and the audit has no `--wrench-key` yet.
- **First audit of that robot data (owner's run):** the residual is large even
  in FREE motion — median 13 mm, contact 24 mm; at the real 200 N/m that is
  ≈2.7 N and ≈4.9 N (the run itself assumed 400 and printed double). Only 12 %
  of frames are in contact (336 frames). Tracking lag
  (tau 130–290 ms) explains R2 0.14–0.53 of the free residual; 6–11 mm rms is
  left over (static sag / friction / a frame offset are the candidates, not
  yet separated). So the trajectory term matters at least as much as tactile.
- **Tactile is ON HOLD by owner decision (2026-11):** a closed gripper makes
  the skins read (finger-on-finger), which is being fixed in hardware — the
  handheld set shows "contact" in 81–86 % of frames against 7–12 % on the
  robot. Do not tune the tactile probe or the layout hint until that is
  settled. Also seen: the robot dataset has no `<tactile>.source_stamp_ns`
  column, so its CSVs cannot be joined to frames yet; and `row_width_hint`
  mistakes same-row neighbours for a row width (it printed 36 x 2; the
  untouched taxels repeat every 6 indices, so the width is probably 6;
  superseded: RUN_SHEETS sheet 27 step 7 finds 6 rows of 12, row by row).
  **Lifted (2026-12-25):** closed, the skins do not touch each other (owner,
  2026-12-10, below), and the owner wants a tactile-aware model trained on the
  real recordings (§5). The CSVs are joined to frames by the recording PC's
  clock since 2026-12-22 (below).
- **KNOWN WEAKNESS of step D on sparse-contact data — do not read its tactile
  rows as evidence.** That run printed R2 of −300 for tactile. `ridge_cv`
  scales each taxel by its spread over ALL training frames; with 88 % of them
  out of contact that spread is the rest noise, so a firm contact in a
  held-out episode lands far outside the training range and the prediction
  explodes. 144 inputs against 336 contact frames is also too few. Fix agreed
  as a proposal, not done: fit/score on contact frames, a few PCA components
  instead of raw taxels, ridge strength chosen by inner validation.
- **Why `next_tcp_pose` is a weak action in contact.** Under the CIC the force
  is `K (x_cmd − x)`. In contact the measured pose barely moves, so replaying it
  commands ~zero force. The command (`extra.target_cartesian`) is ACP's "virtual
  target"; `T_tcp^-1 @ T_cmd` is the residual, `≈ F/K` in steady contact plus a
  tracking-lag term in motion.
- **Where the CIC gains come from — NOT where it looks.** Every dric Franka env
  sets `cartesian_control_param_config: null`; the gains are the bring-up's
  (`crisp_controllers_demos/.../config/fr3/controllers.yaml`,
  `cartesian_impedance_controller`: k_pos 400, k_rot 30 as of this writing).
  `config/control/default_cartesian_impedance.yaml` (600/30) is loaded only by
  `factr_franka_robotiq.yaml`. Gains are deliberately NOT stored in the dataset
  (owner decision); read them from the config the controller was launched with
  and trust `audit_command_residual.py` step C over either file.
  The UR envs DO set the field: `control/ur_cartesian_impedance.yaml`,
  **200 N/m / 60 Nm/rad** (owner confirmed this is what `ur_electricbox` ran
  with). Agreed convention: the env's `cartesian_control_param_config` is the
  one place gains live — it is pushed to the controller at start-up, so it is
  what ran; do NOT add a second copy to the crisp_py robot config. The audit's
  `--env-config` follows that field with the same search order as
  `find_config` (§6.1) and reports a shadowed duplicate.
- **The residual only means something together with the stiffness it was
  recorded at.** Recordings so far use ONE gain, so no model can learn the
  dependence on stiffness from them; use `K × residual` as the gain-independent
  quantity, and record a short session at a second gain to test that scaling.
- **Gripper.** The same weakness exists (measured width stalls at the object),
  hence `extra.gripper_target`. It yields squeeze / no squeeze, NOT a graded
  force: the Robotiq applies its fixed `max_effort` once blocked.
- **Do not run a tactile → residual LABELLING model as an online feedback law.**
  `x_cmd = x_ref + F_measured / K` sustains whatever force is already there
  (unity positive feedback): it regulates nothing and drifts. An online fast
  layer must track a force/tactile TARGET produced by the policy, or be trained
  as a policy head.
- **Timing stack a fast/slow design has to fit into (verified in code).**
  policy chunk (`n_action_steps` steps, open loop) → env tick at 15 Hz
  (`robot.set_target`) → crisp_py re-publishes the latest target at
  `publish_frequency` (50 Hz default), ZERO-ORDER HOLD, no interpolation → CIC
  at 1 kHz. The CIC is the only layer that reacts between ticks, and it reacts
  mechanically, not to tactile. The policy server
  (`scripts/policy_server.py`, merged in from `claude/vigilant-tesla-VZJT6`) and
  its non-blocking `WorkerConnection` mean that with `async_inference: true`
  the next-chunk request no longer blocks the tick (default is still `false`;
  the first chunk always blocks). The server takes ONE client and answers in
  order: a fast tactile model must be a SECOND worker behind a second
  connection, not a second request on that socket. `RemotePolicy`
  (`remote_policy`) is a different, minimal client that still blocks — do not
  grow it.
- **High-rate tactile lives in CSVs next to the 15 Hz dataset**
  (`<dataset>/tactile_raw/episode_<NNNNNN>_<side>.csv`, DVC-tracked; a LeRobot
  dataset has one fps for all it holds: owner, 2027-01-02): tactile only — no
  pose, so it gives high-rate INPUT windows and no action labels above 15 Hz.
  LeRobot timestamps are `frame_index / fps`, not capture times, but the
  per-frame `source_stamp_ns` is the CSV's own clock: frames join to CSV rows by
  exact int64 equality (measured: 100 %, identical taxels). The stream is BURSTY
  — median interval 4.7 ms (~213 Hz), mean rate 157 Hz, 1 % of intervals above
  18 ms, max 34 ms — so cut windows by TIME, never by row count
  (`crisp_gym/util/tactile_raw.py::windows`, causal hold + sample age).
- **The Franka recordings keep no stamp in the dataset (2026-12-22, the
  owner's listing of `franka_electricbox/lerobot/tactile_raw`).** Per episode,
  `episode_<NNNNNN>_frames.csv` (`frame_index, data_fn_start_monotonic_ns,
  data_fn_end_monotonic_ns`: when the recorder gathered each frame) and
  `episode_<NNNNNN>_left.csv` / `_right.csv` (`episode_index,
  receive_monotonic_ns, receive_wall_time_ns, elapsed_ns, source_stamp_ns,
  frame_id, taxel_00` … `taxel_71`), about 223 Hz. Join frames and skins by
  `receive_monotonic_ns`, the recording PC's clock, not by `source_stamp_ns`,
  the sensor's: in episode 0 the skins start 70.5 ms before the first frame
  and end 57.5 ms after the last, so the two files share the clock.
  `latch_presses.py` checks it by value (each frame's skins a raw row received
  before the frame was gathered, `tactile_raw.match_by_value`): 100.0 % (left)
  and 99.9 % (right) of the 50,125 frames, age median 5 ms (2026-12-22,
  RUN_SHEETS sheet 27). Live on the robot PC the skins publish on
  `/left/hit/tactile_data` and `/right/hit/tactile_data`, type
  `dric_msgs/msg/TactileStamp` (a header stamp, `force_x/y/z`, `data[72]`):
  226 Hz, 72 taxels, every taxel 0 at rest (RUN_SHEETS sheet 25 step 7,
  2026-12-29).
- **Measured-pose vs command action comparison (owner asked for it, 2026-11).**
  The tooling existed already: `swap_action_offline.py` (command -> `action`
  copy) + `lerobot_relative_pose.py` on both = two RELATIVE policies that differ
  only in the action source, deployed with the same `relative_lerobot_policy`.
  Protocol in USAGE §14. Added for it: audit step F (`lookahead_gap`) — the gap
  between command[t] and pose[t+L], free vs contact, which separates plain lag
  (closes at some L) from what only the command carries (stays open in
  contact). A relative checkpoint now RECORDS its action source:
  `lerobot_relative_pose.read_action_source` reads the dataset
  (`meta/action_repr.json` from the swap wins over `meta/record_config.json`,
  which a swapped copy still carries) and `stamp_pose_repr` writes it to
  `pose_repr.json` -> `action.source` (`kind`: measured / command / unknown).
  The inference worker puts it in its metadata (`action_source`) and both
  sides log it; `check_policy_openloop.py` warns `ACTION SOURCE MISMATCH`,
  twice, when the checkpoint and the dataset are of different kinds. The stamp
  reader exists in TWO copies by necessity (trainer file imports torch, robot
  side has none) — `test_both_readers_of_the_stamps_agree` pins them. Not run
  with a real lerobot training or a real worker (no torch here).
  The owner will run the comparison on the FRANKA first (no F/T sensor needed:
  step C uses `extra.ext_torque`). `ur_electricbox` (10 episodes) is too small
  to train either policy. Known gap: `swap_action_offline.py` swaps the ARM
  only — the gripper action of both models is the measured width, so a
  "command" model still does not command a squeeze; `extra.gripper_target`
  must be recorded (it is not in the existing Franka data) before that can
  change.
- **A "promoted" column is not a model input for a diffusion policy
  (2026-11-16, CODE_REVIEW C11).** `postprocess_align_datasets.py --promote`
  only renames `extra.foo` to `observation.state.foo`. lerobot's diffusion
  model reads `observation.state`, the images and
  `observation.environment_state`, nothing else (source read at v0.4.4 and
  main; not run). Feeding torque, force or tactile to the model therefore
  goes through `observation.environment_state` (owner's decision):
  `add_environment_state.py` writes it into a dataset copy (2026-11-17, tested
  on synthetic data only). Confirmed on the owner's GPU PC the same day:
  diffusion and ACT read that key; `multi_task_dit` does NOT (its model reads
  `observation.state`, the images and the task text), so for it the only
  route is appending to `observation.state`, not decided. Nothing on the
  robot side produces the key yet.
  **DECIDED (owner, 2026-11-17): extra inputs go INTO `observation.state`,
  after the gripper** — `[pose 9, gripper 1, extras, (wrt-start 6)]` — because
  `multi_task_dit` and GR00T read nothing else, and because the robot side
  already works that way: a sensor in the env's `sensor_configs` is added to
  `observation.state` automatically (`observation.state.sensors_<name>`),
  `build_obs_frame` joins every `observation.state.*` in env order, the
  worker converts dimensions 0-8 only and appends wrt-start last, and
  `_verify_state_dim` compares the width with the checkpoint. So deployment
  is a deploy env with the recording env's sensor entry, no new code (not
  yet run). Missing on the data side: `--promote` renames a column but does
  not rebuild the joined `observation.state`; for NEW recordings the record
  YAML can simply use `observation.state.<name>` with `include_in_state:
  true`. Order trap: the env joins cartesian, gripper, joints, effort, then
  sensors; a dataset appended in another order passes every width check with
  the numbers in the wrong slots. `add_environment_state.py` stays as the
  diffusion / ACT-only alternative. ROADMAP F2.
- **Owner's answers, 2026-11-17.** GR00T is trained in SE3 mode (through
  `lerobot_relative_pose.py`, so its checkpoints carry `pose_repr.json` like
  the others; deploy with `groot_se3_lerobot_policy`). The measured-vs-command
  comparison runs with `multi_task_dit` and diffusion first. Rebuilding
  `observation.state` in `--promote` is left for a later session.
- **Simulation (2026-11-16).** The research plan and the simulators are in
  `RESEARCH_FORCE_TACTILE.md`; the starter is `crisp_gym/sim/spring_pad.py`
  (tests pass on MuJoCo 3.2.7 and 4.0.1). The `touch_grid` sensor plugin
  from the pip wheel gives a 6 x 12 = 72-taxel pad (3 channels each); on a
  400 N/m position servo pressed onto a peg, stiffness x (command - measured)
  equalled the summed taxel force to two decimals while the measured position
  stayed at the surface. Three traps, all pinned by tests: the sensor's site
  looks along its -z axis (the other way round every taxel reads zero); its
  `fov` is a HALF angle and bins by angle, so put the site far away to make
  taxels equal in size; and a command that JUMPS makes a stiff spring (from
  about 800 N/m) drive the pad into the peg, where every contact normal turns
  sideways and the pad stays sunk at a fraction of the force — move the
  command at a finite speed. Plate thickness does not matter (measured).
  Not executed: `tactile_envs` (a floating Robotiq 2F-85 with taxel pads on
  spring-like position actuators — the closest ready-made match). The "fake
  hardware" Franka of crisp_controllers_demos IS MuJoCo behind ros2_control:
  arm only, gravity off, no gripper, camera or external-torque topic.
- **Simulated press-button data (2026-11-23).** `crisp_gym/sim/button_task.py`
  and `button_dataset.py` (ROADMAP F7, USAGE §15). Checked in a cloud session
  with lerobot 0.6.1 and CPU torch (both install there from PyPI and the
  PyTorch CPU index): `inspect_dataset.py`, `check_schema_drift.py`, the audit,
  `swap_action_offline.py`, diffusion and `multi_task_dit` (launcher,
  `SKIP_PREFLIGHT=1` for the missing camera) run unchanged on its datasets,
  and the checkpoints are stamped `measured` / `command`. The audit's step B
  recovers the simulator's lag exactly, 2·√(m/K): 141 ms at 400 N/m, 200 ms
  at 200 N/m. Physics found and
  fixed while building it: the light button cap sank into the fingertips on
  release (MuJoCo's softness scales with how hard a body is pushed; stiffer
  contacts); 144 box contacts flickered on the panel (one sphere per taxel);
  sliding off the cap's edge pushed the button through its stop (lift clear
  first); and sliding with friction makes the fingertips hop by micrometres at
  every setting tried (pyramidal and elliptic cones, softer and over-damped
  panel contacts, noslip, a 4x smaller step; gone without friction), so the
  skins and the true force are averaged per frame. About 1 s per episode on
  one CPU core.
- **Simulated data on the GPU PC (2026-11-26, owner, RUN_SHEETS sheet 4).**
  The 400 N/m dataset (200 episodes, 20,111 frames) and its audit match what
  the simulator was given: lag 141.4 / 141.6 / 142.0 ms against 141.4; largest
  contact spring force 15.2 N against the hardest button's 15 N; the command
  leads along base z only. DiT and diffusion smoke runs on both copies stamped
  `measured` / `command` correctly. CORRECTION to the entry above: on the 12
  cloud episodes the audit's step D gave tactile alone R2 −0.5 to 0.3, and that
  entry read it as the step-D weakness. On these 200 episodes the same step
  gives R2 0.95 for the vertical residual on contact frames (x and y 0.0: the
  skins measure normal force only, the sideways gap is sliding friction), and
  tactile + velocity 0.77 / 0.77 / 0.98. So the weak result was mostly too few
  episodes, which also weighs on the R2 of −300 from `ur_electricbox`'s 10
  episodes below. Next: sheet 5 (one DiT pair at 400 N/m, 200 epochs; the
  owner's choice) and the rollout script (ROADMAP F7).
- **First answer to Q1, in simulation (2026-11-29, owner, RUN_SHEETS sheets
  5–7).** At 400 N/m, `multi_task_dit` models that differ ONLY in the action
  label (same 200 demonstrations, settings and seed) clicked the button in 0 %
  (measured-pose label) and 72 % (command label) of 50 new setups; the scripted
  demonstrator 100 %. Both fit equally well open loop (err/move 0.42 and 0.41
  held-out), and the measured model is over the cap in every rollout: it
  touches it and never pushes more than ~1–2 N. That is the controller's
  K × (command − measured): replaying where the fingertips were stretches the
  spring only by how far the cap moved, 400 N/m × 2–4 mm. So a measured-pose
  label (and handheld data, which only has that) cannot press with an
  impedance controller, and a force INPUT cannot fix it: the label never asks
  for the push. The deploy configs are softer still: `ur_cartesian_impedance`
  sets 200 N/m, and F11 notes the Franka delivering 150–280 N/m. The command
  model pushes ~9–14 N whatever the button needs (no force input), so it
  misses hard buttons: 13 of its 14 misses need over 11 N. Training lesson:
  lerobot's DiT learning rate, 2e-5, left both models underfit on state-only
  inputs (err/move 0.71–0.85, POOR, even on training episodes); 3e-4 with 500
  warmup steps fits. Next: F7 at 200 and 800 N/m; F8 (correct the measured
  label) step 1 in simulation.
- **The press target is the latch (2026-12-22, owner).** The red part under
  the white handle (聖益) of the electrical box's door: the closed gripper's
  fingertips press it, the handle pops out and the door is pulled open
  (`franka_electricbox` episode 72: the fingertips at the latch near frame
  135, the handle out by frame 205). Each of the 100 episodes holds such a
  press with the raw skins, so the robot parts of RUN_SHEETS sheet 26,
  written for a loose button, give way to sheet 27, offline
  (`latch_presses.py`); sheet 25 measures the latch's release force with the
  scale held against it. The episodes were teleoperated: the operator often
  pressed more than once before the handle popped out, and the gripper stays
  closed all episode but the start, so neither the first press nor the
  gripper tells which press worked. The wrist camera does: `latch_frames.py`
  draws each try for the owner to mark, and the marks score the rules that
  pick it in the other episodes. Touches far from the others are listed.
- **The latch presses on `franka_electricbox` (2026-12-22, owner, RUN_SHEETS
  sheet 27 steps 1–5).** One try at the latch in 80 episodes, retries in 17
  (up to five), none in 3; the door's pull shows along the fingertips in 35.
  From the wrist camera the owner marked which try worked in the 17 with
  retries: the last one in 15; in the other two a short press released the
  latch and the operator pushed again within 0.6 s (`last_before_pull` and
  `last` agree with 18 of 20 marks). A failed try barely moves the fingertips
  (0.2 mm from its start to its hardest push, median, against 5.7 for the try
  that worked) and pushes farther from the latch (14.1 against 8.3 mm); the
  skins see both kinds and snap in 10 of the 20 tries that worked and 7 of the
  19 that failed, so they do not tell them apart. In the press one end of each
  pad reads and the other never lights (the centroids, row 0.7 left and 1.1
  right of 0–7, were read as 8 × 9, which step 7 rules out: the pad layout,
  below), the right pad about twice the left; a snap in 60 of 95. At the
  click, median: 8 N along the fingertips with the command 14 mm ahead, 5.3 mm
  of travel from the touch. The TCP at the touch (median; spread): episodes
  0–69 at 511.5, −122.9, 404.0 mm (2.1, 5.6, 6.2); in 70–99 y drifts with the
  episode, −98.6 in 70–82 and −115.7 in 83–99. The owner moved the box between
  episodes on purpose, so that the model learns more than one path
  (2026-12-23): the touches are where the box was (p10 to p90 of the 84
  reading 5,000 counts or more: y −129 to −107 mm, z 397 to 413, x within 7
  mm), not one latch position, and the tries, found within 40 mm of a block's
  median, can miss a press with the box moved farther (89's two presses sit
  48–52 mm from it; 22 and 25 have no arm press at all, though the skins read
  one); sheet 25 measures the latch on the robot. The summed counts track the
  push only loosely (Spearman 0.30). In episode 72 the latch press read only
  right taxel 64, the one sheet 15 found reading often: the pads' front did
  not touch, as in several block-2 presses. Details: sheet 27's Results.
- **The latch from the wrist camera (2026-12-30, owner, RUN_SHEETS sheet 34,
  `latch_camera_check.py`).** A small image model, read on episodes it never
  saw, misses the operators' touch by 5.1 mm sideways (median; p90 11.4), and by
  8.7 (18.2) where the box stood elsewhere. The usual spot misses it by 9.0, and
  straight ahead of the fingertips by 13.7 from 30 mm out, so the model does see
  the latch, but not to the 2.4 (4.3) that cost nothing in simulation. Its own
  error is 2.7 mm or more; how much of the rest is the scatter of the touches is
  not known. Where the first try missed the latch, the reading went about
  halfway to the wrong spot (`lean` 0.49; a camera that sees the latch would
  stay under about 0.30), so it follows the arm too and cannot tell a miss from
  a hit (2026-12-31). The dataset's pictures are 480 × 640 and lag the poses
  stored with them by about 160 ms (a weak peak: correlation 0.79, 0.76 without
  a lag).
- **How the operators backed off at the latch (2026-12-28, owner, RUN_SHEETS
  sheet 30, `latch_backoff.py`).** Over the 97 tries that worked and the 19 that
  failed before them: after a miss the operators eased off as after a success
  (0.46 against 0.41 s from the hardest push), pulled back about 30 mm (18 to
  52) and came back about 4 s later. The misses began a median 13.4 mm beside
  the try that worked (p90 21.8), 16 of the 19 by 8 mm or more (2026-12-31). The
  arm does not flag a miss early: the best rule, 14 N with under 0.5 mm moved,
  fires on 5 of the 19 and on 10 of the 97 (score +0.16, the same with each
  episode left out), so a retry has to be triggered from the wrist camera. The
  operators broke the simulation's 18 N bar in 17 of the 97 tries that worked
  (largest push 19.3 N median, 28.7 p90): a model trained on the recordings
  pushes like that, so the push needs a cap on the robot (ROADMAP F3).
- **The lead that gives a push, and what a push cap would touch (2026-12-29,
  owner, RUN_SHEETS sheet 31, `push_cap_check.py`).** On the 118 latch tries
  the push does not follow one line: up to 40 mm of lead the median stays at
  13–16 N, above that it rises about 460 N/m (19.6 N at 40–50 mm, 34.1 N at
  70–80 mm), and nothing clipped it below 100 mm. The first audit saw the
  same floor (2026-11-16, above); a scale against the arm tells whether the
  floor is force or the estimate. Read a force's lead off the bands (18 N
  about 40 mm, 20 N about 46 mm, give or take 6 N), not off the line through
  all frames (255 N/m and +10.4 N at no lead). A cap at 40 mm would have
  touched 0.1 % of the free-motion frames and 20 of the 97 presses that
  worked, and the latch gave with the command 33.8 mm ahead or less in 9 of
  10 presses (sheet 27): 40 mm was the candidate for `max_push_lead_m`.
  Held still at the deploy's 680 N/m, 40 mm pushes about 35 N (the bullet
  on 680 N/m below, 2026-12-29); at 400 N/m 23.5 N, ±6 N, so the owner
  picked 15 mm instead, later 20 (sheet 32, the bullet on 400 N/m below).
- **At home the Franka rests 5.7 mm in +x beyond its command (2026-12-18,
  owner, RUN_SHEETS sheet 23 Part C, `rest_offset.py`).** On
  `franka_electricbox`, frames still for 0.5 s out of contact before the
  command first moves (5,504 frames, 82 episodes): command − measured x
  −5.70 mm (p10 / p90 −8.52 / −3.57), y −0.46, z −0.16. Every episode's median
  is below 0 in x, and looser limits give the same. That is 2.3 N at 400 N/m
  and 0.8–1.6 N at 147–282 N/m, against the 0.4 N the simulation needs
  (Notion, back-off results log, rounds 29–32). It is the x constant of the
  first audit's step I without the lag; z ≈ 0 again rules out payload sag.
  The owner records with crisp_gym's streamed teleop (confirmed 2026-12-18).
  Its recorder re-seeds the target from the measured pose before it switches
  to the impedance controller at every episode start
  (`ManipulatorBaseEnv.reset`), and afterwards only adds the device's motion
  to the target. Friction cannot move an arm off a target set at its own pose,
  so a steady force pushes the arm along +x at home. Its source, and
  whether it acts away from home, are open (ROADMAP F11). Rests after the
  command moves are too few to read (66 frames, 7 episodes at 10 mm/s and
  10 deg/s). They point along −x and −y, like the contact gap: probably
  touches under the 2 Nm threshold.
- **Live, the arm leaves a fresh command within 0.25 s and rests anywhere in a
  wide friction band (2026-12-18, owner, robot PC, RUN_SHEETS sheet 24, two
  runs).** After `env.reset()` at `open_pose`: x −4.2 mm at 0.25 s and −4.52
  at 3 s in both runs, the command still. That is the recorded 5.7 mm, live,
  and a force. Hands-off rests in x lie between −17.7 mm (back from a +x push,
  in both runs) and −4.5 (sliding off a fresh command), whatever came before:
  a steady part of about −11 mm and a friction band of at least ±6.6 mm, about
  4.4 N and 2.6 N at 400 N/m (2.8 N and 1.6 N at 250). So the recorded 5.7 mm
  is the band's near edge, and with no contact the measured pose sits
  4.5–17.7 mm from the command, depending on the last motion. y: steady about
  0, band at least ±2 mm; z: steady roughly +3 mm (the arm below its
  command), band at least ±2.9 mm. A push along one axis moves the other
  axes' rests too (the friction is in the joints). The external joint torques
  at rest move with where the arm rests (up to 1.1 Nm, mostly joint 2), a hand
  holding it still 3.0–14.2 Nm. The stiffness is not measured with a scale
  yet; it was likely the deploy's 680 N/m (the next bullet). Either way the
  arm's own error at rest is several N, against the
  0.4 N the simulation needs. The simulated FR3 leaves joint friction out
  because the robot is taken to compensate its own (`fr3_arm.py`; left in,
  Menagerie's holds the TCP up to ~25 mm behind at 400 N/m): the real arm
  compensates only part of it, and the bring-up's Cartesian impedance
  controller adds none (`use_friction: false`, crisp_controllers_demos
  `config/fr3/controllers.yaml`). Turned on (RUN_SHEETS sheet 25 step 4,
  2026-12-29), it left the rests at home as they were: x −16.5 to −4.65 mm,
  steady −10.6, band at least ±5.95. It stayed on: the env loads no
  Cartesian parameter file (`cartesian_control_param_config: null` on the
  robot PC, 2026-12-29), so with it on the arm rests at home as with it off
  (one run each).
- **The deploy runs at 680 N/m, the recordings at 400 (2026-12-29, owner;
  RUN_SHEETS sheet 32 step 2).** Teleop recorded `franka_electricbox` at
  400 N/m. The owner's deploy env (robot PC only) loads
  `control/fr3_cartesian_impedance.yaml` (robot PC only too): k_pos 680,
  k_rot 35, d_pos 68, d_rot 11, nullspace 5.5 / 1.2, error clip 0.1 m and
  0.5 rad, max_delta_tau 0.5, limit_error and limit_torques,
  `use_friction: true`, no gravity compensation. The repo's two Franka
  deploy envs load no Cartesian file. The controller keeps the deploy's
  file afterwards: `task.k_pos_x` read 680.0 after sheet 32's run B
  (`use_friction` off since sheet 25 step 5), so sheet 32's runs A and B
  ran at the deploy's stiffness, and so did sheets 24 and 25: their
  near-edge rest, 4.5 mm, is 680's (7.8 mm at 400, next bullet). The joint
  torques of sheet 32's 18 holds (no scale read) fit 673 N/m and +6.8 N at
  no lead along the fingertips, all within 2.6 N; 680 N/m with sheet 24's
  11.1 mm offset leaves them within −3.2 to +1.9 N. A candidate: the push
  from the joint torques is honest, the arm gives the controller's
  stiffness, sheet 24's steady force and friction are 7.5 N and ±4.5 N at
  680 N/m, and sheet 31's floor at small leads is force. The check: the
  scale at a few holds. Held still at the deploy's 680 N/m, a lead pushes
  7.5 N plus 0.68 N per mm: 35 N at 40 mm, and 20 N at about 18 mm, 12 mm
  if the friction adds its most. The leads the recordings pressed the latch
  with at 400 N/m (33.8 mm or less, sheet 27) push about 30 N there.
- **The steady force at rest is a force, and the push cap acts on the real
  arm (2026-12-29, owner, RUN_SHEETS sheet 32 at 400 N/m).** With
  `task.k_pos_x` at 400, the arm rested 7.8 mm ahead of a fresh command at
  home, against 4.5 mm at 680 N/m: 3.12 N and 3.06 N of spring. Under a
  20 mm cap, with the arm pulled 21 to 47.6 mm back, the command sent
  stayed 20.0 mm ahead of it. The owner took the joint torques as the
  force; no scale was read.
- **At 400 N/m a lead pushes 7.5 N plus 0.4 N per mm, ±6 N, the side set
  by how the arm got there (2026-12-29, sheet 32's last run).** The push
  less the spring was 7.9–13.5 N held after a pull back, 1.6–5.7 N after
  the arm came forward. The recordings' presses push hardest in the upper
  band (19.2 N at 16.6 mm of lead, medians, sheet 27) and click in the
  lower (8.0 N at 13.9 mm). A press under a 15 mm cap comes forward and
  reaches about 8–13 N, not the upper band (corrected 2026-12-31, sheet 36's
  check): the 14 recorded tries that opened the latch with the command at
  most 15 mm ahead pushed 11 to 13 N at their hardest, medians; the 19.3 N of
  all 97 (sheet 30) came after a command farther ahead. The owner picked
  15 mm (2026-12-29), then 20 mm (2027-01-01, by the push the latch takes,
  below): 9.6 to 13.7 N held coming forward, up to 21.5 N after a pull
  back. It is set in the repo's two Franka deploy envs. Sheet 32's last
  two runs were at 400 N/m, the recordings' stiffness; the owner's deploy
  env loads the 680 N/m file, so it needs a 400 N/m one to use these.
- **Closed, the gripper's skins do not touch each other (2026-12-10, owner).**
  The electrical-box recordings include presses made with the gripper closed.
  So the readings taken with the gripper closed (sheet 12: 89–100 % of contact
  frames; sheet 13: 85 % of the Franka's skin-only readings) are not
  self-contact (F9) but contacts with the box. The Franka's skin-only readings
  are then most likely touches the joint torques do not register (the torque
  force has a ~4 N floor, contact needs 2 Nm). This replaces the self-contact
  explanation in the sheet 12–13 entries below; `inspect_tactile.py`,
  `score_tactile_force.py`, USAGE §15 and scripts/README still name it (not
  changed yet). The sheet 13 reading "the skins measure the squeeze" needs
  revisiting too: with nothing between the fingers there is no squeeze, unless
  they close on part of the box. Sheet 16 presses with the gripper closed.
- **The Franka and UMI skins press different parts of the pads (2026-12-07,
  owner, RUN_SHEETS sheet 15, `compare_tactile.py`).** On contact frames the
  UMI's right skin reads 4.2× harder (median 5,105 against 1,220): 1.86× more
  taxels × 1.74× harder each (geometric means). Not a unit reading higher
  across the board: the top ends match (90th percentile 17,700 against 16,900)
  and the UMI lacks the Franka's light touches. The left skins read alike
  (median 61 against 60). A linear classifier tells the two apart on 98 % of
  contact frames from which taxels are lit alone, at chance from the sums: the
  UMI's right skin presses its front rows (taxels 1–3), which the Franka's
  barely touches. A few taxels read often and low (Franka left 50, on 93 % of
  that skin's contact frames, median 38). The gripper is closed on 86 % of all
  frames in both. The Franka-fitted encoder predicts UMI forces in the
  Franka's range (median 5.5 N), but on patterns it never saw, unchecked. So
  the robot data for F8 must touch the pads where the UMI does: the same task
  and grasp on both devices (the button-press recording), compared again
  before relabelling. Page: an artifact built with `--render --fragment`.
- **The Franka skins add to what the motion says about the command's push
  (2026-12-31, owner, RUN_SHEETS sheet 23 Part A, `score_tactile_force.py
  --target command`).** On held-out episodes, where skin and arm both feel
  contact, the small skin encoder explains R² 0.71 of K × (command −
  measured), the raw taxels 0.70, the encoder's network with the skins blanked
  0.53; the error is 28.8 against 36.3 mm of lead (59.3 with no correction).
  Where the skins read nothing they change next to nothing (0.59 against
  0.60). At most half of those frames are tries at the latch, the rest the
  door's pull and other contact; the next entry takes them apart. One split,
  one seed.
- **At the latch the Franka skins are worth their touch signal, and a rule does
  as well as the learned corrector (2026-12-31, owner, RUN_SHEETS sheet 35,
  `refit_corrector.py`).** The corrector's network on top of the planner's
  targets, fitted on the recordings; how far the command is from the
  operators', held at the 15 mm cap, on unseen episodes. At the tries: 8.4 mm
  with the skins, 7.9 knowing only whether they touch, 13.1 without them, 12.8
  with nothing added, and 9.2 with the rule "15 mm ahead while the skins
  touch, unless the planner's next 4 targets go back by over 1 mm" (no clear
  difference from 8.4). In the other touches (the door's pull and other
  contact) the planner alone and the rule stay 40 mm off along the fingertips
  and 45 mm sideways, the corrector 12 and 17. There it reaches 102 mm
  sideways (99 % of the frames; 154 at most) and 75 mm back, which the push
  cap does not hold. The planner's targets were the arm's true future here;
  whether GR00T's own go back in time is open.
- **The wrist picture tells the add-on its stage; going on in front of the
  latch it cannot learn from these recordings (2026-12-31, owner, RUN_SHEETS
  sheet 36, `train_addon.py`).** On unseen episodes 99 % or more of the
  pictures were read right and "handle out" never came too early (0 of 97; 2
  of 29 where the box stood elsewhere, likely no errors, next entry), 0.6 s
  after the let-go in the median.
  The press comes 7.1 mm from the operators' command (12.6 GR00T's targets
  alone, 8.0 without the picture, 7.9 with the targets hidden), and in the
  door's pull the add-on still pushes on 2 % of the frames (15 % without the
  picture). With the arm and the targets at rest in front of the latch it adds
  1.8 mm: it learned from the arm's own next poses as targets, so targets at
  rest always meant that the operator waited. For the same reason it never saw
  a target behind the fingertips in a press, where GR00T's will stand on the
  robot (at 400 N/m the arm rests 7.8 mm ahead of its command). Checked on the
  recorded presses: with the targets 5 mm farther back, its command goes from
  14 mm ahead of the fingertips to 11 mm behind them. The add-on saved in
  `outputs/addon` must not run on the robot.
- **Often the latch has given before a press pushes hardest (2026-12-31,
  owner, the pictures of sheets 27 and 36).** In three of the four presses
  that opened it and whose pictures were sent (episodes 0, 72 and 85, not 29)
  the handle is already out at the hardest push. So the push of the tries that
  worked (19.3 N, sheet 30) says more than the latch needs, and no label may
  take the handle to be in until then. 14 of the 97 opened it with the command
  at most 15 mm ahead, two of them with 6.1 and 7.4 N at their hardest. In
  episode 78 the listed try missed, and the press that opened the latch is not
  in the list: sheet 27's marks count 78 as worked, sheet 37 corrects them.
- **Where the fingertips press the red part decides the push the latch takes
  (2027-01-01, owner, RUN_SHEETS sheet 37; that the place is the cause is a
  candidate).** By the joint torques at the wrist picture where the handle comes
  out: 7.4 N (10 to 90 %: 5.3 to 10.2) in slow presses, the fingertips at its
  lower edge; 18 N (12.7 to 34.9) in episodes 70 to 88, where most stand higher
  up on it or beside its middle. Held still, a 15 mm cap gives 7.6 to 11.7 N,
  20 mm 9.6 to 13.7, so higher up it hardly ever opens. A policy trained on all
  100 episodes learns both places.
- **Under the 15 mm cap there is nothing to learn about how hard to push
  (2027-01-01, owner, RUN_SHEETS sheet 37).** In 86 of 95 presses the
  operators' command had gone past 15 mm before the handle was seen out. So a
  network trained on them pushes to the cap, as well as a fixed 15 mm does (3.5
  and 3.4 mm off on unseen episodes). It is needed sideways (8.9 against
  12.6 mm) and in the door's pull (5.4 against 10.9). Another cap may change
  that. The stage reader now says "handle out" before the let-go in 49 of 96
  episodes, in 5 of them before the listed press, and it is right: the owner's
  pictures show the handle out at the end of all 55 pushes that end by the
  let-go. The listed presses begin late.
- **The skins' click is not the moment the latch gives (2027-01-01, owner,
  RUN_SHEETS sheet 37).** In the 25 episodes where the wrist pictures show when
  the handle came out, the click of `latch_presses.py` came 0.8 s before it to
  0.7 s after it (10 to 90 %), within 0.15 s in 3 of 24. Do not read "at the
  click" (8 N, 14 mm ahead) as what opens the latch. The handle is near-white in
  the picture only when it is out, which finds the moment without a network.
- **What the add-on needs on the robot, and why it has to know the stage
  (owner, 2026-12-31).** The rule above is out: the fingertips sometimes stop
  within 3 cm in front of the latch, where nothing touches yet, and the door's
  pull should not get that much push. The stages come from sheet 27's marks: at
  the latch within 30 mm of where a try began; handle out from 3 frames after
  the let-go of the try that worked (the pictures lag the poses by 160 ms);
  nothing is claimed between that try's start and there. On the robot it has to
  get what it was trained on (`addon_run.py` sees to it, 2027-01-01; on a
  recording it gave the training's own replay in every frame):
  - the 480 × 640 picture halved by `addon_picture.shrink`;
  - touch as `press_encoder.touched` finds it: both pads' sum above their zero
    from the episode's first second, which must be untouched, by more than 100
    counts and 5 × its noise;
  - one `addon_live.Live` with the saved `Rule`, reset per episode and asked
    once per frame, 15 times a second, with the measured TCP. Its docstring
    says why the push counts from the fingertips, grows slowly and waits there
    when the touch is gone: keep all three (sheet 36's check, the arm model);
  - the push network's inputs through `addon_live.reads`, which hides how far
    along the fingertips GR00T's targets stand until the handle is out.
- **The pattern on the Franka skins does carry the load (2026-12-07, owner,
  RUN_SHEETS sheet 14, `score_tactile_force.py`).** Models predicting the push
  at the TCP from the joint torques, scored on held-out episodes where skin
  and arm both feel contact: motion alone R² −0.15, + summed readings 0.10, +
  the 8 × 9 grids through a small convolution 0.60 (9.9 N RMSE, median force
  14.5 N), + the raw taxels with no layout 0.58. Where the skins read with no
  load, the encoders predict the torque floor (4.0 against 4.3 N). CORRECTION
  to the two entries below: the SUM tracks the load weakly, but WHERE the pads
  press carries it, so F8 on real data needs the encoder or the taxels, not
  the ridge on sums. Not yet separated: part of the gain may be the encoders'
  non-linear use of the motion (they also beat `motion` where the skins read
  nothing, arm only 0.14 against 0.03). Skin layout: the owner gave 8 rows × 9
  columns, row-major as stored (`--tactile-shape 8 9` above), but the data are
  stored 6 rows of 12, row by row (the same as 12 × 6 column by column): over
  182 clicks in 95 episodes both pads fit it best in all 1,000 resamples of
  the episodes, and 8 × 9 is 7th of 8 folds (2026-12-23, RUN_SHEETS sheet 27
  step 7, `pad_layout.py`). The code reads 6 × 12 since the owner's go-ahead
  the same day (`press_events.COLUMNS` 12, the pads latch_summary.py prints,
  compare_tactile.py's default); for real skins pass `--tactile-shape 6 12` to
  score_tactile_force.py, relabel_command.py and tactile_corrector.py (their
  default 12 × 6 is the button simulation's, row by row, so simulated and real
  taxels are in different orders).
- **On `franka_electricbox` the fingertip skins measure the grip, not the arm's
  load (2026-12-06, owner, RUN_SHEETS sheet 13, `inspect_tactile.py` against
  the TCP force from the joint torques).** Of all frames: skin and arm both
  feel contact 7.5 %, skin only 13.0 % (85 % with the gripper closed), arm
  only 4.4 %. Where both do, the reading tracks the arm force only weakly
  (+0.38) and with the push along TCP z (+0.33; printed as −0.33 before the
  torque sign was fixed, §1.7), always with the gripper closed. So in this
  grasp-and-pull task a normal-force skin at the fingertips sees the squeeze,
  not the force the controller must produce, and most of its readings carry
  no load: the reason for the weak link to the command gap
  (+0.19, sheet 12). F8 as built (skins → push) suits contacts whose load
  goes into the skins, like the simulated button press. The torque force
  has a floor of ~4 N in free motion.
- **Q1 on the robot (owner, 2026-12-06).** The command-label policy performed
  better than the measured-pose (position) policy, and the position policy needs
  a stiffer controller to work: what the simulation predicts, since a
  measured-pose label pushes only K × how far the surface gave. Trial counts
  and settings are not recorded here yet. Owner, on the skins: they sit at the
  FINGERTIPS, and only the front of the tips touches in these tasks, which is
  why about half of each UMI pad never reads (untouched, not broken).
- **The real datasets, compared (2026-12-06, owner, RUN_SHEETS sheets 11–12,
  `inspect_tactile.py`).** Re-recorded since the 2026-11-16 audit:
  `franka_electricbox` is now 100 episodes / 50,125 frames WITH
  `extra.tactile.left/right` (72 taxels, raw counts, no stamp columns) and
  `extra.gripper_target`; `umi_electricbox` 217 episodes / 100,181 frames,
  tactile with stamps (synced on 100 % of frames), `extra.target_cartesian`
  all zero; `ur_electricbox` 10 episodes. Owner: the skins on the Franka and
  the UMI device are the same; only `extra.tactile.left/right` are taxels
  (`.source_stamp_ns` / `.sync_*` are bookkeeping). On contact frames: the
  Franka and UMI readings are short (median 0.27–0.33 s) and few-taxel
  (median 1–8 lit), 89–100 % of them with the gripper closed (self-contact,
  F9, or closed-gripper work: this report cannot tell); half of each UMI pad
  never reads (35–36 dead taxels); the reading tracks the command gap only
  weakly (rank correlation +0.19 Franka, +0.39 UR; +0.96 in the simulation).
  UMI and UR approach contacts along the TCP's +z (consistency 0.48, 0.44),
  so their TCP frames look alike; the Franka has no common approach (0.07)
  and its contact gap points mostly along −z (0.28). So the correction model
  of F8 has no usable tactile signal in these recordings yet.
- **F8 holds at 200 N/m too (2026-12-06, owner, RUN_SHEETS sheet 11).** The
  hand-held demonstrations of sheet 9, relabelled by a linear model fitted on
  the 200 N/m robot demonstrations (1.0 N from the true push on contact
  frames, R² 0.92, cloud run), trained a DiT that clicked 74 % at 200 N/m; the
  robot data's true command 58 % in the same run (68 % in sheet 10); the
  hand-held measured pose 0 %. A label is for one stiffness: relabel with a
  model fitted at the deploy stiffness.
- **Q1 holds at the UR7e's stiffness, 200 N/m (2026-12-05, owner, RUN_SHEETS
  sheet 10).** The same DiT pair trained on the 200 N/m demonstrations:
  command label 68 % clicks (62 % then slid), measured pose 0 %; demonstrator
  100 %. The measured model's peak push, 0.7 N, is 200 N/m × the cap's 2–4 mm
  travel, half of what it reached at 400 N/m: a measured-pose label pushes
  only as far as the surface gave, whatever the stiffness. Everything is
  slower at 200 N/m (demonstrator click at 3.73 s against 2.63 s). Labels
  relabelled for 400 N/m (sheet 9) are not for a 200 N/m controller: the
  lead is force ÷ K, so relabel with a model fitted at the deploy stiffness.
- **F8 step 1 done in simulation: hand-held demonstrations, relabelled by a
  model taught on robot data, train a policy that presses (2026-12-05, owner,
  RUN_SHEETS sheet 9).** 200 demonstrations held by a 2000 N/m "hand" (the
  robot command never existed for them) were labelled by the linear
  correction model fitted on the 400 N/m robot set (`--fit-on`). On the robot's
  400 N/m controller, 50 setups: the DiT on their predicted command clicked
  72 % (70 % then slid), the DiT on their measured pose 0 % (peak 2.1 N);
  the true-command model of the robot data gave 72 % and 80 % on the same
  setups. The policy keeps the hand's faster timing (click at 1.77 s; the
  hand-held demonstrations 1.67 s, the robot's 2.6 s) and adds the push the
  robot needs. Open loop against the robot's demonstrations 0.59 (the timing
  again). Still a simulation: the "hand" is a stiff spring, the skins are
  ideal, one task, one robot stiffness. Next on the robot side: F8 step 2,
  the same fit on robot teleoperation with tactile (F9; the hold was lifted
  2026-12-25).
- **Fitted on robot data, the correction carries over to data held by a
  stiffer "hand", the linear model better than the encoder (2026-12-01, cloud
  session, `relabel_command.py --fit-on`).** 200 demonstrations at 2000 N/m
  (seed 4) labelled by models fitted on the 400 N/m robot set, scored against
  the true contact force on contact frames: linear 2.9 mm (R² 0.90), encoder
  4.5 mm (R² 0.75), no correction 15.8 mm. On held-out ROBOT episodes the
  ranking is the other way (0.7 against 2.0 mm). Fewer epochs (5–20) and an
  encoder whose motion term is linear and separate (R² 0.88) did not close the
  gap. So for data from another holder (handheld) use `--model linear`; the
  score on held-out robot episodes does not pick the model that transfers.
  Caveat of the yardstick: on the robot data itself the push differs from the
  contact force by ~1 N (the arm's acceleration and damping). Policy result:
  RUN_SHEETS sheet 9.
- **A policy trained on the PREDICTED command presses like one trained on the
  true command (2026-12-01, owner, RUN_SHEETS sheet 8).** At 400 N/m, the DiT
  trained on `extra.command_relabelled` (predicted from the measured motion and
  the skins, cross-fitted, never from the command) clicked 72 % of 50 new
  setups; the true-command model 80 % in the same run (72 % in sheet 7: the
  spread of 50 rollouts is about ±6 points); the measured-pose model 0 %. Open
  loop against the held-out true command: 0.48 against 0.41. So, in
  simulation, the push a measured label lacks is recoverable from tactile +
  motion, which is ROADMAP F8's premise for handheld data. Not yet shown: on
  episodes moved kinematically (as a hand does, F8 step 1's second half), at
  other stiffnesses, and on robot data (step 2). Both command-label models
  still push ~1.3x what a button needs and miss the hardest ones (no force
  input).
- **The command can be predicted from motion and tactile, in simulation
  (2026-12-01, cloud session, `relabel_command.py`).** On the 200
  demonstrations at 400 N/m, cross-fitted by episode, the predicted command is
  0.7 mm from the true one on contact frames with a small conv encoder of the
  skins (R² 0.99), 2.0 mm with ridge regression on the summed skins (R² 0.96),
  against 15.9 mm with no correction (the measured pose); in free motion 0.5,
  1.0 and 7.8 mm. Motion alone cannot see the push (R² −0.2 on contact frames,
  16 episodes): the skins carry it, and the window's future frames carry the
  controller's lag. Whether a policy trained on that label clicks like the
  true command's (72 %) is RUN_SHEETS sheet 8.
- **Training without cameras waited for data (2026-11-27, sheet 5).** The two
  DiT runs on the simulated 400 N/m data took 4-4.7 h for 17,598 steps:
  `data_s` 0.7-1.2 s against `updt_s` 0.06 s. lerobot 0.6.1 reads every
  delta-timestamp window through the Hugging Face dataset per item: 10.4 ms an
  item on this set (11.3 ms through `RelativePoseDataset`). `--in-memory`
  (`memory_dataset.py`) reads the table once: 0.27 ms (1.1 ms), the same items.
- **The deploy path never sends `observation.environment_state` (found
  2026-11-26, building the rollout).** `numpy_obs_to_torch`
  (`util/lerobot_features.py`) passes `observation.state*`, `task` and
  `observation.images*` only, and `build_obs_frame` builds no environment
  state. A checkpoint that reads it (diffusion or ACT trained after
  `add_environment_state.py`, ROADMAP F2's alternative route) gets it in
  training and nothing on the robot. `multi_task_dit` and GR00T do not read it,
  so the simulated datasets' copy of the button position there is harmless.
  Not fixed; another reason for the `observation.state` route (D-10).
- Planned order: audit existing data → robot-only ablation of measured-pose vs
  command action (true commands exist, no residual model needed) → residual
  model on robot data → relabel handheld data into a NEW column (never
  overwrite `action`, §1.2).
