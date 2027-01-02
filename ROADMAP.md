# Roadmap: unfinished and untested features, and how to finish them

For any assistant, including one with a small context, asked to take a feature
of this repository from "written" to "works on the robot". It is deliberately
high level: what each feature is for, what exists, what has actually been
proven, the order to finish it in, and how you will know it works. File-level
detail is in the documents each section names.

Written 2026-11-17 at commit `36d133e`. `GUIDANCE.md` holds the working rules
and the small clean-up packages; **features come first**, and a clean-up
package is worth doing when it stands in a feature's way.

---

## 1. How to finish a feature here

### 1.1 Three levels of "done"

| level | means | evidence |
|---|---|---|
| **BUILT** | the code exists | a file |
| **FAKES** | it passes tests that replace ROS, torch, lerobot or the robot with stand-ins | `python -m pytest` |
| **REAL** | it ran on the GPU PC with the real lerobot, or on the robot, and the output was looked at | output pasted by the owner, recorded in `HANDOFF.md` |

Almost everything in §2 is at FAKES. **Finishing a feature means moving it to
REAL.** Writing more code on top of a FAKES layer is how this repository got
several features deep without knowing whether the first one works.

### 1.2 You cannot run the real thing. The owner can.

A cloud session has no robot, no GPU and no ROS, and the test suite runs
without torch or lerobot. It CAN install lerobot with CPU-only torch in a
separate environment (below) and smoke-test the GPU-PC path on small data. That
catches import errors, wrong column names, shape mismatches and crashes before
the owner spends time on them, but it moves nothing to REAL: CPU is not the
GPU PC (its CUDA, memory, speed, exact package versions, real datasets). So the
unit of work for a REAL step is still a **run sheet**, not code:

1. one command per block, copyable, with real paths;
2. what the output should show if it works, and what it shows if it does not;
3. exactly what to paste back.

A run sheet looks like this:

```
RUN SHEET: F2 part A, step 1 (GPU PC)
1. python crisp_gym/scripts/add_environment_state.py --input IN --output OUT \
       --columns extra.ext_torque --dry-run
   works: a line "[  0:  7]  extra.ext_torque  min ... max ..." and
          "--dry-run: the request is valid"
   fails: "Refused, nothing written: ..." (the sentence says why)
Paste back: everything the command printed.
```

Then stop and wait. When the output comes back, read it before explaining it.
The sheets written so far, with a place for their results, are in
`RUN_SHEETS.md`.
This loop (you prepare, the owner runs, you interpret) is how every finding in
`HANDOFF.md` §7 was made.

**A CPU lerobot environment for smoke runs.** Verified 2026-11-23: lerobot
0.6.1, torch 2.11 CPU, Python 3.13, about 2 GB, a few minutes to install. Use a
virtual environment of its own: never install lerobot into the environment
the tests run in (`tests/requirements.txt` pins numpy), and never install
`tests/requirements.txt` on the GPU PC.

```bash
python3 -m venv /tmp/lrvenv
```

```bash
/tmp/lrvenv/bin/pip install "torch>=2.7,<2.12" "torchvision>=0.22,<0.27" --index-url https://download.pytorch.org/whl/cpu
```

```bash
/tmp/lrvenv/bin/pip install "lerobot[training,dataset,diffusion,multi-task-dit]==0.6.1" --extra-index-url https://download.pytorch.org/whl/cpu
```

Without the extras, training stops at its first import (`accelerate`, then
`diffusers`). What ran with it on simulated data (F7): writing and reading a
dataset, the audit, `swap_action_offline.py`, 20 diffusion steps through
`lerobot_relative_pose.py` (`--policy.device=cpu`, about 2.5 s a step) and 10
`multi_task_dit` steps through `train_multi_task_dit_server.sh` (append
`--policy.device=cpu`; it needs `NUM_WORKERS` of at least 1 and downloads the
CLIP encoder from the Hugging Face hub, which was reachable). Keep such runs to
tens of steps and say in the hand-over that they ran on CPU in a cloud session.

### 1.3 Thinnest path first

Take ONE feature through the whole chain before widening it:

```
dataset → training smoke run (100 steps) → open-loop check → one robot rollout
```

One new thing per run. If the smoke run fails, nothing after it was worth
writing yet.

### 1.4 Plug into what exists

| to add | plug it in here | pattern to copy |
|---|---|---|
| a quantity to record | a `@register_source` function in `record/record_config.py`, and a line in the record YAML with an `extra.` key | `gripper.target_width_normalized`; `tests/test_gripper_target_source.py` |
| a ROS sensor | crisp_py's `@register_sensor`, then `sensor_configs` in the env YAML | `ext_torque` in `dric_franka_oakw_umi.yaml` |
| a derived column or label | an offline script that writes a COPY, adds statistics, and leaves a small `meta/*.json` note | `swap_action_offline.py`, `add_environment_state.py` |
| a model input | `observation.state` (every policy reads it) or `observation.environment_state` (diffusion and ACT only) | `add_environment_state.py`; the wrt-start append in `lerobot_relative_pose.py` |
| something done to every training sample | `RelativePoseDataset.convert_item` in `lerobot_relative_pose.py`, plus recomputed statistics | wrt-start |
| what a checkpoint must tell deployment | a field in `pose_repr.json`, written by `stamp_pose_repr`, read by `find_pose_repr` | `action.source` |
| what the robot sends the model | `build_obs_frame` (robot side) and `inference_worker` (model side), both in `relative_lerobot_policy.py` | the `state_input` handling |
| a check before a rollout | `scripts/deploy_preflight.py`; `_verify_state_dim`, `_verify_image_keys` | — |
| a limit on commands | a pure function in `util/safety.py`, called from `ManipulatorCartesianEnv.step` | `limit_target_step` |
| a look at recorded data | a step in `audit_command_residual.py`, or a small read-only script | `check_tactile_sync.py` |
| a simulation | `crisp_gym/sim/` | `spring_pad.py`; `button_task.py` with its writer `button_dataset.py`, its rollouts `button_rollout.py` and its viewer `button_view.py`; `fr3_button_task.py`, the same task on the FR3; `fr3_pick_place.py`, pick and place on the FR3 |

Do not build a second mechanism beside one of these.

### 1.5 Make silent failures loud

Every expensive mistake so far was silent: a "promoted" input the model never
read, an all-zero placeholder column that looks like data, a command column
that is frozen under joint teleop, a finetune that kept the base model's input
list, a bound of 0.0 read as "no bound". So for every new data path:

- find out what the CONSUMER actually reads (open its source or grep it), do
  not trust a name or a document;
- make the tool REFUSE the cases that would train or command on nothing
  (missing, constant, NaN, wrong width), with a message that says what to do;
- record what was produced in a small file next to it, and have the next stage
  read that file instead of guessing.

### 1.6 When a result surprises you

Say "candidate", name the measurement that would settle it, and get it. Twice
in this project a confident explanation was wrong (gripper weight; a thin
collision plate) and only a measurement showed it. After a fix, break it on
purpose once and watch its test fail.

### 1.7 Report

What was done; what the tests showed; what was NOT run and where it must be
run; the run sheet; the questions. Update the level in §2 and the note in the
feature's section in the same commit.

---

## 2. Where everything stands

| # | feature | level | what is missing | needs |
|---|---|---|---|---|
| F1 | Measured-pose vs command action (models M and C), `multi_task_dit` and diffusion first | REAL: on the robot the command policy did better, and the measured-pose (position) policy needs a stiffer controller (owner, 2026-12-06); simulation agrees (F7) | the trial counts and settings of that run, for the record (optional) | owner |
| F2 | Torque, force or tactile as a model input | route decided; one dataset step not built; not for GR00T, which reads no touch (owner, 2026-12-30; F8) | `--promote` must rebuild `observation.state`; then training and one robot start; the current plan does not need it | code, GPU PC, robot |
| F3 | Safety limits on the commanded pose | FAKES | not in a deploy yet; the push cap acted on the real arm in sheet 32 (2026-12-29: the command held 20.0 mm ahead of the arm pulled up to 47.6 mm back); no workspace box chosen (optional); the push cap is 20 mm (owner, 2027-01-01; 15 before): at 400 N/m it holds 10–14 N coming forward, 21.5 N at most after a pull back (sheet 32); set in the repo's two Franka deploy envs; the add-on's policy holds it by itself (F8 step 4), the owner's own deploy env does not have it yet and needs a 400 N/m control file too | robot |
| F4 | One-camera Franka configs (`dric_franka_oakw_*`) | FAKES (YAML checks) | never started on the robot; for the current plan only the deploy env, if the first deploy uses it (the recording envs optional) | robot |
| F5 | Policy server and asynchronous inference | REAL on one machine | optional for the current plan: the robot-to-GPU link; async on the robot; speed options for `multi_task_dit` | robot + GPU PC |
| F6 | Gripper command as a label | in simulation: the swap option built; pick and place with the command label places every box once, the measured label never lifts one (sheet 18, 2026-12-12) | no robot dataset has it (optional for the latch, where the gripper stays closed); the swap does not yet refuse a constant column | robot, then code |
| F7 | Simulation | task, writer and rollouts REAL (GPU PC, sheets 4–7); F1 answered at 400 and 200 N/m: command label 72–80 % and 68 % clicks, measured 0 % (2026-11-29, 2026-12-05); pick and place on the FR3 at 400 N/m: command label places every box once, measured none (sheet 18, 2026-12-12) | the pair at 800 N/m; `tactile_envs`; the real controller in MuJoCo | GPU PC, then owner's PC |
| F8 | Residual model (relabel handheld data) | step 1 DONE in simulation: robot-taught labels on hand-held demonstrations train a DiT that clicks 72 % (measured 0 %, true command 72–80 %; sheets 8–9, 2026-12-05) | step 2 on robot data started: on `franka_electricbox` the taxel pattern predicts the arm's force on held-out episodes (R² 0.60; sums 0.10, motion −0.15; sheet 14, 2026-12-07), and the skins add to the command fit (R² 0.71 against 0.53 without them; sheet 23, 2026-12-31); handheld data (step 3). Online variant tried in simulation (2026-12-13, sheet 19): a tactile corrector on top of the measured-label DiT clicks 22–32 % (alone 0 %); it pushes, but the DiT lifts before the click. With the button position the DiT reads off (sheet 20): believed 2–10 mm lower it pushes without a ceiling (up to 261 N), believed higher it does not reach the button. Reading the button and fitted on plans shifted in height (sheet 21), with a 15.2 N ceiling, it clicks 50–80 % at every height offset (the command DiT 4–86 %); sideways still not. Above the trained force it ran away (to 406 N without the ceiling); models that read the felt totals (`Corrector` runs them, 2026-12-16; fitted outside the repo so far) back off in simulation; since round 25 they read the button at rest, as a robot can, and round 38's `arm_r38_s1` passes the 18 N bar on the latch (Notion, back-off results log, 2026-12-25). They test the design: the robot's model is trained on the real recordings (owner, 2026-12-25). For the robot (owner, 2026-12-30): GR00T reads no touch, and this model sits on top of it. It is trained on the recordings and also reads the wrist picture, to know the stage (owner, 2026-12-31): `train_addon.py`, sheet 36 (the picture tells the stage); a slow forward move in front of the latch and a push that holds are built and trained (sheet 37, 2027-01-01; the handle was out in all 55 pushes its picture ended by the operators' let-go; pressed at the red part's lower edge the latch opens under a 15 mm cap about 8 times in 10, under 20 mm more than 9 times). The cap is 20 mm now (owner, 2027-01-01), so it is trained once more (sheet 38, not run); its robot side is built (`addon_policy.py`, FAKES; sheet 39, not run) | GPU PC, then robot; the relabelling: research |
| F9 | Tactile | hold lifted: the owner wants a tactile-aware model (2026-12-25); offline on `franka_electricbox`, the raw skins joined to the frames and the pads read as 6 × 12 (sheet 27) | reading the skins live on the robot; the audits and the probe; then the tactile model on top of GR00T (F8, owner 2026-12-30), Franka first, then UMI | code, GPU PC, robot |
| F10 | The test suite in the real environments | never run there | optional: one pytest run each on robot PC and GPU PC (sheet 2 must not `git pull` on the robot PC) | owner |
| F11 | Open measurements | — | delivered stiffness (680 and 400 N/m: the joint torques agree, sheet 32; the owner took them as the force, so no scale is read), duplicated configs, loop left-overs; for the current plan only sheet 32 and sheet 25 steps 2 and 7 were needed, all done (step 11's release force came from the recordings, sheet 37); the rest is optional | robot |
| F12 | GR00T (SE3 mode) | in use by the owner; a new one in SE3 mode with 480 × 640 pictures is trained (owner, 2027-01-02); sometimes it presses beside the latch and stays there | with the add-on on top (sheet 39) | owner |

**On the robot, for the current plan** (owner, 2026-12-29: a tactile model
trained on `franka_electricbox`, deployed with the push cap), three things
are needed:

1. the skins on the robot PC: their topics and a minute of them at rest
   (RUN_SHEETS sheet 25 steps 2 and 7), to read them live (F9); done
   2026-12-29 (`dric_msgs/msg/TactileStamp`);
2. the push cap's value: 20 mm at 400 N/m (owner, 2027-01-01), from sheet 32
   (the joint torques as the force) and from the latch's release force in the
   recordings (sheet 37); done (F3, F8 step 3);
3. the first deploy, RUN_SHEETS sheet 39, after sheet 38's training: GR00T
   with no skins in its state (owner, 2026-12-30), the tactile model on top
   first only watching, then helping (F8 step 4). F3 steps 1 and 5 (the env's
   own limits in the log) need an env code that knows them; the robot PC's may
   be older.

Everything else on the robot is optional: the rest of sheet 25 and sheet 24's
third run (they measure what the simulated models assume), F4's recording
envs (the robot PC records with its own `dric_oakcam_franka_umi`), F5, F6
(the latch press keeps the gripper closed; with the next data collection if
wanted), F10, the workspace box, and F11's other rows. So are the questions
for the owner (F1's trial counts, F12), which are for the record. The earlier
order, F10 → F4 → F3 → F1, was for F1's rollouts, which the owner has
answered on the robot (F1). F2 in parallel on the GPU PC. F7 whenever no
robot time is available.

---

## 3. Feature guides

### F1 · Measured-pose vs command action

**For.** Deciding whether the pose the operator COMMANDED is a better action
label in contact than the pose the arm REACHED. If it is, handheld data (which
has no command) is missing something, and F8 is worth building.

**Exists.** `swap_action_offline.py` makes the command copy;
`lerobot_relative_pose.py` trains both and writes `action.source` into
`pose_repr.json`; `check_policy_openloop.py` warns `ACTION SOURCE MISMATCH`;
the deploy log prints the source. The audit says the two labels differ by a
median of 48 mm in contact on `franka_electricbox`. The protocol, with
commands, data amounts and trial counts, is in USAGE §14 "Measured-pose action
vs command action".

**Answered on the robot (owner, 2026-12-06):** the command-label policy
performed better than the measured-pose (position) policy, and the position
policy needs a stiffer controller to work. The simulation shows why (F7,
HANDOFF §7): a measured-pose label pushes only K × how far the surface gave, so
only a high K makes it push. The steps below are how it was planned; the trial
counts and settings of the owner's run are not in this repository yet
(optional, for the record: 2026-12-29).

**To finish.**
1. [GPU PC] Make the command copy. Confirm `meta/action_repr.json` exists in it.
2. [GPU PC] Smoke-train each for 100 steps. Confirm each output folder's
   `pose_repr.json` says `measured` and `command`. This is the first time the
   stamp runs with a real lerobot.
3. [GPU PC] Train both fully, same settings and seed. Pin `--policy.horizon`
   and `--policy.n_action_steps` (lerobot 0.6.1 defaults are 64 and 32).
4. [GPU PC] Open-loop check, each model against its OWN dataset.
5. [robot] Roll out both, alternating, with `dric_franka_oakw_deploy_umi`
   (after F4 and F3). Record the rollouts.
6. [cloud] Run the audit on the recorded rollouts; compare the contact gap.

**It works when.** Both stamps are right; both open-loop checks pass; a table
of success, time and contact gap exists for 20–30 trials each.

**Traps.** The gripper is NOT swapped: both models learn the measured width,
so neither commands a squeeze (F6). Do not compare the two open-loop errors
with each other. Recordings use ONE stiffness; the answer may change with it.

**Decided (owner, 2026-11-17): `multi_task_dit` and diffusion first, GR00T
later.** That is four trainings (two policies, two labels) and four sets of
rollouts. Diffusion goes through `lerobot_relative_pose.py` directly;
`multi_task_dit` through `train_multi_task_dit_server.sh`, which calls the
same wrapper, so both record the action source. Its dataset gate will warn
on the command copy that the action "is not the next measured pose":
expected. `RUN_SHEETS.md` sheet 3 is the smoke run for both.

**Later, with GR00T.** The owner trains it in SE3 mode, which also goes
through the wrapper, so the same two datasets and the same stamp apply (F12).

**Ask the owner.** How many rollout trials per model?

---

### F2 · Torque, force or tactile as a model input

**For.** Letting the policy feel contact, not only see it.

**What each policy reads** (lerobot source; confirmed on the owner's GPU PC):

| policy | low-dimensional inputs |
|---|---|
| `diffusion`, `act` | `observation.state` and `observation.environment_state` |
| `multi_task_dit`, GR00T | `observation.state` only |

Nothing reads `extra.*` or a separate `observation.state.<name>` column.

**Decided (owner, 2026-11-17): the extra values go INTO `observation.state`,
after the gripper.** One route for every policy:
`[pose 9, gripper 1, extras …, (wrt-start 6)]`. The robot side already works
this way: a sensor listed in the env's `sensor_configs` is added to the state
automatically, and `_verify_state_dim` compares the width with the checkpoint.

**Not for GR00T any more (owner, 2026-12-30): the planner reads no touch.** The
skins go to a separate tactile model on top of it (F8). The current plan needs
none of the steps below; the route stays for other policies.

**Exists.**
- *New recordings need no tool*: in the record YAML give the column the key
  `observation.state.<name>` and `include_in_state: true` (today it is
  `extra.ext_torque` with `include_in_state: false`).
- *Existing data*: `postprocess_align_datasets.py --promote` renames the column
  to `observation.state.<name>` but does NOT add it to the joined
  `observation.state`. That is the missing piece (CODE_REVIEW C11).
- The training wrapper passes state dimensions 9 and up through untouched,
  recomputes the statistics of the whole state, and lists the state's parts in
  `pose_repr.json` (`state_components`) when the sub-keys add up to its width.
- `add_environment_state.py` is the other route (diffusion and ACT only; no
  robot side). Keep it for experiments. Do not build its robot side unless the
  state route fails.
- *A press / no-press input from the skins* (owner's question, 2026-12-23):
  `press_encoder.py` with `util/press_models.py` labels frames from the arm's
  presses and scores small models that read only the two skins, on episodes
  they never saw (RUN_SHEETS sheet 28, not run yet). If one holds, its
  p(press) is one number for this route. Neither writing it into a copy of
  the dataset nor reading it live on the robot is built (ask first).

**To finish.**
1. [cloud; not needed for the current plan since 2026-12-30] Make
   `--promote` also rebuild `observation.state`: append the
   promoted columns in the order given, extend its `names` and `shape`,
   recompute its statistics in all three places. Copy the tests and the
   refusals (missing, constant, NaN) from `tests/test_add_environment_state.py`.
2. [GPU PC] Run it on `franka_electricbox` with `extra.ext_torque`.
   `inspect_dataset.py` must show `observation.state` 17 wide.
3. [GPU PC] Smoke-train 100 steps. `pose_repr.json` must list three state
   parts (9, 1, 7) and wrt-start.
4. [GPU PC] Open-loop check.
5. [robot] A deploy env that is `dric_franka_oakw_deploy_umi` plus the SAME
   `ext_torque` entry in `sensor_configs` as the recording env, nothing else.
   Start it: the width check must pass with no code change.
6. Compare with the same model trained without the extra input.

**It works when.** The checkpoint's state is 17 (+6) wide; the deploy env
starts; pressing the gripper by hand changes the state the log shows.

**Traps.**
- **Order.** The env joins the state as cartesian, gripper, joints, effort,
  then the sensors in `sensor_configs` order. Dataset columns appended in
  another order land in the wrong slots while every width check passes. Compare
  once by hand: the sizes `_verify_state_dim` prints against `state_components`.
- `has_effort_feedback: true` adds 7 more numbers (total joint torque): keep it
  `false` on the deploy env unless that column was promoted too.
- wrt-start stays last.
- GR00T: in SE3 mode (the owner's) its own relative conversion is off and
  the wrapper handles the state, so a wider state is just more state. In the
  DEFAULT mode it forms the relative action as action minus the matching
  state dimensions; appending at the end keeps the pose at 0–8 and the
  gripper at 9, which it needs. Neither has run with a wider state:
  smoke-train and run `check_trained_groot.sh` first.
- External torque rests at a bias (joint 1 about −1.3 Nm) that may differ from
  day to day. Look at a resting stretch before trusting it as an input.
- A model given force may ignore it (FACTR, TA-VLA): compare under occlusion.
- A finetune from `--policy.path` keeps the old input list.
- Robot only: handheld data has no joint torque.

---

### F3 · Safety limits on the commanded pose

**For.** A wrong frame, decode or scale must not reach the controller as a jump.

**Exists.** `max_target_step_m` / `max_target_step_deg` (0.03 m and 5° in the
three deploy envs; off elsewhere), a workspace box `min_x … max_z` (none set
anywhere) and, since 2026-12-28, the push cap `max_push_lead_m` (0.020 in the
two Franka deploy envs). USAGE §9 "Safety limits on the commanded pose".

**The push cap (built 2026-12-28; 20 mm, owner, 2027-01-01).** A model
trained on `franka_electricbox` pushes as the operators did: over 18 N for
more than 0.5 s in 17 of the 97 presses that worked, 28.7 N at p90 (RUN_SHEETS
sheet 30). Under the impedance controller the push comes from how far the
command runs ahead of the arm, so `max_push_lead_m` holds the target's lead
over the MEASURED fingertips (`PushLeadCap`, `crisp_gym/util/safety.py`): a
longer lead is pulled back along them, and the command of a blocked arm
cannot run far ahead and lunge when the latch gives. The cap has to leave room
for the release: the push at the click was 19.3 N or less, with the command
33.8 mm ahead or less, in 9 of 10 presses (sheet 27; the click is not when the
handle comes out: the push then is in F8 step 3).
Sheet 31 (2026-12-29) read the lead for a force off the recordings: up to 40
mm of lead the push stayed at 13–16 N (median), above it rose about 460 N/m,
and nothing clipped it below 100 mm; 18 N is about 40 mm, give or take 6 N
between frames. A cap at 40 mm would have touched 0.1 % of the free-motion
frames and 20 of the 97 presses that worked: it is the candidate. The cap
holds neither the impact at the touch (the step limit bounds the speed), nor
twisting, nor the gripper's squeeze. The controller's own error clip
(`limit_error`, `task.error_clip`) would cap the push at the controller's
rate, but the FR3 bring-up sets neither, a value set for a deploy would stay
set for the next teleop recording, and the Franka envs load no Cartesian
parameter file (their YAMLs say why): it is left as it is.

**To finish** [robot].
1. Deploy any working checkpoint. Look for `Target step limit acted` in the
   log. In the recorded Franka data the command exceeds the limit in 0.21 % of
   steps, so expect it rarely; if it fires constantly, something is wrong
   upstream, not with the limit.
2. Optional (2026-12-29). Choose box values for the rig with the owner (the
   arm may be on a mobile base and reach below its own base, so there is no
   default floor).
3. The push cap's value: sheet 31 is done (2026-12-29, 40 mm the candidate,
   too much at the deploy's 680 N/m: step 4).
   The latch's release force is read (sheet 37, 2027-01-01; F8 step 3): by it
   20 mm is better than 15, and the owner chose 20.
4. The force a cap gives on the robot: RUN_SHEETS sheet 32
   (`push_cap_live.py`, built 2026-12-29, tested on fakes only). It holds
   the arm's command through the deploy env's step limit and push cap while
   the luggage scale pulls the gripper back along the fingertips (base +x at
   home, as at the latch). Its line converts the chosen force into the cap's
   lead, a cap's level checks it, and the push from the joint torques beside
   the scale tells whether the 13–16 N floor at small leads (sheet 31) is
   force or the estimate. It needs no chosen value, so it can run before
   step 3. Runs A and B ran once each (2026-12-29), with no scale
   reading. The controller was at the deploy's 680 N/m (the owner's deploy
   file; the recordings were at 400), and the joint torques
   of their 18 holds give 673 N/m and 6.8 N at no lead: held still, 40 mm
   pushes about 35 N, and 20 N comes at about 18 mm (12 mm with the
   friction's most). A third run, at 400 N/m with a 20 mm cap: the cap held
   the command 20.0 mm ahead of the arm pulled 27.8 mm back, and the rest
   at 7.8 mm (4.5 at 680) shows the steady force is a force. A fourth, at
   400 N/m with a 20 mm cap, finished it (08:54 UTC; the owner took the
   joint torques as the force, with no scale): past the cap the push was
   17.0–21.5 N held after a pull back. A press comes forward, and under a
   15 mm cap it reaches about 8–13 N (corrected 2026-12-31, sheet 36's check;
   14 of the 97 recorded tries that worked opened the latch within 15 mm).
5. Set `max_push_lead_m: 0.020` (the owner's pick, 2027-01-01, for 400 N/m) in
   the deploy env the owner runs (robot PC only; it loads
   `control/fr3_cartesian_impedance.yaml`, 680 N/m, so it needs a 400 N/m
   file, as in teleop); the repo's two Franka deploy env YAMLs have it. Deploy,
   and look for `Push cap acted` and `Push cap acted in N of M steps` in the
   log. Presses that stall with the cap acting mean it is too low for the
   latch. With the add-on (F8 step 4) its policy holds the same cap, whatever
   the env sets, and its own log tells.
6. Record what was seen in `HANDOFF.md`.

**Traps.** The step limit compares with the previous TARGET, never the measured
pose; do not "fix" that. The push cap compares with the MEASURED pose, on
purpose: that lead is what pushes; do not move it to the previous target or
merge the two. Read a force's lead off sheet 31's bands, not its straight
line: below 40 mm the push hardly follows the lead. Set the push cap in
deploy envs only: in a recording env it would cap the operators' pushes,
which the model learns from. The box limits position only, not orientation.

---

### F4 · One-camera Franka configs

**For.** The rig as it is now: one OAK-W wrist camera.

**Exists.** `dric_franka_oakw_umi` (streamed teleop recording),
`factr_dric_franka_oakw` (FACTR recording), `dric_franka_oakw_deploy_umi`,
`dric_franka_oakw_deploy_groot`, and `umi_robot_full_record.yaml`. Written from
the owner's description of the camera; checked only as YAML
(`tests/test_franka_oakw_configs.py`).

**To finish** [robot]. For the current plan (2026-12-29) only the deploy env
is needed, if the first deploy uses it; the recording envs are optional,
since the robot PC records with its own `dric_oakcam_franka_umi`. Start one
recording with each recording env and one deployment with each deploy env.
The first failure is usually a topic name, a camera that publishes nothing,
or a sensor the record config expects and the env lacks; the error message
names it. Record one short episode and run `inspect_dataset.py` on it: the
columns and sizes must match the existing `franka_electricbox` data, plus
the new `extra.gripper_target`.

The owner deploys with an env of their own on the robot PC (2026-12-29). It
loads `control/fr3_cartesian_impedance.yaml` (680 N/m, `use_friction: true`;
HANDOFF §7), which the repo's two Franka deploy envs do not. Copy both into
the repo before a deploy depends on the repo's envs.

**The picture size does not match yet (2026-12-30).** `franka_electricbox`
holds 480 × 640 pictures, as the robot PC's `dric_oakcam_franka_umi_tactile`
asks for (`resolution: [480, 640]`). Both repo deploy envs ask for 800 × 1280,
the size of the 2026-11 recordings. A checkpoint trained on the current ones
would get differently cut pictures from them, by a sixth of the width or
height, and nothing would raise: `deploy_preflight.py` compares the cameras'
names only. Whichever env deploys it needs `[480, 640]`. Changing the repo's
`dric_franka_oakw_deploy_groot`, which names this dataset, waits for the
owner's yes.

**It works when.** A dataset recorded with the new configs merges with, or
trains like, the old one.

---

### F5 · Policy server and asynchronous inference

**For.** Running the model on the GPU PC, and removing the pause between
chunks.

**Exists.** `scripts/policy_server.py` and the `server:` setting of
`relative_lerobot_policy`; `async_inference: true` (default `false`). Checked
with a real checkpoint over loopback on one machine.
`GUIDE_REMOTE_SERVER_AND_TACTILE.md` part 1.

**To finish** [robot + GPU PC]. Optional (2026-12-29): only if the model has
to run on the GPU PC, or the pause between chunks hurts.
1. Serve a checkpoint; deploy with `server:` set. Read the round-trip time both
   sides log.
2. Turn `async_inference` on. The arm should no longer pause at each chunk; if
   it still does, the round trip is longer than `n_action_steps` steps.
3. For `multi_task_dit`: `--num-inference-steps` and `--scheduler` do not
   reach it yet. Find its own speed setting before writing code.

**Traps.** One robot per server. No encryption: private wired link only. The
first chunk always blocks. `_start_worker` is the only place that knows local
from remote; keep it so.

---

### F6 · The gripper command as a label

**For.** The measured width stalls at the object, as the measured pose stalls
at a surface. A model trained on it never commands a squeeze.

**Exists.** The record source `gripper.target_width_normalized`, already listed
in `umi_robot_full_record.yaml` as `extra.gripper_target`. No robot dataset has
the column yet; the simulated pick and place has it (F7,
`crisp_gym/sim/pick_place_dataset.py`). `swap_action_offline.py
--gripper-source extra.gripper_target` swaps the gripper with the arm. Audit
step E reads it. In simulation the gripper label decides the grasp: a model
trained on the measured opening closes to the box's width and never lifts it,
one trained on the command lifts and places every box (RUN_SHEETS sheet 18).

**To finish.**
1. [robot] Optional for the latch press, which keeps the gripper closed
   (2026-12-29). Record new data with `umi_robot_full_record.yaml`; confirm
   the column exists and moves (`inspect_dataset.py`, audit step E).
2. **Partly done 2026-12-12 (the assistant; sheet 18).** [cloud] Add an
   option to the swap tool that also swaps the gripper dimension, refusing
   when the column is missing or constant. Test it like the arm swap.
   `--gripper-source` swaps it and refuses a missing column or one that is not
   1-D (`tests/test_swap_action_offline.py`, and a copy of a simulated dataset
   in `tests/test_sim_pick_place_dataset.py`). Not built: the refusal of a
   column constant within every episode.

**Trap.** It gives squeeze or no squeeze, not a graded force: the Robotiq
applies its fixed effort once blocked.

---

### F7 · Simulation

**For.** Trying label and input ideas with a known ground truth, without robot
time. Plan and simulators: `RESEARCH_FORCE_TACTILE.md`.

**Exists.**
- `crisp_gym/sim/spring_pad.py`: a 72-taxel pad on a spring pressed onto a
  peg; spring force equals taxel force; 11 tests in CI.
- `crisp_gym/sim/button_task.py`: the press-button task. The closed gripper's
  two fingertips, a 6 × 12 skin each, on a 3-D spring of stiffness K; a spring
  button (5–15 N to click, 2–4 mm travel, varied per episode); a scripted
  demonstrator: approach, press until the click, hold, lift clear, slide on
  the panel beside the button, lift. Frames at 15 Hz with the Franka
  recording's columns, plus the true contact force and the button's state. No
  camera: the button's position in the TCP frame goes into `observation.state`
  after the gripper (D-10) and into `observation.environment_state`.
  `crisp_gym/sim/button_dataset.py` previews an episode or writes one LeRobot
  dataset per stiffness (USAGE §15). Tests: `tests/test_sim_button_task.py`,
  `tests/test_sim_button_dataset.py`.
- `crisp_gym/sim/button_rollout.py`: runs trained checkpoints closed loop on
  new setups through the deploy worker and counts clicks, slides and forces,
  with the scripted demonstrator as the reference. Tests:
  `tests/test_sim_button_rollout.py`.
- `crisp_gym/sim/button_view.py`: plays the same setups one at a time, the
  demonstrator and then each checkpoint, in a MuJoCo window or with `--video`
  into a file drawn on the GPU without a screen; stepped by the same code as
  the numbers. RUN_SHEETS sheet 17. Tests: `tests/test_sim_button_view.py`.
- `crisp_gym/sim/fr3_button_task.py`: the same task on MuJoCo Menagerie's FR3
  and Franka Hand under a Cartesian impedance controller with the
  crisp_controllers settings; `--robot fr3` in the rollouts and the viewer.
  Joint friction left out (the FR3 compensates it in torque mode). Sheet 7's
  command model clicks 74 % on it (70 % on the spring), the measured one 0 %
  (sheet 17). Tests: `tests/test_sim_fr3_button_task.py`.
- `crisp_gym/sim/fr3_pick_place.py`: pick and place on the FR3 and the
  Franka Hand. A box of random size, mass and friction, a target, and a
  scripted demonstrator; an inner and a tip skin on each finger; `--video`
  into a file. The arm and controller it shares with `fr3_button_task.py`
  are in `crisp_gym/sim/fr3_arm.py`. On 50 setups at 200, 400 and 800 N/m
  every box is placed within 1 mm. Tests: `tests/test_sim_fr3_pick_place.py`.
- `crisp_gym/sim/pick_place_dataset.py`: writes those demonstrations as a
  LeRobot dataset, UMI-style: the action is the pose and opening measured one
  frame later; the commanded ones are in `extra.target_cartesian` and
  `extra.gripper_target`. No camera: the box's centre and size and the
  target's centre, in the TCP frame, follow the gripper in
  `observation.state`. Tests: `tests/test_sim_pick_place_dataset.py`.
- `crisp_gym/sim/pick_place_rollout.py`: runs checkpoints closed loop on new
  setups through the deploy worker, the model driving the hand too, and scores
  grasp, lift, placement (once, and at the end), grip, slip and whether the
  box was touched again; `--replay measured|command` plays a demonstration's
  label back instead of a model; `--video`. RUN_SHEETS sheet 18. Tests:
  `tests/test_sim_pick_place_rollout.py`.

**To finish.**
1. **Done 2026-11-23 (commit `768f6ba`).** [cloud] A small task driven by a
   scripted expert, and a writer with the REAL column names. Proof, run in a
   cloud session with lerobot 0.6.1 on CPU: `inspect_dataset.py`,
   `check_schema_drift.py` and the whole audit run on it unchanged (its lag fit
   gives the simulator's 2·√(m/K): 141 ms at 400 N/m, 200 ms at 200 N/m);
   `swap_action_offline.py` makes the command copy; 20 diffusion steps and 10
   `multi_task_dit` steps (through the launcher) train on both copies, each
   checkpoint stamped `measured` / `command`.
2. **Done 2026-11-26 (owner, GPU PC).** `RUN_SHEETS.md` sheet 4: the
   datasets, the audit (it recovers the simulator's lag and force), the command
   copies, smoke trainings of both policies with the right stamps. HANDOFF §7.
3. **Done 2026-11-27 (owner, GPU PC, sheet 6).** [cloud] `button_rollout.py`: the deploy worker of
   `relative_lerobot_policy.py` in a thread, the deploy frames, composition and
   30 mm step limit, 50 setups of seed 2, 20 s each (owner's choices). Checked
   on CPU with the real worker and a 10-step checkpoint, and with fake models
   (pushing past the button clicks, commanding its top never does). "Force at
   the click" was dropped as a
   measure: at the click the force always equals what the button needs; the
   push in the second after the click is reported instead.
4. **400 N/m done 2026-11-29 (owner, sheets 5–7).** [GPU PC] Run F1 in
   simulation. Owner's choice (2026-11-26): `multi_task_dit` only, 200 epochs,
   first the pair at 400 N/m, then 200 and 800 N/m. At 400 N/m, with 3e-4
   (sheet 7): command label 72 % clicks (66 % then slide), measured label 0 %;
   the measured model reaches the cap and never pushes over ~2 N. HANDOFF §7.
   **200 N/m done 2026-12-05 (sheet 10):** command 68 %, measured 0 % (peak
   0.7 N = 200 N/m × the cap's travel). Still to run: 800 N/m (`IN_MEMORY=1`,
   about 50 min a model).
5. [owner's PC] `tactile_envs` (a Robotiq 2F-85 with taxel pads); it could not
   be executed in a cloud session.
6. [owner's PC] The real controller in MuJoCo (`FRANKA_FAKE_HARDWARE=true`).
   That scene has the arm only: no gripper, camera or torque topic, so the
   usual configs do not start on it as they are.
7. **Pick and place at 400 N/m done 2026-12-12 (the assistant on the GPU PC,
   sheet 18).** F1 with the hand: the pair trained as sheet 7's (200
   demonstrations, seed 0; `multi_task_dit`, 3e-4, 200 epochs, checkpoint
   032305). Both models follow their own label on held-out data (open loop
   GOOD: err/move 0.17 command, 0.14 measured). On 50 new setups the command
   model grasps, lifts and places every box once (median 2.8 mm off the
   target, 20 N grip), the measured model none: it closes the hand to the
   box's width and lifts an empty hand. Played back without a model, the
   measured label also places none and the command label all, and a
   measured arm with the commanded opening all (a one-off check, not in the
   script): the opening decides it (F6).
   Still open: the pair at 200 and 800 N/m; a stop at the end of the task
   (the command model comes back for the placed box in 82 % of the setups).

**Traps.** Use the simulator to compare variants, never for absolute numbers.
Pinned by `tests/test_sim_spring_pad.py`: the touch sensor looks along its
site's −z axis; move the command, do not jump it. Found building the button
task (the fixes are in `button_task.py`, the checks in its tests):
- MuJoCo's contact softness scales with how hard a body is pushed: the light
  button cap, pushed by its own spring, sank into the fingertips when they
  lifted off. Stiffer contacts (`CONTACT_SOLREF`) fixed it.
- One box per taxel gives up to four contacts each, and 144 boxes on the flat
  panel flickered: one sphere per taxel.
- Sliding with friction makes the fingertips hop by micrometres at every
  contact setting tried, so the skins and the true force are frame averages.
  Never read the contact at one physics step.
- Sliding off the cap's edge pushes the button through its stop: the
  demonstrator lifts clear first.

Found building pick and place on the FR3 (fixes in `fr3_arm.py` and
`fr3_pick_place.py`, checks in `tests/test_sim_fr3_pick_place.py`):
- With gravity in the controller's torque, the 0.5 Nm-per-step limit, from
  zero torque at the start, let the hand sag 3 mm in the first second. The
  FR3 takes gravity off in torque mode, so MuJoCo's `gravcomp` does it here
  and the controller adds only the Coriolis term.
- With crisp's damping of 2·√k on the real arm's inertia the arm sways for up
  to 2 s after the lift. The demonstrator waits until the TCP is still (under
  1 mm/s for 0.2 s) before it measures where the box sits in the hand; then
  the sag is the box's weight over K to within 4 %.
- The Franka Hand's skins barely give (0.04 mm at 20 N), so while it holds
  a box the measured opening is the box's width to within that: a model
  taught the measured opening closes to the width and grips with almost
  nothing (0.1–0.25 N). The 20 N comes only from commanding the hand shut.
- A model does not stop when the box is placed: the demonstrations end once
  the hand is clear, and the scene after placing looks like the start of a
  pick. Score the first placement and, apart from it, the state at the end
  (`pick_place_rollout.py` reports both); the command model came back for the
  box in 82 % (74 %) of the setups and held it again at 30 s in 7 (8).
- The DiT launcher's dataset gate fails on "no cameras": `SKIP_PREFLIGHT=1` for
  simulated data, and nothing else fails. Simulated and robot contracts are
  deliberately not mixable (their state inputs differ).
- lerobot's `multi_task_dit` learning rate, 2e-5, leaves it underfit on these
  state-only inputs (err/move 0.7–0.85 even on training episodes, and neither
  model clicked); `--policy.optimizer_lr=3e-4` with 500 warmup steps fits
  (sheet 7). Judge a model on its OWN training episodes first: POOR there is
  underfitting, not overfitting.

---

### F8 · Residual model: a command label for handheld data

**For.** Handheld demonstrations have tactile and motion but no command. If F1
shows the command matters, predict it.

**Step 1 built (2026-12-01).** F1's first answer in simulation (F7 step 4,
400 N/m): the measured label never pushes, so handheld data needs this.
`crisp_gym/scripts/relabel_command.py` (model in `command_correction.py`) writes
`extra.command_relabelled` into a copy, cross-fitted by episode; on the
simulated 400 N/m set it is 0.7 mm from the true command on contact frames
(small skin encoder; 2.0 mm with ridge on the summed skins; 15.9 mm with no
correction). Owner's choices: F8-lite first, i.e. the robot-style demonstrations
with their command hidden from the model, not yet kinematically moved
"handheld-like" episodes; both models, the held-out score picks; future frames
in the motion window. **Rolled out 2026-12-01 (owner, sheet 8):** the DiT on
the predicted command clicked 72 % of 50 setups, the true-command model 80 %
(72 % in sheet 7), the measured one 0 %. Still to do for step 1: episodes moved
kinematically. **Built 2026-12-01:** `--fit-on ROBOT_DATASET` fits on one
dataset and labels another without reading its command, which steps 2-3 need.
The stand-in for kinematic episodes (owner's choice): the fingertips held by a
2000 N/m "hand"; fitted on the 400 N/m robot set, the linear model's label is
2.9 mm from the true push on contact frames (R² 0.90), the encoder's 4.5 mm
(0.75): use linear for data from another holder. **Step 1 done 2026-12-05
(owner, sheet 9):** the DiT on the hand-held demonstrations' predicted command
clicked 72 % on the robot's 400 N/m controller, on their measured pose 0 %; the
robot data's true command gave 72 % and 80 % on the same setups. At 200 N/m
(sheet 11, 2026-12-06), relabelled by a model fitted on the 200 N/m robot set:
74 %, true command 58–68 %, measured 0 %.
**Step 2 begun 2026-12-07 (owner, sheets 12–14):** on `franka_electricbox`
the summed readings track the arm's force weakly (+0.38), but the pattern over
the taxels predicts it on held-out episodes where skin and arm both feel
contact (R² 0.60 grid, read then as 8 × 9; the pads are 6 × 12, sheet 27
step 7; 0.58 raw taxels, which need no layout; 0.10 sums, −0.15 motion
alone): on real data use the encoder or the taxels. The command fit itself,
with the control sheet 14 lacked: R² 0.71 with the skins, 0.53 for the same
network without them (2026-12-31, sheet 23 Part A).
**Step 3's precondition (2026-12-07, owner, sheet 15):** the UMI's skins press
other parts of the pads than the Franka's (told apart on 98 % of contact frames
from which taxels are lit; right skin 4.2× harder, firmer and wider rather than
a different gain), so a model fitted on `franka_electricbox` would label UMI
data from patterns it never saw. Record the same task with the same grasp on
both devices, and run `compare_tactile.py` on the pair before relabelling.
**Online variant, tried in simulation 2026-12-13 (owner's choices; sheet
19).** Instead of relabelling the data and training on the label, keep the
model trained on the measured (UMI-style) label and put a second, small
tactile model on top of it at run time: `crisp_gym/scripts/tactile_corrector.py`,
run by `button_rollout.py --corrector`. Every frame it reads both skins (t-2..t),
the measured position (t-2, t-1) and the policy's next targets (t..t+3; in
training the dataset's label), no task state, and adds R f̂ / K to the
command. Its target is the push ONE FRAME AHEAD, K R^T (command[t+1] −
label[t]), which leads the push already there while pressing; that is what
gets past the trap below. Fitted on `sim_button_k400` (7 s): on held-out
contact frames 0.39 N (1.0 mm) from the target, against 0.96 N for holding
the present push read without error and 6.63 N for no correction; on press
frames it asks 0.33 N beyond the present push (true 0.52 N, same sign on
97 %). Results on 50 setups (seed 2):
- the measured LABEL replayed with the corrector on top clicks 86 % on the
  spring and on the FR3 (alone 0 %, the command label 100 %), at 1.03–1.05 ×
  the force the button needs, the demonstrator's 1.03–1.04: the corrector
  supplies the push;
- the measured-label DiT with the corrector clicks 22 % and 32 % on the
  spring, 40 % and 30 % on the FR3 (two draws each; alone 0 %; the command
  DiT 72–74 %, the relabelled one 78–80 %). The misses build to 0.77–0.81 ×
  the needed force (median) and stop: the DiT lifts the fingertips on its
  own learned timing, before the click (spring setups 1–4 traced), and the
  corrector follows the lift. Neither model can tell when the click comes:
  the DiT never saw a push, and the skins feel no click in this button (a
  plain spring). In the replay the lift is the demonstration's own, after
  its click. It also rarely slides on the panel afterwards (8–14 %; the
  command DiT 72 %).
Open: what decides when to leave the button. The DiT would need to see the
contact (the skins as its input, F2) or the click; a corrector that sees
the button (not tried: the owner chose contact-only inputs) would not move
the DiT's lift.

**A wrong button position, tried in simulation 2026-12-13 (sheet 20).** The
button position the DiT reads (`observation.state.button_in_tcp`, its
stand-in for vision) offset by a constant, `button_rollout.py
--button-offset-mm`; the button and the corrector stay as they are. On 50
setups (spring, one or two draws):
- believed 2–10 mm LOWER: the DiT with the corrector clicks 92–100 %, at a
  median 2–10 × the force the button needs, up to 261 N. Traced: the DiT's
  own target stays 6–10 mm below the cap (it believes it has not arrived) and
  the corrector adds its push on top every frame (see the trap below). The
  command DiT drops to 60 %, 4 %, 4 % (not traced);
- believed 2–5 mm HIGHER: the DiT stops above the cap; with the corrector it
  clicks 0–4 %. The command DiT is unaffected (82–86 %);
- sideways 4–16 mm: the corrector's clicks fall from 22–32 % to 2–30 %
  (2–22 % from 8 mm on), its push to 0.58–0.73 of the need (median; 0.92
  without the offset); the command DiT holds 74–86 % to 12 mm.
So the contact-only corrector does not make the DiT robust to a wrong
position, and a latent from the same DiT would carry the same wrong
position. Open: a ceiling on the corrector's push; fitting it on plans that
already enter the surface (the plan shifted by d, the target shifted by
−K R^T d); the FR3.

**Correctors that see the button, fitted on shifted plans, tried 2026-12-13
(owner's choices; sheet 21).** `tactile_corrector.py --button` adds the button
position the DiT reads; `--shift-height-mm -10 5` also fits on copies whose
plan and button reading are moved by one height d per episode, the target
dropping by K R^T d (height only: the skins stay valid);
`button_rollout.py --push-ceiling-n` holds the push to a size (15.2 N, the
largest push in the data). Three correctors, the same data: A (button), B
(button + shifts), C (shifts). On sheet 20's offsets (50 setups, one draw):
- the shifts are what take the plan's push off (held out, shifted plans:
  B 0.30 N, C 0.46 N, A 5.16 N, the original 6.13 N); A behaves like the
  original in the loop;
- the button is what finds a button believed higher: B clicks 52–64 % at +2
  and +5 mm, the original and A 0–10 %, C 10–24 %. The owner's point holds
  once the corrector is fitted on examples where the reading and the contact
  disagree;
- B with the ceiling clicks 50–80 % at every height offset (none: 74 %), 0–4
  setups of 50 past twice the force needed, the largest force 23 N; the
  command DiT 4–86 % on the same offsets. Without an offset B clicks 62–74 %
  against the original's 26–28 % (not traced);
- the ceiling bounds every corrector (the largest force 30 N, against 319 N
  without) but leaves the original and A pushing twice what weak buttons need
  on a button believed lower;
- sideways no corrector helps (0–48 %; the command DiT 54–86 %).
Open: shifts sideways, which need demonstrations that press off-centre; the
FR3; second draws; B on top of the command DiT; why B clicks more without an
offset.

**Step 2 on real data, offline (2026-12-17, RUN_SHEETS sheet 23):**
`score_tactile_force.py --target command` scores the command fit on
`franka_electricbox` per kind of frame, beside `none` (no correction) and the
motion-only models; if the skins add to the motion, `relabel_command.py
--log-readings` writes the labelled copy and `swap_action_offline.py` the two
training copies (predicted and true command) for a robot pair. They do
(2026-12-31, Part A); the copies are not written.

**How much of the skins the add-on needs (RUN_SHEETS sheet 40, not run yet).**
The recordings keep 1 reading of each skin a frame, because a LeRobot dataset
has one rate for all it holds (owner, 2027-01-02); the CSV files beside them
keep all, about 15 a frame. The add-on learned from the 1 and reads 1 on the
robot. `compare_skin_rates.py` fits its push network on the 1, on the frame's
mean and on all 15, and scores them on episodes they never saw. Only if one of
them is worth it does the robot have to keep every reading between two frames
(not built; ask first). In simulation a corrector trained on the means released
2.5 points less with one reading a frame (6 from starts below 36.5 mm; Notion,
back-off results log). Sheet 29 (`skin_frame_mean.py`, not run) asks how far the
one is from the mean on the real skins: only for a corrector from simulation.

**How the operators backed off (RUN_SHEETS sheet 30, run 2026-12-28).** The
robot's model learns backing off from the recordings, not from the
simulation's labels. `latch_backoff.py` on sheet 27's marks: after each of
the 19 misses the operators eased off, pulled back about 30 mm and came back
about 4 s later, which a policy can copy if the misses stay in the training
episodes. The arm does not flag a miss early (the best rule, 14 N with under
0.5 mm moved, catches 5 of 19 and stops 10 of 97 presses that worked), nor do
the skins (sheet 27): the trigger has to come from the wrist camera. The
recordings cannot teach a back-off past 18 N: the operators stayed over it
for more than 0.5 s in 17 of 97 presses that worked. That stays a cap on the
push outside the model (F3: 20 mm, owner 2027-01-01).

**The design for the robot (owner, 2026-12-30): GR00T reads no touch, and a
separate tactile model sits on top of it.** Its training has run (step 3) and
runs once more for the 20 mm cap; its robot side is built, on fakes (step 4).
- The planner is GR00T (F12). It finds the latch in the wrist image. The skins
  are not in its state.
- The tactile model on top (the owner's "add-on", the corrector above) runs
  every frame and adds a push to GR00T's target. In simulation (`arm_r38_s1`;
  Notion, back-off results log) it reads both skins at the last 3 frames, the
  last 2 positions, GR00T's next 4 targets, how far the command leads the arm,
  and the latch position, 3 numbers in the TCP frame. On the recordings it does
  without the last two and reads the wrist picture for the stage (step 3).
- In simulation both models are handed the latch position. On the robot it
  would come from the wrist camera, through a small image model, the "latch
  finder". That is not accurate enough, and on a miss it follows the arm
  halfway to the wrong spot (step 1 below; sheet 34).
- What the position was worth there (sheet 21, the same data with and without
  it, the push ceiling on, 50 setups): 74 against 50 % clicked with it right,
  64 and 62 against 24 and 16 % with it read 2 and 5 mm too high. Read
  5 and 10 mm too low, the one without it clicks more (92 and 88 against 58
  and 80 %) and passes twice the force needed more often (22 setups of 100
  against 5).
- How right it must be, in simulation (Notion, the same log): one error per
  run of 2 mm (sigma) on each axis, with noisy skins, cost about nothing (95.0
  against 96.0 % released). Off sideways by 2, 4 and 6 mm, with an older
  planner and no retry: 54.8, 49.5 and 38.4 % against 57.0 %. In all of these
  the planner read the wrong position too, which GR00T will not; an error to
  the tactile model alone was never run.
- A sideways miss of GR00T's own stays: with the planner 4 mm off, handing
  only the tactile model the true position gained nothing (30.8 against
  31.5 %; 46.5 % with no error).
- No simulated planner ever found the latch in the image, and GR00T was never
  simulated: only the robot can show that part.

In this order, each step after the owner's go-ahead:
1. Can the wrist camera tell where the latch is, on real frames? Run offline
   on the recordings (2026-12-30, `latch_camera_check.py`, RUN_SHEETS sheet
   34): it sees the latch, but misses the touch by 5.1 mm sideways (median;
   p90 11.4), and by 8.7 (18.2) where the box stood elsewhere. An error of 2.4
   (4.3) cost nothing in simulation. The camera's own part is 2.7 mm or more;
   the rest may be the scatter of the operators' touches. More recordings
   like these gain little (76 episodes against 32: 0.2 mm).
2. Do the real skins add to what the motion says about the push? Yes, in
   contact (2026-12-31, sheet 23 Part A, unseen episodes): R² 0.71 with them,
   0.53 for the same network without. At most half of those frames are tries
   at the latch, the rest the door's pull and other contact, so step 3 has to
   score the tries alone.
3. Fit the tactile model on `franka_electricbox`, in two parts, both run.
   - Without the picture: done (2026-12-31, `refit_corrector.py`, RUN_SHEETS
     sheet 35), scored on unseen episodes by how far its command is from the
     operators'. At the latch a rule does as well: 15 mm ahead while the skins
     touch, unless GR00T's targets go back (9.2 mm off; the model 8.4; knowing
     only whether the skins touch 7.9; nothing added 12.8). In the other
     touches, the door's pull among them, only the model comes close: 12 mm
     off along the fingertips and 17 sideways, GR00T alone and the rule 40 and
     45. It read neither the latch position nor how far the command leads the
     arm (offline a model would copy that).
   - Knowing the stage, from the wrist picture (`train_addon.py`, RUN_SHEETS
     sheet 36). The owner ruled the rule out (2026-12-31): the fingertips
     sometimes stop in front of the latch, where nothing touches yet, and the
     door's pull should not get that much push. The stage (on the way, at the
     latch, handle out) decides what it may add. Run 2026-12-31, on unseen
     episodes: the picture tells the stage, also where the box stood
     elsewhere, and wrong pushes in the door's pull fall from 15 to 2 % of its
     frames. But the push lets go when GR00T's target stands 5 mm farther
     back (on the robot it stands 7.8 mm back when the arm just rests): the
     saved add-on is not for the robot.
   - Built after that (2026-12-31, `addon_live.py`; FAKES, not on the robot):
     a slow forward move until the skins touch, since these recordings cannot
     teach it; a push that learns how far the command went in each press and
     does not follow GR00T's target; labels that claim nothing between a
     press's start and its let-go. Trained again (sheet 37, 2027-01-01), on
     unseen episodes: the push is as close to the operators' as pushing to the
     cap every time (3.5 and 3.4 mm off), the door's pull twice as close as
     GR00T's targets alone (5.4 and 10.9 mm).
   - The handle was out in all 55 pushes that the picture ended by the
     operators' let-go (their pictures, 2027-01-01).
   - Decided (owner, 2027-01-01): the slow move waits 1 s instead of 0.5. On the
     recordings it then starts 3 times in 96 episodes while the operators still
     aim, instead of 21; GR00T has to stay at the latch for 1 s.
   - Decided (owner, 2027-01-01): a 20 mm cap instead of 15, so it is trained
     once more (RUN_SHEETS sheet 38, not run). By the joint torques at the
     picture where the handle comes out (sheet 37) the latch takes 7.4 N (5.3 to
     10.2) with the fingertips at the lower edge of the red part. Held still,
     15 mm opens about 80 % of those presses, 20 mm 96 %.
   - In episodes 70 to 88 the fingertips stand mostly higher up on the red part
     or beside its middle, and it took 18 N, up to 47: hardly any press under
     the owner's 20 N opens that (that the place is the cause is a candidate; a
     finger on the red part can tell). The first robot runs need the box as in
     episodes 0 to 69, new recordings the fingertips at the lower edge.
4. Run it beside GR00T on the robot, under the push cap (F3), and compare
   GR00T alone with GR00T plus the tactile model. Built (2027-01-01, FAKES):
   the policy `addon_policy` (`policy/addon_policy.py`, `scripts/addon_run.py`)
   and the log of what it did (`scripts/addon_log.py`). Not run on the robot:
   RUN_SHEETS sheet 39, first with the model only watching. What only that run
   can tell: whether GR00T stays at the latch for the 1 s the slow move waits,
   and the hit when the handle gives (on the small arm model over 20 N for a
   moment in 1 to 6 % of the presses, 12 to 15 % where the latch takes 8 to
   12 N).
   *GR00T's misses stay* (owner, 2027-01-02, with a picture: it stands beside
   the red part and goes on pushing). By the code and the small arm model the
   add-on pushes there once, for 2 s, and then adds nothing until the
   fingertips are 1 cm away. An idea for after sheet 39 (owner: test the add-on
   first): pull back, aim again from the picture, press again. The camera is
   fixed to the gripper, so the red part's place tells how far beside it the
   fingertips stand: 1.1 of its widths in that picture and in episode 78's
   miss, under 0.5 in 20 of 22 good presses (0.8 at most). Two misses are not
   enough: first read-only on all 19 (sheet 30).
   Sheet 33 (on Notion, 2026-12-29) compares GR00T with and without the skins
   in its state, which this decision rules out; it needs rewriting.

**A simulation test, written up and not run (2026-12-31; on Notion, under the
back-off results log: "The add-on after a missed press"): what could stand in
for the true latch position?** The owner keeps it, but step 3 does not wait for
it: the add-on is trained on the recordings directly (2026-12-31). It gets no
position, which is this test's fourth version. The first touch, proposed on
2026-12-30, cannot give the position: in 16 of 97 episodes the operators'
first try missed the latch (19 misses, a median 13.4 mm beside; owner, sheet
30).
- The first try is aimed beside the latch by one of those misses and pushes
  the panel; the arm backs off, and the second try is aimed right. Only what
  the tactile model reads changes, never the planner's aim.
- Compared with the true position: how far the fingertips have moved since the
  current touch began (it starts again at every touch, so it is true on a miss
  too; the candidate); the camera's reading with sheet 34's errors, on a miss
  pulled halfway to the wrong spot; no position at all.
- To pass: at most 5 points fewer releases than with the true position, and no
  run over 18 N for more than 0.5 s, the push on the panel included.
- Not shown by it: whether GR00T sees the miss and tries again. The tactile
  model cannot steer the arm back onto the latch.

Trap: the env puts every sensor it reads into the policy's state
(`_get_obs`, then `build_obs_frame`). With the skins in a deploy env's
`sensor_configs`, a GR00T checkpoint trained without touch refuses to start
(the state-width check). `addon_policy` takes them out of what GR00T gets; the
env's own state must still be the pose and the gripper alone, without the joint
positions or efforts (sheet 39 step 4).

**Shape of the work.**
1. In simulation (F7), where the true contact force is known: fit
   `stiffness × (command − measured)` from tactile and velocity on
   spring-driven episodes; test on episodes moved kinematically, which is what
   a handheld device is.
2. On robot data, where the command is known: the same fit, scored on held-out
   EPISODES, contact frames only.
3. Relabel handheld data into a NEW column. Never overwrite `action`.

**Traps.** It is a labelling model, not a controller: applied online it only
sustains whatever force is already there (the online corrector above is trained
on the push one frame ahead for that reason). The online corrector in turn was
fitted under a plan that never enters the surface (the measured label), so for
it the felt force is its own push: under a policy whose target already lies
inside the surface it raises the force every frame, with no ceiling (sheet 20:
up to 261 N with the button believed 2–10 mm lower). Do not run it on a robot
without a ceiling, nor on top of a policy that pushes by itself. Fitting it on
plans shifted in height teaches it to take that push off (sheet 21); reading
the button without those shifts does not. The residual means something only
together with the stiffness it was recorded at; use `K × residual`. A
handheld device has the skins but no joint torque: a relabeller fitted on the
Franka for handheld data reads the skins and the motion, not the torques
(tactile is no longer on hold, F9).

---

### F9 · Tactile

**The hold is lifted (2026-12-25).** It was held until the skins stopped
reading when the gripper closed on itself; closed, they do not touch each
other (owner, 2026-12-10, HANDOFF §7). The owner now wants a tactile-aware
model trained on the real recordings, `franka_electricbox` first, then
`umi_electricbox` (HANDOFF §5). Done offline: the raw skins joined to the
frames by the recording PC's clock (sheet 27: a raw row received before the
frame in 100.0 / 99.9 % of frames, median 5 ms old) and the pads read as
6 rows × 12 (sheet 27 step 7). Still open:

1. Reading the skins on the robot goes through this repository: a sensor
   config and a record source for the taxels AND their time stamp
   (`source_stamp_ns`), handed to a policy as the recordings hold them (the
   newest raw row, or the frame's mean: sheet 29). Today an external tool
   records them; the dataset has no stamp, and the offline join uses the
   CSVs' receive times (HANDOFF §7). The skins' topics:
   `/left/hit/tactile_data` and `/right/hit/tactile_data`, 226 Hz, 72
   taxels, every taxel 0 at rest (sheet 25 step 7, 2026-12-29). The type is
   `dric_msgs/msg/TactileStamp` (a header stamp, `force_x/y/z`, `data[72]`),
   the owner's package, on the robot PC only. So is the code that read and
   recorded them (the owner's grep, 2026-12-29), on no GitHub branch: the
   sensor type `crisp_py/sensors/tactile_sensor.py` (`hit_tactile_to_array`;
   it imports `dric_msgs` only when a sensor is made), the env
   `dric_oakcam_franka_umi_tactile.yaml` (its skin entries) and
   `crisp_gym/record/raw_tactile_recorder.py`. A deploy should read the
   skins through the same sensor type and entries. The owner's paste
   (2026-12-29): the type is `hit_tactile_raw`, `data` as 72 float32 in
   message order, any other shape refused; the same file registers
   `tactile_tensor` (216 values of a `Float32MultiArray` as 72 × 3), and
   crisp_py's `sensors/__init__.py` imports it, so both are registered when
   crisp_py starts. The env reads `ext_torque` (7), then `tactile_left` on
   `/left/hit/tactile_data`, then `tactile_right` on
   `/right/hit/tactile_data` (72 each, `max_data_delay: 0.1`). A deploy env
   with those entries puts them in the state in that order (F2's traps).
2. `audit_command_residual.py --tactile-only` on handheld and robot data;
   compare noise, dead taxels and contact share.
3. Fix the probe of audit step D before reading it: fit on contact frames, a
   few components instead of raw taxels (HANDOFF §7 "KNOWN WEAKNESS").
4. Then the tactile model on top of GR00T (F8, "The design for the robot").
   Not the taxels as columns of GR00T's state (owner, 2026-12-30).

Loader for the high-rate CSVs: `util/tactile_raw.py` (cut windows by time,
never by row count).

---

### F10 · The test suite in the real environments

**For.** Knowing that "tests pass" means the same on the machines that matter.

**State.** Run only in a ROS-free environment. `tests/conftest.py` gives every
test file its own fake modules; with the real ROS and lerobot installed that
isolation has never been exercised. Tests marked `lerobot` have not run under
pytest anywhere.

**To finish** [owner]. Optional (2026-12-29). RUN_SHEETS sheet 2 runs
`git pull`, which the robot PC must not do (it holds files on no branch):
rewrite it before it runs there. One run on each machine, pasted back:

```bash
python -m pytest -rs -q
```

Expect failures. Sort each one: (a) a fake that now collides with the real
package: fix the test; (b) the isolation: try `CRISP_TEST_NO_ISOLATION=1`
on that file to confirm, then fix the conftest; (c) a real bug: that is the
find.

---

### F11 · Open measurements

For the current plan (2026-12-29) only sheet 25 steps 2 and 7 and sheet 32 were
needed, all done; the rest is optional (the simulation's assumptions and the
record).

| question | how to settle it | why it matters |
|---|---|---|
| The arm delivers 150–280 N/m against 400 configured | RUN_SHEETS sheet 24, scale pulls (`rest_offset_live.py`): hold a fixed target, pull the gripper with a scale at 5, 10 and 15 N each way (the forces typed first, each read as it is held), a line through force against displacement; or the same in the MuJoCo stack (F7 step 4) | the size of every command-minus-measured gap depends on it |
| What pushes the arm 5.7 mm in +x beyond its command at home (measured in every episode, RUN_SHEETS sheet 23 Part C; 2.3 N at 400 N/m; a steady force, since the recorder sets the command at the arm's own pose, owner 2026-12-18), and how much friction comes on top | RUN_SHEETS sheet 24 (`rest_offset_live.py`) on the robot. Two runs (2026-12-18): the arm leaves a fresh command within 0.25 s (x −4.5 mm), so a force; hands-off rests in x span −17.7 to −4.5 mm, whatever came before: a steady part of about −11 mm and a friction band of at least ±6.6 mm (4.4 N and 2.6 N at 400 N/m), the recorded 5.7 mm being the band's near edge (HANDOFF §7). The second run found two faults in the nudge reader (it named a nudge after the largest push since the last rest, and its 1 Nm hand threshold missed rests: hands off up to 1.1 Nm, a hand 3.0 Nm and up); fixed 2026-12-21, with every sample now recorded (`--record`). Open: sheet 24's third run, x only, at home and in front of the latch, where a press starts (`--home none`): the scale pulls above, which give the stiffness and so the steady force and friction in N, and the cables held away against hanging as usual | in the simulation a steady 2 N error (5 mm at 400 N/m) broke the press under a measured-pose planner, corrector or not; it needs about 0.4 N (Notion, back-off results log, 2026-12-17). The simulated FR3 has no joint friction (`fr3_arm.py`); the real one holds a band of ±6.6 mm or more. With more friction along the press than the steady force towards the button, the arm stalls short of the button under a measured-pose planner (simulation at 5 and 6 N against 4.44 N, Notion, 2026-12-22). At home the real arm slides towards the target on a fresh command (to −4.5 mm), so there the steady force wins; in front of the latch, where a press starts, it is not measured yet |
| What the simulated button press assumes of the real robot beyond that: how the skins' raw counts turn into newtons and which taxel is where, the friction with the controller's compensation on (`use_friction: true`), the latch's release force and travel (the target is the latch, the red part under the white handle, owner 2026-12-22) | RUN_SHEETS sheet 25 (`log_skins.py` beside `rest_offset_live.py`), prepared 2026-12-21 and rewritten for the latch 2026-12-22 (the release force with the scale held against the latch), not run yet except steps 4 and 7 (2026-12-29): with the compensation on, the rests at home are as with it off (x band at least ±5.95 mm, off ±6.6), a candidate that it does nothing at rest if it stayed on through the run (the check: the sheet's result); at rest every taxel read 0. The latch's position comes from sheet 27 while the box stays where it was recorded | the simulated correctors (round 36's `arm_r36_s2`, round 38's `arm_r38_s1`; Notion, back-off results log) read 12 × 6 taxels in newtons and the real pads are 6 × 12 in raw counts (sheet 27 step 7), so they cannot read them as they are; `arm_r36_s2` was trained with 0–4 N of friction at 400 N/m and passes in simulation up to 4 N (3 of 4 seeds at 4 N, 2026-12-22). They test the design: the robot's model is trained on the real recordings (owner, 2026-12-25; HANDOFF §5) |
| What the real skins show in a real press: which taxels the latch covers, whether its release shows, how far the command leads the arm then and the push the joint torques give; where the latch is and how much the touch point varies | RUN_SHEETS sheet 27 (`latch_presses.py`), offline on the 100 recorded presses of `franka_electricbox` with the raw skins at about 220 Hz, in place of sheet 26's robot presses (written on Notion 2026-12-22); teleop retries, so the owner marks which try worked from the wrist camera (`latch_frames.py`, 20 episodes first); run 2026-12-22 with the owner's marks (sheet 27's Results: retries in 17 episodes, all marked, the last try worked in 15; a failed try barely moves and the skins do not tell it from one that worked; the latch on the pads' front rows; the box was moved between episodes on purpose (owner), so the touches span 22 mm in y and 16 mm in z, p10 to p90, and sheet 25 measures the latch on the robot; step 7: over 182 clicks each pad's 72 values are stored 6 rows of 12, row by row, in all 1,000 resamples, not the 8 × 9 assumed (7th of 8), so the centroids so far were read in the wrong layout; the code reads 6 × 12 since, with the owner's go-ahead). The recordings hold no presses off the middle on purpose, nor a known force: counts per newton stay with sheet 25 Part B | the simulated correctors were trained on simulated skins, 12 × 6 taxels in newtons, on the button and, since round 37, on a latch whose release force and snap come from these recordings (2026-12-22); the robot's model is trained on the recordings themselves (owner, 2026-12-25) |
| Which copy of the four duplicated configs is in effect | `echo "CRISP_CONFIG_PATH=$CRISP_CONFIG_PATH"` in the robot PC's pixi shell | decides which copy is kept (HANDOFF §6.1) |
| Skipped frames per episode | count the "returned None" lines of one episode | confirms the tested explanation (2 relative, 1 otherwise) |
| Single-frame jumps of up to 138 mm in the measured pose | look at those frames' timing in a recorded episode | possibly dropped frames (HANDOFF §4b) |
| FACTR absolute-joint teleop on the Franka | ask the owner whether it has been used since HANDOFF §6.3 was written | marked "not yet validated on hardware" there |

---

### F12 · GR00T

**For.** The owner's language-conditioned policy (lerobot's GR00T N1.7),
trained in **SE3 mode** (`--se3` / `SE3=1`; owner, 2026-11-17).

**Exists.** Launchers `scripts/train_groot.sh` and `train_groot_server.sh`,
`check_gpu_groot.sh`, `groot_preflight.py` (is the dataset fit),
`check_trained_groot.sh` (did the pinned flags survive), the policy config
`groot_se3_lerobot_policy`, the deploy env `dric_franka_oakw_deploy_groot`.
USAGE §8 "Train GR00T N1.7", §9 "Deploy a GR00T checkpoint"; HANDOFF §4c.

**What SE3 mode means here.**
- Training goes through `lerobot_relative_pose.py`, like diffusion and
  `multi_task_dit`: relative poses made by the wrapper, GR00T's own relative
  conversion switched off (`--policy.use_relative_actions=false`).
- So the checkpoint gets a `pose_repr.json`, with the action source in it, and
  F1 and F2 apply to it unchanged.
- Deploy with `groot_se3_lerobot_policy` (`state_input: relative_wrt_start`,
  `action_repr: relative`); with `WRT_START=0`, set `state_input: relative`.
  The values are pinned in the YAML on purpose: do not switch them to `auto`.
- The env config is the same as for the other policies: the robot still sends
  the 10-wide state and the worker appends wrt-start.

**No touch in it (owner, 2026-12-30).** GR00T is the planner. It reads the task
text, the wrist image and the state (pose, gripper, wrt-start) and finds the
latch in the image itself. The skins go to a separate tactile model that adds
a push to its targets (F8, "The design for the robot").

**Whatever the mode.** The task string is a model input (a stale label trains
a wrong mapping). The model is slow: measure the loop rate before judging its
behaviour (HANDOFF §4c). Install the `groot` extra on the deploy machine or
the first action fails (USAGE §9).

**The other mode, if it is ever used.** The default mode is fed the dataset as
recorded, builds its relative actions itself by subtraction, writes no
`pose_repr.json`, and deploys with `groot_lerobot_policy`. Mixing the two
modes' configs is silent: the arm composes an absolute pose twice, or receives
a relative one as absolute.

**Level.** In use by the owner. The two runs of 2026-09-18 (Notion, Policy
Runs) are in the default mode. A new one in SE3 mode with 480 × 640 pictures is
trained (owner, 2027-01-02). GR00T runs on the robot; sometimes it presses
beside the red part and stays there (owner, 2027-01-02, with a picture; by the
picture's shape it is the new one). RUN_SHEETS sheet 39 checks the new one (step
0) and runs it with the add-on. The SE3 path itself, from the launcher to the
robot's commands, was tried with lerobot's own GR00T code and a small random
network (sheet 39, "Tried before").

**Known.** `check_trained_groot.sh` knows the default mode only: it says FAIL
for every right SE3 run, and both launchers name it at their end.

**SmolVLA** was tried and underperformed a from-scratch diffusion policy on
this rig; HANDOFF §4c says why. Do not restart that without reading it.

---

## 4. First-run checklist

Things that exist and have never run for real. One line each; the commands are
in the USAGE section named.

**GPU PC**

| run | where | look for |
|---|---|---|
| the test suite | `RUN_SHEETS.md` sheet 1 | failures to sort |
| `add_environment_state.py --dry-run` on real data | USAGE §7.1 | the slice table; no refusal |
| `swap_action_offline.py` | `RUN_SHEETS.md` sheet 3 | `meta/action_repr.json` in the copy |
| a 100-step relative training on each | `RUN_SHEETS.md` sheet 3 | `pose_repr.json` with the right `action.source` |
| `check_policy_openloop.py` on each | USAGE §14 | no `ACTION SOURCE MISMATCH` |
| `deploy_preflight.py` on a new checkpoint | USAGE §9 | every check green |
| `policy_server.py` | GUIDE part 1 | `/healthz` answers `OK` |

**Robot PC**

| run | where | look for |
|---|---|---|
| the test suite | `RUN_SHEETS.md` sheet 2 | failures to sort |
| one recording with `dric_franka_oakw_umi` | USAGE §5 | starts; `inspect_dataset.py` shows the expected columns, incl. `extra.gripper_target` |
| one deployment with `dric_franka_oakw_deploy_umi` | USAGE §9 | starts; the action source line; step-limit warnings rare |
| GR00T with the add-on, first only watching | `RUN_SHEETS.md` sheet 39 | its log: the loop's rate, no touch on the way, the hardest push 20 N or less |
| the same through the server, then with `async_inference: true` | GUIDE part 1 | round-trip time; no pause between chunks |
| `echo "CRISP_CONFIG_PATH=$CRISP_CONFIG_PATH"` | F11 | which config copy is live |

---

## 5. Keeping this true

When a feature changes level, change §2 and its section in the same commit,
and write the measured result in `HANDOFF.md`. When the owner answers a
question listed here, write the answer into the section. Keep this file under
550 lines; detail goes to the document a section names.
