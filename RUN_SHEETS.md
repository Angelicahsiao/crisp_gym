# Run sheets

Commands for the owner to run where an assistant cannot: on the GPU PC and on
the robot PC. Each sheet says what the output should show and what to paste
back. `ROADMAP.md` §1.2 explains the idea; results are written into the
"Result" line of each sheet once they are known.

Paths are the owner's, on two GPU PCs (owner, 2026-12-18). The original one
keeps the real-world datasets and runs the sheets on them: the repository at
`/workspace/team/anglica/crisp_gym`, datasets under `/workspace/datasets`,
outputs in `/workspace/team/anglica/outputs`. The new one (from 2026-12-12)
runs the simulation: the repository at `~/workspace/crisp_gym`, Python
`~/.venvs/lerobot/bin/python`, datasets under `~/workspace/datasets` (sheet
17). Sheets up to 16 are for the original one; from sheet 17 on, each says
which. One command per block. If `git pull` refuses because of local changes,
paste what it says and stop there.

The robot PC (owner, 2026-12-18): the repository at `/workspace/crisp_gym`,
crisp_py at `/workspace/crisp_py`, run in the pixi environment
`crisp_gym:humble-lerobot`, outputs in `/workspace/crisp_gym/outputs`. It
records with the env config `dric_oakcam_franka_umi`. That config, the RSG
gripper config it loads and `should_be_active_controllers` exist only there,
on no GitHub branch, so robot sheets fetch the files they need instead of
pulling (sheet 24).

---

## Sheet 1 · The test suite on the GPU PC (ROADMAP F10)

**Why.** The tests have only ever run without lerobot and torch. With the real
packages installed some may behave differently; that is what this finds.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. Is pytest there? (If this prints a version, skip step 3.)

```bash
python -m pytest --version
```

3. Only if step 2 failed. This adds one package and changes nothing else. Do
   NOT install `tests/requirements.txt` here: it pins numpy and could change
   the versions lerobot runs on.

```bash
python -m pip install pytest
```

4. Run.

```bash
cd /workspace/team/anglica/crisp_gym && python -m pytest -rs -q 2>&1 | tail -60
```

**Works:** a last line like `7xx passed, N skipped`. The simulator tests skip
unless `mujoco` is installed; that is fine. An error about a missing package
(`websockets`, `msgpack`, `gymnasium`, ...) is part of the answer too.
**Does not work:** lines starting with `FAILED` or `ERROR`. That is a result,
not a problem: do not try to fix anything.
**Paste back:** everything step 4 printed.

**Result:** not run yet.

---

## Sheet 2 · The test suite on the robot PC (ROADMAP F10)

**Optional (owner, 2026-12-29).** As written it runs `git pull`, which the
robot PC must not do (it holds files on no branch; sheets 24, 25): rewrite it
before it runs there.

**Why.** Same reason, with real ROS and crisp_py present.

Run these in the shell you record in (the pixi environment, inside the
container). Change the path if the repository is elsewhere on that machine.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. Is pytest there? (If this prints a version, skip step 3.)

```bash
python -m pytest --version
```

3. Only if step 2 failed. One package, into the current environment.

```bash
python -m pip install pytest
```

4. Run. No robot motion: the tests start no controller and send no command.

```bash
cd /workspace/team/anglica/crisp_gym && python -m pytest -rs -q 2>&1 | tail -60
```

5. While you are there, one line for another open question (which copy of the
   duplicated configs is in effect):

```bash
echo "CRISP_CONFIG_PATH=$CRISP_CONFIG_PATH"
```

**Paste back:** everything steps 4 and 5 printed.

**Result:** not run yet.

---

## Sheet 3 · Comparison smoke run on the GPU PC (ROADMAP F1, steps 1–2)

**Why.** Before spending GPU hours on four full trainings (diffusion and
`multi_task_dit`, each on the recording and on the command copy), prove in a
few minutes that the command copy is made correctly and that every checkpoint
records which action it learned. Nothing here has run with a real lerobot.

### Part A · the command copy

1. What the dataset says about itself, and how big it is (step 3 duplicates
   the videos).

```bash
ls /workspace/datasets/franka_electricbox/lerobot/meta/ && du -sh /workspace/datasets/franka_electricbox/lerobot && df -h /workspace/datasets | tail -1
```

2. Dry run. Writes nothing.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/franka_electricbox/lerobot --output /workspace/datasets/franka_electricbox_cmd/lerobot --dry-run
```

**Works:** `--dry-run: features OK, target varies. No data written.`
**Does not work:** an error naming a missing column, or saying the target is
constant. Stop and paste it.

3. Make the copy.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/franka_electricbox/lerobot --output /workspace/datasets/franka_electricbox_cmd/lerobot
```

**Works:** `Done: 103040 frames, 293 episodes.` and a file
`/workspace/datasets/franka_electricbox_cmd/lerobot/meta/action_repr.json`.

### Part B · diffusion, 100 steps each

4. On the recording (the "measured" model).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/lerobot_relative_pose.py \
    --dataset.repo_id=franka_electricbox \
    --dataset.root=/workspace/datasets/franka_electricbox/lerobot \
    --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
    --policy.horizon=16 --policy.n_action_steps=8 --seed=1000 \
    --output_dir=/workspace/team/anglica/outputs/train/smoke_diffusion_measured \
    --batch_size=8 --steps=100 --save_freq=100 --num_workers=4 --wandb.enable=false
```

5. On the command copy.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/lerobot_relative_pose.py \
    --dataset.repo_id=franka_electricbox_cmd \
    --dataset.root=/workspace/datasets/franka_electricbox_cmd/lerobot \
    --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
    --policy.horizon=16 --policy.n_action_steps=8 --seed=1000 \
    --output_dir=/workspace/team/anglica/outputs/train/smoke_diffusion_command \
    --batch_size=8 --steps=100 --save_freq=100 --num_workers=4 --wandb.enable=false
```

**Works (steps 4 and 5):** the log shows `Wrapped dataset with
RelativePoseDataset`, then `Stamped .../pose_repr.json`, then loss lines, and
the run ends by itself.
**Does not work:** `Could not stamp pose_repr.json`, or a traceback. If the
output folder already exists, lerobot refuses: delete that folder or change
the name.

### Part C · `multi_task_dit`, 100 steps each

The launcher must sit in the folder that CONTAINS the `crisp_gym` clone (it
looks for `crisp_gym/crisp_gym/scripts` beside itself).

6. Is it there, and is it the repository's version?

```bash
ls -l /workspace/team/anglica/train_multi_task_dit_server.sh && diff -q /workspace/team/anglica/train_multi_task_dit_server.sh /workspace/team/anglica/crisp_gym/scripts/train_multi_task_dit_server.sh && echo "same as the repository"
```

   If it is missing, copy it there. If it is there but differs, do not
   overwrite it: paste what step 6 printed and keep going with your copy.

```bash
cp /workspace/team/anglica/crisp_gym/scripts/train_multi_task_dit_server.sh /workspace/team/anglica/
```

7. Dry run on the recording: runs the dataset gate and the hub check, prints
   the training command, launches nothing.

```bash
cd /workspace/team/anglica && DRY_RUN=1 DATASET=/workspace/datasets/franka_electricbox/lerobot DATASET_NAME=franka_electricbox OUT=/workspace/team/anglica/outputs/train/smoke_dit_measured STEPS=100 SAVE_FREQ=100 BATCH_SIZE=16 NUM_WORKERS=4 ./train_multi_task_dit_server.sh --seed=1000
```

**Works:** gate lines, then `==> python .../lerobot_relative_pose.py --wrt-start
--dataset.repo_id=franka_electricbox ...`, then `(dry run — nothing launched)`.
**Does not work:** `Preflight FAILED` or `Hub check FAILED`. Paste it.

8. The same without `DRY_RUN=1`: the measured model.

```bash
cd /workspace/team/anglica && DATASET=/workspace/datasets/franka_electricbox/lerobot DATASET_NAME=franka_electricbox OUT=/workspace/team/anglica/outputs/train/smoke_dit_measured STEPS=100 SAVE_FREQ=100 BATCH_SIZE=16 NUM_WORKERS=4 ./train_multi_task_dit_server.sh --seed=1000
```

9. The command model. Its dataset gate prints a warning that the action "is
   not the next measured pose". That is what a command copy is: expected.

```bash
cd /workspace/team/anglica && DATASET=/workspace/datasets/franka_electricbox_cmd/lerobot DATASET_NAME=franka_electricbox_cmd OUT=/workspace/team/anglica/outputs/train/smoke_dit_command STEPS=100 SAVE_FREQ=100 BATCH_SIZE=16 NUM_WORKERS=4 ./train_multi_task_dit_server.sh --seed=1000
```

### Part D · what each run recorded

10. Read the action source of all four.

```bash
python -c "
import glob, json
for f in sorted(glob.glob('/workspace/team/anglica/outputs/train/smoke_*/pose_repr.json')):
    print(f.split('/')[-2], '->', json.load(open(f))['action']['source'])
"
```

**Works:** four lines. The two `..._command` ones say
`{'kind': 'command', 'column': 'extra.target_cartesian', ...}`; the two
`..._measured` ones say `{'kind': 'measured', 'column': 'next_tcp_pose',
'lookahead': 1, ...}`. `'kind': 'unknown'` for a measured one means the
dataset has no `meta/record_config.json` (step 1 shows whether it does); say
so when pasting.

**Paste back:** the output of steps 1, 2, 3, 6, 7 and 10, and the last 20
lines of steps 4, 5, 8 and 9.

**Result:** not run yet.

**After it works.** Delete the four `smoke_*` folders; keep the command copy.
The full trainings are ROADMAP F1 step 3 (USAGE §14): your usual batch size
and steps, and for each policy the same settings and `--seed` on both
datasets.

### Part E · a FIRST pair (planned; the training part cannot run yet)

**Why.** FACTR 2 (arXiv 2606.12406v2, read in full) changes one thing in
training, which it calls FIRST: frames in the second before each contact
starts (pre-contact) and during contact are drawn more often. The model, the
loss and the data stay the same. Its contact labels come from the size of the
external joint torque, which this dataset records (`extra.ext_torque`). Its
best weights, free : pre-contact : contact, are 1 : 5 : 1, and 1 : 3 : 3 on its
one task with sustained contact (cap screwing); weights above about 5 gave
nothing more or made things worse, and up-sampling contact alone did not help.
Its policies also take the torque as input, but the re-sampling mostly helped
policies without any force input too (its Table 9), and that is the case for
the two models here.

**The rule.** FIRST is an extra PAIR beside the four runs above, never a swap
inside them: measured + FIRST and command + FIRST, with the same sampler,
settings and `--seed` as each other. A FIRST model against a plain one answers
a different question (does re-sampling help), so read the two pairs apart.

**Why the training part cannot run yet.** lerobot 0.6.1 (the GPU PC's) and
0.7.0 have no weighted frame sampler: the training loop always builds a
uniform `EpisodeAwareSampler`. Their `sample_weighting` option scales the loss
per frame instead, and only for policies whose `forward` takes `reduction`;
diffusion, `multi_task_dit` and GR00T do not, so it fails on all three. FACTR 2
also tried weighting the loss by phase and found it worse than re-sampling (its
Table 11), so that option is the wrong tool anyway. The pair needs a sampler in
`lerobot_relative_pose.py` first. Not built; postponed by the owner.

11. What runs now: how many frames each phase would get. The audit with the
    joint-torque contact flag (each joint against its resting level at the
    start of the episode, 2 Nm), keeping its per-frame flags.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/audit_command_residual.py /workspace/datasets/franka_electricbox/lerobot --contact-from torque --out /workspace/team/anglica/outputs/first_audit.json --dump-npz /workspace/team/anglica/outputs/first_frames.npz
```

**Works:** the report, with `Contact flag: torque, ...% of frames in contact`
(the second audit run found 22.6 %), then `wrote .../first_frames.npz`.

12. Contact, pre-contact (the second before each contact starts, as in
    FACTR 2) and free frames. Reads the two files of step 11, writes nothing.

```bash
python -c "
import json, numpy as np
d = np.load('/workspace/team/anglica/outputs/first_frames.npz')
fps = json.load(open('/workspace/team/anglica/outputs/first_audit.json'))['fps']
ep, c = d['episode'], d['contact'].astype(bool)
pre, w, onsets = np.zeros_like(c), int(round(fps)), 0
for e in np.unique(ep):
    i = np.flatnonzero(ep == e)
    s = np.flatnonzero(c[i] & ~np.r_[False, c[i][:-1]])
    onsets += len(s)
    for k in s:
        pre[i[max(0, k - w):k]] = True
pre &= ~c
print(f'{len(c)} frames at {fps:g} Hz | contact {100*c.mean():.1f}% | pre-contact (1 s before) {100*pre.mean():.1f}% | free {100*(~c & ~pre).mean():.1f}% | {onsets / len(np.unique(ep)):.1f} contact onsets per episode')
"
```

**Works:** one line: `103040 frames at ... Hz | contact ...% | pre-contact
(1 s before) ...% | free ...% | ... contact onsets per episode`. The owner's
torque plot shows three contact phases per episode, so about 3 onsets per
episode is expected. Many more means the flag flickers around 2 Nm: rerun
step 11 with `--torque-threshold 3` and compare. (The audit has one threshold;
FACTR 2 uses two, a higher one to switch contact on and a lower one to switch
it off, which avoids that flicker.)

**Paste back:** the `Contact flag` line of step 11 and the line of step 12.
With them, the paper's 1 : 5 : 1 turns into the share of each phase per batch.

**Result:** not run yet.

---

## Sheet 4 · Simulated press-button data on the GPU PC

**Why.** Three datasets of the same 200 simulated demonstrations, each pressing
a spring button and then sliding on the panel beside it, at spring stiffness
200, 400 and 800 N/m (`crisp_gym/sim/button_task.py`). They have the Franka
recordings' column names, so the audit, the command copy and both trainings
run on them unchanged, and the simulator knows the true contact force
(`extra.contact_force`). No camera: the button's position is in
`observation.state` after the gripper. Tested in a cloud session with lerobot
0.6.1 on CPU: 12 episodes written and read back, the audit, the command copy,
20 diffusion steps and 10 `multi_task_dit` steps (through the launcher) on
both copies. Never run on the GPU PC.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. Is MuJoCo there? (If this prints a version, skip step 3.)

```bash
python -c "import mujoco; print(mujoco.__version__)"
```

3. Only if step 2 failed. First see what the install would change:

```bash
uv pip install --dry-run mujoco
```

   **Works:** it adds `mujoco` and a few small packages and changes nothing
   that is already installed. If it would change numpy or torch, stop and
   paste what it printed. Otherwise install it:

```bash
uv pip install mujoco
```

4. One demonstration, printed. Writes nothing.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/sim/button_dataset.py --preview --stiffness 400
```

**Works:** `clicked: yes`, and a line `command below measured, largest: X mm
(clicking needs Y mm at this spring)` with X a little above Y.

5. The three datasets, one per stiffness. Each takes a few minutes. The same
   `--seed` makes the same 200 demonstrations (button, start, speeds) at each
   stiffness.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/sim/button_dataset.py --root /workspace/datasets/sim_button_k200/lerobot --stiffness 200 --episodes 200 --seed 0
```

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/sim/button_dataset.py --root /workspace/datasets/sim_button_k400/lerobot --stiffness 400 --episodes 200 --seed 0
```

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/sim/button_dataset.py --root /workspace/datasets/sim_button_k800/lerobot --stiffness 800 --episodes 200 --seed 0
```

**Works:** each ends with `Done: 200 episodes, ... frames, 0 skipped without a
click, at ... N/m`. A few skipped is fine (they are replaced). If the folder
already exists it refuses: delete it or pick another `--root`.

6. The audit on the 400 N/m dataset. Here the right answers are known.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/audit_command_residual.py /workspace/datasets/sim_button_k400/lerobot --k-pos 400 --out /workspace/team/anglica/outputs/sim_audit_k400.json
```

**Works:** in section B, `tau` close to 141 ms on x, y and z: that is the
simulator's true lag, 2·√(2 kg / 400 N/m). Section C says skipped (the
simulation has no joints). Section F shows the contact gap that a
measured-pose label does not carry.

7. The command copies.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/sim_button_k200/lerobot --output /workspace/datasets/sim_button_k200_cmd/lerobot
```

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/sim_button_k400/lerobot --output /workspace/datasets/sim_button_k400_cmd/lerobot
```

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/sim_button_k800/lerobot --output /workspace/datasets/sim_button_k800_cmd/lerobot
```

**Works:** `Done: ... frames, 200 episodes.` for each.

8. Diffusion, 100 steps, on the 400 N/m recording and its command copy.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/lerobot_relative_pose.py \
    --dataset.repo_id=sim_button_k400 \
    --dataset.root=/workspace/datasets/sim_button_k400/lerobot \
    --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
    --policy.horizon=16 --policy.n_action_steps=8 --seed=1000 \
    --output_dir=/workspace/team/anglica/outputs/train/sim_smoke_diffusion_measured \
    --batch_size=8 --steps=100 --save_freq=100 --num_workers=4 --wandb.enable=false
```

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/lerobot_relative_pose.py \
    --dataset.repo_id=sim_button_k400_cmd \
    --dataset.root=/workspace/datasets/sim_button_k400_cmd/lerobot \
    --policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false \
    --policy.horizon=16 --policy.n_action_steps=8 --seed=1000 \
    --output_dir=/workspace/team/anglica/outputs/train/sim_smoke_diffusion_command \
    --batch_size=8 --steps=100 --save_freq=100 --num_workers=4 --wandb.enable=false
```

**Works:** `observation.state: widened 13 -> 19 dims`, `Wrapped dataset with
RelativePoseDataset`, `Stamped .../pose_repr.json`, loss lines, and the run
ends by itself.

9. `multi_task_dit`, 100 steps each, through the launcher of sheet 3 (step 6
   there puts it in `/workspace/team/anglica`). `SKIP_PREFLIGHT=1` because the
   dataset gate fails on "no cameras", which is expected here; it is the gate's
   only failure on these datasets.

```bash
cd /workspace/team/anglica && SKIP_PREFLIGHT=1 DATASET=/workspace/datasets/sim_button_k400/lerobot DATASET_NAME=sim_button_k400 OUT=/workspace/team/anglica/outputs/train/sim_smoke_dit_measured STEPS=100 SAVE_FREQ=100 BATCH_SIZE=16 NUM_WORKERS=4 ./train_multi_task_dit_server.sh --seed=1000
```

```bash
cd /workspace/team/anglica && SKIP_PREFLIGHT=1 DATASET=/workspace/datasets/sim_button_k400_cmd/lerobot DATASET_NAME=sim_button_k400_cmd OUT=/workspace/team/anglica/outputs/train/sim_smoke_dit_command STEPS=100 SAVE_FREQ=100 BATCH_SIZE=16 NUM_WORKERS=4 ./train_multi_task_dit_server.sh --seed=1000
```

**Works:** loss lines, `End of training`, then `==> Finished.`

10. What each run recorded.

```bash
python -c "
import glob, json
for f in sorted(glob.glob('/workspace/team/anglica/outputs/train/sim_smoke_*/pose_repr.json')):
    print(f.split('/')[-2], '->', json.load(open(f))['action']['source']['kind'])
"
```

**Works:** four lines; the two `..._command` say `command`, the two
`..._measured` say `measured`.

**Paste back:** the output of steps 2 and 4, the `Done` lines of steps 5 and
7, sections B and F of step 6, the last 20 lines of steps 8 and 9, and the
output of step 10.

**Result (2026-11-26, owner, GPU PC):** works.
- Step 5: `sim_button_k400` written, 200 episodes, 20,111 frames. The 200 and
  800 N/m `Done` lines were not pasted.
- Step 6, the audit, against the values the simulator was given: tracking lag
  141.4 / 141.6 / 142.0 ms (x / y / z) against 141.4 expected; largest contact
  spring force 15.2 N against the hardest button's 15 N; in contact the command
  leads along base z only (−12.4 mm mean, x and y about 0); no step over the
  30 mm limit. Section F: 10.5 mm median gap in contact at the best lookahead,
  0.6 mm in free motion. Section D: tactile alone predicts the vertical
  residual with R² 0.95 on contact frames (x and y 0.0: the skins measure
  normal force only, the sideways gap is sliding friction); tactile + velocity
  0.77 / 0.77 / 0.98.
- Step 10: the four smoke checkpoints stamped `command` / `measured`
  correctly; the folders were deleted afterwards. The logs of steps 8 and 9
  were not pasted.

**After it works.** Delete the four `sim_smoke_*` folders and keep the six
datasets. The full comparison is the same pair (recording against command
copy) at each stiffness. Its answer needs the rollout script that runs a
trained policy inside the simulation and counts clicks and force; that script
is not built yet (owner: later).

---

## Sheet 5 · `multi_task_dit` on the simulated data at 400 N/m (full trainings)

**Why.** The first pair of the measured-vs-command comparison in simulation
(ROADMAP F7 step 4): two models, the same settings and seed, differing only in
the action label, trained 200 epochs (UMI's schedule for its transformer). The
owner chose this one pair first (2026-11-26): it shows the answer at one
stiffness before GPU time goes into 200 and 800 N/m. Which model presses the
button better needs the rollout script (F7 step 3, not built yet); these are
the checkpoints it will be tested on. The open-loop check here only shows that
each model learned its own label, on demonstrations it never saw.

1. Get the newest code, and check that the launcher beside the clone is the
   repository's (sheet 3, step 6).

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

```bash
diff -q /workspace/team/anglica/train_multi_task_dit_server.sh /workspace/team/anglica/crisp_gym/scripts/train_multi_task_dit_server.sh && echo "same as the repository"
```

   If it differs, copy the repository's version over it:

```bash
cp /workspace/team/anglica/crisp_gym/scripts/train_multi_task_dit_server.sh /workspace/team/anglica/
```

2. The measured model. `SKIP_PREFLIGHT=1` as in sheet 4: the gate fails only
   on "no cameras".

```bash
cd /workspace/team/anglica && SKIP_PREFLIGHT=1 EPOCHS=200 DATASET=/workspace/datasets/sim_button_k400/lerobot DATASET_NAME=sim_button_k400 OUT=/workspace/team/anglica/outputs/train/sim_dit_k400_measured ./train_multi_task_dit_server.sh --seed=1000
```

3. The command model: the same, on the command copy.

```bash
cd /workspace/team/anglica && SKIP_PREFLIGHT=1 EPOCHS=200 DATASET=/workspace/datasets/sim_button_k400_cmd/lerobot DATASET_NAME=sim_button_k400_cmd OUT=/workspace/team/anglica/outputs/train/sim_dit_k400_command ./train_multi_task_dit_server.sh --seed=1000
```

**Works (steps 2 and 3):** near the start, `[epochs]` lines: `--epochs 200 ->
epoch target = ceil(200 x N / 320) = ... steps` and `target checkpoint at step
...`, with the same N in both runs (the copy has the same frames). Then loss
lines, `End of training` and `==> Finished.` There are no camera images, so
these should run much faster than your image trainings.

4. Twenty demonstrations the models never saw (seed 1; the trainings used
   seed 0), and their command copy.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/sim/button_dataset.py --root /workspace/datasets/sim_button_k400_heldout/lerobot --stiffness 400 --episodes 20 --seed 1
```

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/sim_button_k400_heldout/lerobot --output /workspace/datasets/sim_button_k400_heldout_cmd/lerobot
```

5. Print the two open-loop commands, each pointing at its run's epoch-target
   checkpoint (read from its `train.log`), and each against the held-out copy
   with its own label.

```bash
cd /workspace/team/anglica && python -c "
import glob, re
for run in ('measured', 'command'):
    out = '/workspace/team/anglica/outputs/train/sim_dit_k400_' + run
    step = int(re.findall(r'target checkpoint at step (\d+)', open(out + '/train.log').read())[0])
    ckpt = [d for d in glob.glob(out + '/checkpoints/*') if d.split('/')[-1].isdigit() and int(d.split('/')[-1]) == step][0]
    data = 'sim_button_k400_heldout' + ('_cmd' if run == 'command' else '')
    print('python crisp_gym/crisp_gym/scripts/check_policy_openloop.py --path ' + ckpt + '/pretrained_model --repo-id ' + data + ' --root /workspace/datasets/' + data + '/lerobot --episodes 0 1 2 3 4')
"
```

**Works:** two lines starting `python crisp_gym/crisp_gym/scripts/check_policy_openloop.py`.

6. Run the two printed lines, one after the other, from
   `/workspace/team/anglica`.

**Works:** each ends with a `[openloop] verdict:` line. GOOD (err/move ≤ 0.3)
means the model reproduces demonstrations it never saw. Either model may be
weaker in contact; the rollouts decide which presses better, not this.

**Paste back:** the `[epochs]` lines and the last 20 lines of steps 2 and 3,
the `Done` lines of step 4, and the table and the two `[openloop]` lines of
each run in step 6.

**Result (2026-11-27, owner).** Both runs trained 17,598 steps (target 12570
= ceil(200 × 20,111 / 320), the same N in both), 4–4.7 h each: `data_s`
0.7–1.2 s against `updt_s` 0.06 s, the GPU waited for data. Loss at the end
0.005 (measured) and 0.008 (command). Open loop at step 11, err/move:

| checkpoint | measured, held-out | command, held-out | command, training episodes |
|---|---|---|---|
| 002514 | 0.95 | 0.90 | – |
| 012570 (target) | 0.71 | 0.85 | 0.77 (measured: 0.82) |
| 017598 | 0.73 | 0.75 | – |

All POOR; 100 denoising steps instead of 10 changed nothing (0.87). The models
are underfit, not memorising: they are as poor on their own training episodes.
`--diagnose` on the command model: it uses its state (loss 3.2x with another
frame's state), but the mean of 4 samples is 16.6 mm off at step 11. A
10-nearest-neighbour lookup on the same inputs, built from the same 200
episodes (cloud session), reaches 0.31 held-out and 0.25 on training episodes.
A CPU test at 1e-4 (batch 64, 2000 steps) could not settle the learning rate:
3% of a GPU run. Sheet 7 did.

---

## Sheet 6 · The first DiT pair, rolled out in the simulation (ROADMAP F7, steps 3–4)

**Why.** Sheet 5 trained the measured and the command model at 400 N/m. This
runs each of them, closed loop, on 50 new button setups (seed 2: neither the
training data, seed 0, nor the held-out check, seed 1) for 20 s each, and
counts clicks. It is the first answer to Q1 in simulation. The model side is
the deploy code itself (`relative_lerobot_policy.inference_worker`, the same
frames, the same composition against the pose at observation time, the same
30 mm step limit), so a model that fails here would fail the same way on the
robot. Tested in a cloud session on CPU with that worker and a 10-step
checkpoint, and with fake models: one that pushes past the button clicks it,
one that commands the button's top never does. Needs sheet 5 first.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. Print the rollout command with both epoch-target checkpoints. It reuses
   the CLIP text encoder the DiT launcher downloaded (`HF_HOME`).

```bash
cd /workspace/team/anglica && python -c "
import glob, re
paths = []
for run in ('measured', 'command'):
    out = '/workspace/team/anglica/outputs/train/sim_dit_k400_' + run
    step = int(re.findall(r'target checkpoint at step (\d+)', open(out + '/train.log').read())[0])
    ckpt = [d for d in glob.glob(out + '/checkpoints/*') if d.split('/')[-1].isdigit() and int(d.split('/')[-1]) == step][0]
    paths.append(ckpt + '/pretrained_model')
print('HF_HOME=/workspace/team/anglica/.home/.cache/huggingface python crisp_gym/crisp_gym/sim/button_rollout.py --checkpoint ' + paths[0] + ' --checkpoint ' + paths[1] + ' --out /workspace/team/anglica/outputs/sim_rollouts_k400.json')
"
```

**Works:** one line starting `HF_HOME=`.

3. Run the printed line from `/workspace/team/anglica`. It takes several
   minutes (100 rollouts of up to 20 s of physics on the CPU).

**Works:** per checkpoint a line `...: arm action = {'kind': 'measured', ...}`
(or `'command'`), progress lines every 10 rollouts, then a table:

| column | meaning |
|---|---|
| `click` | share of rollouts in which the button clicked |
| `+slide` | clicked, then slid at least 10 mm on the panel at 1 N or more |
| `to click` | median time to the click |
| `push/need` | median of the largest force in the second after the click over the force that button needs: about 1 = just enough, much more = slamming |
| `peak F` | the largest force in any rollout |
| `artef` | rollouts with a simulation artefact (fingertips sunk into the panel, button pushed through its stop); listed in the JSON, read the rest without them |

The `scripted demonstrator` row is the reference and should read 100 % /
100 % with `push/need` near 1.00. If the command model clicks clearly more
often than the measured one, the command label matters at this stiffness.

**Paste back:** the two `arm action` lines and the table.

**Result (2026-11-27, owner), with sheet 5's models.** Demonstrator 100 % /
100 %, push/need 1.03, peak 14.9 N. Measured 0 % / 0 %, peak 2.9 N. Command
0 % / 0 %, peak 13.0 N, 1 artefact. A per-rollout diagnostic on 10 setups
(`rollout_diag.py`, written on the GPU PC from the chat): the measured model
came within 6 mm of the cap's centre once and never pushed more than 1 N; the
command model never came closer than 18 mm and pushed on the panel, 35–200 mm
from the button. Both underfit (sheet 5). The rerun with sheet 7's models is
in sheet 7's result.

---

## Sheet 7 · Faster DiT trainings at higher learning rates (command label, 400 N/m)

**Why.** Sheet 5's models are underfit. On their own training episodes they
score err/move 0.82 (measured) and 0.77 (command), POOR, while a
nearest-neighbour lookup on the same inputs reaches 0.25. In sheet 6 neither
clicked: the measured model never pushes, and the command model pushes on the
panel 20–40 mm from the button. Both trained at lerobot's DiT default learning
rate, 2e-5, and each took over 4 h because the GPU waited for data. `IN_MEMORY=1`
(2026-11-27) removes the wait. This sheet trains the command model at 1e-4 and
3e-4 (500 warmup steps, 200 epochs each) and checks both open loop, on training
and held-out episodes. If one reaches PARTIAL or better, it gets its measured
twin and the rollouts on the next sheet.

1. Get the newest code, and copy the launcher beside the clone (it gained
   `IN_MEMORY`).

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

```bash
cp /workspace/team/anglica/crisp_gym/scripts/train_multi_task_dit_server.sh /workspace/team/anglica/
```

**Works:** the log line is the commit of this sheet or a later one.

2. Learning rate 1e-4.

```bash
cd /workspace/team/anglica && SKIP_PREFLIGHT=1 IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500 DATASET=/workspace/datasets/sim_button_k400_cmd/lerobot DATASET_NAME=sim_button_k400_cmd OUT=/workspace/team/anglica/outputs/train/sim_dit_k400_command_lr1e-4 ./train_multi_task_dit_server.sh --seed=1000 --policy.optimizer_lr=1e-4
```

**Works:**
- early in the log, `Holding the 20111 frames in memory (--in-memory).`;
- the `[epochs]` lines with the same target as sheet 5, step 12570;
- loss lines whose `data_s` is well below `updt_s` (sheet 5: 0.7 s of data per
  0.06 s step). The run should take well under an hour.

`lr:` is logged as the average over the last 200 steps, so it reads below
1.0e-04 until the warmup is over, about at the step-800 line.

3. Learning rate 3e-4: the same, with a new folder.

```bash
cd /workspace/team/anglica && SKIP_PREFLIGHT=1 IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500 DATASET=/workspace/datasets/sim_button_k400_cmd/lerobot DATASET_NAME=sim_button_k400_cmd OUT=/workspace/team/anglica/outputs/train/sim_dit_k400_command_lr3e-4 ./train_multi_task_dit_server.sh --seed=1000 --policy.optimizer_lr=3e-4
```

4. The open-loop check of both, on 5 training and 5 held-out episodes, at the
   200-epoch checkpoint.

```bash
cd /workspace/team/anglica && for run in lr1e-4 lr3e-4; do for ds in sim_button_k400_cmd sim_button_k400_heldout_cmd; do echo "== $run on $ds"; python crisp_gym/crisp_gym/scripts/check_policy_openloop.py --path outputs/train/sim_dit_k400_command_$run/checkpoints/012570/pretrained_model --repo-id $ds --root /workspace/datasets/$ds/lerobot --episodes 0 1 2 3 4 2>&1 | grep "re-observe after\|verdict:"; done; done
```

**Works:** 8 lines, two per run and dataset. Sheet 5's command model (2e-5) at
the same checkpoint read 0.77 on training episodes and 0.85 held-out; the
nearest-neighbour lookup reads 0.25 and 0.31.

**Paste back:** for each run the first two and the last loss line
(`grep "loss:" outputs/train/sim_dit_k400_command_lr1e-4/train.log | sed -n '1,2p;$p'`,
and the same for lr3e-4), and the 8 lines of step 4.

**Result (2026-11-29, owner).** With `IN_MEMORY=1` a run took about 50 min
(6.1 steps/s; sheet 5: 4.7 h). The 1e-4 run stopped at step 8290 when its
terminal closed (not a crash: the launcher never moved its log) and was not
evaluated. Open loop at 012570, err/move at step 11:

| model (3e-4) | training episodes | held-out |
|---|---|---|
| command | 0.48 PARTIAL | 0.41 PARTIAL |
| measured (the twin, same settings) | 0.39 PARTIAL | 0.42 PARTIAL |

Rollouts (sheet 6's command with these checkpoints, 50 setups of seed 2):

| | click | +slide | to click | push/need | peak F | artef |
|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % | 100 % | 2.63 s | 1.03 | 14.9 N | 0 |
| measured, 3e-4 | **0 %** | 0 % | – | – | 1.8 N | 0 |
| command, 3e-4 | **72 %** | 66 % | 2.53 s | 1.31 | 14.5 N | 0 |

Diagnostic, 10 setups: the measured model is over the cap in all 10 (closest
0.4–4.6 mm) and touches it, never with more than 1.0 N; the button never
moves. The command model is on the cap in all 10 with 10.7–13.2 N and clicks
9. By how hard the button is, in the 50 rollouts: 5–8 N 20 of 20 clicked,
8–11 N 11 of 12, 11–13 N 4 of 11, 13–15 N 1 of 7. The command model pushes
about 9–14 N whatever the button needs: it has no force input. HANDOFF §7.

---

## Sheet 8 · A command label for handheld-style data, in simulation (ROADMAP F8, step 1)

**Why.** Sheet 7: at 400 N/m the model trained on the measured pose (what
handheld data has) never clicks; the one trained on the true command clicks
72 %. Handheld data has no command, so it has to be predicted. This sheet
predicts it for the same 200 demonstrations, from what a handheld device also
records (the measured motion and both skins), WITHOUT looking at their true
command: each half of the episodes is labelled by a model fitted on the other
half. Then it trains the same DiT on that label and rolls it out beside the two
models of sheet 7. If the predicted label clicks about as often as the true
command, the correction works in simulation. In a cloud session on the same 200
demonstrations, the predicted label was 0.7 mm from the true command on contact
frames (small tactile encoder; 2.0 mm with the linear model, 15.9 mm with no
correction).

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. The predicted label: a copy of the dataset with the new column
   `extra.command_relabelled` (the original is not changed). Under a minute.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/relabel_command.py --input /workspace/datasets/sim_button_k400/lerobot --output /workspace/datasets/sim_button_k400_relabelled/lerobot --stiffness 400
```

**Works:** a table close to the cloud session's:

```
                          contact frames               free motion
                          RMSE N   label mm   R2      RMSE N   label mm   R2
measured (no correction)    6.37       15.9   -1.82      3.11        7.8   -0.01
linear                      0.79        2.0    0.96      0.41        1.0    0.98
encoder                     0.28        0.7    0.99      0.18        0.5    1.00
-> extra.command_relabelled written from the encoder model
```

`label mm` is how far the predicted command is from the true one. The encoder
trains on your GPU PC's torch, so its row may differ in the second decimal.

3. The training copy: its action becomes the predicted command.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/sim_button_k400_relabelled/lerobot --output /workspace/datasets/sim_button_k400_relabelled_cmd/lerobot --source extra.command_relabelled
```

**Works:** `Done: 20111 frames, 200 episodes.`

4. Train it with sheet 7's settings, in the background (about 50 min).

```bash
cd /workspace/team/anglica && nohup env SKIP_PREFLIGHT=1 IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500 DATASET=/workspace/datasets/sim_button_k400_relabelled_cmd/lerobot DATASET_NAME=sim_button_k400_relabelled_cmd OUT=/workspace/team/anglica/outputs/train/sim_dit_k400_relabelled_lr3e-4 ./train_multi_task_dit_server.sh --seed=1000 --policy.optimizer_lr=3e-4 > /dev/null 2>&1 &
```

To follow it (Ctrl-C stops only the watching):

```bash
tail -f /workspace/team/anglica/outputs/train/sim_dit_k400_relabelled_lr3e-4.log
```

**Works:** the log ends with `==> Finished.` and moves to
`outputs/train/sim_dit_k400_relabelled_lr3e-4/train.log`.

5. The open-loop check against the held-out demonstrations' TRUE command, the
   same yardstick as sheet 7's command model (0.41 held-out).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/check_policy_openloop.py --path outputs/train/sim_dit_k400_relabelled_lr3e-4/checkpoints/012570/pretrained_model --repo-id sim_button_k400_heldout_cmd --root /workspace/datasets/sim_button_k400_heldout_cmd/lerobot --episodes 0 1 2 3 4 2>&1 | grep "re-observe after\|verdict:"
```

6. The rollouts of the three models: measured, true command, predicted command.

```bash
cd /workspace/team/anglica && HF_HOME=/workspace/team/anglica/.home/.cache/huggingface python crisp_gym/crisp_gym/sim/button_rollout.py --checkpoint /workspace/team/anglica/outputs/train/sim_dit_k400_measured_lr3e-4/checkpoints/012570/pretrained_model --checkpoint /workspace/team/anglica/outputs/train/sim_dit_k400_command_lr3e-4/checkpoints/012570/pretrained_model --checkpoint /workspace/team/anglica/outputs/train/sim_dit_k400_relabelled_lr3e-4/checkpoints/012570/pretrained_model --out /workspace/team/anglica/outputs/sim_rollouts_k400_relabelled.json
```

**Works:** the third checkpoint's line reads `arm action = {'kind': 'command',
'column': 'extra.command_relabelled', ...}`, then the table with four rows. The
first two models are sampled anew, so expect about 0 % and 72 % again, not
exactly. If the predicted label is close to the true command's row, the
correction does its job here.

**Paste back:** the table of step 2, the two lines of step 5, and the table of
step 6.

**Result (2026-12-01, owner).** Open loop against the held-out demonstrations'
TRUE command: err/move 0.48 PARTIAL (the true-command model: 0.41). Rollouts,
50 setups of seed 2:

| | click | +slide | to click | push/need | peak F | artef |
|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % | 100 % | 2.63 s | 1.03 | 14.9 N | 0 |
| measured, 3e-4 | 0 % | 0 % | – | – | 1.3 N | 0 |
| true command, 3e-4 | 80 % | 78 % | 2.77 s | 1.29 | 14.9 N | 0 |
| **predicted command, 3e-4** | **72 %** | **72 %** | 2.53 s | 1.34 | 14.6 N | 0 |

The true-command checkpoint is sheet 7's: it clicked 72 % there and 80 % here,
the rollouts' sampling spread (about ±6 points at 50 rollouts). The predicted
label is within it, and far from the measured label's 0 %. The relabel table of
step 2 was not pasted; the cloud session's (same 200 demonstrations): 0.7 mm
from the true command on contact frames (encoder), 2.0 mm (linear), 15.9 mm (no
correction). HANDOFF §7.

---

## Sheet 9 · Hand-held demonstrations, labelled by a model taught on robot data (ROADMAP F8, step 1)

**Why.** Sheet 8 predicted the command for the same robot demonstrations it was
fitted on (cross-fitted). Real handheld data differs: a hand, not the robot's
controller, holds the fingertips, and nothing records the robot command. This
sheet makes that case in simulation. 200 new demonstrations (seed 4) with the
fingertips held by a stiff "hand", 2000 N/m instead of the robot's 400 N/m (a
truly rigid hand cannot press a rigid panel in a physics engine; owner's choice,
2026-12-01). Their recorded "command" is the hand's, wrong for the robot, and is
never read. The correction model is fitted on the ROBOT data (`sim_button_k400`)
and labels the hand-held data from its motion and skins. Then two DiTs are
trained on the hand-held data, one on its measured pose and one on the predicted
command, and rolled out on the ROBOT's 400 N/m controller beside sheet 7's
true-command model.

In a cloud session on the same seeds: the linear model's label was 2.9 mm from
what the true contact force asks of the robot (R² 0.90, contact frames); the
small encoder's 4.5 mm (R² 0.75), although it is the better one on held-out
robot episodes. A sum of the taxels plus the motion transfers best to data held
differently, so this sheet uses `--model linear`.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. The hand-held demonstrations (a few minutes).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/sim/button_dataset.py --root /workspace/datasets/sim_button_hand2000/lerobot --stiffness 2000 --episodes 200 --seed 4
```

**Works:** `Done: 200 episodes, ... frames, 0 skipped without a click, at 2000 N/m`
(14,631 frames in the cloud session).

3. Label them with the model fitted on the robot data.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/relabel_command.py --fit-on /workspace/datasets/sim_button_k400/lerobot --input /workspace/datasets/sim_button_hand2000/lerobot --output /workspace/datasets/sim_button_hand2000_relabelled/lerobot --stiffness 400 --model linear --true-force-key extra.contact_force
```

**Works:** two tables close to the cloud session's:

```
held-out episodes of .../sim_button_k400/lerobot (against its command):
                          contact frames               free motion
                          RMSE N   label mm   R2      RMSE N   label mm   R2
measured (no correction)    6.37       15.9   -1.82      3.11        7.8   -0.01
linear                      0.79        2.0    0.96      0.41        1.0    0.98
.../sim_button_hand2000/lerobot, labelled, against its true contact force (extra.contact_force; contact frames only):
                          contact frames               free motion
                          RMSE N   label mm   R2      RMSE N   label mm   R2
measured (no correction)    6.34       15.8   -2.06         -          -       -
linear                      1.16        2.9    0.90         -          -       -
-> extra.command_relabelled written from the linear model
```

4. The training copy of the labelled data.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/sim_button_hand2000_relabelled/lerobot --output /workspace/datasets/sim_button_hand2000_relabelled_cmd/lerobot --source extra.command_relabelled
```

5. Train both models, one after the other, in the background (about 1.5 h in
   all): the hand-held measured pose as recorded, then the predicted command.

```bash
cd /workspace/team/anglica && nohup sh -c 'SKIP_PREFLIGHT=1 IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500 DATASET=/workspace/datasets/sim_button_hand2000/lerobot DATASET_NAME=sim_button_hand2000 OUT=/workspace/team/anglica/outputs/train/sim_dit_hand2000_measured_lr3e-4 ./train_multi_task_dit_server.sh --seed=1000 --policy.optimizer_lr=3e-4; SKIP_PREFLIGHT=1 IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500 DATASET=/workspace/datasets/sim_button_hand2000_relabelled_cmd/lerobot DATASET_NAME=sim_button_hand2000_relabelled_cmd OUT=/workspace/team/anglica/outputs/train/sim_dit_hand2000_relabelled_lr3e-4 ./train_multi_task_dit_server.sh --seed=1000 --policy.optimizer_lr=3e-4' > /dev/null 2>&1 &
```

To follow them (the second log appears when the first run ends):

```bash
tail -f /workspace/team/anglica/outputs/train/sim_dit_hand2000_measured_lr3e-4.log
```

```bash
tail -f /workspace/team/anglica/outputs/train/sim_dit_hand2000_relabelled_lr3e-4.log
```

**Works:** each ends with `==> Finished.` The hand-held set has fewer frames,
so the 200-epoch checkpoint is near step 9145, not 12570; step 6 reads it
from each log.

6. Print the open-loop and rollout commands with each run's 200-epoch
   checkpoint.

```bash
cd /workspace/team/anglica && python -c "
import glob, re
def ckpt(run):
    out = '/workspace/team/anglica/outputs/train/' + run
    step = int(re.findall(r'target checkpoint at step (\d+)', open(out + '/train.log').read())[0])
    return [d for d in glob.glob(out + '/checkpoints/*') if d.split('/')[-1].isdigit() and int(d.split('/')[-1]) == step][0] + '/pretrained_model'
m, r = ckpt('sim_dit_hand2000_measured_lr3e-4'), ckpt('sim_dit_hand2000_relabelled_lr3e-4')
c = '/workspace/team/anglica/outputs/train/sim_dit_k400_command_lr3e-4/checkpoints/012570/pretrained_model'
print('python crisp_gym/crisp_gym/scripts/check_policy_openloop.py --path ' + r + ' --repo-id sim_button_k400_heldout_cmd --root /workspace/datasets/sim_button_k400_heldout_cmd/lerobot --episodes 0 1 2 3 4 2>&1 | grep -E \"re-observe after|verdict:\"')
print('HF_HOME=/workspace/team/anglica/.home/.cache/huggingface python crisp_gym/crisp_gym/sim/button_rollout.py --stiffness 400 --checkpoint ' + m + ' --checkpoint ' + r + ' --checkpoint ' + c + ' --out /workspace/team/anglica/outputs/sim_rollouts_hand2000.json')
"
```

**Works:** two lines; run each from `/workspace/team/anglica`.

7. The first printed line: the predicted-command model against the held-out
   ROBOT demonstrations' true command (sheet 7's true-command model: 0.41).

8. The second: the rollouts on the robot's 400 N/m controller. `--stiffness 400`
   is deliberate: the two hand-held checkpoints were trained on a 2000 N/m
   dataset, so each gets a `WARNING: ... was trained at 2000 N/m, not 400`.
   That is the experiment, not a mistake.

**Works:** a table with the demonstrator and three models. If the predicted
command, made from hand-held data the robot never produced, clicks close to the
true command (72–80 % in sheets 7 and 8) while the hand-held measured pose stays
near 0 %, the relabelling carries over to data held by something other than
the robot.

**Paste back:** the tables of step 3, the two lines of step 7, and the table
of step 8.

**Result (2026-12-05, owner).** Step 2's dataset was already there from an
earlier run, and complete (14,631 frames, 200 episodes); step 3's tables
matched the cloud session's to the last digit. The true-command reference model
of sheet 7 had been deleted, so step 6's helper was skipped and the rollout ran
with the two hand-held models only; the reference's earlier rows on the same 50
setups are 72 % (sheet 7) and 80 % (sheet 8). Open loop of the predicted-command
model against the held-out ROBOT demonstrations' true command: err/move 0.59
PARTIAL (true-command model 0.41). Rollouts on the robot's 400 N/m controller:

| | click | +slide | to click | push/need | peak F | artef |
|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % | 100 % | 2.63 s | 1.03 | 14.9 N | 0 |
| hand-held, measured pose | 0 % | 0 % | – | – | 2.1 N | 0 |
| **hand-held, predicted command** | **72 %** | **70 %** | 1.77 s | 1.28 | 14.6 N | 0 |
| (true command, sheets 7 and 8) | 72 %, 80 % | 66 %, 78 % | 2.5–2.8 s | 1.29–1.31 | | |

The hand-held demonstrations click sooner than the robot's (median 1.67 s
against 2.6 s, cloud session): the policy keeps the hand's timing and adds the
push the robot needs. The open-loop score is worse for the same reason: it is
measured against the ROBOT demonstrations' motion. HANDOFF §7.

---

## Sheet 10 · The measured-vs-command pair at 200 N/m (ROADMAP F7, step 4)

**Why.** Sheets 5–7 answered Q1 at 400 N/m: the command label clicks 72–80 %,
the measured pose 0 %. 200 N/m is the stiffness of the UR7e deploy config
(`control/ur_cartesian_impedance.yaml`), and there the gap is largest: a
15 N button needs the command 75 mm past the fingertips, and replaying the
measured pose pushes only 200 N/m × 2–4 mm of travel, 0.4–0.8 N. Sheet 4
already wrote the 200 N/m demonstrations (seed 0) and their command copy; this
sheet trains the pair with sheet 7's settings and rolls it out. The deploy step
limit (30 mm) applies to the step from one command to the next, not to the lead
over the fingertips, so the 75 mm lead can build up over a few frames.

1. Get the newest code, and check that sheet 4's 200 N/m datasets are there.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

```bash
ls -d /workspace/datasets/sim_button_k200/lerobot /workspace/datasets/sim_button_k200_cmd/lerobot
```

**Works:** both paths are listed. If one is missing, run sheet 4's command for
it (the dataset at `--stiffness 200 --seed 0`, then `swap_action_offline.py`).

2. Train both, one after the other, in the background (about 1.5–2 h).

```bash
cd /workspace/team/anglica && nohup sh -c 'SKIP_PREFLIGHT=1 IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500 DATASET=/workspace/datasets/sim_button_k200/lerobot DATASET_NAME=sim_button_k200 OUT=/workspace/team/anglica/outputs/train/sim_dit_k200_measured_lr3e-4 ./train_multi_task_dit_server.sh --seed=1000 --policy.optimizer_lr=3e-4; SKIP_PREFLIGHT=1 IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500 DATASET=/workspace/datasets/sim_button_k200_cmd/lerobot DATASET_NAME=sim_button_k200_cmd OUT=/workspace/team/anglica/outputs/train/sim_dit_k200_command_lr3e-4 ./train_multi_task_dit_server.sh --seed=1000 --policy.optimizer_lr=3e-4' > /dev/null 2>&1 &
```

```bash
tail -f /workspace/team/anglica/outputs/train/sim_dit_k200_measured_lr3e-4.log
```

```bash
tail -f /workspace/team/anglica/outputs/train/sim_dit_k200_command_lr3e-4.log
```

**Works:** each ends with `==> Finished.` The 200 N/m demonstrations have a
different frame count from the 400 N/m ones, so step 3 reads each run's
200-epoch checkpoint from its log.

3. Print the rollout command with both 200-epoch checkpoints, then run it.

```bash
cd /workspace/team/anglica && python -c "
import glob, re
def ckpt(run):
    out = '/workspace/team/anglica/outputs/train/' + run
    step = int(re.findall(r'target checkpoint at step (\d+)', open(out + '/train.log').read())[0])
    return [d for d in glob.glob(out + '/checkpoints/*') if d.split('/')[-1].isdigit() and int(d.split('/')[-1]) == step][0] + '/pretrained_model'
print('HF_HOME=/workspace/team/anglica/.home/.cache/huggingface python crisp_gym/crisp_gym/sim/button_rollout.py --stiffness 200 --checkpoint ' + ckpt('sim_dit_k200_measured_lr3e-4') + ' --checkpoint ' + ckpt('sim_dit_k200_command_lr3e-4') + ' --out /workspace/team/anglica/outputs/sim_rollouts_k200.json')
"
```

**Works:** one line starting `HF_HOME=`; run it from `/workspace/team/anglica`.
The table's demonstrator row is at 200 N/m now. At 400 N/m the pair read 0 %
and 72–80 %.

**Paste back:** the rollout table.

**Result (2026-12-05, owner).** Both runs reached their 200-epoch checkpoint at
step 16820 (the 200 N/m demonstrations are longer: about 26,900 frames).
Rollouts, 50 setups of seed 2, at 200 N/m:

| | click | +slide | to click | push/need | peak F | artef |
|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % | 100 % | 3.73 s | 1.01 | 14.8 N | 0 |
| measured, 3e-4 | **0 %** | 0 % | – | – | 0.7 N | 0 |
| command, 3e-4 | **68 %** | 62 % | 4.00 s | 1.21 | 14.6 N | 0 |

The measured model's largest push, 0.7 N, is what replaying the cap's travel
gives at this stiffness (200 N/m × 2–4 mm = 0.4–0.8 N; 1.3–2.1 N at 400 N/m).
The command label still clicks, within the rollouts' spread of 400 N/m's
72–80 %. HANDOFF §7.

---

## Sheet 11 · F8 at 200 N/m in simulation, and a first look at the real datasets

**Why.** Sheet 9 showed, at 400 N/m, that a correction model taught on robot
data turns hand-held demonstrations into a command label that presses. The
UR7e deploys at 200 N/m, and the label depends on the stiffness (the lead is
force ÷ K), so Part A repeats it at 200 N/m: the same hand-held demonstrations
(sheet 9), labelled by a model fitted on the 200 N/m robot demonstrations
(sheet 4), one DiT, rolled out at 200 N/m beside sheet 10's command model (68 %).
Part B is read-only: what the real Franka, UMI and UR datasets hold, to plan
the same on real data (ROADMAP F8 steps 2–3).

### Part A · Simulation

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. Label the hand-held demonstrations for a 200 N/m controller.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/relabel_command.py --fit-on /workspace/datasets/sim_button_k200/lerobot --input /workspace/datasets/sim_button_hand2000/lerobot --output /workspace/datasets/sim_button_hand2000_relabelled_k200/lerobot --stiffness 200 --model linear --true-force-key extra.contact_force
```

**Works:** tables close to the cloud session's:

```
held-out episodes of .../sim_button_k200/lerobot (against its command):
                          contact frames               free motion
                          RMSE N   label mm   R2      RMSE N   label mm   R2
measured (no correction)    6.17       30.8   -2.00      2.05       10.3   -0.02
linear                      0.58        2.9    0.97      0.36        1.8    0.97
.../sim_button_hand2000/lerobot, labelled, against its true contact force (extra.contact_force; contact frames only):
                          contact frames               free motion
                          RMSE N   label mm   R2      RMSE N   label mm   R2
measured (no correction)    6.34       31.7   -2.06         -          -       -
linear                      1.00        5.0    0.92         -          -       -
-> extra.command_relabelled written from the linear model
```

The force error is the same as at 400 N/m (1.0 N); in mm it is twice as much,
because each newton is twice the lead on a spring half as stiff.

3. The training copy.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/sim_button_hand2000_relabelled_k200/lerobot --output /workspace/datasets/sim_button_hand2000_relabelled_k200_cmd/lerobot --source extra.command_relabelled
```

**Works:** `Done: 14631 frames, 200 episodes.`

4. Train it in the background (about 45 min).

```bash
cd /workspace/team/anglica && nohup env SKIP_PREFLIGHT=1 IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500 DATASET=/workspace/datasets/sim_button_hand2000_relabelled_k200_cmd/lerobot DATASET_NAME=sim_button_hand2000_relabelled_k200_cmd OUT=/workspace/team/anglica/outputs/train/sim_dit_hand2000_relabelled_k200_lr3e-4 ./train_multi_task_dit_server.sh --seed=1000 --policy.optimizer_lr=3e-4 > /dev/null 2>&1 &
```

```bash
tail -f /workspace/team/anglica/outputs/train/sim_dit_hand2000_relabelled_k200_lr3e-4.log
```

**Works:** the log ends with `==> Finished.`

5. Print the rollout command (three models at 200 N/m: the hand-held measured
   pose of sheet 9, the new label, and sheet 10's command model as the
   reference), then run the printed line from `/workspace/team/anglica`.

```bash
cd /workspace/team/anglica && python -c "
import glob, re
def ckpt(run):
    out = '/workspace/team/anglica/outputs/train/' + run
    step = int(re.findall(r'target checkpoint at step (\d+)', open(out + '/train.log').read())[0])
    return [d for d in glob.glob(out + '/checkpoints/*') if d.split('/')[-1].isdigit() and int(d.split('/')[-1]) == step][0] + '/pretrained_model'
runs = ('sim_dit_hand2000_measured_lr3e-4', 'sim_dit_hand2000_relabelled_k200_lr3e-4', 'sim_dit_k200_command_lr3e-4')
print('HF_HOME=/workspace/team/anglica/.home/.cache/huggingface python crisp_gym/crisp_gym/sim/button_rollout.py --stiffness 200 ' + ' '.join('--checkpoint ' + ckpt(r) for r in runs) + ' --out /workspace/team/anglica/outputs/sim_rollouts_hand2000_k200.json')
"
```

**Works:** two `WARNING: ... was trained at 2000 N/m, not 200` lines (the
hand-held models: expected), then a table with the demonstrator and three
models. If the new label clicks close to sheet 10's command model (68 %), the
relabelling works at the UR7e's stiffness too.

### Part B · The real datasets (read-only)

6. Write a small inspection script, then run it. It reads only the first data
   file of each dataset and changes nothing.

```bash
cat > /workspace/team/anglica/inspect_real.py <<'PYEOF'
import glob, json, os
import numpy as np, pandas as pd
ROOT = "/workspace/datasets"
for name in ("franka_electricbox", "umi_electricbox", "ur_electricbox"):
    root = os.path.join(ROOT, name, "lerobot")
    print("==", name)
    if not os.path.isdir(root):
        print("   not there"); continue
    info = json.load(open(os.path.join(root, "meta", "info.json")))
    feats = info["features"]
    print("   episodes", info.get("total_episodes"), "frames", info.get("total_frames"), "fps", info.get("fps"))
    print("   columns:", ", ".join(f"{k}{list(v.get('shape', []))}" for k, v in feats.items() if not k.startswith("observation.images")))
    print("   cameras:", [k for k in feats if k.startswith("observation.images")])
    df = pd.read_parquet(sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))[0])
    def arr(k):
        return np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in df[k]])
    cart = arr("observation.state.cartesian") if "observation.state.cartesian" in df else None
    if cart is not None:
        print("   first pose rot6d:", np.round(cart[0, 3:9], 2).tolist())
    if "extra.target_cartesian" in df:
        tc = arr("extra.target_cartesian")
        if not np.abs(tc).max():
            print("   target_cartesian: all zero")
        elif cart is not None:
            gap = np.linalg.norm(tc[:, :3] - cart[:, :3], axis=1) * 1000
            print(f"   target_cartesian: median gap to the pose {np.median(gap):.1f} mm")
    for side in ("left", "right"):
        k = f"extra.tactile.{side}"
        if k in df:
            t = arr(k); s = t.sum(1)
            print(f"   {k}: {t.shape[1]} taxels, values {t.min():.3g}..{t.max():.3g}, row sum median {np.median(s):.3g}, 95th pct {np.percentile(s, 95):.3g}, NaN {np.isnan(t).mean():.1%}")
            if f"{k}.sync_valid" in df:
                print(f"   {k}.sync_valid: {np.asarray(df[k + '.sync_valid'].tolist(), dtype=float).mean():.1%} of frames")
    raw = os.path.join(root, "tactile_raw")
    if os.path.isdir(raw):
        files = sorted(os.listdir(raw))
        print(f"   tactile_raw: {len(files)} entries, e.g. {files[:3]}")
PYEOF
```

```bash
cd /workspace/team/anglica && python inspect_real.py
```

**Works:** one block per dataset: episodes and frames, the columns and
cameras, the first pose's orientation, whether `extra.target_cartesian` holds a
command or zeros, and, for each skin, its value range, typical summed reading
and the share of frames whose stamp synchronised. `not there` for a dataset you
do not have.

**Paste back:** the tables of step 2, the rollout table of step 5, and the
whole output of step 6.

**Result (2026-12-06, owner).** Part A, at 200 N/m, 50 setups of seed 2:

| | click | +slide | to click | push/need | peak F | artef |
|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % | 100 % | 3.73 s | 1.01 | 14.8 N | 0 |
| hand-held, measured pose | 0 % | 0 % | – | – | 4.1 N | 0 |
| **hand-held, relabelled for 200 N/m** | **74 %** | **74 %** | 1.73 s | 1.40 | 17.4 N | 0 |
| robot, true command (sheet 10: 68 %) | 58 % | 54 % | 3.60 s | 1.30 | 14.5 N | 0 |

The relabelling works at the UR7e's stiffness: at least as many clicks as the
true command (whose two runs, 68 % and 58 %, show the rollouts' spread). It
pushes harder than needed (1.40) and keeps the hand-held demonstrations' faster
timing. Step 2's tables were not pasted. Part B's output is in the chat of
2026-12-06; it goes into HANDOFF §7 once the owner has confirmed what it shows
(sensor scales, a re-recorded franka_electricbox).

---

## Sheet 12 · The real datasets, compared before F8 on real data (read-only)

**Why.** Simulation says a correction model taught on robot data can relabel
handheld data (sheets 8–11). Before fitting one on the real Franka / UR data and
applying it to the UMI data, the recordings have to be comparable. The owner:
the skins on the Franka and the UMI device are the same; the trajectories and
the readings differ because one is teleoperated and the other handheld. Sheet
11's first look took percentiles over ALL frames, which mostly measure how
often a skin touches. `inspect_tactile.py` describes the readings on contact
frames only, the contacts themselves, readings with the gripper closed
(self-contact), the approach direction in the TCP frame (do both kinds of
recording mean the same by the TCP axes?), and, for the robot data, how the
command gap grows with the reading. It changes nothing.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. The report of the three datasets (well under a minute).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/inspect_tactile.py /workspace/datasets/franka_electricbox/lerobot /workspace/datasets/umi_electricbox/lerobot /workspace/datasets/ur_electricbox/lerobot --json /workspace/team/anglica/outputs/tactile_report.json
```

**Works:** one block per dataset, e.g. (a simulated robot set, cloud session):

```
== k400: 200 episodes, 20111 frames, 15 fps
   left skin: reads on 59.0% of frames; 0 dead taxels
      summed reading on contact frames: median 1.84 (10-90%: 0.652-5.31, max 25.8)
      taxels lit on contact frames: median 17 (10-90%: 8-72, max 72)
      share of its readings with the gripper closed: -
   ...
   contacts: 410 (2.0 per episode), lasting median 1.8 s (10-90%: 1.27-2.93, max 4.6)
   TCP speed: median 17.2 mm/s (...); on contact frames median 3.54 mm/s (...)
   approach before contact, TCP frame: (+0.01, -0.01, +1.00), consistency 0.87, n 410
   command gap on contact frames: median 11.6 mm (...)
   command gap on free frames:    median 6.24 mm (...)
   gap direction on contact, TCP frame: (+0.01, -0.01, +1.00), consistency 0.87, n 11882
   rank correlation, summed reading vs gap (contact frames): +0.96
```

The UMI block says `command: none`. The JSON keeps every number.

**Paste back:** the whole output of step 2.

**Result (2026-12-06, owner).** Contact frames only, unless said otherwise:

| | franka_electricbox | umi_electricbox | ur_electricbox |
|---|---|---|---|
| episodes / frames | 100 / 50,125 | 217 / 100,181 | 10 / 2,778 |
| skins read on (left / right) | 17.7 % / 9.4 % of frames | 8.6 % / 3.5 % | 12.2 % / 7.2 % |
| summed reading, median (left / right) | 60 / 1,220 | 61 / 5,100 | 3,240 / 3,190 |
| taxels lit, median (left / right) | 1 / 3 | 2 / 8 | 14 / 11.5 |
| dead taxels (left / right, of 72) | 17 / 12 | 36 / 35 | 18 / 26 |
| readings with the gripper closed (left / right) | 88.9 % / 100 % | 88.9 % / 88.8 % | – (gripper column constant) |
| contacts per episode, median length | 7.1, 0.33 s | 4.0, 0.27 s | 3.9, 0.20 s |
| TCP speed, median (all / contact frames) | 40.7 / 36.4 mm/s | 46.4 / 14.8 mm/s | 17.5 / 12.6 mm/s |
| approach before contact, TCP frame (consistency) | none common (0.07) | +z (0.48) | mostly +z (0.44) |
| command gap, contact / free, median | 30.1 / 24.0 mm | – | 24.2 / 13.5 mm |
| gap direction on contact, TCP frame (consistency) | mostly −z (0.28) | – | +z (0.69) |
| rank correlation, reading vs gap | +0.19 | – | +0.39 |

The simulated robot set, for comparison: whole pads lit over 1–2 s presses,
approach +z (0.87), rank correlation +0.96. On the real robots the reading
tracks the command gap only weakly, readings are short and few-taxel, and most
come with the gripper closed. HANDOFF §7.

---

## Sheet 13 · The Franka skins against the force the arm feels (read-only)

**Why.** Sheet 12: on `franka_electricbox` the skins read in short, few-taxel
bursts, mostly with the gripper closed, and their reading tracks the command
gap only weakly (+0.19). That could be self-contact (F9), or skins that do feel
the contacts while the command gap is mostly something else (teleoperation lag).
The Franka records its joint torques, which give the contact force at the TCP
independently of the skins (the audit's step C, each episode's resting torque
removed). This sheet compares the two, frame by frame. The owner: the skins sit
at the fingertips, and only their front touches in these tasks.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. The report of the Franka dataset, now with the force section (well under a
   minute).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/inspect_tactile.py /workspace/datasets/franka_electricbox/lerobot --json /workspace/team/anglica/outputs/tactile_force_report.json
```

**Works:** the block of sheet 12, ending in a new section (a synthetic test set,
cloud session):

```
   force from the joint torques (FR3; TCP rigid on the flange within 0.00 mm): the arm feels contact on 15.0% of frames
      skin and arm both: 15.0% of frames; arm only: 0.0%; skin only: 4.2%
      skin-only readings with the gripper closed: 100.0%
      force where both feel contact: median 23 N (10-90%: 10.8-35.2, max 36)
      force where neither does: median 0 N (10-90%: 0-0, max 0)
      rank correlation of the reading, where both feel contact: with the force +1.00, with the push along TCP z +1.00
         gripper open +1.00, gripper closed -
```

How to read it:
- `skin only` large, and mostly with the gripper closed: readings the arm does
  not feel, i.e. self-contact or touches too light for the joints. They would
  have to be masked before fitting the correction model.
- `arm only` large: contacts that do not reach the fingertips (the gripper body
  or the outside of the fingers takes the load).
- the rank correlation with the force, where both feel contact: clearly
  positive means the skins do measure the contact force there, and the weak
  link to the command gap (sheet 12) is the gap's fault, not the skins'.
  `TCP rigid on the flange` above 5 mm, or `none (...)` instead of the
  section, means the kinematics did not fit this recording: paste it anyway.

**Paste back:** the whole output of step 2.

**Result (2026-12-06, owner).** The kinematics fit (TCP rigid on the flange
within 0.68 mm). The arm feels contact on 11.9 % of frames. Skin and arm both:
7.5 % of frames; arm only: 4.4 %; skin only: 13.0 %, 84.9 % of it with the
gripper closed. Force where both feel contact: median 14.5 N (10–90 %: 7–29.5);
where neither does: median 4.2 N (the torque estimate's floor in free motion).
Where both feel contact the reading rises only weakly with the force (+0.38) and
runs AGAINST the push along TCP z (−0.33); every such frame has the gripper
closed (gripper open: too few frames to rank). Read: in this task the skins
measure the grip on a held object, not the push or pull the arm exerts, and
63 % of their readings carry no load at all. HANDOFF §7.

---

## Sheet 14 · Do the Franka skins carry the load? Held-out scores (read-only)

**Why.** Sheet 13: on `franka_electricbox` the SUMMED reading tracks the force
the arm feels only weakly (+0.38), and 63 % of the readings carry no load. The
pattern over the 72 taxels might still carry it (a pull shears an object
against the pads and shifts where they press). This fits, cross-fitted by
episode, four models that predict the push at the TCP from the joint torques:
the motion alone, plus each skin's sum, plus the grids through a small
convolution (the real skins: 8 rows × 9 columns, taxels 1–9 on the first row,
10–18 on the second, row-major as stored; `--tactile-shape 8 9`), plus the raw
taxels with no layout. Each is scored on held-out episodes. Readings on a log
scale.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. The scores (a few minutes: the two encoders train on the CPU).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/score_tactile_force.py /workspace/datasets/franka_electricbox/lerobot --tactile-shape 8 9 --json /workspace/team/anglica/outputs/tactile_force_scores.json
```

**Works:** a header with the share of each kind of frame (sheet 13: both 7.5 %,
skin only 13.0 %, arm only 4.4 %), then one row per model.

How to read it:
- `both: R2` is the question. `motion` is the baseline (the arm's lag and
  dynamics, no skins). If `encoder` or `taxels` is clearly above it (by 0.2 or
  more), the pattern on the skins carries the load. If `linear` is as good as
  them, the sum is enough; if none rises above `motion`, the skins do not
  carry it in this task.
- `skin only: mean |pred| / |true|`: on readings with no load, a usable model
  predicts little (the true value is the torque estimate's floor, ~4 N).
- `arm only`: contacts the skins never see; only the motion can help there.

**Paste back:** the whole output of step 2.

**Result (2026-12-07, owner).** `franka_electricbox`, 50,125 frames (none near
a singularity), held-out episodes (2-fold), readings log1p, grid 8 × 9. Of all
frames: both 7.5 %, skin only 13.0 %, arm only 4.4 %, neither 75.0 %.

| model | both: R² | RMSE N | skin only: mean \|pred\| / \|true\| N | arm only: R² | RMSE N | neither: RMSE N |
|---|---|---|---|---|---|---|
| motion | −0.15 | 16.82 | 2.87 / 4.29 | 0.03 | 10.91 | 3.90 |
| linear (sums) | 0.10 | 14.89 | 3.37 / 4.29 | −0.01 | 11.13 | 3.76 |
| encoder (8 × 9 grid) | 0.60 | 9.94 | 3.99 / 4.29 | 0.14 | 10.26 | 3.27 |
| taxels (no layout) | 0.58 | 10.12 | 4.00 / 4.29 | 0.15 | 10.21 | 3.25 |

Read: where skin and arm both feel contact, the PATTERN over the taxels
predicts the arm's force on held-out episodes (R² 0.60, 9.9 N RMSE; the force
there has a median of 14.5 N, sheet 13); the summed reading barely does (0.10)
and the motion alone not at all (−0.15). The layout adds little (grid 0.60, raw
taxels 0.58). On readings with no load the encoders predict the torque
estimate's floor (4.0 against 4.3 N), not a phantom load. Caveat, not yet
separated: the encoders also treat the motion non-linearly, and they beat
`motion` where the skins read nothing too (arm only 0.14 against 0.03; neither
3.27 against 3.90 N). A control with the skins zeroed in the same network
tells how much of the 0.60 is the skins. HANDOFF §7.

---

## Sheet 15 · Franka and UMI skins side by side; the control for sheet 14 (read-only)

**Why.** Sheet 14: the pattern over the taxels predicts the Franka arm's force
on held-out episodes (R² 0.60 against −0.15 for the motion alone), but the
encoder also treats the motion non-linearly. Part A runs the same network with
the skins blanked (`motion_net`), so the share of the 0.60 that is the skins
shows. Part B puts the UMI's skins beside the Franka's: a model fitted on the
Franka labels UMI data only if the two read alike. Sheet 12 found the UMI's
right skin reading about 4× harder on contact (median 5,100 against 1,220),
with more taxels lit (8 against 3). The skins are separate units of the same
model (owner), so part of that may be calibration.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. Part A, the control (a few minutes).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/score_tactile_force.py /workspace/datasets/franka_electricbox/lerobot --models motion_net --tactile-shape 8 9
```

**Works:** the same header as sheet 14 and one row, `motion_net`. The folds and
seed are sheet 14's, so its rows compare directly (encoder 0.60, motion
−0.15). Read: `motion_net` near −0.15 to 0.2 on `both` means the 0.60 is the
skins; near 0.60 means it was the motion.

3. Part B, the comparison (several minutes: it reads 150,000 frames and trains
the encoder twice on the CPU).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/compare_tactile.py /workspace/datasets/franka_electricbox/lerobot /workspace/datasets/umi_electricbox/lerobot --tactile-shape 8 9 --json /workspace/team/anglica/outputs/tactile_compare.json --html /workspace/team/anglica/outputs/tactile_compare.html
```

**Works:** a text summary (one row per skin with the ratio split, taxels that
never read, contacts, the gripper, the classifier, the encoder), then two
`wrote` lines. The page opens in a browser on the GPU PC from
`outputs/tactile_compare.html`.

4. The summary, to paste back (about 10 KB on one line; lines the terminal
breaks are fine).

```bash
cat /workspace/team/anglica/outputs/tactile_compare.json
```

**Paste back:** the output of step 2, the text of step 3 and the whole output
of step 4. The page is published as an artifact from it.

How to read part B:
- The ratio row: UMI ÷ Franka. On average (geometric means) summed = taxels
  lit × reading per lit taxel, so the "4×" splits exactly. A unit that reads
  more for the same press shows mostly in "per lit taxel"; a larger or firmer
  contact patch in "taxels lit".
- The classifier (balanced accuracy, 0.5 = alike): `where` (which taxels are
  lit) high means the two press different parts of the pad; `pattern_level_matched`
  below `pattern` means part of the difference is the level, which a scale
  factor can fix.
- The encoder: if the UMI's predicted force is far above the Franka's measured
  force and the level-matched one is close to it, the UMI readings need scaling
  before they are relabelled.

**Result, part B (2026-12-07, owner; the page was published as an artifact from
the pasted summary).** `franka_electricbox` (100 episodes, 50,125 frames) against
`umi_electricbox` (217, 100,181). On each skin's contact frames:

| | Franka | UMI | UMI ÷ Franka |
|---|---|---|---|
| left: frames read / summed median | 17.7 % / 60 | 8.6 % / 61 | 1.02 (taxels lit 1.49 × per lit taxel 0.62) |
| right: frames read / summed median | 9.4 % / 1,220 | 3.5 % / 5,105 | 4.18 (taxels lit 1.86 × per lit taxel 1.74; geometric means 3.24) |
| right: summed 10 % / 90 % | 39 / 17,700 | 334 / 16,900 | |
| right: per lit taxel 10 % / 90 % | 34 / 1,290 | 173 / 1,106 | |
| taxels that never read (left / right) | 17 / 12 | 36 / 35 | |
| contacts per episode, median duration | 7.1, 0.33 s | 4.0, 0.27 s | |
| TCP speed in contact, median | 36 mm/s | 15 mm/s | |
| gripper closed, all frames | 86 % | 86 % | |

Read:
- The 4× is the right skin only, and it is not a unit reading higher across the
  board: the top ends match (90th percentile 17,700 against 16,900 summed,
  1,290 against 1,106 per lit taxel), and what the UMI lacks is the Franka's
  light touches (10th percentile 39 against 334). The UMI's right skin is
  pressed firmer and over more taxels. An inference: a uniform gain would move
  the top as well.
- They press different parts of the pads. A linear classifier tells them apart
  on 98 % of contact frames from which taxels are lit alone (97 % full pattern,
  95 % level matched), but only at chance from the sums (49 %). The UMI's right
  skin presses its front rows (taxels 1–3 lit on 41–82 % of its contact frames,
  on the Franka at most 3 %); its rows 5–8 never read.
- A few taxels read often and low: Franka left taxel 50 (row 6, column 5) on
  93 % of that skin's contact frames, median 38, and 58 % of those frames light
  one taxel only; Franka right taxel 64 on 57 % (median 66); UMI left taxel 56 on
  65 % (median 47). Noise or a constant touch; they inflate the Franka's left
  contact share.
- A typical right-skin press: Franka median ~340 at onset, gone by ~0.6 s; UMI
  median 550, rising to 2,500–3,200 over 0.3–0.5 s and held to ~0.8 s.
- The gripper is closed on 86 % of all frames in both, so here it does not
  separate a grip from a push.
- The encoder fitted on the Franka's arm force predicts a median 5.5 N on the
  UMI's contacts (90 %: 14.4; level matched 5.8 / 15.1), in the Franka's range
  (measured 5.8 / 18.7, its held-out prediction 4.9 / 17.3). But the UMI's
  patterns are ones the model has not seen, and nothing measures the force on
  the UMI: these predictions cannot be checked. So before the F8 model labels
  UMI data, the robot data must touch the pads where the UMI does: the same
  task with the same grasp on both devices, then this comparison again.

**Result, part A:** not pasted yet. Sheet 23 Part A has the same control for the
command's push (2026-12-31): 0.53 without the skins, 0.71 with them.

---

## Sheet 16 · The button press on the Franka and the UMI: record, compare, relabel (ROADMAP F8, step 2)

**Why.** Sheet 15: in the electrical-box task the two devices press different
parts of the pads (told apart on 98 % of contact frames from which taxels are
lit), and most of the Franka's skin readings come with no load the arm feels
(sheet 13). A model fitted there would label UMI data from patterns it
never saw. The button press is the task the simulation tested (sheets 8–11):
the press goes into the fingertip skins, and hand-held data relabelled by a
model fitted on robot data trained a policy that clicked 72–74 %. This sheet
records that task on both devices the same way, checks on a pilot that the two
skins now read alike and carry the load, records the full sets, then writes
the UMI data's command label. Training and robot rollouts are the next sheet.

Datasets (rename if you prefer, and paste the names back):
`/workspace/datasets/franka_button_pilot/lerobot`,
`/workspace/datasets/umi_button_pilot/lerobot`, then
`/workspace/datasets/franka_button/lerobot`,
`/workspace/datasets/umi_button/lerobot`.

### Part A · Recording protocol (owner, with your own recording tools)

The skins are recorded by the tools that wrote `franka_electricbox` and
`umi_electricbox`, not by this repository (HANDOFF §7). Keep everything below
the same on both devices; the point is that the robot data touches the pads
where the UMI data does.

- **The button.** The same button on the same panel for both devices, one
  that needs a firm press and clicks.
- **The grasp.** The gripper closed on both devices, as in the electrical-box
  data. Closed, the two skins do not touch each other (owner, 2026-12-10), so
  what they read comes from the button.
- **The contact.** Press with the same part of the fingertips on both devices,
  the part where the skin is, so the press goes into the skins (as in the
  simulation, where the fingertip skins press the button). In sheet 15 the
  UMI's right skin pressed its front rows (taxels 1–3) and the Franka's did not.
- **The motion.** Approach straight along the TCP's +z (the fingertips point at
  the button), press until it clicks, hold about half a second, lift clear. One
  press per episode.
- **The spread.** Move the panel (or the start pose) between episodes so the
  button is not always in the same place, with the same spread on both devices.
- **The Franka.** Cartesian teleoperation at the controller gains the policy
  will be deployed with; write them down (the stiffness enters Part D; the
  bring-up gains were 400 N/m / 30 Nm/rad). Columns as `franka_electricbox`:
  `observation.state.cartesian`, `observation.state.gripper`,
  `extra.target_cartesian`, `extra.joints`, `extra.ext_torque`,
  `extra.tactile.left/right`.
- **The UMI.** Columns as `umi_electricbox`. Its TCP frame must be the
  Franka's: z through the fingertips, y along the jaw axis (HANDOFF §1.4). The
  pilot checks it.
- **Both.** 15 fps, as the electrical-box data.
- **How many.** A pilot of 20 episodes per device first (Part B). Then 100 per
  device, or more on the UMI (Part C).

### Part B · The pilot checks (GPU PC, read-only)

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. Each pilot's skins and motion, and on the Franka the force the arm feels
(a minute).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/inspect_tactile.py /workspace/datasets/franka_button_pilot/lerobot /workspace/datasets/umi_button_pilot/lerobot --json /workspace/team/anglica/outputs/button_pilot_report.json
```

**Works:** one block per dataset, as in sheet 12; the Franka's block ends with
the force from the joint torques, as in sheet 13.

How to read it (guides, not hard limits):
- Franka, `skin and arm both` should now be the largest of the three shares
  (electrical box: both 7.5 %, skin only 13.0 %, arm only 4.4 %), and the rank
  correlation of the reading with the force clearly positive, about +0.6 or
  more (electrical box +0.38). If it is not, the press is not going into the
  skins: change the contact (Part A) before recording more.
- Both: `approach before contact` mostly along +z, and about one contact per
  episode.
- Franka: `gap direction on contact` along +z (the command leads into the
  button).

3. The two pilots side by side (a few minutes).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/compare_tactile.py /workspace/datasets/franka_button_pilot/lerobot /workspace/datasets/umi_button_pilot/lerobot --tactile-shape 8 9 --json /workspace/team/anglica/outputs/button_pilot_compare.json --html /workspace/team/anglica/outputs/button_pilot_compare.html
```

4. The summary, to paste back (one line; lines the terminal breaks are fine).

```bash
cat /workspace/team/anglica/outputs/button_pilot_compare.json
```

How to read steps 3–4 (the page is published from the pasted summary, as in
sheet 15):
- `where` (balanced accuracy from which taxels are lit) well below the
  electrical box's 0.98: about 0.7 or less means the two devices now press the
  same parts of the pads. Above 0.9 they still do not: look at the maps on the
  page, adjust the grasp, record the pilot again.
- The ratio rows: if `taxels lit` is near 1× but `per lit taxel` is far from it
  (2× or more), the two units read the same press differently and the UMI
  readings need scaling before Part D (see the note there).
- The encoder transfer: the UMI's predicted force should sit in the Franka's
  measured range.

5. Does the pattern carry the load on the Franka pilot? (a few minutes; with 20
episodes the scores are rough.)

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/score_tactile_force.py /workspace/datasets/franka_button_pilot/lerobot --models motion motion_net linear encoder --tactile-shape 8 9
```

How to read it: `both: R2` of `encoder` clearly above `motion_net` (the same
network with the skins blanked) means the skins carry the press. Here `linear`
(the summed readings) may do well too, unlike the electrical box (0.10): in a
press the load goes into the skins.

**Paste back:** the output of step 2, the text of step 3, the whole output of
step 4 and the output of step 5. Record the full sets (Part C) once steps 2 and
3 look as described, or paste anyway and we adjust the protocol.

**Result:** not run yet.

### Part C · The full recording

Record 100 episodes per device (more on the UMI if it is quick) with the
pilot's protocol unchanged. Then run steps 2–5 of Part B again on
`franka_button` and `umi_button` (the same commands with `_pilot` removed from
the dataset names, and `button_report.json`, `button_compare.json`,
`button_compare.html` as the output names).

**Paste back:** the same four outputs.

**Result:** not run yet.

### Part D · The UMI data's command label (after Part C)

The model is fitted on the Franka set, whose command is known, and labels the
UMI set, whose command it never reads (`--fit-on`, as sheet 9 did in
simulation). The label is the measured pose plus the predicted push divided by
the stiffness, so with the same `--stiffness` for fit and label it is the
command the Franka would have been sent at its recorded gains, whatever its
delivered stiffness (HANDOFF §7: 150–280 N/m at 400 N/m gains). The newtons in
the table are that stiffness × the command gap, not the arm's force.

Before running it, two changes to `relabel_command.py` may be needed, decided
from Part C's results: it reads the RAW readings (sheets 14–15 used log1p; the
real readings span 39 to 17,700 per contact), and it has no scale for a skin
unit that reads differently. Neither is built yet. The commands below are
today's flags.

1. Fit on the Franka set, label a copy of the UMI set (several minutes: both
models are cross-fitted on the CPU to choose, then the chosen one is fitted on
all of it). Replace 400 by the Franka's translational stiffness from Part A.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/relabel_command.py --fit-on /workspace/datasets/franka_button/lerobot --input /workspace/datasets/umi_button/lerobot --output /workspace/datasets/umi_button_relabelled/lerobot --stiffness 400 --model best --tactile-shape 8 9
```

**Works:** a table of the Franka set's held-out episodes (no correction,
linear, encoder; contact frames and free motion), then `-> extra.command_relabelled
written from the ... model` and `Done:`. The UMI set is unchanged; the copy has
the new column and `meta/command_relabel.json`.

How to read it: on contact frames, the chosen model's `label mm` well below the
`measured (no correction)` row means it recovers the command on Franka episodes
it did not see. In simulation: 0.7–2.0 mm against 15.9 mm with no correction.
On data held differently from the robot the linear model transferred better
than the encoder (sheet 9), so if `best` picks the encoder by a small margin,
say so: we may write a linear copy as well.

2. How far the UMI's label leads its measured pose, on contact and free frames.

```bash
cd /workspace/team/anglica && python -c "import glob, numpy as np, pandas as pd; k = ['observation.state.cartesian', 'extra.command_relabelled', 'extra.tactile.left', 'extra.tactile.right']; df = pd.concat(pd.read_parquet(f, columns=k) for f in sorted(glob.glob('/workspace/datasets/umi_button_relabelled/lerobot/data/*/*.parquet'))); s = lambda c: np.stack(df[c].to_numpy()); lead = 1000 * np.linalg.norm(s(k[1])[:, :3] - s(k[0])[:, :3], axis=1); on = (s(k[2]).clip(0).sum(1) + s(k[3]).clip(0).sum(1)) > 0; [print(n, int(m.sum()), 'frames, lead mm at 50/90/99 %:', np.percentile(lead[m], [50, 90, 99]).round(1)) for n, m in (('contact', on), ('free', ~on))]"
```

**Works:** two lines. Compare the contact line with the Franka's own
`command gap on contact frames` (Part C, step 2): of the same order means the
UMI label asks for the push the Franka's command asked for.

3. The training copy: the relabelled command as the action's arm part.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/umi_button_relabelled/lerobot --output /workspace/datasets/umi_button_relabelled_cmd/lerobot --source extra.command_relabelled
```

**Works:** it ends with `Done: N frames, M episodes. New dataset: ...`; the
action's arm part is now `extra.command_relabelled`, the gripper part
unchanged.

**Paste back:** the output of steps 1–3.

**Result:** not run yet.

---

## Sheet 17 · Watch the button press: a video, or a MuJoCo window at the PC (ROADMAP F7)

**Why.** Sheets 6 and 7 count clicks; this shows them.
`crisp_gym/sim/button_view.py` plays one setup at a time: the scripted
demonstrator first, then each `--checkpoint` on the same button. They are
stepped by the same code as the numbers (the demonstrator as `button_task.py`
steps it, a model as `button_rollout.py` steps it, through the deploy worker),
and the terminal prints each playback's click, push/need and slide as sheet 6
scores them. With `--video FILE` it draws on the GPU without a screen and
writes every playback into one video file; without it, it opens a live window,
which needs a screen. A diffusion model samples its actions, so the same setup
can end differently from one run to the next: a playback is an example, sheet
6's table is the measure.

**The machine.** The new GPU PC (from 2026-12-12; the old one and its
`/workspace/team/anglica` are gone). Repository `~/workspace/crisp_gym`; the
environment `~/.venvs/lerobot` (Python 3.12, lerobot 0.6.1 from the clone in
`~/workspace/lerobot`, torch 2.11 with CUDA 13.0, mujoco 4.1; the RTX 5070 Ti is
`sm_120`, which this torch supports); datasets in `~/workspace/datasets`;
training runs in `~/workspace/output/train`; the DiT launcher copied to
`~/workspace/`, its CLIP cache in `~/workspace/.home`. Sheet 7's pair was
retrained there with sheet 4's and sheet 7's commands at these paths; see the
result.

In the picture: the blue fingertips; the red button cap, which turns **green**
when it clicks; the see-through panel; the **green ball**, the command (where
the spring pulls the fingertips: in a press it sinks below the panel's top,
and that gap is the push); the **yellow balls**, the rest of the model's
current action chunk; the **red arrow**, the contact force (2 mm per N). Top
left: who plays, the time, the phase or chunk, the push against what the
button needs, the button's depth.

1. Get the newest code.

```bash
cd ~/workspace/crisp_gym && git pull && git log --oneline -1
```

2. The video: the demonstrator, the measured model and the command model on
   three buttons. Any terminal works, an ssh login included.

```bash
cd ~/workspace && HF_HOME=$HOME/workspace/.home/.cache/huggingface ~/.venvs/lerobot/bin/python crisp_gym/crisp_gym/sim/button_view.py --checkpoint output/train/sim_dit_k400_measured_lr3e-4/checkpoints/012570/pretrained_model --checkpoint output/train/sim_dit_k400_command_lr3e-4/checkpoints/012570/pretrained_model --setup 0 --count 3 --video output/videos/k400_setups0-2.webm
```

**Works:** per setup a line `setup N of seed 2, 400 N/m: button needs ... N`
and three playback lines, then `wrote output/videos/k400_setups0-2.webm: ... s
of video`, in about a minute. Messages from torchcodec about FFmpeg versions
are expected (this PC has FFmpeg 6; the simulated data has no video). Open the
file in VS Code with `code ~/workspace/output/videos/k400_setups0-2.webm`.
`.webm` (VP9) because VS Code's player cannot decode H.264; an `.mp4` plays in
a browser or a desktop player. `--setup N` picks another button, `--slowdown
3` plays three times slower, `--video-size 1920x1080` makes it larger.

3. The live window, only in a desktop session at the PC's own screen, in a
   terminal there, as the user who runs it.

```bash
~/.venvs/lerobot/bin/python ~/workspace/crisp_gym/crisp_gym/sim/button_view.py --stiffness 400 --slowdown 3
```

**Works:** a window in which the demonstrator presses, the cap turns green, and
the fingertips slide beside it; the terminal prints the result line. Space
pauses, the mouse moves the camera, closing the window stops.
**Does not work:**
- `no screen (DISPLAY is not set)`: the terminal is an ssh login. Use step 2.
- The window opens but nothing plays, and no result line comes: the screen is
  locked or switched off, and a window there does not draw (seen 2026-12-12
  on another user's locked desktop). Unlock it, or use step 2.

The window also shows MuJoCo's own drawing of the skins, a tall red bar over
every taxel in contact; it cannot be turned off there. The video leaves it out.

4. The same on the FR3 and the Franka Hand under the impedance controller
   (`crisp_gym/sim/fr3_button_task.py`) instead of the ideal spring: add
   `--robot fr3` to step 2 or step 3, and count the clicks with sheet 6's
   rollouts. Needs MuJoCo Menagerie in `~/workspace/mujoco_menagerie` (on this
   PC already; elsewhere the sparse clone in that file's docstring).

```bash
cd ~/workspace && ~/.venvs/lerobot/bin/python crisp_gym/crisp_gym/sim/button_view.py --robot fr3 --stiffness 400 --count 3 --video output/videos/fr3_k400_setups0-2.webm
cd ~/workspace && HF_HOME=$HOME/workspace/.home/.cache/huggingface ~/.venvs/lerobot/bin/python crisp_gym/crisp_gym/sim/button_rollout.py --robot fr3 --checkpoint output/train/sim_dit_k400_measured_lr3e-4/checkpoints/012570/pretrained_model --checkpoint output/train/sim_dit_k400_command_lr3e-4/checkpoints/012570/pretrained_model --out output/sim_rollouts_k400_fr3.json
```

**Works:** the setup lines read `setup N of seed 2, FR3, 400 N/m`; the
rollouts end with the table under `50 setups (seed 2), FR3, 400 N/m, 20 s
each` and `wrote output/sim_rollouts_k400_fr3.json`, in about 3 minutes.
**Does not work:** `MuJoCo Menagerie not found`: clone it as the message says,
or set `MUJOCO_MENAGERIE` to where it is.

**Paste back:** the terminal lines of step 2 (`setup`, the playback lines and
`wrote`) and what the video showed; for step 4, the rollout table.

**Result (2026-12-12, the assistant on the new GPU PC; before commit).**
- Sheet 4's dataset at 400 N/m (seed 0) came out the same: 200 episodes,
  20,111 frames, 0 skipped. The command copy as in sheet 4.
- Sheet 7's pair retrained (`IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500`,
  learning rate 3e-4, seed 1000): 41 min each at 7.5 steps/s, the same
  checkpoint steps (target 012570). Last loss lines: command 0.004, measured
  0.002 (step 17598).
- Sheet 6's rollouts on these checkpoints, 50 setups of seed 2:

| | click | +slide | to click | push/need | peak F | artef |
|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % | 100 % | 2.63 s | 1.03 | 14.9 N | 0 |
| measured, 3e-4 | **0 %** | 0 % | – | – | 1.2 N | 0 |
| command, 3e-4 | **70 %** | 68 % | 2.60 s | 1.19 | 14.4 N | 0 |

  Sheet 7 read 0 % and 72 % / 66 %: the new PC reproduces the answer.
- Step 2's video, setups 0–2 (11.0, 5.4 and 11.9 N buttons), kept as
  `~/workspace/output/videos/k400_setups0-2.webm`: the demonstrator clicks all
  three; the measured model clicks none and never pushes more than 1.1 N; the
  command model misses the 11.0 N button (9.2 N at most), clicks the 5.4 N one
  at 1.8 s pushing 1.7 times what it needs, and clicks the 11.9 N one only at
  18.5 s. Two earlier runs of the same command clicked 2 and 3 of the three:
  the model samples, so a playback is one draw.
- The live window was not seen: it opened on a locked, switched-off screen
  and did not draw.
- The test suite in `~/.venvs/lerobot`: all pass but two in
  `tests/test_lerobot_record.py` (`queue_capacity` missing on the test's
  recording manager; a CPU tensor reaching a CUDA model), both outside the
  simulation; F10.

**Result, step 4 (2026-12-12, the assistant; commits 7d2f454 and cf745b8).**
Menagerie at commit 526cc49 (`franka_fr3`, `franka_emika_panda`). The arm's
joint friction is left out of the model, because the FR3 compensates it
itself in torque mode; left in, the hand stayed on the cap and never slid.
- The demonstrator on the FR3 matches the spring: on 50 setups at 200, 400
  and 800 N/m every one clicks and slides, the click within a frame of the
  spring's.
- Sheet 7's pair (the checkpoints above, trained on the spring), 50 setups of
  seed 2 at 400 N/m on the FR3, with the spring rollouts above in brackets:

| | click | +slide | to click | push/need | peak F | artef |
|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % (100 %) | 100 % (100 %) | 2.63 s (2.63 s) | 1.04 (1.03) | 15.0 N (14.9 N) | 0 |
| measured, 3e-4 | **0 %** (0 %) | 0 % (0 %) | – | – | 2.9 N (1.2 N) | 0 |
| command, 3e-4 | **74 %** (70 %) | 72 % (68 %) | 2.60 s (2.60 s) | 1.27 (1.19) | 19.5 N (14.4 N) | 0 |

  The command model presses as often on the arm as on the spring (74 % against
  70 % is within one draw's spread at 50 setups) but pushes harder after the
  click (push/need 1.27, peak 19.5 N). The measured model still never presses.
  Kept as `~/workspace/output/sim_rollouts_k400_fr3.json`.
- The demonstrator's video on the FR3, setups 0–2, kept as
  `~/workspace/output/videos/fr3_k400_setups0-2.webm`: all three click and
  slide 30–32 mm. The camera looks from the side at both fingers, the skins
  and the cap; during the press the force arrow is hidden between the fingers,
  so read the push in the text.
- While sliding, friction tilts the hand up to ~3 degrees (k_rot 30 Nm/rad):
  the TCP, midway between the skins, rides up to 0.25 mm above the panel,
  close to the 0.3 mm under which sheet 6 counts a slide.
- Not run: the live window with `--robot fr3`; the models trained at 200 and
  800 N/m on the FR3.

---

## Sheet 18 · Pick and place on the FR3: the UMI-style label against the command (ROADMAP F7)

**Why.** On the button (sheets 6–10, 17) a model trained on the measured pose,
the label a handheld UMI recording holds, never pushes. Pick and place adds
the hand: while it holds a box, the measured opening is the box's width (the
skins barely give), while the command is closed, and the 20 N grip comes from
that difference. Does a model trained on the measured pose and opening still
grasp, lift and place? The pair is trained as sheet 7's: same settings and
seed, the two datasets differ only in the action column. No camera: the box's
centre and size and the target's centre, in the TCP frame, are in
`observation.state` after the gripper (as the button's position is).

**The machine.** As sheet 17: the new GPU PC, `~/workspace/crisp_gym`,
`~/.venvs/lerobot`, the DiT launcher in `~/workspace/`, MuJoCo Menagerie in
`~/workspace/mujoco_menagerie`. Messages from torchcodec about FFmpeg versions
are expected throughout.

1. Get the newest code.

```bash
cd ~/workspace/crisp_gym && git pull && git log --oneline -1
```

2. One demonstration, nothing written.

```bash
cd ~/workspace/crisp_gym && ~/.venvs/lerobot/bin/python crisp_gym/sim/pick_place_dataset.py --preview --stiffness 400
```

**Works:** `400 N/m | box 47 x 38 x 42 mm, 471 g | 255 frames, 17.0 s`, the box
placed 0.0 mm from the target, `hand while holding: measured 54.2 mm,
commanded 0.0 mm`, the inner skin at 20.0 N.

3. The datasets at 400 N/m: 200 episodes (seed 0) for training, 20 (seed 1)
   held out. About 6 minutes and 35 seconds.

```bash
cd ~/workspace/crisp_gym && ~/.venvs/lerobot/bin/python crisp_gym/sim/pick_place_dataset.py --root ~/workspace/datasets/sim_pick_place_k400/lerobot --stiffness 400 --episodes 200 --seed 0
cd ~/workspace/crisp_gym && ~/.venvs/lerobot/bin/python crisp_gym/sim/pick_place_dataset.py --root ~/workspace/datasets/sim_pick_place_k400_heldout/lerobot --stiffness 400 --episodes 20 --seed 1
```

**Works:** `Done: 200 episodes, 51687 frames, 0 skipped (failed), at 400 N/m`
and `Done: 20 episodes, 5293 frames, 0 skipped (failed), at 400 N/m`.

4. The command copies: the arm from `extra.target_cartesian` and, new here,
   the hand from `extra.gripper_target` (without `--gripper-source` the copy
   would keep the measured opening).

```bash
cd ~/workspace && for ds in sim_pick_place_k400 sim_pick_place_k400_heldout; do ~/.venvs/lerobot/bin/python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input datasets/$ds/lerobot --output datasets/${ds}_cmd/lerobot --gripper-source extra.gripper_target; done
```

**Works:** each copy's `meta/action_repr.json` has `"source":
"extra.target_cartesian"` and `"gripper_source": "extra.gripper_target"`.

5. The labels alone, before any training: each setup's demonstration label
   played back through the deploy path, on 50 new setups (seed 2). About 7
   minutes.

```bash
cd ~/workspace && ~/.venvs/lerobot/bin/python crisp_gym/crisp_gym/sim/pick_place_rollout.py --replay measured --replay command --stiffness 400 --out output/pick_place/replays_k400.json
```

6. The pair, sheet 7's settings (`IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500`,
   learning rate 3e-4, seed 1000), command first. About 1 h 45 min each; the
   target checkpoint is 032305 (200 epochs).

```bash
cd ~/workspace && source ~/.venvs/lerobot/bin/activate && for run in command measured; do if [ "$run" = command ]; then ds=sim_pick_place_k400_cmd; else ds=sim_pick_place_k400; fi; SKIP_PREFLIGHT=1 IN_MEMORY=1 EPOCHS=200 WARMUP_STEPS=500 DATASET=$HOME/workspace/datasets/$ds/lerobot DATASET_NAME=$ds OUT=$HOME/workspace/output/train/sim_pp_dit_k400_$run ./train_multi_task_dit_server.sh --seed=1000 --policy.optimizer_lr=3e-4 > output/train/sim_pp_dit_k400_$run.console.log 2>&1; echo "$run exit $?"; done
```

**Works:** `command exit 0`, `measured exit 0`; the console logs say
`observation.state: widened 19 -> 25 dims`.

7. Open loop on the held-out data, each model on its own label.

```bash
cd ~/workspace && for run in command measured; do if [ "$run" = command ]; then ds=sim_pick_place_k400_heldout_cmd; else ds=sim_pick_place_k400_heldout; fi; echo "== $run"; ~/.venvs/lerobot/bin/python crisp_gym/crisp_gym/scripts/check_policy_openloop.py --path output/train/sim_pp_dit_k400_$run/checkpoints/032305/pretrained_model --repo-id $ds --root $HOME/workspace/datasets/$ds/lerobot --episodes 0 1 2 3 4 2>&1 | grep -E "re-observe after|verdict:"; done
```

8. Closed loop: the demonstrator, both replays and both models on the same 50
   setups, 30 s each, and a video of the first two setups of each. About 20
   minutes.

```bash
cd ~/workspace && HF_HOME=$HOME/workspace/.home/.cache/huggingface MUJOCO_GL=egl ~/.venvs/lerobot/bin/python crisp_gym/crisp_gym/sim/pick_place_rollout.py --checkpoint output/train/sim_pp_dit_k400_measured/checkpoints/032305/pretrained_model --checkpoint output/train/sim_pp_dit_k400_command/checkpoints/032305/pretrained_model --replay measured --replay command --out output/pick_place/rollouts_k400.json --video output/videos/pick_place_models_k400.webm
```

**Works:** the table under `50 setups (seed 2), FR3, 400 N/m, grip 20 N, 30 s
each`, the reasons per source, `wrote output/videos/pick_place_models_k400.webm`
and `wrote output/pick_place/rollouts_k400.json`. "Placed once" counts a box
set down on the target and let go at any moment; "placed at end" one still
there, untouched, at 30 s; "touched again" one the model came back for after
placing it. The demonstrations end once the hand is clear, so a model has
never seen what to do after that.

**Paste back:** the `Done:` lines of step 3, the tables of steps 5 and 8, the
two verdict lines of step 7, and what the video showed.

**Result (2026-12-12, the assistant on the new GPU PC; before commit).**
- Step 2 as above: the hand holds the box's 46.6 mm side at 54.2 mm measured
  (box + skins) while commanded to 0.0 mm; the 20 N come from that gap.
- Step 3: `Done: 200 episodes, 51687 frames, 0 skipped` and `Done: 20
  episodes, 5293 frames, 0 skipped`, in 6 min and 35 s (written side by side).
- Step 5, the labels alone (7 min 19 s):

| | grasp | lift | placed | error | grip | slip | placed at |
|---|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % | 100 % | 100 % | 0.2 mm | 20.0 N | 0.1 mm | 15.6 s |
| replay: measured label | 0 % | 0 % | 0 % | 145.8 mm | – | – | – |
| replay: command label | 100 % | 100 % | 100 % | 0.2 mm | 20.0 N | 0.1 mm | 15.7 s |

  The measured label commands the opening the hand measured while holding,
  the box plus its skins, so the hand's servo has almost no gap to push
  across: 0.09 N on a 36.8 mm box, 0.25 N on a 53.3 mm one, and the box stays
  on the table. A
  one-off replay (not in the script) of the measured ARM with the commanded
  OPENING placed all 50 (0.4 mm, 20.0 N): at 400 N/m the opening decides it.
- Step 6: both trainings exit 0, 1 h 44 min each (45,227 steps, ~7.3 steps/s;
  the target checkpoint 032305 is 200 epochs). Last loss lines: command
  0.002, measured 0.001.
- Step 7, held out, 200 frames: command `err/move 0.17; predicted motion =
  0.99x`, GOOD, gripper error 0.018; measured `err/move 0.14; 1.03x`, GOOD,
  gripper error 0.009. Each model follows its own label.
- Step 8 (12 min 14 s), with the first run in brackets (that run scored two
  boxes the measured model knocked over as off the table; the scoring was
  corrected and step 8 run again):

| | grasp | lift | placed once | placed at end | error at end | grip | slip | placed at (first) | touched again |
|---|---|---|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % | 100 % | 100 % | 100 % | 0.2 mm | 20.0 N | 0.1 mm | 15.6 s | 0 % |
| replay: measured label | 0 % | 0 % | 0 % | 0 % | 145.8 mm | – | – | – | – |
| replay: command label | 100 % | 100 % | 100 % | 100 % | 0.2 mm | 20.0 N | 0.1 mm | 15.7 s | 0 % |
| measured model | **0 %** (4 %) | 0 % (0 %) | **0 %** (0 %) | 0 % (0 %) | 148.3 mm | – | – | – | – |
| command model | **100 %** (100 %) | 100 % (100 %) | **100 %** (100 %) | 86 % (84 %) | 2.8 mm (2.9 mm) | 20.0 N | 0.2 mm | 17.1 s (17.4 s) | 82 % (74 %) |

  Why not placed at the end: the measured model `not grasped 50, not lifted
  50, off the target 50, tilted 1` (one tall box knocked over); the command
  model `still held 7` (8): it had placed those boxes, came back, and was
  holding them again at 30 s. The command model first places a box at
  13.5–23.8 s, the demonstrator at 12.9–18.2 s; on four setups traced phase
  by phase it grasps 0–1.6 s and lets go 0.3–6.5 s later than the
  demonstrator, and is slower, not lost.
- The video, `~/workspace/output/videos/pick_place_models_k400.webm`, 295 s:
  the demonstrator, the two replays, the measured model and the command
  model on setups 0 and 1. The measured model closes the hand to 44.4 mm on
  setup 0's box, held at 44.5 mm (0.0 N and 0.1 N on the skins, against the
  demonstrator's 20 N), and to 60.9 mm on setup 1's, held at 61.0 mm (0.3 N
  and 0.0 N), then lifts an empty hand and leaves the box where it stood.
  The command model commands the hand shut on the box (20.0 N on each skin),
  lifts it, sets it on the target and has let go by 17.8 s. In the first
  run's video (`..._run1.webm`, kept) the same, and the command model comes
  down around the placed box again at 23.8 s.
- Kept: `~/workspace/output/pick_place/` (the logs, `replays_k400.json`,
  `rollouts_k400.json`, `rollouts_k400_run1.json`, the training script
  `train_pair_k400.sh`), the runs in
  `~/workspace/output/train/sim_pp_dit_k400_{command,measured}`.
- Not run: the pair at 200 and 800 N/m; the `last` checkpoints (045227);
  a stop at the end of the task; a robot.

---

## Sheet 19 · A tactile corrector on top of the UMI-style button model (ROADMAP F8, online)

**Why.** The DiT trained on the measured pose (the label a handheld UMI
recording holds) never pushes the button: 0 % clicks (sheets 6–10). Sheet 8
fixed the LABEL offline (relabel, then train). This tries the other way: keep
that model as it is and put a second, small tactile model on top of it at run
time, which adds the push every frame. Its inputs are what exists at run time:
both skins (this frame and the two before), the measured position (the two
frames before) and the DiT's next four targets; no button position (owner's
choice: contact only). Its target is the push one frame ahead, which leads the
push already there while pressing (ROADMAP F8's trap: a model that only reads
the present push never raises it).

**The machine.** As sheet 18: `~/workspace/crisp_gym`, `~/.venvs/lerobot`, the
datasets of sheet 7 in `~/workspace/datasets` (`sim_button_k400`,
`sim_button_k400_heldout`), the measured-label DiT in
`~/workspace/output/train/sim_dit_k400_measured_lr3e-4`.

1. Get the newest code.

```bash
cd ~/workspace/crisp_gym && git pull && git log --oneline -1
```

2. Fit the corrector on the 200 demonstrations, score it on the 20 held out.
   Seconds.

```bash
cd ~/workspace/crisp_gym && ~/.venvs/lerobot/bin/python crisp_gym/scripts/tactile_corrector.py --dataset ~/workspace/datasets/sim_button_k400/lerobot --heldout ~/workspace/datasets/sim_button_k400_heldout/lerobot --stiffness 400 --output ~/workspace/output/correctors/button_k400
```

**Works:** two tables (train, heldout); on the held-out contact frames the
corrector's RMSE is well under "hold the push" and far under "no correction".

3. The labels replayed: each setup's demonstration label played back through
   the deploy path, without and with the corrector, on the spring and on the
   FR3 (50 setups, seed 2). About 1 minute on the spring, 3.5 on the FR3.

```bash
cd ~/workspace/crisp_gym && C=~/workspace/output/correctors && for robot in spring fr3; do ~/.venvs/lerobot/bin/python crisp_gym/sim/button_rollout.py --robot $robot --replay measured --replay command --out $C/replay_$robot.json; ~/.venvs/lerobot/bin/python crisp_gym/sim/button_rollout.py --robot $robot --replay measured --corrector $C/button_k400 --no-reference --out $C/replay_corrected_$robot.json; done
```

**Works:** the measured label clicks 0 %, the command label 100 %, the
measured label with the corrector most setups.

4. The measured-label DiT with the corrector, spring and FR3. About 1 and 2
   minutes.

```bash
cd ~/workspace/crisp_gym && C=~/workspace/output/correctors && M=~/workspace/output/train/sim_dit_k400_measured_lr3e-4/checkpoints/012570/pretrained_model && for robot in spring fr3; do ~/.venvs/lerobot/bin/python crisp_gym/sim/button_rollout.py --robot $robot --checkpoint $M --corrector $C/button_k400 --no-reference --out $C/rollouts_corrected_$robot.json; done
```

**Works:** a row `sim_dit_k400_measured_lr3e-4@012570 + corrector` in each table.

### Result (2026-12-13, this PC)

- Step 2 (7 s): on the 20 held-out episodes, against the push one frame ahead:

| | contact frames | free motion |
|---|---|---|
| no correction | 6.63 N (16.6 mm) | 3.33 N (8.3 mm) |
| hold the push of this frame, read without error | 0.96 N (2.4 mm) | 0.93 N (2.3 mm) |
| corrector | **0.39 N (1.0 mm)**, R² 0.99 | 0.17 N (0.4 mm) |

  On held-out press frames it asks 0.33 N beyond the push already there (the
  true lead 0.52 N; the same sign on 97 % of them), on release frames 1.83 N
  below it (true 1.86 N).
- Steps 3 and 4, 50 setups (seed 2), 400 N/m, 20 s each. The DiT with the
  corrector was run twice: once by the one-off comparison script
  (`~/workspace/output/plots/button_compare.py --add`, which calls the same
  `rollout`), then by step 4's command; both draws are given (first / second).
  The DiTs without it are from the same setups, run earlier the same day:

| | spring: click | +slide | push/need | FR3: click | +slide | push/need |
|---|---|---|---|---|---|---|
| scripted demonstrator | 100 % | 100 % | 1.03 | 100 % | 100 % | 1.04 |
| replay: measured label | 0 % | 0 % | – | 0 % | 0 % | – |
| replay: command label | 100 % | 100 % | 1.02 | 100 % | 100 % | 1.04 |
| replay: measured label + corrector | **86 %** | 86 % | 1.03 | **86 %** | 22 % | 1.05 |
| measured DiT | 0 % | 0 % | – | 0 % | 0 % | – |
| measured DiT + corrector | **22 % / 32 %** | 12 % / 14 % | 1.12 / 1.22 | **40 % / 30 %** | 8 % / 14 % | 1.25 / 1.12 |
| command DiT | 72 % | 72 % | 1.36 | 74 % | 72 % | 1.26 |
| tactile-relabelled DiT (sheet 8's way) | 78 % | – | 1.34 | 80 % | – | 1.25 |

- Reading: the corrector supplies the push. On the measured label's own
  timing it clicks 86 %, at the force the button needs (the demonstrator's
  1.03–1.04), the time to click 2.53–2.60 s against 2.63 s. On the DiT it
  clicks 22–40 %. The DiT's misses build to 0.81 (spring) and 0.77 (FR3) of
  the needed force (median) and stop: on spring setups 1–4, traced frame by
  frame, the DiT lifts the fingertips on its own learned timing before the
  click, and the corrector follows the lift. Neither model knows when the
  click comes: the DiT never saw a push, and this button has no snap for
  the skins to feel. The difference between the two robots is within the
  spread of two draws (22–32 % against 30–40 %).
- The figures (one-off, not in the repository):
  `~/workspace/output/plots/button_compare_spring_corrected.png` and
  `..._fr3_corrected.png` (and `.svg`), the first draw.
- Kept: `~/workspace/output/correctors/` (`button_k400/`, the logs and JSON of
  steps 2–4), `~/workspace/output/plots/traces_{spring,fr3}_corrected.pkl`.
- Not run: a corrector that sees the button; a policy that sees the skins
  (ROADMAP F2); the DiT's other checkpoints; other stiffnesses; hand-held
  demonstrations (sheet 9's); a robot.

---

## Sheet 20 · A wrong button position: the corrector and the DiTs (ROADMAP F8, online)

**Why.** In this simulation the button position (3 numbers,
`observation.state.button_in_tcp`) is the DiT's stand-in for vision and, with
its pose input relative to the present frame, its only clue to where the panel
is. A camera that places the button wrongly is that input off by a constant.
The corrector of sheet 19 does not read it. This asks how the measured DiT
alone, the same DiT with the corrector and the command DiT fare when the
position they read is wrong: the baseline before passing the DiT's state (a
latent) to the corrector (the owner's question, 2026-12-13).
`button_rollout.py --button-offset-mm DX DY DZ` moves only what the models
read; the button, the scoring, the scripted reference and the corrector keep
the true button.

**The machine.** As sheet 19, with its corrector `button_k400` (step 2).

1. Get the newest code.

```bash
cd ~/workspace/crisp_gym && git pull && git log --oneline -1
```

2. 13 offsets in mm, world frame: x along the jaw axis, y along the
   fingertips, z up (+z: the button believed higher than it is). Two calls
   each: both DiTs, then the measured DiT with the corrector. 50 setups (seed
   2), 20 s each. About 2.5 minutes per offset one after the other; this PC ran
   four calls at a time in 10 minutes.

```bash
cd ~/workspace/crisp_gym && O=~/workspace/output/offsets && mkdir -p $O && T=~/workspace/output/train && M=$T/sim_dit_k400_measured_lr3e-4/checkpoints/012570/pretrained_model && C=$T/sim_dit_k400_command_lr3e-4/checkpoints/012570/pretrained_model && K=~/workspace/output/correctors/button_k400 && R="$HOME/.venvs/lerobot/bin/python crisp_gym/sim/button_rollout.py" && for o in "none 0 0 0" "z-10 0 0 -10" "z-5 0 0 -5" "z-2 0 0 -2" "z+2 0 0 2" "z+5 0 0 5" "x+4 4 0 0" "x+8 8 0 0" "x+12 12 0 0" "x+16 16 0 0" "y+6 0 6 0" "y+12 0 12 0" "y+16 0 16 0"; do set -- $o; n=$1; shift; ref=--no-reference; [ $n = none ] && ref=; $R --button-offset-mm "$@" --checkpoint $M --checkpoint $C $ref --out $O/${n}_models.json > $O/${n}_models.log 2>&1; $R --button-offset-mm "$@" --checkpoint $M --corrector $K --no-reference --out $O/${n}_corrected.json > $O/${n}_corrected.log 2>&1; done; tail -n 4 $O/*.log
```

**Works:** every log ends with its table, whose header names the offset ("the
button the models read moved (…)"); the scripted demonstrator row is in
`none_models.log` only (it presses the true button). The logs also hold
lerobot's video-decoder probe ("Could not load this library: libavutil…"):
harmless here, as in sheet 19.

3. A second draw of the corrector where it came within 10 points of the DiT
   alone (0 %), in the same shell:

```bash
for o in "z+2 0 0 2" "z+5 0 0 5" "x+8 8 0 0" "x+12 12 0 0" "x+16 16 0 0" "y+16 0 16 0"; do set -- $o; n=$1; shift; $R --button-offset-mm "$@" --checkpoint $M --corrector $K --no-reference --out $O/${n}_corrected_draw2.json > $O/${n}_corrected_draw2.log 2>&1; done
```

### Result (2026-12-13, this PC)

50 setups (seed 2), spring, 400 N/m; buttons need 5–15 N. Per cell: touched
the cap / clicked / clicked and slid, in %. Where a second draw was run, the
two draws are given as first · second. The corrector's peak force is the
median over the 50 setups, the largest in brackets; "> 2×" counts setups whose
peak passed twice what their button needs. No artefacts in any run.

| offset (mm) | measured DiT | measured DiT + corrector | its peak force | > 2× | command DiT |
|---|---|---|---|---|---|
| none | 96 / 0 / 0 | 100 / 28 / 18 | 8.3 N (26.4) | 6 | 100 / 80 / 80 |
| z −10 | 100 / 0 / 0 | 100 / **100** / 12 | **76.3 N (261.0)** | **50** | 100 / 4 / 0 |
| z −5 | 100 / 0 / 0 | 100 / **100** / 80 | **43.9 N (117.1)** | **49** | 100 / 4 / 0 |
| z −2 | 100 / 0 / 0 | 100 / 92 / 60 | 19.6 N (237.9) | 29 | 100 / 60 / 38 |
| z +2 | 44 / 0 / 0 | 92 / 4 / 0 · 98 / 0 / 0 | 4.8 N (20.6) | 0 | 100 / 82 / 82 |
| z +5 | 2 / 0 / 0 | 36 / 0 / 0 · 24 / 0 / 0 | 0.4 N (7.8) | 0 | 100 / 86 / 84 |
| x +4 | 86 / 0 / 0 | 100 / 30 / 8 | 7.9 N (28.6) | 5 | 100 / 78 / 78 |
| x +8 | 92 / 0 / 0 | 100 / 8 / 2 · 98 / 22 / 4 | 5.6 N (26.5) | 3 | 100 / 74 / 74 |
| x +12 | 96 / 0 / 0 | 100 / 10 / 0 · 98 / 8 / 2 | 6.3 N (20.5) | 1 | 100 / 76 / 74 |
| x +16 | 80 / 0 / 0 | 92 / 2 / 0 · 96 / 14 / 2 | 5.0 N (19.7) | 2 | 100 / 62 / 58 |
| y +6 | 90 / 0 / 0 | 100 / 22 / 6 | 7.0 N (30.1) | 10 | 100 / 86 / 86 |
| y +12 | 88 / 0 / 0 | 100 / 12 / 2 | 7.7 N (18.2) | 2 | 100 / 78 / 72 |
| y +16 | 74 / 0 / 0 | 86 / 8 / 2 · 90 / 10 / 2 | 5.5 N (20.6) | 1 | 94 / 54 / 50 |

The scripted demonstrator: 100 / 100 / 100, peak 9.4 N (14.9).

- **Button believed lower (z −2 to −10): the corrector pushes without a
  ceiling.** It clicks 92–100 %, but at 2–10 × the force the button needs
  (median) and up to 261 N; at −5 and −10 mm nearly every setup goes past
  twice the need. Traced on setups 0–2 at 0, −5 and −10 mm
  (`offset_trace.py`): the DiT's own target stays 6–10 mm below the true cap
  top (it believes it has not arrived yet), and the corrector adds its push on
  top of the force that target already makes; its added offset climbs to
  63–205 mm. The force rises 12–39 N in the 10 frames after the first touch,
  against 2–7 N without the offset. The corrector was fitted with a plan that
  never enters the surface (the measured label), so for it the felt force is
  its own push; under a target that already pushes, it raises the force again
  every frame. The command DiT, which pushes by itself, mostly fails here
  instead (60 %, 4 %, 4 %; peaks 5–9 N): not traced; it reaches the cap but
  does not ramp its push as it does without the offset.
- **Button believed higher (z +2, +5): the corrector cannot reach it.** The
  measured DiT stops above the cap (touched 44 % and 2 %). The corrector's
  lead before contact (about 3.5 mm) gets it there more often (92–98 %,
  24–36 %), but it clicks 0–4 % in two draws. The command DiT is unaffected
  (82 %, 86 %): believing the cap higher, it starts its press early and its
  command keeps descending.
- **Sideways: the corrector pushes less.** The cap is still touched on
  86–100 %. The corrector's clicks go from 28 % (22–32 % over three draws
  without an offset) to 30 % at 4 mm and 2–22 % from 8 mm on, and its push
  weakens in both draws: the median peak force over the need is 0.58–0.73 from
  8 mm on, against 0.92 without an offset. From about 7 mm along x only one
  fingertip is on the cap, and off-centre contact is outside what the
  corrector was fitted on (the demonstrator aims within 3 mm); not traced.
  The command DiT holds 74–86 % to 12 mm, 54–62 % at 16 mm.
- So the contact-only corrector does not make the measured DiT robust to a
  wrong button position: a button believed higher it never reaches, one
  believed lower it pushes without bound, an off-centre one it pushes less.
  Passing it the DiT's state (a latent) would pass the same wrong position.
  The runaway needs a ceiling on its push, or a corrector fitted on plans that
  already enter the surface; neither is tried.
- The figure (one-off, not in the repository):
  `~/workspace/output/plots/offset_sweep.png` (and `.svg`), drawn by
  `~/workspace/output/plots/offset_sweep.py`.
- Kept: `~/workspace/output/offsets/` (the logs and JSON of steps 2 and 3;
  `offset_trace.py` and its `offset_trace.pkl`).
- Not run: the FR3; more than two draws; the command DiT with the corrector
  (it already pushes, so by the reading above it would over-push too); a
  ceiling on the corrector's push; an offset that changes from setup to
  setup; a camera.

---

## Sheet 21 · Correctors that see the button, fitted on shifted plans, and a ceiling (ROADMAP F8, online)

**Why.** Sheet 20: with the button position the DiT reads off, the corrector
of sheet 19 pushed without a ceiling on a button believed lower (up to 261 N)
and never reached one believed higher. The owner's idea (2026-12-13): let the
corrector see where the button is. Seeing it cannot help if the data never
shows the reading disagree with the contact (the demonstrator aims within
3 mm, so in contact it always reads about 0), so three correctors are fitted
on the same data (the owner's choices: all three, height only, a ceiling):

- **A** `--button`: also reads the button position the DiT reads
  (`observation.state.button_in_tcp`, this frame only);
- **B** `--button --shift-height-mm -10 5`: also fitted on 4 copies whose plan
  (the label) and button reading are moved by one height d per episode,
  uniform in −10..+5 mm; the target, computed from the moved label, drops by
  K Rᵀd, the push that plan already makes. Height only: the skins and the past
  stay as recorded, which holds for a height shift (the same press);
- **C** `--shift-height-mm -10 5`: the shifts without the button;

and each, with the original, is run without and with a ceiling on its push,
`button_rollout.py --push-ceiling-n 15.2`: the largest push in the recorded
data (`largest_push_n` in corrector.json, 15.21 N for all four).

**The machine.** As sheet 20.

1. Get the newest code.

```bash
cd ~/workspace/crisp_gym && git pull && git log --oneline -1
```

2. Fit the three, score each on the 20 held-out episodes, as recorded and
   with one copy shifted in height. 7 s, 27 s, 27 s.

```bash
cd ~/workspace/crisp_gym && D=~/workspace/datasets && C=~/workspace/output/correctors && TC="$HOME/.venvs/lerobot/bin/python crisp_gym/scripts/tactile_corrector.py --dataset $D/sim_button_k400/lerobot --heldout $D/sim_button_k400_heldout/lerobot --stiffness 400" && $TC --button --score-shift-mm -10 5 --output $C/button_k400_A_button && $TC --button --shift-height-mm -10 5 --output $C/button_k400_B_button_shift && $TC --shift-height-mm -10 5 --output $C/button_k400_C_shift
```

**Works:** three tables each; the third, "heldout, shifted in height", is the
held-out data with one shifted copy (seed 1).

3. The measured DiT with each corrector, without and with the ceiling, on
   sheet 20's 13 offsets: 91 calls (the original without a ceiling is sheet
   20's). About 80 minutes one after the other; this PC ran 8 at a time in 19
   minutes.

```bash
cd ~/workspace/crisp_gym && O=~/workspace/output/offsets/sheet21 && mkdir -p $O && M=~/workspace/output/train/sim_dit_k400_measured_lr3e-4/checkpoints/012570/pretrained_model && C=~/workspace/output/correctors && R="$HOME/.venvs/lerobot/bin/python crisp_gym/sim/button_rollout.py" && for o in "none 0 0 0" "z-10 0 0 -10" "z-5 0 0 -5" "z-2 0 0 -2" "z+2 0 0 2" "z+5 0 0 5" "x+4 4 0 0" "x+8 8 0 0" "x+12 12 0 0" "x+16 16 0 0" "y+6 0 6 0" "y+12 0 12 0" "y+16 0 16 0"; do set -- $o; n=$1; shift; for c in orig:button_k400 A:button_k400_A_button B:button_k400_B_button_shift C:button_k400_C_shift; do for cap in free cap15; do [ $c$cap = orig:button_k400free ] && continue; ceil=; [ $cap = cap15 ] && ceil="--push-ceiling-n 15.2"; $R --button-offset-mm "$@" --checkpoint $M --corrector $C/${c#*:} $ceil --no-reference --out $O/${n}_${c%%:*}_$cap.json > $O/${n}_${c%%:*}_$cap.log 2>&1; done; done; done
```

**Works:** each log's header line names the corrector, "push ceiling 15.2 N"
or "no push ceiling", and "reads the button: True" for A and B.

### Result (2026-12-13, this PC)

- Step 2, held-out contact frames, RMSE against the corrector's target:

| | as recorded | plans shifted in height (one copy) |
|---|---|---|
| no correction | 6.63 N | 5.96 N |
| hold the push of this frame | 0.96 N | 2.27 N |
| original (sheet 19) | 0.39 N | 6.13 N |
| A: + button position | 0.38 N | 5.16 N |
| B: + button position + shifted plans | **0.30 N** | **0.30 N** |
| C: + shifted plans | 0.46 N | 0.46 N |

  The test `test_fitted_on_shifted_plans_it_takes_off_the_push_the_plan_already_makes`
  (16 + 6 simulated episodes, model seeds 0–2): with the plan and the button
  5 mm deeper on held-out contact frames, a corrector fitted with the shifts
  asks 2.01–2.06 N less (the right answer: K × 5 mm = 2.00 N); fitted on the
  recorded plans only it asks 3.1–3.5 N MORE, sheet 20's runaway offline.
- Step 3, 50 setups (seed 2), spring, 400 N/m, one draw per cell; buttons
  need 5–15 N. Clicked % / clicked and slid %; the command DiT (no corrector,
  sheet 20) for reference:

| offset (mm) | original | A | B | C | original, ceiling | A, ceiling | B, ceiling | C, ceiling | command DiT |
|---|---|---|---|---|---|---|---|---|---|
| none | 28 / 18 | 44 / 20 | 62 / 54 | 40 / 28 | 26 / 14 | 42 / 22 | 74 / 70 | 50 / 42 | 80 / 80 |
| z −10 | 100 / 12 | 100 / 24 | 78 / 22 | 90 / 44 | 100 / 32 | 100 / 32 | 80 / 18 | 88 / 58 | 4 / 0 |
| z −5 | 100 / 80 | 100 / 74 | 52 / 32 | 90 / 72 | 100 / 88 | 100 / 74 | 58 / 44 | 92 / 86 | 4 / 0 |
| z −2 | 92 / 60 | 74 / 44 | 52 / 48 | 66 / 52 | 84 / 64 | 72 / 36 | 50 / 46 | 70 / 62 | 60 / 38 |
| z +2 | 4 / 0 | 8 / 2 | 60 / 56 | 24 / 14 | 4 / 2 | 10 / 2 | 64 / 58 | 24 / 18 | 82 / 82 |
| z +5 | 0 / 0 | 0 / 0 | 52 / 48 | 10 / 4 | 0 / 0 | 0 / 0 | 62 / 60 | 16 / 8 | 86 / 84 |
| x +4 | 30 / 8 | 32 / 14 | 32 / 24 | 36 / 20 | 24 / 12 | 26 / 12 | 34 / 28 | 44 / 26 | 78 / 78 |
| x +8 | 8 / 2 | 18 / 4 | 10 / 0 | 24 / 12 | 12 / 6 | 14 / 4 | 20 / 8 | 12 / 4 | 74 / 74 |
| x +12 | 10 / 0 | 4 / 0 | 12 / 6 | 14 / 6 | 8 / 0 | 4 / 2 | 10 / 4 | 20 / 6 | 76 / 74 |
| x +16 | 2 / 0 | 4 / 0 | 6 / 2 | 18 / 10 | 8 / 0 | 6 / 2 | 18 / 6 | 12 / 8 | 62 / 58 |
| y +6 | 22 / 6 | 20 / 8 | 20 / 16 | 48 / 30 | 16 / 4 | 14 / 8 | 18 / 12 | 42 / 38 | 86 / 86 |
| y +12 | 12 / 2 | 2 / 0 | 16 / 10 | 36 / 22 | 10 / 2 | 0 / 0 | 16 / 8 | 24 / 16 | 78 / 72 |
| y +16 | 8 / 2 | 2 / 2 | 12 / 6 | 32 / 26 | 6 / 2 | 0 / 0 | 12 / 10 | 20 / 10 | 54 / 50 |

  Peak force, median over the 50 setups (largest), N; then how many setups
  passed twice the force their button needs:

| offset (mm) | original | A | B | C | original, ceiling | A, ceiling | B, ceiling | C, ceiling |
|---|---|---|---|---|---|---|---|---|
| none | 8.3 (26); 6 | 9.2 (24); 5 | 10.1 (17); 2 | 6.6 (76); 5 | 7.9 (16); 1 | 10.0 (16); 3 | 11.3 (21); 1 | 8.3 (16); 3 |
| z −10 | 76.3 (261); 50 | 37.3 (178); 50 | 11.3 (123); 4 | 18.1 (95); 26 | 17.8 (21); 22 | 17.8 (19); 22 | 12.0 (23); 4 | 17.0 (26); 15 |
| z −5 | 43.9 (117); 49 | 26.6 (185); 43 | 9.5 (45); 1 | 12.9 (66); 7 | 16.6 (18); 20 | 16.5 (18); 19 | 9.8 (19); 1 | 14.5 (18); 7 |
| z −2 | 19.6 (238); 29 | 13.1 (208); 20 | 8.7 (30); 3 | 10.9 (73); 5 | 15.7 (16); 13 | 15.1 (17); 8 | 9.6 (16); 1 | 11.2 (16); 4 |
| z +2 | 4.8 (21); 0 | 4.6 (15); 0 | 9.7 (21); 1 | 6.0 (94); 4 | 4.6 (14); 0 | 5.0 (15); 0 | 10.7 (17); 0 | 6.0 (16); 2 |
| z +5 | 0.4 (8); 0 | 0.2 (9); 0 | 10.3 (59); 5 | 4.6 (18); 1 | 0.2 (5); 0 | 0.4 (8); 0 | 9.9 (16); 1 | 4.7 (15); 1 |
| x +4 | 7.9 (29); 5 | 7.6 (18); 2 | 6.9 (14); 0 | 7.5 (31); 5 | 9.3 (20); 4 | 8.1 (15); 2 | 6.6 (15); 1 | 8.0 (16); 3 |
| x +8 | 5.6 (26); 3 | 7.0 (20); 2 | 5.8 (16); 0 | 5.6 (24); 3 | 6.8 (16); 4 | 7.1 (16); 1 | 6.3 (18); 2 | 4.8 (15); 0 |
| x +12 | 6.3 (21); 1 | 5.9 (12); 0 | 5.9 (18); 1 | 5.1 (20); 1 | 5.3 (16); 3 | 6.0 (12); 0 | 5.3 (16); 1 | 4.4 (20); 2 |
| x +16 | 5.0 (20); 2 | 5.9 (23); 1 | 5.6 (17); 0 | 4.4 (22); 3 | 5.1 (16); 4 | 5.3 (30); 2 | 5.9 (17); 2 | 4.8 (18); 3 |
| y +6 | 7.0 (30); 10 | 7.4 (18); 1 | 5.7 (16); 1 | 8.4 (46); 7 | 8.7 (17); 2 | 7.8 (16); 3 | 6.1 (21); 1 | 7.9 (17); 4 |
| y +12 | 7.7 (18); 2 | 6.4 (18); 0 | 5.6 (30); 4 | 5.6 (319); 6 | 7.6 (16); 3 | 6.4 (15); 3 | 5.7 (16); 0 | 5.8 (16); 1 |
| y +16 | 5.5 (21); 1 | 6.0 (23); 2 | 6.1 (25); 6 | 6.2 (43); 9 | 6.9 (23); 1 | 6.8 (19); 1 | 6.5 (19); 3 | 6.0 (18); 2 |

- **The shifted plans are what take the plan's push off; the button position
  alone does not.** Offline, B and C hold 0.30 and 0.46 N on shifted plans,
  A 5.16 N and the original 6.13 N. In the loop, A behaves like the original:
  on a button believed lower it clicks 74–100 % at a median 13–37 N, up to
  208 N.
- **The button position is what finds a button believed higher.** B clicks
  52–64 % at +2 and +5 mm (with and without the ceiling), where the original
  and A click 0–10 % and C 10–24 %. Without the button, a plan hovering above
  the cap looks like any other moment in the air; with it, "the DiT is at the
  button and the skins feel nothing" is a reading B was fitted on. So the
  owner's point holds, with a condition: seeing the button matters once the
  corrector was fitted on examples where the reading and the contact disagree.
- **Believed lower, B pushes about what the button needs**: a median 8.7–11.3 N
  (1.0–1.3 × the need), clicks 52–78 %, 1–4 setups of 50 past twice the need.
  C pushes harder (11–18 N, 5–26 setups past twice the need) and clicks more
  (66–90 %).
- **Without an offset B clicks 62 % (74 % with the ceiling) and slides 54–70 %**,
  against 26–28 % for the original, near the command DiT's 80 %. Not traced;
  it may read the DiT's early lift as a plan above the button and keep
  pushing.
- **The ceiling bounds every corrector**: the largest force in any run with it
  is 30 N (the ceiling plus the push of the DiT's own target), against 319 N
  without. It barely changes the clicks. The original and A still push past
  twice the need of the weak buttons when the button is believed lower (8–22
  setups of 50), since 15.2 N is twice a 7.6 N button. B with the ceiling:
  50–80 % clicks on every height offset, 0–4 setups past twice the need, the
  largest force 23 N. Without the ceiling even B has outliers (123 N at
  −10 mm), and C reached 319 N at y +12 mm.
- **Sideways, no corrector helps**: 0–48 % against the command DiT's
  54–86 %. The shifts were in height only; off-centre contact needs
  demonstrations that press off-centre.
- One draw per cell; sheet 20's two draws of the same setups differed by up to
  14 points, so differences under about 15 points are within the noise.
- The figure (one-off, not in the repository):
  `~/workspace/output/plots/corrector_variants.png` (and `.svg`), drawn by
  `~/workspace/output/plots/corrector_variants.py`.
- Kept: `~/workspace/output/correctors/button_k400_{A_button,B_button_shift,C_shift}/`
  and their logs, `~/workspace/output/offsets/sheet21/` (91 logs and JSON).
- Not run: second draws; the FR3; shifts sideways (needs off-centre
  demonstrations); B on top of the command DiT; other ceilings; B's own
  traces (why it clicks more without an offset).

---

## Sheet 23 · The command label on the real Franka data, offline (ROADMAP F8, step 2)

Sheets 18–21 were written on the new GPU PC (pick and place, then the tactile
corrector; Notion, "Tactile correction under a planner"). There is no sheet 22.

**Why.** In simulation a command label predicted from the skins and the motion
trained a planner that pressed like the true command (sheet 8: 72 % against
80 % clicks; the corrector survey on Notion: 76 % against 80 %). This is the
same test on `franka_electricbox`, where the command is recorded: hide it,
predict it from what a handheld device also records (the motion around each
frame and both skins), and score the prediction against the real command on
held-out episodes. Offline, the tactile corrector's fit is this test too: with
the plan = the measured pose it reads the same inputs and predicts the same
push one frame later. Its closed-loop tests need the skins live on the robot.

What to expect (sheets 12–14): in this task most of the command gap is
teleoperation lag (median 24 mm in free motion, 30 mm in contact), which the
motion window (2 frames back, 4 ahead) can predict. The summed reading tracks
the gap weakly (+0.19); the pattern over the taxels tracks the arm's force
better (R² 0.60). The question is whether the skins add to the motion.

**The machine.** The original GPU PC, which keeps the real-world data (owner,
2026-12-18; sheet 17's note that it is gone is wrong): the paths of sheets
12–15. The simulation runs on the new GPU PC.

**Parts.** A scores the label (read-only, minutes); B writes the copies, only
if A passes; C reads how far the arm sits from its command at rest (read-only,
seconds), whatever A shows.

1. Get the newest code.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1
```

2. Room for Part B, which writes three copies of the dataset, videos included
(Part A writes only its report).

```bash
du -sh /workspace/datasets/franka_electricbox/lerobot && df -h /workspace/datasets
```

**Works:** the free space is more than three times the dataset's size.

### Part A · Held-out scores (read-only, a few minutes)

3. The command fit, per kind of frame.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/score_tactile_force.py /workspace/datasets/franka_electricbox/lerobot --target command --stiffness 400 --tactile-shape 8 9 --json /workspace/team/anglica/outputs/command_fit_scores.json
```

400 N/m is the bring-up stiffness the electrical-box data was recorded at; use
the recording's own if it differs. It only scales the newtons: R² and mm do not
depend on it.

**Works:** sheet 14's header (the same split of frames: both 7.5 %, skin only
13.0 %, arm only 4.4 %), the target line `the command's push K x (command -
measured), K = 400 N/m`, then one row per model: `none`, `motion`,
`motion_net`, `linear`, `encoder`, `taxels`, with RMSE in N and (mm).

How to read it:
- `none` is the measured pose as the label: its mm are the gap a label must
  close (sheet 12: median 30 mm in contact).
- `motion` and `motion_net` show what the motion alone recovers, mostly the
  lag. In simulation the motion alone could not see the push (R² −0.2 on
  contact frames).
- The question is the `both` columns. `encoder` or `taxels` above `motion_net`
  by about 0.1 R² or more, with fewer mm, means the skins add to the label: go
  on to Part B. Close to `motion_net` means they add nothing in this task:
  stop after Part A and paste. The button recording of sheet 16 is then the
  data for it.
- `arm only`: contacts the skins never see, so only the motion can help.
  `neither`: free motion, the lag.

**Paste back:** the whole output of step 3.

### Part B · The labelled copy and the two training copies (only if Part A passes)

4. The predicted command, written into a copy (several minutes: both models are
cross-fitted on the CPU).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/relabel_command.py --input /workspace/datasets/franka_electricbox/lerobot --output /workspace/datasets/franka_electricbox_relabelled/lerobot --stiffness 400 --model best --tactile-shape 8 9 --log-readings
```

**Works:** a table of held-out episodes (no correction, linear, encoder; contact
frames are those with any skin reading, and free motion), then `->
extra.command_relabelled written from the ... model` and `Done:`. The source is
unchanged. Each episode's label comes from the model fitted on the other half,
so the table scores the written label itself. `best` writes the one with the
lower contact error; from sheet 14 (sums 0.10, grids 0.60) expect the encoder.

5. The training copy on the predicted command.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/franka_electricbox_relabelled/lerobot --output /workspace/datasets/franka_electricbox_relabelled_cmd/lerobot --source extra.command_relabelled
```

6. The training copy on the true command, from the same copy so every other
column matches.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/swap_action_offline.py --input /workspace/datasets/franka_electricbox_relabelled/lerobot --output /workspace/datasets/franka_electricbox_truecmd/lerobot
```

**Works:** steps 5 and 6 each end with `Done: N frames, M episodes. New
dataset: ...`.

**Paste back:** the output of steps 4–6.

**Next, on the robot (a later sheet).** Train two policies with your Q1 robot
pair's recipe, the same settings and seed, one on
`franka_electricbox_truecmd` and one on `franka_electricbox_relabelled_cmd`,
and roll them out alternately from the same start poses: sheet 8 on the real
robot.

### Part C · The arm at rest against its command (read-only, seconds; whatever Part A shows)

**Why (added 2026-12-18).** The newest simulation rounds (Notion, back-off
results log, rounds 29–32) found the arm itself the weak point. A steady 2 N
between the push the arm is told and the push it makes, 5 mm at 400 N/m, broke
the press under the measured-pose planner with or without the corrector: 2 N
less and the fingers never reached the button, 2 N more and the press stayed
over the force limit too long. The arm has to hold its command in free space to
within about 0.4 N, 1 mm at 400 N/m. The November audit (HANDOFF §7, step I)
found constant parts of about −7 mm (x) and +3 mm (z) in free motion, but over
every free frame, so the lag is in them. This step keeps only the frames where
the TCP and the command have both been still for 0.5 s, out of contact: there
command − measured is what the controller leaves at rest. Untested reasoning:
a planner trained on this arm's own commands (true or relabelled) has that
offset in its labels; a corrector added to a measured-pose planner does not.

7. The offset at rest.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/rest_offset.py /workspace/datasets/franka_electricbox/lerobot --json /workspace/team/anglica/outputs/rest_offset.json
```

**Works:** a line with the frames, episodes and 15 Hz; the definition of rest,
ending `out of contact (from joint torques and skins)`; then two blocks, `at
rest after the command first moved` and `at rest before the command first moved
(episode start)`, each a table of x, y, z and |offset| (median mm, p10 / p90 mm,
N at 400 N/m) and a line `each episode's median`.

How to read it:
- The first block is the measurement. Every axis's median within about ±1 mm
  (0.4 N at 400 N/m) means the arm holds its command at rest as the simulation
  needs. If the arm really delivers 150–280 N/m, 0.4 N is 1.4–2.7 mm; read 1 mm
  as the strict bar until the push test of ROADMAP F11 settles the stiffness.
- Several mm on an axis, with the episodes' share above 0 near 0 % or 100 %, is
  a constant error: the gravity or payload model, or a frame offset. It has to
  be fixed on the robot before a corrector added to a measured-pose planner can
  work there.
- p10 and p90 on both sides of zero, shares near 50 %: friction, the arm stops
  wherever static friction holds it.
- The second block at 0.00 on every axis while the first is not: the teleop
  holds the command at the measured pose until it starts, and that block says
  nothing about the arm.
- Fewer than a few hundred frames in the first block: run again with
  `--still-mm-s 10` (a held command may jitter faster than 5 mm/s).

**Paste back:** the whole output of step 7, with step 3's.

**Result, Part C (2026-12-18, owner, original GPU PC).** `franka_electricbox`,
100 episodes / 50,125 frames at 15 Hz, contact from the joint torques and the
skins. Run at the defaults, then with `--still-mm-s 10`, then with
`--still-mm-s 10 --still-deg-s 10`. Command − measured, base frame, mm:

| block | frames / episodes | x median (p10 / p90) | y | z | episodes with x above 0 |
|---|---|---|---|---|---|
| episode start, defaults | 5,504 (11.0 %) / 82 | −5.70 (−8.52 / −3.57) | −0.46 | −0.16 | 0 % |
| after the command moved, 10 mm/s and 10 deg/s | 66 / 7 | −10.69 (−12.31 / −6.15) | −12.93 | −1.93 | 0 % |

- The first block, the planned measurement, is too thin to read: 27 frames in
  2 episodes at the defaults, 60 in 6 at 10 mm/s, 66 in 7 with both limits
  doubled. Once working, the operator seldom pauses for half a second out of
  contact. These rests point along −x and −y, where the command leads in
  contact (HANDOFF §7, the first audit's step I): most likely light touches
  below the 2 Nm torque threshold that the skins also missed.
- The second block is the reading, unchanged with the looser limits (5,643
  frames, 84 episodes, x −5.70). At home, before the command moves, the arm
  sits 5.7 mm in +x beyond its command in every episode, with the y and z
  medians within 0.5 mm. That is 2.3 N at 400 N/m, 0.8–1.6 N at the
  147–282 N/m the audit measured: 2–6 times the 0.4 N the simulation needs.
  Not 0.00, so not the teleop; z ≈ 0, so not the payload. It is step I's
  −7 mm in x without the lag.
- Steady force or friction: the owner records with crisp_gym's streamed
  teleop (confirmed 2026-12-18). Its recorder starts every episode with
  `env.reset()`, which re-seeds the target from the measured pose, then
  switches to the Cartesian impedance controller (crisp_py
  `Robot.reset_targets`). After that, each step only adds the device's motion
  to the target. Friction can stop an arm short of its target, but it cannot
  move the arm 5.7 mm off a target set at the arm's own pose. So a steady
  force pushes the arm along +x at home. Its source, whether it acts away from
  home, and how much friction comes on top are open. The robot settles them:
  the nudge test and the push test of ROADMAP F11.

**Result, Part A (2026-12-31, owner, original GPU PC): the skins add to what
the motion says, so it passes.** Run with `--tactile-shape 6 12`, the pads'
layout (sheet 27 step 7), not the 8 9 above. 50,125 frames, none near a
singularity, split as in sheet 14. Held-out episodes (2-fold), K = 400 N/m;
the error is the RMSE in mm of lead:

| model | both: R² | both: error | arm only: R² | arm only: error | neither: error | skin only: mean \|pred\| / \|true\| N |
|---|---|---|---|---|---|---|
| none | −0.25 | 59.3 | −0.29 | 46.2 | 29.9 | 0.00 / 10.78 |
| motion | 0.36 | 42.4 | 0.53 | 28.0 | 15.9 | 8.84 / 10.78 |
| motion_net (the encoder, skins blanked) | 0.53 | 36.3 | 0.60 | 25.7 | 13.3 | 9.22 / 10.78 |
| linear (sums) | 0.46 | 39.0 | 0.52 | 28.1 | 15.8 | 9.08 / 10.78 |
| encoder (6 × 12 grid) | 0.71 | 28.8 | 0.59 | 26.1 | 12.9 | 9.79 / 10.78 |
| taxels (no layout) | 0.70 | 29.3 | 0.59 | 26.2 | 12.6 | 9.79 / 10.78 |

- *The skins add 0.18 R²* where skin and arm both feel contact: 0.71 against
  0.53 for the same network without them, over the 0.1 set above. The error
  drops by a fifth. The raw taxels do as well, so the layout does not matter.
  Where the skins read nothing they change next to nothing, as they should.
- *Not shown: that they help with the press itself.* At most half of the
  `both` frames can belong to the tries at the latch (1,864 frames, sheet 31,
  of about 3,760); the rest are the door's pull and other contact. The gain
  may be that the skins tell a pull from a press, or touching from not
  touching (candidates). Settled by sheet 35 (2026-12-31): at the latch it is
  whether they touch; what they feel counts in the other contact.
- *The error is still large:* 28.8 mm, where the robot's push cap allows a
  lead of 15 (ROADMAP F3).
- One split into two halves, one seed.

**Part B:** not run. It prepares a robot pair, the true command against the
predicted one, on the way to labelling handheld data. Refitting the tactile
model that sits on top of GR00T (ROADMAP F8, step 3) does not need its copies.

---

## Sheet 24 · The Franka at rest against its command: nudges, scale pulls, cables (robot PC; ROADMAP F11)

**Why (2026-12-18).** Sheet 23 Part C: at home, before the command first
moves, the arm rests 5.7 mm in +x beyond its command in every recorded episode,
2.3 N at 400 N/m. The recorder sets the command at the arm's own pose at every
episode start, so a steady force pushes the arm there. The simulation needs
the arm within about 0.4 N of its command at rest (Notion, back-off results
log). This sheet measures on the robot what the recordings cannot show:

- whether the arm moves off a fresh command right after the controller takes
  over (the first run, below: it does, within a quarter of a second);
- how much friction comes on top of the steady force (nudges);
- the stiffness the arm delivers, and the steady force and the friction in
  newtons (scale pulls: the first open measurement of ROADMAP F11);
- whether the cables cause the force.

**The machine.** The robot PC, in the shell you record in (the pixi
environment `crisp_gym:humble-lerobot`), with the robot running as for
recording. The cameras are not needed. The repository there has changes of its
own that are on no GitHub branch, so step 1 fetches this sheet's two files and
leaves everything else as it is.

**What moves.** Step 2 homes the arm to `open_pose`, the pose the recorder
starts every episode from: clear the workspace and keep the stop button in
reach. After that nothing commands the arm. It holds a fixed command, you move
it by hand, and it springs back when you let go. A 15 N pull moves it about
4 cm at 400 N/m, up to 10 cm if the arm is as soft as the audit found; stop
pulling at 10 cm. If the arm gives way, moving on while the scale reads the
same, stop too and note how far it had moved: the controller caps the error it
acts on (`task.error_clip`, 0.1 m in this repository's controller configs; the
FR3 controller config leaves it at the controller's default). If the robot
stops (a reflex), let go and note what happened.

**You need.** A luggage or spring scale that reads to 15 N (1.5 kg) or more,
and a loop of string around the gripper body, not over the fingertip skins.
For step 6, three weights of 0.5 kg if you have them.

**Nothing is typed while you hold the arm (since the first run; the reader
fixed after the second, 2026-12-21).** The script reads the arm by itself:
- **Nudges.** Once the arm has been at least 3 mm from where it comes to rest
  and then stays still for 1.5 s with no hand on it, it is read there and
  named after where it came back from: `reading 4 "+x" (nudge, from the
  motion)` when it was last further along +x, as after a push along +x. A
  push not mainly along one axis comes out as `"+x?"` (unclear). Until the
  second run a nudge was named after the largest push since the last rest.
- **A hand on the arm** is a change of over 2 Nm in the robot's external joint
  torques from their level in the first seconds (1 Nm until the second run,
  which found hands-off rests up to 1.1 Nm off and a hand 3 Nm or more); while
  there is one, nothing is read, and the script says so once: `still, but the
  torques read a hand (3.4 Nm): not read until it is off`. Each live line
  ends with that change (about 0 with hands off). The scale, a weight or a
  cable pulling on the arm counts as a hand too.
- **Pulls.** Type the forces first, with the arm at rest and your hands off
  it: `5 10 15`, or `+x 5 10 15` to fix the direction. Each time the scale
  then holds the arm still for 1.5 s, further out than the time before, with
  the torques over 0.5 Nm off their level when you typed, the next force is
  read.
- **Notes** (`cables held`) are read 3 s after Enter, so there is time to get
  in place. Enter alone reads at once.
- A live line comes every second while the arm moves, every 10 s while it is
  still. Everything printed also goes into the log as it goes (runs 1–2:
  `--log outputs/rest_offset_live.txt`; from the third, `--record` keeps a
  folder per run); Ctrl-C keeps it all.

1. Get this sheet's two files; nothing else changes.

```bash
cd /workspace/crisp_gym && git fetch origin claude/determined-faraday-1z6rx0 && git checkout FETCH_HEAD -- crisp_gym/scripts/rest_offset_live.py crisp_gym/scripts/rest_offset_readings.py
```

**Works:** no output; `git status` lists the two files as changed, as
expected.

2. Start. It homes the arm, sets the command where the arm is and switches on
the impedance controller, as every recorded episode starts. Then it watches
3 s and waits.

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/rest_offset_live.py --follower-config dric_oakcam_franka_umi --log outputs/rest_offset_live.txt --json outputs/rest_offset_live.json
```

**Works:** `homing to open_pose`, then `watching 3 s: do not touch the arm`
(do not), the table of command − measured from 0.00 to 3.00 s, `the TCP moved
... the command moved 0.00 mm`, `external joint torques then, hands off, Nm:`
with seven numbers, then `ready: ...`, ending `a hand on the arm shows as an
external torque change over 1 Nm`. If it says `no external torque sensor`
instead, the env config lacks the `ext_torque` sensor: carry on, but take your
hand off at once after each nudge (a hand holding the arm still reads as a
rest), and paste that line back.

3. **Nudges along x**, the part that matters most. Push the gripper about
   3 cm along +x (the x column of the live line goes more negative), let it
   come back slowly under your hand until it stops pulling, and take your hand
   off. Wait for `reading N "+x" (nudge, from the motion)` before the next.
   Three along +x, then three along −x. A `"+x?"`: push straighter and repeat.
4. **Scale pulls along x**, straight after the −x nudges, which leave the arm
   on the far side of its friction for a pull along +x. Hook the scale on the
   loop and hold it with the string just slack. Type `5 10 15` and Enter. Pull
   slowly along +x until the scale reads 5 N and hold it there until
   `reading N "+x 5" (pull 5 N, from the motion)` appears. Without easing off,
   go on to 10 N, hold until it is read, then 15 N. Never ease off between
   forces: friction then pushes the other way. After `all forces read: let go
   slowly`, let the arm come back slowly under the scale. Then along −x: type
   `5 10 15` again and pull along −x. If the scale showed another force when a
   reading came, write it down.
5. **y**, the same way: three nudges along +y, three along −y, then pulls
   along +y (`5 10 15`), then along −y (`5 10 15`).
6. **z**: press the gripper down about 3 cm and let it come back, three times
   (`"-z"`); lift it about 3 cm and let it come back, three times (`"+z"`).
   Then, if you have the weights, type `4.9 9.8 14.7` and hang 0.5 kg from the
   loop; once it is read, add the second 0.5 kg, then the third. Never take one
   off in between. Take them off together, slowly.
7. **The cables.** Type `cables held` and Enter, and within 3 s hold the
   gripper and camera cables away from the arm so they pull on nothing; keep
   holding until its reading appears. Type `cables normal` and Enter, and let
   them hang as usual. Twice each. A nudge read just after a cables line means
   the cables moved the arm: that answers the question too, so say so.
8. Type `q` and Enter (Ctrl-C works too). The summary follows, then
   `wrote outputs/rest_offset_live.json`.
9. Everything but the live lines, for pasting back:

```bash
grep -v "^   live" /workspace/crisp_gym/outputs/rest_offset_live.txt
```

**If** no reading comes once the arm is still after a nudge, the script says
why: `still, but the torques read a hand (X Nm)`. With your hands off, the
scale, the string or a cable pulls on the arm; free it. Nothing touching it:
the hands-off level has drifted; end with `q` and start again at step 2 (the
log keeps both runs). **If** a pull held still is not read: end with `q` and
start again with `--pull-hand-nm 0.3` added to step 2.

How to read it:
- **The first seconds.** As in the first run: x falls to about −4.5 mm within
  0.25 s while the command moves 0.00 mm. The external torques then are the
  hands-off level a hand is told from; every reading keeps them, with the
  joint angles, so the forces can later be estimated from the arm's own
  torque sensing.
- **`nudged both ways`.** `steady` is where the steady force alone would hold
  the arm, `band` the friction in mm. The first run points to a steady part
  near −10 mm and a band near 5 mm along x (or −3 and 12; see below): this
  decides. `OVERSHOT`: let the arm come back more slowly and repeat that axis.
- **`pulled with the scale`.** The stiffness each way, against the 400 N/m set
  and the 147–282 N/m the audit fitted from contact (along the TCP's own
  axes). `x both ways` gives the steady force along +x and the friction in N.
  The line after it turns the nudges' steady part into N at that stiffness;
  the two should agree to within about the friction.
- **The cables.** The x of the `cables held` readings against `cables
  normal`: a difference over about 1 mm means the cables push the arm.

**Paste back:** what step 9 prints.

**Result, first run (2026-12-18, owner, robot PC, `dric_oakcam_franka_umi`,
the first version, which took typed labels).** Command − measured after the
controller took over, base frame, mm:

| after | x | y | z |
|---|---|---|---|
| 0.00 s | 0.00 | 0.00 | 0.00 |
| 0.25 s | −4.43 | −0.31 | −0.88 |
| 1.00 s | −4.50 | −0.32 | −0.79 |
| 3.00 s | −4.52 | −0.32 | −0.75 |

- The arm leaves a command set at its own pose within a quarter of a second,
  along +x, while the command moves 0.00 mm: the recorded offset, live
  (5.7 mm in the recordings, 4.5 mm here, 1.8 N at 400 N/m), and a force, as
  sheet 23 Part C concluded. It then crept to −4.56 over half a minute.
- Typing while holding the arm did not work, so the pushes went unlabelled;
  the live lines show them. After pushes of about 3 cm along +x the arm came
  back only to x −17.5 and −14.5 (the second still for 16 s). After pushes
  along −x the lines show +8 and +10 while still drifting 0.4–1.1 mm/s, and
  then the arm moved by itself to about −5.5, still settling at 2.6 mm/s:
  most likely a hand held it at +8 and +10, and −5.5 is where it came to rest.
  After lifting and pressing along z, x went from −14.5 to −6.6. y and z have
  friction too: z rested 5.5 mm below its command after the x pushes and at
  −0.2 after the z ones; y at +3.3 after the y pushes.
- Two readings of x. If −5.5 is the rest after −x: the steady part is about
  −10 mm and the band about ±5 mm, about 4 N of steady force and 2 N of
  friction at 400 N/m (2.5 N and 1.3 N at 250 N/m). That fits the first
  seconds: a steady force larger than friction takes the arm off a fresh
  command to the near edge of the band, −(F_st − F_f)/K ≈ −5.5 mm, and −4.5
  was seen. The recorded 5.7 mm would then be that edge, with friction holding
  the rest of the force. If +8 and +10 were rests: a steady part of about
  −3 mm and a band of ±12 mm; but then friction (5 N at 400 N/m) beats the
  steady force (1.4 N) and the arm could not have left a fresh command, which
  it did. So the first reading is the likelier one. The nudges of this sheet,
  read with the hand known from the torques, settle it.
- Ctrl-C under `| tee` closed the pipe, the script's last prints failed, and
  the summary and the JSON were lost. The script now keeps its own log and
  writes the JSON after Ctrl-C too, and reads nudges and pulls from the
  motion.

**Result, second run (2026-12-18 13:17, owner, robot PC,
`dric_oakcam_franka_umi`, nudges read from the motion; no pulls, weights or
cables).**
- **The first seconds repeat to 0.01 mm:** x −4.23 at 0.25 s, −4.52 at 3 s
  (−4.52 in the first run too), y −0.33, z +0.21, the command still. Hands-off
  torques +0.11 −1.14 +0.16 −1.06 +0.24 +0.57 +0.03 Nm.
- **Seven nudges were read by themselves, but the summary's x line is wrong.**
  Reading 1 came after a push along +x, one along −x, a lift and a press down;
  it was named `"+x"` after the largest push since the last rest, though the
  arm came to rest from the press (`"-z"`). The rest straight after the +x push
  (x −17.68, still) was not read: its torque change, 1.1 Nm, counted as a hand.
  So `x after +x -11.53, after -x -9.63, band 0.95` compares two rests from
  inside the band. Readings 2–7 were named right; a few rests were missed
  because the next push came within 1.5 s.
- **x, every hands-off rest of both runs:**

| how the arm got there | x, mm |
|---|---|
| the controller took over: it slid along +x from 0 | −4.52 (both runs) |
| back from a −x push to +9.8 (not still yet when the next push came) | about −5 (first run −5.5) |
| back from a −x push to +27, fast (reading 6) | −9.63 |
| after y and z pushes (readings 1–5, 7) | −9.75 to −14.42 |
| back from a +x push (not read: 1.1 Nm) | −17.68 (first run −17.5, −14.5) |

- **x settles the first run's question.** The rests span −17.7 (back from +x)
  to −4.5 (sliding along +x): a steady part of about −11.1 mm and a friction
  band of at least ±6.6 mm, about 4.4 N steady and 2.6 N or more of friction
  at 400 N/m (2.8 N and 1.6 N at 250 N/m). The first run's first reading
  (−10 mm, ±5 mm) was the right one; its +8 and +10 were a hand, as here the
  arm held at +9.5 to +9.8 shows 3.4–3.8 Nm. A fresh command at the arm's own
  pose leaves it at the band's near edge, −4.5 mm: the 5.7 mm of the
  recordings. A long, fast return overshoots into the band (−9.63), so the
  farthest rest each way marks the edges, not the mean.
- **y:** back from +y −1.94 (reading 4), back from −y +1.91 and +0.58
  (readings 2, 5); all rests −2.26 to +1.91: steady about 0, band at least
  ±2 mm (0.8 N at 400 N/m).
- **z:** back from a lift +1.69 (reading 7), back from a press +3.93 and
  +5.77 (readings 3, 1); all rests +0.2 to +6.0: steady roughly +3 mm (the arm
  below its command, about 1.2 N down at 400 N/m), band at least ±2.9 mm. The
  pushes along x and y moved z too (+6.0 after a −y push): the friction is in
  the joints, so where a push along one axis ends depends on the others.
- **The hands-off torque level moves with where the arm rests.** At the read
  rests it changed by 0.29–0.98 Nm, mostly on joint 2, whose torque followed
  its own angle at about −22 Nm/rad (it rested 0.013–0.038 rad from its start
  angle). A hand holding the arm still: 3.0–14.2 Nm. So 2 Nm tells the two
  apart and 1 Nm does not.
- **Not measured yet:** the stiffness (no scale pulls, so the newtons above
  assume 400 or 250 N/m), the weights, the cables. `ready_text` still says
  "about 1 cm"; this sheet says 3 cm.

**Optional for the current plan (owner, 2026-12-29).** The third run measures
what the simulated models assume; the robot's model learns from the
recordings, at the controller setting they were made at. Sheet 32 gives the
stiffness at home.

**Third run (prepared 2026-12-21): x at home and where a press starts, every
sample recorded.** Notion's simulation now rests on numbers this sheet has
not measured: 400 N/m (assumed), 2.63 N of friction along the press (the band
above at 400 N/m, a lower bound) and a 4.44 N steady force, all at home only,
while the press happens in front of the button (Notion, back-off results log,
rounds 35–36; the corrector `arm_r36_s2` was trained at 400 N/m with 0–4 N of
friction). The press goes along base +x (owner). So this run measures x only,
at both places, with the second run's faults fixed:

- a nudge is named after where it came back from; a hand at a rest is a
  change over 2 Nm, and a rest it holds says so; a pull is judged against the
  torques when its forces were typed, at 0.5 Nm; the summary lists every rest
  with the hands off and takes the band from the lowest and the highest, the
  start included; the ready text asks for 3 cm, back slowly;
- `--record outputs/sheet24` keeps each start in a folder of its own,
  `outputs/sheet24/<date>_<time>/`: `log.txt` (everything printed),
  `report.json` (the readings, each line typed with its time, the summary,
  the settings) and `samples.csv` (every sample, 30 a second: time, TCP,
  command, command − measured, joint angles, external torques), each written
  as it goes. Nothing is overwritten, and any reading can be taken again
  later from `samples.csv`.

**You need** the scale and the string loop (above); without a scale, do the
nudges and the cables only: the band in mm still comes out, the newtons do
not. **Where a press starts**, the +x pushes and pulls move the gripper up to
6 cm toward the button (15 N at 250 N/m): take the button away, or stop 6 cm
short of it.

1. Get the three files; nothing else changes.

```bash
cd /workspace/crisp_gym && git fetch origin claude/determined-faraday-1z6rx0 && git checkout FETCH_HEAD -- crisp_gym/scripts/rest_offset_live.py crisp_gym/scripts/rest_offset_readings.py crisp_gym/scripts/rest_offset_summary.py
```

2. **At home.** It homes to `open_pose`, sets the command where the arm is
and watches 3 s: do not touch the arm.

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/rest_offset_live.py --follower-config dric_oakcam_franka_umi --record outputs/sheet24
```

**Works:** `recording into outputs/sheet24/<date>_<time>: log.txt,
report.json, samples.csv`, then as in the second run, ending `a hand on the
arm shows as an external torque change over 2 Nm`.

3. **Nudges along x.** Push the gripper about 3 cm along +x, let it come back
   slowly under your hand until it stops pulling, take the hand off, and wait
   for `reading N "+x"`. Three times; then three along −x (`"-x"`).
4. **Pulls along x**, straight after the −x nudges. Hook the scale on the
   loop, the string just slack, hands off the arm. Type `+x 5 10 15` and
   Enter; pull slowly along +x to 5 N and hold until `reading N "+x 5"`; go on
   to 10 N and 15 N without easing off; then let the arm come back slowly
   under the scale. Type `-x 5 10 15` and pull along −x the same way. If the
   scale showed another force when a reading came, write it down.
5. **Cables.** `cables held` and Enter, and within 3 s hold the gripper and
   camera cables away from the arm until its reading appears; then `cables
   normal`, letting them hang. Twice each.
6. `q` and Enter: the summary, then `wrote outputs/sheet24/<...>/report.json`.
7. **Where a press starts.** With the teleop, put the gripper where a press
   starts, pointing at the button as in a recorded press (the button taken
   away or 6 cm off). Stop the teleop, so that nothing else commands the arm,
   and start again where the arm is:

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/rest_offset_live.py --follower-config dric_oakcam_franka_umi --home none --record outputs/sheet24
```

**Works:** as step 2, without the `homing` line.

8. Steps 3 and 4 again (5 too, if there is time), then `q`.
9. Both logs without the live lines, for pasting back:

```bash
cd /workspace/crisp_gym && for d in $(ls -d outputs/sheet24/*/ | tail -2); do echo "== $d"; grep -v "^   live" "$d/log.txt"; done
```

**Keep** `outputs/sheet24`: copy it to the original GPU PC with the other
real-robot data.

How to read it:
- **The rests**, per axis: every hands-off rest, lowest first, with its
  reading and where it came back from. `(the lowest came back from +x, the
  highest from -x)`: both edges reached, so `steady` is where the steady force
  alone holds the arm and `band` the friction, in mm. At home the second run
  gave about −11 and ±6.6 (−17.7 back from +x, −4.5 the start). `not both
  edges seen`: push along that axis again, slowly.
- **The pulls.** `x both ways` gives the stiffness, the steady force along +x
  and the friction in N, the three numbers the simulation assumes (400 N/m,
  4.44 N, 2.63 N). `the rests' steady part at that stiffness` should agree
  with the steady force to within about the friction.
- **Home against where a press starts.** The same three numbers at both
  places support round 35's premise that the error is the same everywhere; a
  difference is what the simulation has to model.

**Paste back:** what step 9 prints.

**Result, third run:** not run yet.

---

## Sheet 25 · Before the first real press of the latch: the arm, the skins, the latch (robot PC; ROADMAP F8, F11)

**Mostly optional for the current plan (owner, 2026-12-29).** The robot's
model is trained on the recordings, so after step 1's files two steps are
needed: steps 2 and 7, the skins' topics and a minute of them at rest, to
read them live (ROADMAP F9; for step 7 close the gripper as in step 6, whose
arm script is not needed). Step 11, the latch's release force, was the third:
the recordings have given it since (sheet 37, 2027-01-01). The rest (Part A,
Part B's other steps, Part C) measures what the simulated models assume: run
it if a model trained in simulation is to run on the robot.

**Why (2026-12-21).** A corrector for the button press, `arm_r36_s2`, passes in
simulation with the friction sheet 24 found (Notion, back-off results log,
round 36). It adds the push under a measured-pose planner and backs off above
18 N. On the latch it fails that bar, and round 37's `arm_r37_s1` took its
place (2026-12-24: the stiffness row at the end). Both test the design: the
model that presses the real latch is trained on the real recordings (owner,
2026-12-25). Before it can press the real target, three things the simulation
assumes have to be measured:

- **the arm:** friction, steady force and stiffness along the press, with the
  controller's friction compensation off and on (Part A);
- **the skins:** which taxel is where, and how many counts make a newton
  (Part B). The model reads 12 × 6 taxels in newtons, zero when untouched. The
  real pads are 6 × 12 in raw counts, row by row (sheet 27 step 7: another
  order than the simulation's), so **it cannot read them yet**; Part B
  collects what that needs;
- **the latch:** its release force and travel (Part C).

**The target is the latch (owner, 2026-12-22):** the red part under the white
handle (聖益). The closed fingertips press it and the handle pops out. Each of
the 100 episodes of `franka_electricbox` holds such a press, so the latch's
position, the taxels it covers, whether its click shows and the direction of
the press come from them, offline (sheet 27).

**This sheet only measures.** No policy and no corrector runs, and the robot
presses nothing by itself.

**The machine.** The robot PC, in the pixi environment
`crisp_gym:humble-lerobot`, the robot running as for recording. Written so that
an assistant on that PC can carry it out with the owner:

- Never `git pull`, commit or push there: it holds files that are on no GitHub
  branch (the env config `dric_oakcam_franka_umi` for one). Step 1 fetches four
  files and leaves the rest as it is.
- Ask the owner before each step that moves the arm or changes a controller
  setting. The owner keeps the stop button in reach and runs the interactive
  script in their own terminal; the assistant prepares commands, runs the
  logger (it only listens) and reads the files.
- The only setting this sheet changes is `use_friction`, and step 5 puts it
  back. Leave the stiffness and the error limits alone.
- Never push the gripper with more than 20 N. If the arm gives way, creeps by
  itself or buzzes: let go, stop, write down what happened.

**Directions.** The press is taken to go along base **+x**: at home the closed
fingertips point along +x. For the latch, sheet 27
prints where the fingertips point at the touch (`the fingertips (TCP z) at the
touch point along base x y z`); if that is far from `1 0 0`, say so before
Part A, whose steps are along x. `gap_x` is command − measured in x, mm (sheet
24's sign): it goes up when the arm is pushed towards −x, as a press pushes it.

**You need** a digital kitchen scale to 2.5 kg or more, a rigid flat disc about
as wide as the latch's red part, a pencil with an eraser, calipers, a phone
for photos. For sheet 24's pulls also its luggage scale and string; without
them skip the pulls, step 9 gives the newtons for the direction of the press.

1. Get the files, and read this sheet and sheet 24's third run there. If the
first command lists any of the four as changed, show the owner `git diff` of it
before the second, which overwrites them.

```bash
cd /workspace/crisp_gym && git status --short crisp_gym/scripts
```

```bash
cd /workspace/crisp_gym && git fetch origin claude/determined-faraday-1z6rx0 && git checkout FETCH_HEAD -- crisp_gym/scripts/rest_offset_live.py crisp_gym/scripts/rest_offset_readings.py crisp_gym/scripts/rest_offset_summary.py crisp_gym/scripts/log_skins.py && git show FETCH_HEAD:RUN_SHEETS.md > /tmp/RUN_SHEETS.md
```

2. The controller as it is now (nothing moves), and the skins' topics.

```bash
ros2 param get /cartesian_impedance_controller use_friction; ros2 param get /cartesian_impedance_controller task.k_pos_x; ros2 topic list -t
```

**Works:** `False` and `400.0` are what the bring-up file says; write down what
it prints. Another node name: `ros2 node list`. If the list has no topic with
the taxels, look in the owner's recording tool, which stores
`extra.tactile.left/right`; if the skins are not on ROS at all, stop Part B and
say so. Copy the text of `dric_oakcam_franka_umi` into the results: it exists
only here.

### Part A · The arm (optional)

3. **As it is now:** sheet 24's third run, as written there (x only, at home
and in front of the latch, where a press starts).

4. **With friction compensation on,** after the owner's yes. Only the nudges
along x, at home:

```bash
ros2 param set /cartesian_impedance_controller use_friction true
```

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/rest_offset_live.py --follower-config dric_oakcam_franka_umi --record outputs/sheet25/friction_on
```

While it runs, `ros2 param get` in a second terminal must still say `True` (the
env config may load its own values). Watch the arm for 10 s with the hands off
before the first nudge; if it creeps or buzzes, end with `q` and go to step 5.
Then three nudges along +x and three along −x, and `q`.

5. Put it back to what step 2 printed, and check.

```bash
ros2 param set /cartesian_impedance_controller use_friction false && ros2 param get /cartesian_impedance_controller use_friction
```

**How to read it.** Each summary's x line: the lowest and the highest rest,
`steady` and `band`. The band may not shrink with the compensation on: if it
depends on the joints' speed, as its parameters suggest (not checked), it does
little for an arm standing still. That is a result too.

### Part B · The skins against a known force (optional, except step 7)

6. **Hold the arm.** Stop the teleop, so that nothing else commands the arm.
Home it, close the gripper (homing opens it), then in the owner's terminal:

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/rest_offset_live.py --follower-config dric_oakcam_franka_umi --home none --record outputs/sheet25/arm
```

Leave it running until step 10; its `samples.csv` records the arm all the time.
Check that the gripper stays closed. The nudge readings it prints meanwhile do
not matter.

7. **The zero.** Nothing touches the fingers. In a second terminal, with the
two topics of step 2:

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/log_skins.py --topics /LEFT /RIGHT --out outputs/sheet25/skins_zero_start --seconds 60
```

**Works:** a line a second with each topic's messages and sum, then per topic
the number of messages and taxels (72 expected), the rate and the longest gap.

Every step below is a run of its own: the same command without `--seconds`, a
new `--out` folder each time, Ctrl-C at the end.

8. **The map** (`skins_map_left`, then `skins_map_right`). Press the eraser on
the pad's four corners, then its centre, about 3 s each with a pause between,
in the same order on both pads. Photograph the pads and write down which corner
came first. Measure the pad's active area in mm.

9. **Known forces.** Tape the disc on the scale, hold the scale upright with
its plate towards the fingertips and zero it in that position. Push the disc
along −x, towards the robot, and hold each force about 3 s. Never ease off on
the way up, nor push harder on the way down. Each run three times over:

| run | the disc on | forces, N |
|---|---|---|
| `skins_left` | the left pad only | 0, 5, 10, 15, 10, 5, 0 |
| `skins_right` | the right pad only | 0, 5, 10, 15, 10, 5, 0 |
| `skins_both` | the middle of both pads, as in a press | 0, 5, 10, 15, 20, 15, 10, 5, 0 |

The scale shows 510 g for 5 N, 1020 for 10, 1530 for 15 and 2040 for 20. The
order tells the forces apart afterwards, so nobody types; write down any force
that was another. **Stop and say so** if the sums do not rise with the push:
the method needs the press to go into the skins (sheet 13 found only a weak
link, in another task).

Then three short runs, for the skins' threshold and their delay:

| run | what | forces, N |
|---|---|---|
| `skins_light_left`, then `skins_light_right` | the pencil taped on the plate in place of the disc, the scale zeroed with it; its eraser on the pad where the latch presses it (the fingertip end) | 0, 0.1, 0.2, 0.5, 1, 0, three times over |
| `skins_taps` | the disc on the middle of both pads, as in a press | three short, sharp taps of about 10 N, 2 s apart |

The light holds read 10, 20, 51 and 102 g. Sheet 27 found the untouched pads
read exactly 0, so the skins drop readings under some threshold; these holds
find it. The taps show how late the skins arrive against the arm.

10. The zero again (`skins_zero_end`, 60 s), then `q` in the owner's terminal.

**What to compute.** `t_s` is one clock in all files (`time.monotonic()` of the
PC): for each hold take the median of the skins' rows and of `gap_x_mm` in
`samples.csv` over the same seconds.

- **Map:** the taxels each corner lights, so which edge is row 0 and which is
  column 0 (expected 6 rows × 12 columns, row by row: sheet 27 step 7). Taxels
  that never read, and taxels that read untouched. The 26 that sheet 27 never
  saw lit (left 29, 41, 46, 47, 53–59, 68–71; right 42, 53–55, 58, 59, 66–69,
  71) are alive, the owner says: the mechanism keeps them from being pressed
  (2026-12-25). Do not count them as dead if the map does not light them.
- **Noise at rest:** each taxel's standard deviation over `skins_zero_start`
  and `skins_zero_end`, in N once the counts per newton are known; per pad the
  median and the largest, and which taxels are the largest. Sheet 27 found the
  untouched pads read exactly 0, so expect 0: the threshold says more.
- **Threshold** (`skins_light_left`, `skins_light_right`): the lightest hold at
  which the pad's sum leaves 0, in mN, and the smallest reading above 0 that
  any taxel gives in any run, in counts and in mN (over the pad's counts per
  newton, taking the taxels as alike).
- **Counts per newton,** per pad (`skins_left`, `skins_right`): the pad's sum
  less its zero against the force. The slope of a line through 0, the largest
  error from it in %, whether it bends, and whether the way down reads as the
  way up.
- **Both pads** (`skins_both`): each pad's sum less its zero over its own
  slope, the two added, against the force, in % at each step.
- **The arm** (`skins_both`), with g = `gap_x_mm` / 1000: on the way up
  P = K·g + F_steady + F_friction, on the way down
  P = K·g + F_steady − F_friction. A line through each, only over the holds
  where the arm had really moved. So K is the slope, F_steady the mean of the
  two values at g = 0, F_friction half their difference.
- **Delay** (`skins_taps`): for each tap, when the skins' sum starts to rise
  against when the external joint torques in `samples.csv` start to change
  (`tau1_nm` to `tau7_nm`, the joint that changes most), both on `t_s`; the
  median over the taps. `samples.csv` has 30 rows a second, so this is good to
  about 33 ms: enough to see a delay of a frame (67 ms). Without the env's
  `ext_torque` sensor those columns are blank: use `gap_x_mm`, which the
  friction makes late.

### Part C · The latch (optional; step 11 since 2027-01-01)

Sheet 37 read the release force from the recordings: 5 to 10 N with the
fingertips at the lower edge of the red part, much more where they stood higher
up or beside its middle. Whether the place is the reason a finger can tell:
press the red part at its lower edge, then higher up.

11. **Release force and travel, no robot.** The box as in the recordings, the
handle in. A latch fixed on the door cannot go on the scale, so the scale goes
on the latch: zero it held upright, then press its plate (or the disc taped on
it) on the red part, along the direction the fingertips press it, slowly until
the handle pops out. The highest reading, five times, pushing the handle back
in between. With the calipers: how far the red part goes in until it releases,
how far in full, and its size where the fingertips meet it.

12. **Position.** Measure it, with the logger writing the arm's pose too. The
recordings give no one position: the box was moved between episodes on
purpose (owner, 2026-12-23), and sheet 27 gives only the range it was in.

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/log_skins.py --topics /LEFT /RIGHT /current_pose --out outputs/sheet25/latch_position
```

With the teleop and the gripper closed, the owner brings the fingertips to the
red part until they **just touch** (the sums start to rise, under about 2 N),
holds 2 s, backs off 5 cm. Five times. The measured position at each touch: the
mean and the spread in x, y and z.

### How to read it all

| result | what it means |
|---|---|
| on a fresh command the arm slides towards the latch by itself (x after 3 s below 0), at home and where a press starts | the steady force towards the latch beats the friction there, as the simulation assumes (at home 4.44 N against 2.63 N, at 400 N/m) |
| x stays at about 0 on a fresh command, or a hands-off rest in x is above 0 | the friction holds against the steady force, and under the measured-pose planner the arm stalls short of the latch. In simulation, at 5 and 6 N of friction against 4.44 N, it stopped about 10 mm before the cap and clicked 0 %, except 8–16 % at 5 N with the button believed 10 mm lower (Notion, back-off results log, 2026-12-22): the planner asks for less lead than the friction needs, and the corrector, trained only with friction below the steady force, adds nothing before contact. A limit of the planner, not of the back-off; what fixes it is not tested, the owner decides |
| friction along x up to 4 N | inside the model's training (0–4 N). In simulation, with 4.44 N of steady force, 0 of 800 stress setups stayed over 18 N for more than 0.5 s at 2.63 N and 2 of 800 at 4 N (3 of 4 seeds pass, 2026-12-22) |
| more than 4 N, the arm still sliding as in the first row | outside the model's training; not tested in simulation |
| stiffness about 400 N/m delivered (the disc's slope) | what the simulated models need on the latch (the robot's model, trained on the recordings, needs the setting they were made at: next row). In simulation, on an arm delivering 400 N/m (steady 4.44 N, friction 2.63 N), `arm_r36_s2` released 36–48 % of normal latches (B 53 %), but in 22 of 800 stress setups it stayed over 18 N for more than 0.5 s, at most 1.5 s, 20 of them after the release, against the latch's end stop: it fails the 18 N bar on all four seeds (Notion, back-off results log, 2026-12-23). Round 37's `arm_r37_s1` (2026-12-24): 0 of 1,000 stress setups over 18 N for more than 0.5 s on the latch, seeds 2/5/8/11/30, and none on the plain button; it passes the 18 N bar on 3 of 5 seeds on the latch (every failure a releases cell 16–26 points under B on that seed, mostly with the position right; over all seeds that cell is about 10 points under B) and on 5 of 5 on the plain button. It tests the design: the model that presses the real latch is trained on the real recordings (owner, 2026-12-25) |
| about 260 N/m delivered, as sheet 27 found in the recorded presses (400 set) | on such an arm, in simulation, `arm_r36_s2` and B release the latch 0–2 % and the plain button 0 %: after the touch the command leads by about 4 mm against 10–11 mm, too little push to release. For a model trained in simulation: a higher setting (about 615 N/m, if 0.65 of it is delivered) or training again. The robot's model is trained on the real recordings (owner, 2026-12-25), which were made at the 400 setting: keep that setting for it, since a higher one would push harder than in its training data. This sheet changes no setting |
| the steady part at home and where a press starts more than 2.5 mm (1 N) apart | zeroing the arm's reading at home is not enough; an earlier model stopped clicking with this reading 2 N off |
| counts within about 15 % of a straight line, on both pads | one number per pad is the calibration |
| more than that, or a zero that drifts | a curve per pad, or skins like these in the training |
| the latch releases at 4–16 N, 3–8 mm in | inside the simulated latch's range (`latch.py`, outside the repo: a snap in 63 % of setups, then 2 mm free and an end stop) |
| the latch's position known to about 2 mm sideways (step 12's spread) | needed, wherever the position comes from (a touch, a camera). In simulation, the latch on the 400 N/m arm, each millimetre off sideways costs `arm_r36_s2` 3.5–5 points of releases: 46.5 % with the position right, 38–42 % at 2 mm off, 30–34 % at 4 mm, 17–25 % at 6 mm (B 44–45, 34–40, 21–33 %); its largest force stayed at most 22.6 N (2026-12-23). A light touch can give it: in simulation the skins placed the latch within a median 0.5 mm at the first touch, and touching, backing off and pressing again released 56 % with the latch read 4 mm off and 51 % at 8 mm; started straight above the latch as read (55 mm up), 67 % and 57 %, as many as with no error at 4 mm (2026-12-24). So with a touch the camera needs about 8 mm. With `arm_r37_s1` the same procedure released 81 / 74 / 54 % with the latch read 0 / 4 / 8 mm off, 1 of 800 stress setups over 18 N for more than 0.5 s (0.73 s). Step 12's spread shows what a touch gives by hand |
| taxels that never read (step 8's map), on either pad, other than the 26 the mechanism keeps from being pressed | in simulation the model reads them as no force and backs off too early: `arm_r37_s1` released 31 % of latches with 5 % of the taxels dead, 20 % with 10 % dead, 6 % with 20 % dead (46 % with none; never more than 1 of 800 stress setups over 18 N for more than 0.5 s). Filling each dead taxel with the mean of its live neighbours, from this map, brought it back: 43 % with 10 % dead, 42 % with 20 % (2026-12-24). The filling is simulated only (`proto_notice.py SKIN_FAULT_FILL`, outside the repo); the owner decides whether the robot gets it |
| the 26 taxels the mechanism keeps from being pressed (sheet 27; alive, the owner says) | they read 0 in every real press: 21 % of the left pad, 15 % of the right. The robot's model is trained on the real recordings, so it sees them at 0 in training and on the robot alike: nothing to fill. The simulation is not changed to match; it tests the design and does not copy the real pads (owner, 2026-12-25) |
| taxel noise at rest under about 20 mN (each taxel's spread over the zero runs) | in simulation 20 mN per taxel, with readings under three times it set to zero, changed nothing (`arm_r37_s1`: 47 % of latches released), and the skins still placed the latch within 2 mm in 80 % of first touches; at 40 mN 61 %. At the first touch the largest taxel reads about 67 mN. Sheet 27 found the untouched pads read exactly 0 (noise 0), so expect 0 here: the next row says more |
| the skins' threshold (step 9's light holds): a taxel reports from about 60 mN or less | as in the simulation's noise test, which set readings under 60 mN to zero: no harm to `arm_r37_s1`, and the skins placed the latch within 2 mm in 80 % of first touches. With readings under 120 mN set to zero (40 mN noise), 61 %; the corrector was not tried there. At the first touch (0.5 N over about 26 taxels) the largest taxel reads a median 67 mN, so above that the first touch shows late or not at all |
| the skins late against the arm's pose (step 9's taps) | in simulation one frame late (67 ms) cost `arm_r37_s1` 10 points of releases with the position right, two frames (133 ms) 20 points, with no stays over 18 N; a delay of up to 200 ms did not change where the skins placed the latch. In the recordings (sheet 27) each frame held a skin row a median 5 ms old, but once a right-skin row 2.4 s old while that stream never paused over 0.19 s: a policy that reads the skins the same way can meet such a row |
| the latch 20–25 mm from where the model is told | in simulation the fingertips came down on the flat panel beside it and pushed about 14 N (median, largest 23.5 N), never over 18 N for more than 0.5 s (0 of 400 setups; B 4 of 400, up to 46 N). Only a flat panel was simulated, not the handle or the door's edge |

**Paste back** (or write `outputs/sheet25/results.md`), marking what was
estimated and not measured:

| quantity | value |
|---|---|
| date; `use_friction` and `k_pos_x` as found | |
| x rests lowest / highest / steady / band, mm: at home; where a press starts; at home with compensation on | |
| x after 3 s on a fresh command, mm, each run | |
| sheet 24's pulls, if made: stiffness, steady force, friction | |
| from the disc: stiffness up / down (N/m), steady force, friction (N) | |
| left pad, right pad: counts per N, largest error %, bends? same way down? | |
| both pads added against the scale, % at 5 / 10 / 15 / 20 N | |
| each pad's zero at the start and at the end, counts | |
| pad layout: rows × columns, the edges of row 0 and column 0, size in mm | |
| taxels that never read, and that read untouched, left / right | |
| taxel noise at rest, mN: median and largest, left / right | |
| the skins' threshold: the lightest hold that lit each pad, mN; the smallest reading above 0, counts and mN | |
| the skins' delay against the joint torques at the taps, ms: each tap, median | |
| the skins' topics and message types, rate, longest gap | |
| latch: five release forces (g), travel to the release / in full, the red part's size | |
| latch position: step 12's median and spread x / y / z | |
| the text of `dric_oakcam_franka_umi` | |
| anything unexpected | |

**Keep** `outputs/sheet24` and `outputs/sheet25`, photos included: copy them to
the original GPU PC with the other real-robot data.

**Then:** nothing more on the robot for the press: sheet 27 measures the
recorded latch presses offline, in place of sheet 26's robot parts.

**Result:** steps 4 and 7 were run on 2026-12-29 (below), the others not yet.
The sheet was rewritten for the latch on 2026-12-22, its reading table
updated on 2026-12-23 with the latch's simulation results (stiffness,
position, a miss) and on 2026-12-24 with round 37 and the skins' faults (dead
taxels, noise, latency). On 2026-12-25 step 9 gained light holds for the
skins' threshold and taps for their delay, and the 26 taxels sheet 27 never
saw lit are marked alive (owner); the robot's model is trained on the real
recordings, and the simulation tests the design (owner). `log_skins.py` was
run against ROS 2 Humble with made-up skins (two topics of different types at
200 Hz, none lost), not on the robot. Since 2026-12-27 the two stiffness rows
say that the robot's model, trained on the recordings, keeps the controller
setting they were made at; the higher setting is for models trained in
simulation.

**Result, step 4 (2026-12-29 05:44 UTC, owner, robot PC,
`dric_oakcam_franka_umi`, `outputs/sheet25/friction_on/20261229_054400`).**
Compensation on: `use_friction` read `True` just before the run; the read
during the run was not pasted.

- **The first seconds as with it off (sheet 24):** x −4.51 mm at 0.25 s and
  −4.65 at 3 s (off: −4.23 to −4.43, then −4.52), y −0.32 (off −0.32,
  −0.33), z −0.84 (off −0.75, +0.21), the command still. Hands-off torques
  −0.34 −1.16 +0.23 −1.10 −0.13 +0.57 +0.03 Nm, within 0.45 Nm of sheet 24's
  second run.
- **Six nudges, one each way along each axis** (the sheet asked for three
  along +x and three along −x), all read from the motion at 0.3–1.0 Nm; a
  hand holding the arm still at x +22 mm (6.4 Nm) was rightly not read. The
  pushes took the arm 22–46 mm off its command, and it came back within
  about a second, not slowly.
- **x: the band is where it was.** Rests from −16.54 (back from +x) to −4.65
  (the start, sliding along +x): steady −10.59 mm, band at least ±5.95 mm,
  about 4.2 N and 2.4 N at 400 N/m (2.6 N and 1.5 N at 250). Off: −17.7 to
  −4.5, steady −11.1, band at least ±6.6; there the returns from +x stopped
  anywhere from −14.5 to −17.7, and this run's one return lies inside that.
- **y and z within what sheet 24 saw:** y from −2.44 (back from +y) to +1.26
  (back from −y), steady −0.6, band ±1.85 mm (off: about 0, ±2; the summary
  says not both edges were seen only because its lowest, −2.46, came after
  the +z push); z from −1.98 (after the +y push) to +6.34 (back from −z),
  steady +2.2, band at least ±4.2 mm (off: about +3, ±2.9).
- **Also:** the three "exists in 2 config paths" warnings name the same file
  twice: the robot PC's `CRISP_CONFIG_PATH` includes the repo's own config
  folder, which crisp_gym also searches by default. They are harmless.
  Which copy of the four duplicated configs wins (ROADMAP F11) still needs
  the `echo`: the variable may list crisp_py's folder first. The closing
  "exception was never retrieved: Failed to publish: publisher's context is
  invalid" came after the report was written, from a publish after ROS shut
  down: harmless too.

**Candidate: the compensation does nothing for an arm at rest,** as this
sheet expected if it acts on the joints' speed. It holds only if it stayed on
during the run. The env applies a Cartesian parameter file at start only if
its config names one (`cartesian_control_param_config`, null in all the
repo's Franka envs); a file found only in crisp_py's config folder would load
without a warning, and one with `use_friction: false` would give exactly this
result. This line settles it (null: it stayed on):

```bash
cd /workspace/crisp_gym && grep -n cartesian_control_param_config crisp_gym/config/envs/dric_oakcam_franka_umi.yaml
```

**Settled (2026-12-29):** it printed `cartesian_control_param_config: null`,
so the compensation stayed on through step 4: on, the arm rests at home as
with it off (one run each).

**Next: step 5**, back to what step 2 printed (`false` in the bring-up's
`config/fr3/controllers.yaml` on the branch), so that sheet 32 and the first
deploy run with the setting as found. `use_friction` read `False` again on
2026-12-29 (sheet 32 step 2).

**Result, step 7 (2026-12-29 05:58 UTC, owner, robot PC,
`outputs/sheet25/skins_zero_start`).** The skins' topics are
`/left/hit/tactile_data` and `/right/hit/tactile_data` (step 2's listing was
not pasted), both `dric_msgs/msg/TactileStamp` (the run's `summary.json`): a
header with a stamp, `force_x`, `force_y`, `force_z`, then `data[0]` …
`data[71]`, the taxels (the CSV's first line).

- **The stream matches the recordings':** 13,577 and 13,574 messages in
  60 s, 226.3 and 226.2 Hz (the recordings' raw skins: about 223 Hz), 72
  taxels in each, none of another shape. The longest gaps, 7.8 and 8.7 ms,
  are about two periods: at most one message missed at a time. The two pads
  stayed within 3 messages of each other.
- **At rest every taxel read 0:** the 72 taxels of the last message of each
  second summed to 0.0 on both pads, all 60 seconds; the other messages are
  in the CSVs, not checked here. So there is no offset to take off and no
  noise at rest, as in the recordings, where an untouched taxel reads 0 (the
  26 never lit read 0 in every frame).
- **For F9:** the live reader can subscribe to these two topics. The message
  carries its own stamp, which the recordings keep as `source_stamp_ns`, and
  three forces they do not keep. `dric_msgs` is the owner's package, on the
  robot PC only, so a reader must import it only where it runs.

---

## Sheet 26 · The real button pressed, the skins recording: replaced by sheet 27 (ROADMAP F8, F11)

**Where it comes from.** Written on Notion on 2026-12-22 as "Button press with
the skins — task for the robot PC (results go here)", under the back-off
results log. Its two robot parts are not needed any more: the target is the
latch, not a loose button (owner, 2026-12-22), and each of the 100 episodes of
`franka_electricbox` already holds a press of it with the skins at about
220 Hz. Sheet 27 measures those, offline. The robot parts as written are on the
Notion page and in git at `63b39e9`.

**What the recordings replace.** Part 2, the presses with the teleop: which
taxels the latch covers, whether its release shows in the skins, how far the
command leads the arm at that moment, and the push at the TCP from the joint
torques there (sheet 27). Part 1, the loose button on the scale pushed against
the held fingertips, has no counterpart for a latch fixed on a door: its force
and travel are measured in sheet 25 Part C, with the scale held against the
latch.

**What still needs the robot: sheet 25.** Part A: whether the friction at home
and in front of the latch beats the steady force towards it. Part B: counts per
newton from the disc on the scale, and the eraser map. The recordings' only
force is the joint torques', which cannot read below about 4 N. Part C: the
latch's release force and travel.

**One gap.** The recordings hold no presses made off the middle on purpose
(Part 2's presses 7–10, 5 mm to each side). How far the touch point spreads
over the 100 episodes (sheet 27's latch position) shows how much it varies
anyway.

### The definitions (`crisp_gym/util/press_events.py`; sheet 27 uses them)

- **Zero**, per taxel: the median over a stretch with nothing touching (sheet
  27: each episode's first second). **Noise**: its standard deviation there.
- **Pad sum** S: the sum over the pad's 72 taxels of (reading − zero).
  **Both** = S left + S right.
- **A press**: on the robot, a stretch where Both is above 5 % of the run's
  largest Both, stretches less than 1 s apart being one press. A recorded
  episode holds other contacts too, so sheet 27 takes a contact as Both above
  100 counts and above 5 × its noise, joins contacts less than 0.3 s apart,
  and drops those shorter than 0.1 s. It finds the press from the arm first:
  frames with the gripper closed and the arm feeling contact (a joint 2 Nm
  from its rest) that push along the fingertips over 2 N, joined and dropped
  as contacts are, and reach 5 N; each such press pushing hardest within
  40 mm of the latch position from the arm is a try. The episodes hold
  retries, so the press is the try that worked: the owner's mark from the
  wrist camera, else a rule (the last try before the door's pull). The skins
  saw it if one of their contacts overlaps it within 0.3 s, and that contact
  (the largest) is the press. Without joint torques: the first contact with
  the gripper closed at its touch. Touch = the contact's start, release = its
  end.
- **Snap**: the largest fall of Both within 0.2 s between touch and release
  after which Both settles above 30 % of the press's peak: the fall's lowest
  point is above that, and the median of the 0.1 s that follow is not lower
  than the lowest point. In % of Both where the fall starts. Under 5 %: no
  visible snap. **Click** = the start of the snap; with no snap, the peak. The
  Notion text asked only that the fall end above 30 %, which takes the top of
  an ordinary release for a snap; a release keeps falling, so the settling
  rules it out (2026-12-22).
- **Lit taxel**: reading − zero above 5 × its noise and above 1 count.
- **Centroid**: the mean row and column weighted by (reading − zero), negatives
  as 0, with row = index ÷ 9 and column = index mod 9 (index order; sheet 25's
  map says which edge is which).
- **The arm**: the command lead = command − measured position at the click,
  mm, in the base frame and in the TCP frame (TCP z: where the fingertips
  point), and the largest lead along TCP z in the press; the push from the
  joint torques (the torque the robot exerts: positive along TCP z is a push
  where the fingertips point). On the robot it was to
  come from the pose messages nearest in time; in the recordings it comes from
  the frames.
- If sheet 25 gave counts per newton, also give each pad's sum in N.

**Result:** replaced by sheet 27 on 2026-12-22; the robot parts were not run.

---

## Sheet 27 · The latch presses already recorded, offline (original GPU PC; ROADMAP F8, F11)

**Why.** The press target is the latch: the red part under the white handle
(聖益), which the closed fingertips press until the handle pops out (owner,
2026-12-22). Each of the 100 episodes of `franka_electricbox` holds such a
press, with the skins at about 220 Hz in `tactile_raw/` beside the dataset.
This sheet measures them with sheet 26's definitions, in place of sheet 26's
robot parts, and of sheet 25 step 12 while the box stays where it was: which
taxels the latch covers, whether its release shows in the skins, how far the
command leads the arm at that moment and the push the joint torques give
there, how far the arm moves from touch to click, which way the fingertips
point, where the latch is and how much the touch point varies. And the pads
untouched: dead taxels, taxels that read with nothing touching, and how far
the zero drifts between episodes.

**What it cannot give** (sheet 25, on the robot): newtons below about 4 N (the
only force here is the joint torques'), counts per newton from a known force
(Part B), the latch's release force and travel by scale and calipers (Part C),
the arm's friction (Part A). Nor presses made off the latch's middle on purpose
(sheet 26's presses 7–10): the natural spread of the touch point stands in.

**The machine.** The original GPU PC, with the paths of sheets 12–15 and 23.
Read-only on the dataset: it writes its reports, the pictures and the CSV you
mark, all in `outputs`. Steps 2 and 5 take under a minute each (2 s for 10
fake episodes of the same size), with numpy, pandas and pyarrow, as
`inspect_tactile.py` (sheet 13). Step 3 decodes the wrist camera with PyAV,
which lerobot installs, and draws with Pillow; not yet timed on the real
video.

**How it finds the press.** One clock for everything: `episode_<N>_frames.csv`
gives each frame the recording PC's monotonic time when it was gathered, and
the raw rows carry their `receive_monotonic_ns`. The dataset keeps no stamp, so
the script first checks the join: each frame's skins should equal a raw row
received before the frame was gathered. Each taxel's zero and noise come from
the episode's first second. A contact is Both above 100 counts and 5 × its
noise. The arm finds the press first, so that the skins can be checked
against it: the arm presses where, with the gripper closed and the arm feeling
contact (a joint 2 Nm from its rest), it pushes along the fingertips over 2 N
and reaches 5 N. The latch position from the arm is the median, per block, of
where each episode's first press pushed hardest, and every press pushing
hardest within 40 mm of it is a try. The episodes were teleoperated, and the
operator often pressed more than once before the handle popped out (owner,
2026-12-22); the gripper stays closed all episode but the start, so it does
not say which try worked either. The wrist camera does: step 3 draws every try
of 20 episodes, you mark the try after which the handle is out (step 4), and
step 5 uses your marks. Where there is no mark a rule picks, by default the
last try before the door's pull: the first pull back along the fingertips,
over 2 N and reaching 5 N, after the first try. Step 5 scores it and four other
rules (the last try, the first, the hardest push, the largest snap the skins
saw) against your marks. The skins saw the press if one of their contacts
overlaps it, give or take 0.3 s, and that contact is measured. Every touch
more than 15 mm from its block's median is listed, so that a wrong pick shows.
A block is a run of episodes recorded without a pause over 10 minutes: one
session, the box in one place.

1. Get the newest code. The last line names the commit that last changed the
scripts: `1b724dd` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/latch_presses.py crisp_gym/scripts/latch_attempts.py crisp_gym/scripts/latch_summary.py crisp_gym/scripts/latch_frames.py
```

2. All episodes, episode 72 in full (the one in the owner's photos, taken at
evenly spaced frames: the fingertips are at the latch near frame 135, 9 s in),
and a line per episode. The printout also goes to a file, and every number to a
JSON file, both in `outputs`.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/latch_presses.py /workspace/datasets/franka_electricbox/lerobot --show 72 --per-episode --json /workspace/team/anglica/outputs/latch_presses.json | tee /workspace/team/anglica/outputs/latch_presses.txt
```

**Works:** the first line says `100 episodes`, with no `no raw skins for`.
Then the join, each skin untouched, the push against the command lead, the
tries at the latch per episode, the door's pull, `no marks yet`, the presses
the arm found and how many the skins saw, the presses' numbers (p10, median
and p90), the latch position per block, the skins against the push, a table of
one line per episode, episode 72 in full (each arm press with its frames,
which of them are tries, the door's pull), and `wrote …/latch_presses.json`.

3. The wrist camera at every try of 20 episodes, spread over those with more
than one try: one picture per episode and the CSV to mark, in
`outputs/latch_frames`.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/latch_frames.py /workspace/team/anglica/outputs/latch_presses.json --count 20
```

**Works:** `20 episodes, N tries: the pictures in …/latch_frames, to mark:
…/latch_frames/attempts.csv`. `No module named 'av'` or `no video`: paste it
and stop.

4. Mark them. Open each `episode_<N>.png` in `outputs/latch_frames`: a row per
try, with the wrist camera 0.5 s before it, at its hardest push, and 0.5 s and
2 s after it ends, each with its frame number. In `attempts.csv`, put `1` in
the `success` column of the try after which the handle sticks out. If none of
an episode's tries did it, leave its lines blank: it still counts as looked
at. `note` is free. Neither the pictures nor the CSV say which try a rule
picks. Any image viewer and text editor will do, or copy the folder to your
laptop and the CSV back.

5. Again, with your marks.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/latch_presses.py /workspace/datasets/franka_electricbox/lerobot --success /workspace/team/anglica/outputs/latch_frames/attempts.csv --per-episode --json /workspace/team/anglica/outputs/latch_presses_marked.json | tee /workspace/team/anglica/outputs/latch_presses_marked.txt
```

**Works:** `the try that worked: your mark in 20 episodes`, then `each rule
against your marks`, and the tries that worked against those that failed
before them.

6. *Only if* step 5 finds the press in fewer than 90 episodes, lists presses
the skins missed, or lists episodes far from their block: up to five of them in
full. The numbers below are examples; use the episodes step 5 names.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/latch_presses.py /workspace/datasets/franka_electricbox/lerobot --success /workspace/team/anglica/outputs/latch_frames/attempts.csv --show 12 40 77
```

7. The pads' layout (seconds: it reads only step 5's JSON; step 1's `git pull`
first, for `pad_layout.py`). At episode 70's click (step 6) each pad's 72
values form one patch only when read as 6 rows of 12, not as the 8 rows of 9
the code assumes. This scores the ways of folding the 72 values that a
fingertip pad could have (6 × 12, 8 × 9, 9 × 8, 12 × 6, row by row or with
every other row running back) over every click in the JSON.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/pad_layout.py /workspace/team/anglica/outputs/latch_presses_marked.json
```

**Works:** `pad layout from the 72 values at N clicks` (N near 190: both pads
at each of the 95 clicks the skins saw), eight folds best first, and a `best:`
line.

**Read:** the best fold is how the values are stored; `wins` near 100 % means
the episodes agree on it. The fold marked `<- what the code assumes` is 6 x 12
since the owner's go-ahead (2026-12-23; it was 8 x 9 before). Another fold
best: what the code read in that layout was wrong, and `press_events.COLUMNS`
and `--tactile-shape` change to the winner (ask first). Row by row cannot be
told from the transposed grid read column by column (`6 x 12` is also `12 x 6`
column by column; the printout names both); which edge is the front is sheet
25 Part B's map.

### How to read it

| line | reads as | then |
|---|---|---|
| the join: each pad near 100 % of frames | the frames' times and the raw rows are on one clock, so the times below hold | well under 100 %: the arm's numbers at the click may be off in time; say so |
| `the latest row` and `age` | the share of frames that held the newest row received before the frame was gathered, and how old the held row was then | under 100 % is fine here (the skins may be read early in the gathering); for training on the raw stream (F8) the age is the delay |
| `left skin: … Hz`, `longest` | about 220 Hz, as in episode 0; `% of the time in gaps` counts the intervals over twice the median, so it is high if messages come in bursts | a longest interval near 0.1 s or more can hide a click |
| `never lit in any episode` | taxels that read in no episode: dead, or never touched | sheet 25 Part B's map tells which edge they are on |
| `reading untouched in over half the episodes` | taxels that read with nothing touching (sheet 15: left taxel 50 and right taxel 64 read low and often in contact) | they should be left out of a sum |
| `zero sum` median and largest, `noise of the sum` | how far the zero drifts between episodes, and how noisy a pad's sum is untouched | |
| `the push from the joint torques`, `against the command lead` | Spearman and the slope over the frames the arm feels: the arm pushes where its command leads, so both positive, the slope near the stiffness (400 N/m set; the audit's step C found 131–267 N/m delivered) | `NEGATIVE`: the push has the other sign; stop and paste it |
| `tries at the latch … per episode` | how often the operator pressed more than once; `none`: no arm press near the latch | many `none`: step 6 on some under `no try at the latch` |
| `the door's pull … in N of M`, `s after the first try started` | how often the arm feels the door pulled open along the fingertips, and how long after the first try | in few: the pull is not along the fingertips, and `last_before_pull` falls back to the last try |
| `the try that worked: your mark in N episodes …; not the first try in K` | K: episodes where the first try is not the one that worked, which the first try alone would have got wrong | |
| `each rule against your marks (N episodes with a marked try)` | how many of your marked episodes each rule gets right | the highest is the rule for the unmarked episodes. If none gets nearly all, those need marks too: step 3 again draws 20 more, and step 5 takes both CSVs (`--success …/attempts.csv …/attempts_1.csv`) |
| `marked as none worked`, `the mark at frame … is no try now` | episodes where no listed try worked; a mark more than 1 s from every try | the press that worked was not found as a try: say so |
| `the tries that worked against those that failed before them` | what tells the press that worked from a retry: the push, the travel, the distance from the latch, the command lead, the snap, where on the pads | a clear difference is a rule worth trying |
| `latch press found by the arm in N of 100` | the try that worked (your mark, else the rule), found without the skins | under 90: step 6 on some under `no try at the latch` |
| `the skins saw it in M of N`, `the skins missed it in episode …` | how often the skins see the latch press; for a miss, the arm's push then and the most the skins read | many misses: step 6 on some of them |
| `the latch position from the arm`, `its start minus the skins' touch` | the point the 40 mm is counted from, per block; how long after the skins' touch the push passes 2 N | the position sits within a few mm of `latch position` below (it is where the arm pushed hardest, a little further on); a start well before the touch means the torques read a push near the latch with nothing touching: say so |
| `snaps of 5 % or more in N`, `snap, %` | in most episodes: the latch's release shows in the skins at 220 Hz, and the click is timed by it | in few: it does not show, and the click is the peak |
| `lit taxels` and `centroid` at the click, and episode 72's two grids | which taxels the latch covers, on each pad | |
| `command lead, TCP z, at the click, mm` and `push along TCP z at the click, N` | how far the command is ahead along where the fingertips point when the latch gives, and the push the arm feels then (positive: the fingertips push along TCP z) | at 400 N/m, each 10 mm of lead asks for 4 N; what the joint torques do not show of it is friction or lag. The lead includes the arm's offset at rest (sheet 24: about −11 mm in x at home) |
| `travel along TCP z, touch to click, mm` | how far the arm moves while pressing: the latch's travel and the pads' give | set it against the calipers in sheet 25 Part C |
| `the fingertips (TCP z) at the touch point along base x y z` | about `1 0 0`: the press goes along base +x, as sheet 25 assumes | otherwise say so before sheet 25 Part A |
| `latch position`, each block's median and spread (1.4826 × the median distance from it, which the far touches barely move) | where the box was: it was moved between episodes on purpose (owner, 2026-12-23), so the spread is the box's moves more than the presses' scatter | the range a model trained on these episodes has seen; the robot's latch is measured in sheet 25 step 12 |
| `farther than 15 mm from the median` | mostly the box, moved on purpose; else a touch that is not on the latch | step 6 on those the skins barely read |
| `the skins against the push` | Spearman over the press frames, and counts per newton where the push is over 5 N | a rough counts per newton, for sheet 25 Part B's disc to confirm |

### Paste back

The whole of `/workspace/team/anglica/outputs/latch_presses.txt` (step 2) and
`latch_presses_marked.txt` (step 5), the marked `attempts.csv`, two or three of
the pictures where the choice was hard, step 6's printout if it was run, and
step 7's printout.
Keep both JSON files there: they have every press's grids and trace, for
later.

**Then:** the numbers go into HANDOFF §7 and this sheet's Result, with the rule
your marks favour. Sheet 25 Part C measures the latch position on the robot
(the box was moved between the recorded episodes); the skins' input to the
corrector (F8) starts from the taxels the latch covers.

**Result, first run (2026-12-22, owner, original GPU PC, steps 1–3; steps 4–6
wait for the marks).** 100 episodes, every one with its raw skins and frame
times. Retried episodes count their last try until the marks.

- The join holds: 100.0 % (left) and 99.9 % (right) of 50,125 frames hold a
  raw row received before the frame was gathered, the newest one in 82 % and
  90 %; age median 5.3 and 4.8 ms. Once a frame held a right-skin row 2.4 s
  old while that stream never paused over 0.19 s: the recorder kept a stale
  row. Skins at 219 Hz; untouched, the pads read 0 (noise 0; the left's zero
  sum at most 120).
- The sign check passes: the push against the command lead along TCP z,
  Spearman +0.89 over 5,972 frames, 260 N/m (400 set; the audit's step C
  found 131–267 delivered).
- Tries at the latch per episode: one in 80, two in 15, three in episode 28,
  five in 64, none in 22, 25 and 89. The door's pull shows along the
  fingertips in 35 of 100 (median 5.3 s after the first try), so the default
  rule is mostly the last try. Step 3 drew the 17 episodes with retries and
  0, 48 and 99: 41 tries.
- Found by the arm in 97; the skins saw it in 95 (not in 60: 21 N and no
  reading; nor 76: 18 N, at most 736 counts, which made no contact).
- The pads in the press: the front rows read, centroid row 0.7 (left) and
  1.1 (right) of 0–7, column 4.1 and 3.3 of 0–8, 13 and 11 taxels lit; rows
  5–7 hold most of the taxels that never light (15 left, 11 right). The right
  pad reads about twice the left at the click (15,880 against 8,412 counts,
  median). A snap of 5 % or more in 60 of 95 (median 18 %).
- The arm at the click, median (p10, p90): push 8.0 N along the fingertips
  (3.1, 19.3) with the command 13.9 mm ahead (0.2, 33.8); the largest push in
  the press 18.5 N; travel from touch to click 5.3 mm (1.3, 11.9). The push
  passes 2 N about 0.5 s after the skins' touch. The fingertips point along
  base +x (0.99, −0.08, −0.08). Read as the numbers when the latch gives, they
  are not: the click is seldom the moment the handle comes out (sheet 37's
  pictures, 2027-01-01).
- Latch position, the TCP at the touch, mm: block 1 (episodes 0–69, 67
  presses) 511.6, −122.9, 404.0, spread 2.3, 5.6, 6.2, under the 8 mm sheet
  25 needs; block 2 (70–99, 28) 513.3, −108.9, 404.8, spread 5.1, 15.2, 10.4,
  13 touches over 15 mm from the median.
- The skins against the push on the press frames: Spearman 0.30, counts per
  newton 15 to 3,400 (p10 to p90): the summed counts do not measure the push.
- Episode 72: the arm's press, frames 137–162 (hardest 19.9 N at frame 155),
  is where the owner's photos have the fingertips at the latch, but the skins
  read only right taxel 64 (row 7, column 1), flickering: the taxel sheet 15
  found reading often. The pads' front did not touch the latch there. Block 2
  has more presses the skins barely read (74, 78, 81, 87, 88: Both under
  3,200 at the click while the arm pushes 14–32 N).

**Result, steps 4–5 (2026-12-22, owner, original GPU PC).** The owner marked
the 20 pictures, and every episode had a try that worked (episode: the
hardest frame of that try): 0:187, 8:219, 28:357, 29:216, 39:282, 40:235,
46:242, 48:170, 49:288, 53:268, 55:248, 59:383, 64:315, 68:274, 70:228,
71:329, 77:178, 95:247, 97:199, 99:168. They are the 17 episodes with retries
and 0, 48 and 99, so the try that worked is settled in all 97 episodes with a
try; the rule only matters for new recordings. (Corrected 2026-12-31: the one
try in 78 was a miss, by its picture. Sheet 37 steps 2 and 3 mark it and write
`latch_presses_marked2.json`, with 96; sheets 28 to 36 used the 97.)

- The rules against the marks: `last_before_pull` 18 of 20, `last` 18,
  `first` 4, `hardest` 14, `snap` 15. The last try worked in 15 of the 17
  retried episodes. In the other two, 29 and 64, the owner marked a short
  press (6.6 and 6.1 N, hardest on its last frame, as when a latch gives way)
  that the operator followed with another push 0.47 and 0.60 s later; in 29
  the handle came out between frames 216 and 224. The default rule stays.
- The tries that worked (20) against those that failed before them (19),
  median (p10 to p90): travel along the fingertips from the start to the
  hardest push 5.7 mm (0.3 to 11.3) against 0.2 (0.0 to 8.6); the hardest
  push 8.3 mm from the latch position (3.6 to 15.6) against 14.1 (7.8 to
  29.7); the largest push 19.2 N (11.5 to 29.5) against 14.7 (6.9 to 24.4);
  the command lead at the hardest push 16.6 against 15.2 mm. A failed try
  barely moved and pushed farther from the latch. The skins saw 20 of 20 and
  16 of 19, with a snap in 10 and 7, and the centroids match (row 0.7 and 0.6
  left, 1.0 and 1.3 right): the skins do not tell a try that worked from one
  that failed; the arm's travel tells them apart best.
- With the marks the whole-data numbers barely move: at the click 7.9 N and
  13.7 mm of lead (median); block 1 at 511.5, −122.9, 404.0 mm, spread 2.1,
  5.6, 6.2; block 2 as before.
- Block 2's spread is a drift: the touch's y falls with the episode number
  (Spearman −0.60, p 0.001; −0.64 over the 22 touches reading 5,000 counts or
  more). Episodes 70–82 touch at y −98.6 mm (spread 13.6), 83–99 at −115.7
  (9.3), block 1 at −122.9 (5.6); block 1 drifts less (+0.25, p 0.04). The
  owner moved the box between episodes on purpose, so that the model learns
  more than one path (2026-12-23, correcting "did not move" the day before):
  these are where the box was, and a block's median is not one latch
  position. The touch is the robot's measured pose
  (`observation.state.cartesian`), not the command. The 84 touches reading
  5,000 counts or more span x 508.7 to 515.2 mm, y −129.4 to −107.2 and z
  396.9 to 412.6 (p10 to p90); in all, x 506.9 to 519.8, y −139.0 to −77.8,
  z 388.4 to 422.6.
- What the moved box changes here: a try is a press within 40 mm of its
  block's median (`--near-mm`), which takes the box to stay put in a block.
  Episode 70's touch is 34 mm sideways (y and z) from block 2's arm median,
  so a press with the box moved farther would be missed; 22, 25 and 89, with
  no try, may be such. The hardest push's distance from the latch position
  (worked 8.3, failed 14.1 mm) is blurred the same way; the travel (5.7
  against 0.2 mm) is not.
- Odd marked tries: in 28 the command was 24.9 mm behind at the click; 53's
  and 64's barely read on the skins (1,158 and 698 counts).

**Result, step 6 (2026-12-23, owner, original GPU PC; `--show 22 25 89 70`).**

- 22 and 25 have no arm press at all, so the 40 mm window is not why they have
  no try. In 22 the skins read a press-sized contact at 10.80–12.30 s (peak
  25,517) that the arm does not feel (no joint 2 Nm off its start); in 25 the
  arm feels the first contact (12.49–13.86 s, peak 17,590), but the push
  along the fingertips never passes 2 N and reaches 5 N.
- In 89 two arm presses (5.93–6.59 and 7.00–7.40 s, 11.5 and 10.1 N) push
  hardest 48 and 52 mm from block 2's median, just outside the window, and
  the skins barely read them (peaks 177 and 577); its strongest contact
  (11.44–12.82 s, peak 5,918) has no arm press. The moved box may have hidden
  its tries; it is the only one of the three.
- 70: try 0 pushed hardest 20 mm from block 2's median and failed; try 1,
  33 mm from it, worked (37.1 N, 9.5 mm of travel, no snap). With the box
  moved, the distance from a block's median says little about a try.
- The pads at 70's click form one patch each only when the 72 values are read
  as 6 rows of 12: row 0, columns 5–11 (left) and 6–11 (right), fading over
  rows 1–2. Read as 8 rows of 9, as the code does after the owner's layout,
  the break between rows 0 and 1 falls between taxels 8 and 9, two of the
  strongest readings on both pads, and the patch splits in two; taxel i
  agrees more with i + 12 than with i + 9 (0.31 and 0.28 against 0.21 and
  0.11, sum of products over sum of squares). One click only: until all
  contacts are checked, the centroids' rows and columns here are provisional.
  That the front of the pad reads and the back never lights holds either way.

**Result, step 7 (2026-12-23, owner, original GPU PC).** 182 clicks (left 92,
right 90) in 95 episodes; 8 pads that read nothing at the click left out.

| rows x columns | both | left | right | wins |
|---|---|---|---|---|
| 6 x 12 | 0.561 | 0.564 | 0.559 | 100 % |
| 9 x 8 snake | 0.493 | 0.479 | 0.507 | 0 |
| 8 x 9 snake | 0.453 | 0.447 | 0.459 | 0 |
| 12 x 6 | 0.425 | 0.389 | 0.462 | 0 |
| 12 x 6 snake | 0.394 | 0.374 | 0.415 | 0 |
| 6 x 12 snake | 0.390 | 0.374 | 0.406 | 0 |
| 8 x 9 (what the code assumes) | 0.373 | 0.390 | 0.356 | 0 |
| 9 x 8 | 0.346 | 0.348 | 0.344 | 0 |

The same values in random order: 0.137.

- Each pad's 72 values are stored as 6 rows of 12, row by row (the same as
  12 × 6 read column by column), on both pads and in all 1,000 resamples of
  the episodes. The owner's 8 × 9, row by row, is 7th of 8. A second sign,
  from step 5's lists: in 6 × 12 the taxels never lit in any episode form one
  block on both pads (rows 3–5, one in row 2, of columns 5–11), and episode
  70's click lit rows 0–2 of the same columns; in 8 × 9 they spread over all
  nine columns. Which end of the pad is the fingertip's front: sheet 25 Part
  B's map.
- Read in the wrong layout so far: the centroids (this sheet's Results, sheet
  15's rows), the pads `--show` prints, and sheet 14's 8 × 9 encoder (0.60;
  the same network with no layout 0.58). Not affected: sums, lit taxels,
  contacts, snaps, clicks and everything from the arm.
- The button simulation stores its skins as 12 rows of 6, row by row
  (sim/button_task.py), so a model fitted on simulated taxels would read the
  real ones in another order.
- The code read 8 × 9 (`press_events.COLUMNS`, the pads latch_summary.py
  prints, compare_tactile.py's default). Switched the same day with the
  owner's go-ahead: it reads 6 × 12, and real skins get
  `--tactile-shape 6 12`.

---

## Sheet 28 · Press or no press from the skins alone, on unseen episodes (original GPU PC; ROADMAP F2)

**Why.** Can a small model, reading only the skins, tell when the fingertips
press (owner, 2026-12-23)? Not how the skins differ between episodes: every
model is scored only on episodes it never saw, and the report pools them,
with no line per episode.

**What it does.** The labels come from the arm alone, as sheet 27 finds
presses: the gripper closed, the arm feeling contact, the push along the
fingertips over 2 N and reaching 5 N. Every frame inside such a press is a
press, every other frame no press; nothing to mark. The input is the frame's
two skins as the dataset stores them (72 + 72 counts: the latest raw row,
about 5 ms old, as the robot reads them live), on a log scale, and nothing
else. Four models, smallest first:
- the summed counts against one threshold (the baseline to beat);
- logistic regression on the taxels (145 weights);
- a dense network (2,337 weights);
- a convolution on each pad read as 6 × 12 (369 weights).

Press and no press weigh alike in fitting. The two networks train with each
pad's counts scaled by a random factor between 1/3 and 3, so a pad reading
higher or lower in another episode changes little. Two ways of scoring on
unseen episodes:
- 5 folds of episodes, each episode scored once, by a model fitted on the
  other 80;
- fitted on episodes 0–69, scored on 70–99, recorded later.

**What it cannot give.** Presses the skins read nothing on: no skins-only
model finds those (the header gives their share). A press is what the arm
felt: a push under 2 N, or one where the joint torques are poor (near a
singularity), counts as no press.

**The machine.** The original GPU PC, with the paths of sheets 12–15, 23 and
27. Read-only on the dataset: it writes a report, a JSON file and the chosen
model, all in `outputs`. numpy and pandas only, no torch. About 5 to 10
minutes, most of it the convolution: 1.5 s an epoch on 40,000 frames here,
30 epochs, 6 fits.

1. Get the newest code. The last line names the commit that last changed the
scripts: `4adf82b` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/press_encoder.py crisp_gym/util/press_models.py
```

2. All four models, both ways of scoring. The best over the folds is fitted
again on all 100 episodes and saved with its scores. The printout also goes to
a file.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/press_encoder.py /workspace/datasets/franka_electricbox/lerobot --json /workspace/team/anglica/outputs/press_encoder_report.json --save /workspace/team/anglica/outputs/press_encoder.json | tee /workspace/team/anglica/outputs/press_encoder.txt
```

**Works:** while it runs, eight lines `fitting … split` (not in the file).
Then `100 episodes, 50,125 frames at 15 fps`, the labels, two tables with a
row per model, `best over the folds: …`, `wrote … press_encoder.json` and
`wrote … press_encoder_report.json`.

### How to read it

| line | reads as | then |
|---|---|---|
| `labels from the arm alone: N presses in M episodes` | the arm's presses at any target: sheet 27 found 97 latch presses and 19 failed tries at the latch, so N is at least 116 | far fewer: say so |
| `frames: press …, the skins read but no press …, the skins read nothing …` | the three kinds of frame. The middle one is the hard one: the skins read while nobody pushes along the fingertips (holding, the door's pull, a touch on the way) | |
| `the skins read nothing on X % of the press frames` | the ceiling: no model finds those, so `found` stays under 100 − X % unless it calls frames with no touch | a large X: the push starts before the skins read, or they miss presses (sheet 27: they saw 95 of 97) |
| `found` | press frames called a press | |
| `alarm: touch` | frames where the skins read but nobody pushes, called a press | the column `sum` cannot get low. A model that does reads where and how the pads are pressed, not only how hard |
| `alarm: none` | frames the skins read nothing on, called a press | near 0 for every model |
| `balanced` | (found + 1 − the alarm rate over all frames with no press) / 2: 0.5 is chance, 1 is perfect | the headline; `sum` is the baseline |
| `presses missed` | arm presses with no frame called | |
| the folds against the later episodes | close: the model holds on episodes recorded later, the box moved | much lower later: it learned something of the earlier sessions; say so |
| `best over the folds` | the model saved | a smaller model within 0.01: it is the better choice. Fit that one alone (step 2 with `--models NAME`, same `--save`) |

### Paste back

The whole of `/workspace/team/anglica/outputs/press_encoder.txt`. Keep
`press_encoder.json` (the model with its scores) and the report JSON there.

**Then:** the scores go into HANDOFF §7 and this sheet's Result. If a model
tells press from no press well on unseen episodes, two next steps, neither
built yet (ask first): p(press) written into a copy of the dataset as one more
state input for the policy (ROADMAP F2), and read live on the robot PC (the
models need numpy only).

**Result:** not run yet. Tested on small made-up datasets only: a Franka-like one
from the tests (joint torques from a known push), and random frames for the
speed.

## Sheet 29 · One raw skin row per frame against the mean of its rows (original GPU PC; ROADMAP F8)

**Why.** The tactile corrector was trained in simulation on the skins averaged
over each 15 Hz frame. A robot frame holds one raw row of each pad, the newest,
about 5 ms old (sheet 27). In simulation, the corrector given one sample per
frame instead released 2.5 points less, 6 points less from starts below
36.5 mm (Notion, back-off results log, fast tactile test, 2026-12-27). The
skins send about 220 rows a second, about 14 a frame, so the robot could hand
the corrector their mean. This sheet measures, on the recorded latch presses,
how far the one row is from that mean (owner's yes, 2026-12-27).

**What it does.** For every frame of `franka_electricbox`: the raw rows each pad
sent in the 66.7 ms before the frame was gathered, and their mean. The frame's
one row is the skins the dataset stores, checked against the latest raw row as
in sheet 27. Each taxel's zero comes from the first second. Then, pooled over
all episodes, with no line per episode:
- untouched (the first second): |one row − mean| of each pad's summed counts,
  in counts: the noise alone;
- in contact (Both above 100 counts and 5 × its noise, as sheet 27): the same
  over the mean's sum, per pad and for Both, and the same taxel by taxel;
- split into steady frames (Both changing under 10 % a frame), where the
  difference is noise and flicker, and changing frames, where the newest row
  runs ahead of the mean, which lags by about half a frame.

**What it cannot give.** What the corrector would push with the mean instead of
the one row: that needs the corrector and its calibration to the real pads,
which are not on that PC (ask first). Rows that never reached the recording PC.

**The machine.** The original GPU PC, with the paths of sheets 12–15, 23, 27
and 28. Read-only on the dataset: it writes the printout and a JSON file in
`outputs`. numpy, pandas and pyarrow, as sheet 27. Under a minute: 0.4 s here on
10 made-up episodes of 33 s each.

1. Get the newest code. The last line names the commit that last changed the
script: `a85e193` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/skin_frame_mean.py
```

2. All episodes. The printout also goes to a file, every number to a JSON file.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/skin_frame_mean.py /workspace/datasets/franka_electricbox/lerobot --json /workspace/team/anglica/outputs/skin_frame_mean.json | tee /workspace/team/anglica/outputs/skin_frame_mean.txt
```

**Works:** the first line says `100 episodes, … frames at 15 fps`, with no `no
frame times or raw skins for`. Then the raw rows per frame, the frames' skins,
untouched, in contact with four lines below it, and `wrote
…/skin_frame_mean.json`.

### How to read it

| line | reads as | then |
|---|---|---|
| `raw rows per frame` | the rows each pad sent in a frame's period: about 14 at 220 Hz | far fewer, or many frames with none: the stream stalls, and a mean would often hold one row or none. Say so |
| `the latest raw row in X %` | the join: the dataset holds the newest row, as sheet 27 found | well under 100 %: paste it; the comparison is then against what the dataset holds |
| `median N ms old`, then `the mean … ms old` | the one row's age and the mean's: the mean is about half a frame older (30–35 ms) | the mean's lag. The corrector was trained on a mean of that age in simulation |
| `untouched` | the one row against the mean with nothing touching, in counts: the noise | |
| `\|one row - mean\| / mean, the summed counts` | in contact, how far the corrector's input moves if the robot hands it the mean: 0.05 is 5 % of the press | a median under about 0.05 with few frames over 25 %: the mean changes little; keep the one row. A median over 0.1, or many frames over 25 %: the mean is worth building |
| `the taxels` | the same taxel by taxel: single taxels flickering shows here more than in the sums | much larger than the sums: single taxels flicker |
| `steady` | noise and flicker alone: what a mean removes | |
| `changing` … `ahead of the mean on the rise` | where a press builds or ends, the newest row runs ahead and the difference is the mean's lag | many of the contact frames changing: the lag matters as much as the noise |

### Paste back

The whole of `/workspace/team/anglica/outputs/skin_frame_mean.txt`. Keep the
JSON there.

**Then:** the numbers go into this sheet's Result and the Notion results log.
If the one row is far from the mean, the next step is on the robot: hand the
corrector the mean of each frame's raw rows (a change to the robot's
observation code; plan it first, ask). If they are close, the robot keeps the
one row and the simulated cost does not apply to it.

**Result:** not run yet, and not needed for the add-on (2027-01-02): that one
learns from one row a frame, not from means, and sheet 40 asks directly whether
more rows would help it. Tested on a small made-up recording only: a clean pad
and one that flickers ±60 counts from row to row, a press that rises, holds and
drops, and a gap in the stream.

---

## Sheet 30 · How the operators backed off at the latch, from your marks (original GPU PC; ROADMAP F8, F3)

**Why.** In simulation the tactile models must not push over 18 N for more
than 0.5 s, and they learned to back off from labels the simulation made
(Notion, back-off results log). The robot's model is trained on the
recordings (owner, 2026-12-25), so what it can learn about backing off is what
the operators did. Your marks in sheet 27 say which try worked in each retried
episode: 19 tries failed before the one that worked, and the arm tells them
apart, not the skins (travel 0.2 mm against 5.7 mm, median). This sheet
measures how the operators backed off and scores a simple back-off rule on the
marked tries (owner's yes, 2026-12-27).

**What it does.** The tries of sheet 27 step 5, found with its settings, each
labelled from your marks: the one that worked, those that failed before it,
and those after it (episodes 29 and 64 pushed again after the try that
worked). An unmarked episode with one try counts that try as the one that
worked: this assumes every episode opened the box. Per try, along the
fingertips, with the push from the joint torques:
- the longest stretch over 18 N, against the simulation's bar of 0.5 s;
- the time from its hardest push to its end (the push under 2 N);
- how far the TCP went back before the next try, and how long until that try
  began.

Then the rule "pull back once the push reaches F N while the TCP has moved
under D mm since the try began", for F from 4 to 30 N and D from 0.5 to 5 mm.
It should fire on the tries that failed and not on those that worked, which
were about to release the latch. Its score is the share of failed tries it
fires on less the share of worked ones it stops: 1 is perfect, 0 no better
than always or never pulling back. F and D are chosen on all episodes, and
again for each episode left out, on the other episodes: that second score is
the one to trust.

**What it cannot give.** What a policy would do with the rule: it is scored on
the operators' own pushes, and pulling back changes what follows. A back-off
from a stuck latch or from pushing past 18 N: the recordings hold none, and
the operators pushed a median 19.2 N in the marked tries that worked, so the
force cap stays outside the model (ROADMAP F3), set from sheet 25. The UMI
device has no joint torques, so the rule needs the Franka.

**The machine.** The original GPU PC, with the paths of sheets 27–29 and your
marks from sheet 27 (`outputs/latch_frames/attempts.csv`). Read-only on the
dataset: it writes the printout and a JSON file in `outputs`. numpy, pandas
and pyarrow, as sheet 27; it reads the frames' times but not the raw skins.
Under a minute.

1. Get the newest code. The last line names the commit that last changed the
script: `fbade06` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/latch_backoff.py
```

2. All episodes with your marks; episodes 28 and 64 (three and five tries)
try by try. The printout also goes to a file, every number to a JSON file. If
sheet 27 step 3 drew a second CSV of marks, add it after the first
(`…/attempts.csv …/attempts_1.csv`).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/latch_backoff.py /workspace/datasets/franka_electricbox/lerobot --success /workspace/team/anglica/outputs/latch_frames/attempts.csv --show 28 64 --json /workspace/team/anglica/outputs/latch_backoff.json | tee /workspace/team/anglica/outputs/latch_backoff.txt
```

**Works:** the first lines say `back-off at the latch: 100 episodes with frame
times`, `labelled: 20 by your marks, 77 with one try`, `left out: no try [22,
25, 89]` and `tries: worked 97, failed 19, after 2`, as sheet 27 found. Then
the medians, the rule's lines, episodes 28 and 64 try by try, and `wrote
…/latch_backoff.json`.

### How to read it

| line | reads as | then |
|---|---|---|
| `labelled`, `left out`, `tries` | which episodes count, and how | other counts than above: the tries or the marks differ from sheet 27's; paste it. `more tries, no mark [...]`: those episodes need marks (sheet 27 step 3) |
| `over 18 N for more than 0.5 s` | how many tries the operators themselves held over the simulation's bar | many tries that worked over it: the recordings teach pushing past 18 N, and the cap (F3) must sit above what the latch needs |
| `longest stretch over the limit` | the same in seconds | |
| `from its hardest push to its end` | how fast the operators eased off: after a failed try, giving up; after one that worked, once the latch gave way | |
| `pulled back before the next try` | how far they went back to try again, mm | the distance a policy would back off before retrying |
| `from its end to the next try's start` | how long a retry took | |
| `chosen on all episodes … score` | the best F and D on all the tries; too hopeful, since they were chosen on the same tries | |
| `fires … before the operator's hardest push (theirs … N)` | how much sooner the rule would pull back, and the push it would spare | |
| `each episode left out … score` | the score to trust | over about 0.5: the arm alone flags most misses early, and the rule is worth planning as a guard or as inputs (F2). Under about 0.2: it does not; the wrist images must show the miss |
| `chosen: … in N` | how often each F and D was chosen when an episode was left out | one choice in nearly all: a steady rule. Many different ones: 19 failed tries do not settle it |

### Paste back

The whole of `/workspace/team/anglica/outputs/latch_backoff.txt`. Keep the
JSON there.

**Then:** the numbers go into this sheet's Result and the Notion results log.
If the left-out score is high, the next step is a plan (ask first): the rule as
a guard beside the policy on the robot, or the arm's push and travel as inputs
(F2), with the failed tries kept in training and the marks used to check
open-loop that a trained policy pulls back where the operators did. The force
cap (F3) comes first either way.

**Result (2026-12-28, owner, original GPU PC).** The counts are sheet 27's:
100 episodes, 20 labelled by the marks, 77 with one try, none in 22, 25 and
89; 97 tries worked, 19 failed, 2 came after the one that worked (29, 64).
Median (p10 to p90):

| | worked (97) | failed (19) |
|---|---|---|
| largest push, N | 19.3 (13.6–28.7) | 14.7 (6.9–24.4) |
| travel from the try's start to its hardest push, mm | 4.9 (0.7–8.2) | 0.2 (0.0–8.6) |
| over 18 N for more than 0.5 s | 17 tries | 1 try |
| longest stretch over 18 N, s | 0.13 (0.00–0.65) | 0.00 (0.00–0.11) |
| from the hardest push to the try's end, s | 0.41 (0.27–0.67) | 0.46 (0.07–0.70) |
| pulled back before the next try, mm | – | 29.8 (18.1–52.2) |
| from the try's end to the next try, s | – | 4.14 (2.24–6.15) |
| began beside the try that worked, mm (2026-12-31) | – | 13.4 (6.0–21.8) |
| began deeper than it, mm (2026-12-31) | – | 3.4 (−2.6–5.4) |

- The arm does not flag a miss early. The best rule, 14 N with under 0.5 mm
  moved, fires on 5 of the 19 failed tries (a median 0.07 s before the
  operator's hardest push, theirs 17.4 N) and on 10 of the 97 that worked:
  score +0.16, the same with each episode left out, the same F and D in all
  97 folds. Half the failed tries stay under 14.7 N and touch farther from
  the latch (sheet 27), so they look like the start of a press that works.
  The trigger to retry has to come from the wrist camera.
- After a miss the operators eased off as after a success (0.46 against
  0.41 s), pulled back about 30 mm and came back about 4 s later: the
  behaviour a policy can copy, 19 times in 16 episodes.
- They missed by a lot (2026-12-31, owner, read from sheet 27's
  `latch_presses_marked.json`: where the arm's push began,
  `tcp_mm_at_start`, across and along the fingertips). 16 of the 19 began
  8 mm or more beside the try that worked (all: 2.7 to 25.2 mm), and 14 of
  the 19 on a surface that lay deeper. What the fingertips hit, the panel or
  the handle, this does not say. The simulation's miss test (Notion, back-off
  results log) used 20 and 25 mm, farther than most of these.
- The recordings break the simulation's bar: 17 of the 97 tries that worked
  stayed over 18 N for more than 0.5 s. A model trained on them pushes like
  that, and nothing on the robot caps the push (ROADMAP F3). A cap has to
  leave room for the release: the push at the click was 19.3 N or less in 9
  of 10 presses (sheet 27).
- Travel is no clean sign of the release either. In episode 28 the second try
  (failed, by the marks) moved 5.7 mm at 18.2 N, and the third (worked) shows
  none: its push was already 12 N on its first frame, so its travel probably
  misses the start of the press. In 64 the marked try was a light press
  (6.1 N, 0.1 mm) and the push 0.6 s after it moved 10.6 mm at 28.5 N; in 29
  the push after the marked one moved about 7 mm. The marks follow the
  camera, which is what the policy sees.

So the robot gets no back-off rule from the arm: keep the misses and retries
in the training episodes, check after training that the policy pulls back
where the operators did (the marks say where), and cap the push first (F3;
built since, its value from sheets 25 and 31).

---

## Sheet 31 · Which lead gives which push, and what a push cap would have touched (original GPU PC; ROADMAP F3)

**Why.** A model trained on `franka_electricbox` pushes as the operators did:
over 18 N for more than 0.5 s in 17 of the 97 presses that worked (sheet 30).
The deploy env now has a push cap (`max_push_lead_m`, 2026-12-28, owner's
yes). Under the impedance controller the push comes from how far the command
runs ahead of the arm, so the cap holds that lead along the fingertips, and
the push with it. It is off until its value is set. This sheet converts a
force into a lead on this arm, from the recordings, and says what a cap at
each lead would have touched in them.

**What it does.** Per frame, the lead (command − measured along the
fingertips, as the cap measures it) and the push along the fingertips from the
joint torques; the tries of sheet 30, labelled from your marks.
- On the tries' frames: a line through push against lead (N/m, and N at no
  lead), how far the push sits from it, the lead the line gives for 15, 18,
  20 and 25 N, and the push per 10 mm band of lead, which shows where the line
  does not hold.
- Per cap lead from 10 to 100 mm: the push the line gives there; the frames
  with no contact whose lead went over it (there a cap would have slowed the
  arm on its way); the frames with contact outside the tries (handling the
  box, the door's pull); the tries that worked whose lead went over it before
  their hardest push (a cap would have held their push lower), and the failed
  ones.

**What it cannot give.** The latch's release force (sheet 25 Part C, with the
scale), so not the force to cap at; and the level the cap gives on the robot,
which a scale against the arm checks after this sheet (sheet 32). The push
from the joint torques is an estimate: the controller is set to 400 N/m, and
on all contact frames the push rose about 260 N/m with the lead (sheet 27).
And these are the operators' own commands: with a cap the arm moves
differently, and what follows changes.

**The machine.** The original GPU PC, with the paths of sheets 27–30 and your
marks from sheet 27 (`outputs/latch_frames/attempts.csv`). Read-only on the
dataset: it writes the printout and a JSON file in `outputs`. numpy, pandas
and pyarrow, as sheet 30. Under a minute.

1. Get the newest code. The last line names the commit that last changed the
script: `3c60f9e` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/push_cap_check.py
```

2. All episodes with your marks. The printout also goes to a file, every
number to a JSON file. If sheet 27 step 3 drew a second CSV of marks, add it
after the first (`…/attempts.csv …/attempts_1.csv`).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/push_cap_check.py /workspace/datasets/franka_electricbox/lerobot --success /workspace/team/anglica/outputs/latch_frames/attempts.csv --json /workspace/team/anglica/outputs/push_cap_check.json | tee /workspace/team/anglica/outputs/push_cap_check.txt
```

**Works:** the first lines say `push cap check: 100 episodes with frame
times`, `tries at the latch: 118; labelled: worked 97, failed 19, after 2
(episodes: 20 by your marks, 77 with one try)` and `not labelled: no try [22,
25, 89]`, as sheet 30 found. Then the line, the leads for 15 to 25 N, the
bands, one line per cap, and `wrote …/push_cap_check.json`.

### How to read it

| line | reads as | then |
|---|---|---|
| `tries at the latch`, `not labelled` | which tries count | other counts than above: the tries or the marks differ from sheet 30's; paste it |
| `a line through them: K N/m and B N at no lead` | how the push rose with the lead in the presses | K near 260 (sheet 27, all contact frames) and B a few newtons: as expected. K under 0, or a Spearman near 0: the lead does not set the push here, and the cap cannot hold it; paste it |
| `the push sits … from it` | how far one frame's push strays from the line | ± 5 N or more: a lead gives a force only roughly; choose the cap from the bands' p90 rather than the line |
| `the lead the line gives for F N` | the cap's lead for a force | the value for `max_push_lead_m`, in metres, once the force is chosen |
| `the push per band of lead` | the push measured at each lead | a band where the push stops rising: something else holds the push there, perhaps the controller's own error clip |
| `cap L mm … no contact …` | how often the operators' command ran that far ahead with nothing touched | more than about 1 % of the frames: a cap that low would slow the arm's moves; choose a higher one |
| `… other contact …` | the same while handling the box or the door | |
| `… worked: n of 97` | the presses that worked whose command went past L before their hardest push | a cap at L would have held their push lower; whether the latch still releases is sheet 25's |
| `… failed: n of 19` | the same for the misses | |

### Paste back

The whole of `/workspace/team/anglica/outputs/push_cap_check.txt`. Keep the
JSON there.

**Then:** with sheet 25 Part C's release forces, the force to cap at is chosen
with the owner, and this sheet gives its lead. Then a robot check (the scale
against the arm with the cap on, sheet 32), and the value goes into the two
Franka deploy env YAMLs as `max_push_lead_m`, in metres (ROADMAP F3).

**Result (2026-12-29, owner, original GPU PC).** The tries are sheet 30's: 118
at the latch, 97 worked, 19 failed, 2 after, none in 22, 25 and 89.

- The push does not follow one line. Through the tries' 1,864 frames the line
  is 255 N/m with +10.4 N at no lead (Spearman +0.73), the frames −6.7 to
  +6.1 N from it (p10 to p90). The bands show why: from 0 to 40 mm of lead the
  median push rises only from 13.3 to 16.3 N; from the 40–50 mm band (19.6 N)
  to the 70–80 mm band (34.1 N) it rises about 460 N/m, near the 400 N/m set,
  a rise that extrapolates to about 0 N at no lead. Another 432 frames (23 %)
  had the command behind the fingertips: in the line, in no band.
- The first audit of this dataset found the same shape on slow frames (a floor
  of about 7 N below 20 mm, then a rise per band; HANDOFF §7, 2026-11-16): at
  small leads something besides the spring carries the push, or the push from
  the joint torques reads high there. A scale against the arm tells which.
- Nothing clipped the push below 100 mm of lead (42.4 N median at 90–100 mm,
  45.7 N beyond): only the env's cap will hold it.
- The lead for a force, read off the bands' medians: 15 N about 28 mm, 18 N
  about 40 mm, 20 N about 46 mm, 25 N about 55 mm, each give or take 6 N
  between frames. The line's leads (18, 30, 38 and 57 mm) are 8 to 10 mm short
  at 15 to 20 N: do not use them.

What a cap would have touched:

| cap | no contact: frames over it, of 44,098 | other contact: frames over it, of 4,163 | tries that worked, over it before their hardest push, of 97 | tries that failed, of 19 |
|---|---|---|---|---|
| 10 mm | 4,592 (10.4 %) | 320 (7.7 %) | 90 | 13 |
| 20 mm | 1,488 (3.4 %) | 255 (6.1 %) | 75 | 9 |
| 30 mm | 196 (0.4 %) | 200 (4.8 %) | 41 | 4 |
| 40 mm | 35 (0.1 %) | 144 (3.5 %) | 20 | 1 |
| 50 mm | 22 | 109 (2.6 %) | 13 | 1 |
| 60 mm | 15 | 75 (1.8 %) | 8 | 1 |
| 70 mm | 10 | 49 (1.2 %) | 3 | 1 |
| 80 mm | 7 | 35 (0.8 %) | 1 | 1 |
| 100 mm | 0 | 12 (0.3 %) | 1 | 1 |

- Under 30 mm a cap slows the free moves (3.4 % of their frames at 20 mm).
- The misses had smaller leads than the presses that worked (over 30 mm: 4 of
  19 against 41 of 97), so a low cap cuts mostly into presses that worked.
- The latch gave with the command 13.9 mm ahead (median), 33.8 mm or less in
  9 of 10 presses (sheet 27).

So 40 mm is the candidate for `max_push_lead_m`: above the lead at the release
in 9 of 10 presses, above the free moves' lead in all but 0.1 % of their
frames, and the push at 40 mm of lead was about 18 N in the median (the
simulation's bar), about 25 N at p90. It would have reached 20 of the 97
presses that worked, about as many as stayed over 18 N for more than 0.5 s
(17, sheet 30). Not set yet: the latch's release force (sheet 25 Part C) and
the force the cap gives on the robot (a scale against the arm, sheet 32) come
first.

---

## Sheet 32 · The force the push cap gives, against a scale (robot PC; ROADMAP F3, F11)

**Why (2026-12-29).** Sheet 31 put the push cap's candidate at 40 mm, from the
recordings: the push at 40 mm of lead was about 18 N in the median, give or
take 6 N. It left two questions only the robot answers:

- **the force a cap gives.** The recordings' push comes from the joint
  torques, an estimate, and the arm moved. Here the arm holds still against a
  luggage scale, so the scale gives the force for each lead. That converts the
  force chosen into the cap's lead (`max_push_lead_m`). Past the cap the scale
  should level off, and that level is the most the cap lets the arm push with;
- **the floor at small leads.** Below 40 mm of lead the recordings' push
  stayed at 13–16 N, 13 N even at 0–10 mm, where 400 N/m gives under 4 N of
  spring. Either something besides the spring pushes there, or the push from
  the joint torques reads high (the first audit asked for this test, HANDOFF
  §7, 2026-11-16). Each hold prints that push beside your scale reading.

The pulls also give sheet 24's missing newtons along the fingertips: the
stiffness, and the steady force with friction. This sheet needs no chosen
cap. It does not need sheet 25 Part C, and can run in the same session,
before or after it.

**What it does.** `push_cap_live.py` homes the arm to `open_pose` and calls
`env.reset()`, as the recorder starts every episode. Then it holds that
command 15 times a second through what the deploy env does to a target, in
its order: the step limit (30 mm, 5° per step), the push cap (`--cap-mm`, 0
for none), the workspace box, then `set_target`. It calls those functions,
not `env.step`, so the env files on this PC need nothing new. You pull the
gripper straight back with the scale and hold it. The script reads each hold
by itself and pairs it with the number you type next.

**The machine.** The robot PC, in the pixi environment
`crisp_gym:humble-lerobot`, the robot running as for recording.

- Never `git pull`, commit or push there. Step 1 fetches seven files and
  leaves the rest as it is.
- Ask the owner before each step that moves the arm. The owner keeps the stop
  button in reach and runs the script in their own terminal.
- This sheet changes no controller setting.

**What moves.**

- Each run homes the arm to `open_pose`: clear the workspace first. Stop the
  teleop, so nothing else commands the arm.
- After the homing, only your hand moves the arm. The command stays where
  `reset` set it. With the cap acting, the command only moves back toward the
  arm.
- When you let go, the arm springs back to its command. Let it come back
  slowly under the scale.
- **Never more than 25 N on the scale**, and never more than 80 mm back.
  25 N is the owner's limit for this pull on the gripper body (2026-12-29);
  sheet 25's 20 N stays for pushes through the fingertips.
- If the arm gives way (it moves on while the scale reads the same), or the
  robot stops (a reflex), let go slowly and note it.

**What to expect.** Take 400 N/m (the bring-up's `k_pos`) with sheet 24's
steady force and friction at home (4.4 N and 2.6 N; mm times 400 N/m, never
measured in newtons). Then a hold reached by pulling back reads about 7 N,
plus 0.4 N per mm of lead: 11 N at 10 mm, 15 N at 20 mm, 19 N at 30 mm. The
recordings suggest 13–16 N below 40 mm instead. So a cap at 40 mm may hold
about 23 N, near the limit: each cap run is only done if run A's line gives
22 N or less at its cap, which leaves room for the friction's ±3 N.

**Corrected (2026-12-29): the controller reads 680 N/m, not 400** (step 2,
after run B). It is the deploy's own stiffness (owner): the owner's deploy
env loads `control/fr3_cartesian_impedance.yaml` (robot PC only), and the
controller keeps it after the deploy. The recordings were made at 400. So
680 is what the cap has to hold at. With sheet 24's offset that is 7.5 N at
no lead plus 0.68 N per mm: 11 N at 5 mm, 14 N at 10, 18 N at 15, 21 N at
20, each up to 4.5 N more with the friction. The holds and caps of steps 3
to 6 are for 400 N/m: follow the "Next" in the results for the stiffness
the deploy runs at instead.

**You need** the luggage scale and the string loop of sheet 24, around the
gripper body, not over the fingertip skins.

**How a hold goes:**

- **Pull** slowly, straight back toward the robot's base (the opposite of
  where the fingertips point; the start prints that direction). Watch the
  live line until it shows the place, e.g. `20.0 mm back`.
- **Hold** still while you read the scale. After 1.5 s still, the script
  prints `hold N: … mm back, the command … mm ahead, the joint torques …
  N`.
- **Let go, then type.** Let the arm come back slowly, then type the scale's
  reading and Enter: `16.5`, `16.5 N` or `1.68kg`. Typed again, a reading
  replaces the one before for that hold; `-` means you could not read it; any
  other text is a note.

Nothing is typed while you hold. With two people, one pulls and reads the
scale aloud, the other types and keeps the stop button.

1. Get the files. If the first command lists any of the seven as changed,
show the owner `git diff` of it before the second, which overwrites them.

```bash
cd /workspace/crisp_gym && git status --short crisp_gym/scripts crisp_gym/util
```

```bash
cd /workspace/crisp_gym && git fetch origin claude/determined-faraday-1z6rx0 && git checkout FETCH_HEAD -- crisp_gym/scripts/push_cap_live.py crisp_gym/scripts/push_cap_readings.py crisp_gym/scripts/rest_offset_live.py crisp_gym/scripts/rest_offset_readings.py crisp_gym/scripts/rest_offset_summary.py crisp_gym/scripts/audit_command_residual.py crisp_gym/util/safety.py && git show FETCH_HEAD:RUN_SHEETS.md > /tmp/RUN_SHEETS.md
```

`crisp_gym/util/safety.py` adds the push cap. It keeps `limit_target_step`
as it was, which is all an older env imports from it.

2. The controller as it is now (nothing moves):

```bash
ros2 param get /cartesian_impedance_controller task.k_pos_x; ros2 param get /cartesian_impedance_controller use_friction
```

**Works:** `400.0` and `False`. Write down what it prints. If sheet 25 step 4
left the friction compensation on, put it back first (sheet 25 step 5).

3. **Run A: no cap.** After the owner's yes (it homes the arm):

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/push_cap_live.py --follower-config dric_oakcam_franka_umi --cap-mm 0 --record outputs/sheet32/no_cap
```

**Works:** these lines, and no line `no external joint torques`:

- `recording into outputs/sheet32/no_cap/<date>_<time>: …`;
- the homing;
- `watching 3 s: do not touch the arm`;
- `the fingertips point along base (+1.00, +0.00, +0.00)`, or near it. If not,
  `q` and say so: the pulls must go along the fingertips;
- `at rest, hands off: the arm sits … mm ahead of the command`. Sheet 24 saw
  4 to 18 mm at home;
- `ready: the command is held, no cap, …`.

Then four holds: about `0 mm back` (where the command is), `10`, `20` and
`30`. Skip `30` if the 20 mm hold read over 20 N: 10 mm more adds about 4 N.
Then `q` and Enter. If no `hold` prints at 0, the arm rests within 3 mm of its
command: hold at `5` instead.

The summary ends with:

```text
with no cap: a line through the scale's readings: K N/m and B N at no lead (… holds)
the line gives … N at 20 mm, … N at 30 mm, … N at 40 mm
the joint torques read D N from the scale (median; … to …, … holds)
```

4. **Run B: the cap at 20 mm**, only if run A's line gives 22 N or less at
20 mm. A hold at `10 mm back` (under the cap). Then holds at `30` and `50`
(past it): there the live line says `the command 20.0 mm ahead, …, the cap
acting`. Then `q`.

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/push_cap_live.py --follower-config dric_oakcam_franka_umi --cap-mm 20 --record outputs/sheet32/cap20
```

5. **Run C: the cap at 30 mm**, only if run A's line gives 22 N or less at
30 mm. Holds at `15`, then `40` and `60 mm back`. Then `q`.

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/push_cap_live.py --follower-config dric_oakcam_franka_umi --cap-mm 30 --record outputs/sheet32/cap30
```

6. **Run D: the cap at 40 mm**, the candidate, only if run A's line gives
22 N or less at 40 mm. Holds at `20`, then `50` and `70 mm back`. Then `q`.

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/push_cap_live.py --follower-config dric_oakcam_franka_umi --cap-mm 40 --record outputs/sheet32/cap40
```

7. All logs without the live lines, for pasting back:

```bash
cd /workspace/crisp_gym && for d in outputs/sheet32/*/*/; do echo "== $d"; grep -v "^   live" "$d/log.txt"; done
```

**Keep** `outputs/sheet32`: copy it to the original GPU PC with the other
real-robot data. Every sample is in `samples.csv` (time, TCP, the command sent
and held, back, lead, cap cuts, push, joint angles, torques), so any hold can
be read again later.

**If a hold is never read** while you hold still: the hand holding the scale
moves the arm more than 0.6 mm. Rest that hand on something. Otherwise end
with `q` and add `--still-mm 1.0` to the command.

### How to read it

| line | reads as | then |
|---|---|---|
| `at rest, hands off: the arm sits X mm ahead of the command` | the steady force's offset, as sheet 24 measures it | 4 to 18 mm: as sheet 24 found at home |
| `with no cap` or `under the cap: a line … K N/m and B N at no lead` | the stiffness the arm gives, and the steady force plus friction (every hold is reached pulling back) | K near 400: the controller gives what `k_pos` says. K near 260: as soft as the recordings (sheet 27), and a lead gives less force. B near 7 N: sheet 24's steady force and friction |
| `the line gives … N at 20 mm, … at 30, … at 40` | the force a cap at that lead would hold | read the cap's lead for the chosen force off this line, not off sheet 31 |
| `past the cap: the scale held S N (… to …) with the command L mm ahead; the line … gives T N there` | the level the cap holds | S flat across the holds past the cap (within about ±3 N) and near T: the cap holds the push where the line says. S rising with how far back the arm was pulled: the cap does not hold the push; paste it |
| `the joint torques read D N from the scale` | how far the push from the joint torques reads from the scale | D within about ±2 N at every hold: the estimate is honest, so sheet 31's floor at small leads is force, carried by something besides the spring. D several newtons high at the small leads: the floor is the estimate, and sheet 31's bands overstate the push below 40 mm |
| `the cap acted in n of m steps` | how often the cap trimmed the command | n above 0 only in runs with a cap, while the arm was held past it |

### Paste back

What step 7 prints, and what step 2 printed.

**Then:** the force to cap at is chosen with the owner, from the latch's
release force (sheet 25 Part C). Its lead comes from this sheet's line,
checked by a cap's level, and goes into the two Franka deploy env YAMLs as
`max_push_lead_m`, in metres (ROADMAP F3 step 5).

**Result:** done (2026-12-29). Runs A and B ran at the deploy's 680 N/m,
then two runs at 400 N/m with a 20 mm cap (below). The owner took the joint
torques as the force (2026-12-29), so no scale was read. The cap held the
command 20.0 mm ahead of the arm however far it was pulled; what a cap
allows depends on how the arm got there, and the owner picked 15 mm
(2026-12-29, "Result, the last run"), then 20 mm (2027-01-01, sheet 37).
Tested on fakes first (`tests/test_push_cap_live.py`: an FR3 at `open_pose`
under a 400 N/m controller with a steady 2 N, the joint torques through its
Jacobian).

**Result, run A (2026-12-29 07:28 UTC): the start worked, one pull, no
scale reading typed.** In `outputs/sheet32/no_cap/20261229_072801`. Step 2's
output was not pasted.

- The start as the sheet says: the fingertips along base (+1.00, −0.03,
  −0.00); at rest the arm 4.5 mm ahead of its command (sheet 24's near edge);
  the command stayed where it was set.
- The live lines read the joint torques (0.0 to 0.1 N at rest). So the
  summary's `nothing to compare (no external joint torques)` gives the wrong
  reason: no hold had a scale reading to compare with (`describe` in
  `push_cap_readings.py` says the same for both).
- Hold 1, the one pull: 5.6 mm back (10.1 mm from the rest), the joint
  torques 13.2 N. This sheet expects about 9 N there at 400 N/m; 13 N is the
  recordings' floor at small leads (sheet 31). Without the scale's number it
  cannot tell which is right.
- Holds 2 to 7 were no pulls: the arm 5.3 to 11.5 mm ahead of its command, up
  to 7 mm forward of its rest, pushes −2.2 to +0.7 N. A hold is any still
  place 3 mm from the rest in any direction (`HoldDetector`). Hold 2 was
  0.8 mm forward of the rest, so most of its 3 mm was sideways or up and
  down: a candidate, the scale hanging on its loop between pulls (the check:
  `measured_*_m` in `samples.csv` at the holds' `t_s`).

**Result, run B (2026-12-29 07:42 UTC): run before run A's line, no hold
past the cap, no scale reading typed.** In
`outputs/sheet32/cap20/20261229_074207`. After it, step 2 and sheet 25's
grep.

- **Step 2: `task.k_pos_x` 680.0, `use_friction` False.** The bring-up on
  the branch sets 400. The robot PC's `dric_oakcam_franka_umi.yaml` has
  `cartesian_control_param_config: null` (its line 75), so the env sets
  nothing. 680 is the deploy's file (owner, 2026-12-29): k_pos 680, k_rot
  35, d_pos 68, d_rot 11, nullspace 5.5 / 1.2, error clip 0.1 m and 0.5 rad,
  `use_friction: true`, left on the controller by the last deploy. Runs A
  and B ran at it, `use_friction` off since sheet 25 step 5;
  `franka_electricbox` was recorded at 400 (teleop, owner).
- Hold 1 pulled the gripper 34 mm forward, the way the fingertips point
  (38.5 mm ahead of the command): −18.7 N on the joint torques, −24.4 N
  while pulling. The cap cannot act on that; it trims only a command ahead
  of the arm. Holds 2 to 6 were its slow return, 3 to 7 N held. Hold 7
  pulled 13.5 mm back, 16.8 N, under the cap, which acted in 0 of 1825
  steps. Holds 8 to 11: the arm wandering forward again, under 3.2 N.
- **The joint torques give the controller's stiffness.** A line through the
  18 holds of runs A and B, push against how far back: 673 N/m and +6.8 N
  at no lead, every hold within 2.6 N of it. Through the three hard pulls
  (run A's hold 1, run B's 1 and 7): 696 N/m and +8.3 N, within 1 N.
  680 N/m with sheet 24's 11.1 mm offset (7.5 N) leaves every hold within
  −3.2 to +1.9 N, inside sheet 24's band at 680 N/m (±4.5 N). A candidate:
  the push from the joint torques is honest along the fingertips, and
  sheet 31's floor at small leads is force, the steady 7.5 N plus 0.68 N
  per mm (the check: the scale at a few holds).
- So held still at the deploy's 680 N/m, a 10 mm lead pushes about 14 N,
  20 mm 21 N and 40 mm 35 N, each ±4.5 N with the friction. The leads the
  recordings pressed the latch with at 400 N/m (33.8 mm or less, sheet 27)
  push about 30 N there. Sheet 31's 40 mm is far over the
  fingertips' 20 N, which comes at about 18 mm, or 12 mm if the friction
  adds its most. Caps at 30 and 40 mm would hold 28 and 35 N, over this
  sheet's 25 N, so runs C and D are not run.

**Next, if the deploy stays at 680 N/m (2026-12-29): one run at a 15 mm
cap,** in place of run A
again and runs B to D. Keep the scale's weight off the gripper between
pulls. Pull back only (the live line's `back` above 0): holds at about 5 and
10 mm back, under the cap, then 20 and 25 past it, where the live line says
`the cap acting` and the scale should stay near 18 N (up to 22 N with the
friction). If it does not say `the cap acting` past 15 mm, stop pulling:
without the cap, 25 mm back is about 25 N. Hold and read the scale; when
`hold N` prints, let the arm come back slowly in one movement, then type the
number. Type `-` for a hold you did not make. The controller is the
deploy's but for `use_friction` (off now, on in the deploy), which sheet 25
step 4 found leaves the rests at home as they are.

```bash
cd /workspace/crisp_gym && python -u crisp_gym/scripts/push_cap_live.py --follower-config dric_oakcam_franka_umi --cap-mm 15 --record outputs/sheet32/cap15
```

It gives the joint torques against the scale at four holds and the level
past the cap; with the torques' line above, that gives the cap's value.

**Result, the run at 400 N/m with a 20 mm cap (2026-12-29 08:13 UTC).** In
`outputs/sheet32/cap20/20261229_081301`. The owner set `task.k_pos_x` to
400 first (step 2 before and after: 400.0, `use_friction` False; the other
values were not read).

- **The cap acted on the real arm as built.** With the arm pulled 27.8 mm
  back, the command sent stayed 20.0 mm ahead of it; the cap's warning
  printed once, and it acted in 15 of 1263 steps. The pull was not held
  still, so no hold read the force past the cap (21.0 N at 19.7 mm back
  while pulling, 8.8 N past the cap while letting go).
- **The steady force at rest is a force, not an offset.** At rest the arm
  sat 7.8 mm ahead of its command, against 4.5 mm at 680 N/m: 3.12 N and
  3.06 N of spring. So sheets 24 and 25, which saw 4.5 mm, ran at 680 N/m.
  With the 7.5 N at no lead, the friction is about 4.4 N, and at 400 N/m the
  arm should rest anywhere from about 8 to 30 mm ahead of its command.
- No hold was a pull back held still: holds 1 to 4, the arm wandering up to
  4 mm forward of its rest; hold 5, a pull forward to 64.2 mm ahead,
  −21.3 N; holds 6 to 8, its return. Their torques fit 348 N/m and +3.9 N at
  no lead (+5.0 N with the slope held at 400), within 5.2 N: looser than at
  680 N/m, with no pull back among them.
- So held still at 400 N/m, a lead pushes about 7.5 N plus 0.4 N per mm,
  ±4.4 N: 15.5 N at 20 mm, 20 N at about 31 mm, 23.5 N at 40 mm. A 20 mm cap
  keeps the push under 20 N even when the friction adds its most. The
  recordings' latch gave at 13.9 mm of lead in the median (sheet 31), about
  13 N. (Corrected by the last run, below: the friction spans ±6 N, a 20 mm
  cap held 21.5 N after a fast pull back, and the push at the click was
  8.0 N, sheet 27.)

**Next, at 400 N/m (2026-12-29): the same command, holds past the cap.**
Pull back (the live line's `back` above 0) to about 10 mm, then 25 and
35 mm, holding each still for 2 s until `hold N` prints. Past 20 mm the live
line must say `the cap acting`; if it does not, stop pulling. Past the cap
the push should stay near 15.5 N, the same at 25 and 35 mm. The joint
torques' push in each hold line gives it: the owner took the torques as the
force, with no scale (2026-12-29). Run at 08:54 UTC (below).

**Result, the last run, at 400 N/m with a 20 mm cap (2026-12-29 08:54
UTC).** In `outputs/sheet32/cap20/20261229_085454`. Step 2 before: 400.0,
`use_friction` False. At rest the arm sat 7.7 mm ahead of its command (7.8
in the run before). No scale: the push is the joint torques'.

- **The cap held, however far the arm was pulled.** At 21.0 mm and at
  47.6 mm back, the command sent stayed 20.0 mm ahead of the arm; the cap
  acted in 270 of 983 steps. Without it, 47.6 mm back would have pushed
  about 26.5 N, ±6 N.
- **Past the cap the push is the spring's 8 N, the steady force and the
  friction.** Held still: 17.0 N at 21.0 mm back; 21.5 N at 47.6 mm back,
  reached by a fast pull (24.1 N while moving), falling to 18.8 N there
  within 7 s.
- **The friction takes the side of how the arm got there.** The push less
  the spring (0.4 N per mm of lead) was 7.9 to 13.5 N in the three holds
  pulled back to, and 1.6 to 5.7 N in the five the arm came forward to (let
  go, or eased off). Over both runs at 400 N/m it spans 1.4 to 13.5 N: the
  steady 7.5 N, ±6 N.
- **A press pushes hardest in the upper band.** In the recordings, at
  400 N/m, the tries that worked pushed hardest at 19.2 N with the command
  16.6 mm ahead (medians of the 20 marked, sheet 27): 12.6 N over the
  spring. Through the tries, under 10 mm of lead, the median push was
  13.3 N (sheet 31), the upper band too. At the click it was 8.0 N at
  13.9 mm (sheet 27), the lower band. (The click is not the moment the latch
  gives: sheet 37, 2027-01-01.)
- **What a cap allows at 400 N/m, held still** (the spring plus each band):

| cap | upper band: a press at its hardest | lower band: coming forward |
|---|---|---|
| 15 mm | 13.9–19.5 N | 7.6–11.7 N |
| 20 mm | 15.9–21.5 N | 9.6–13.7 N |
| 25 mm | 17.9–23.5 N | 11.6–15.7 N |

- So a 15 mm cap keeps a press under the owner's 20 N in every hold read. A
  press comes forward, so expect about 8 to 13 N of it, not the upper band
  (corrected 2026-12-31, sheet 36's check: the 14 recorded tries that opened
  the latch with the command at most 15 mm ahead pushed 11 to 13 N at their
  hardest, medians; the 19.3 N of all the tries that worked, sheet 30, came
  after a command farther ahead than this cap lets through). 20 mm gives 2 N
  more and reaches 21.5 N after a pull back. The owner picked 15 mm
  (2026-12-29), and 20 mm once sheet 37's last part had shown what the latch
  needs: `max_push_lead_m: 0.020` (2027-01-01; ROADMAP F3 step 5).
- The summary's "0 hold(s) read" and "no external joint torques" count
  scale readings only; the torques were read in every hold (the message's
  known bug).

---

## Sheet 34 · Can the wrist camera tell where the latch is (original GPU PC; ROADMAP F8)

**Done, run twice (2026-12-30 and 2026-12-31): nothing left to run here.** The
add-on's training is sheet 36, `train_addon.py`.

**Why (2026-12-30).** GR00T gets no touch, and a separate tactile model on top
of it adds the push (owner). In simulation that tactile model is handed the
latch position: 3 numbers, seen from the gripper. On the robot they have to
come from the wrist camera. In simulation a small image model found them in
simulated pictures, 0.4 mm off sideways in the median, and lost nothing by it
(Notion, back-off results log, 2026-12-25). No real picture has been tried.
This sheet trains such a model on your recordings and says by how many mm it
misses. Nothing moves.

**What it does.** Where the latch was is known afterwards: where the
fingertips stood when the skins first touched it, in the try that worked
(sheet 27 step 5, with your marks). So each picture before an episode's first
try, within 150 mm of the latch, has its answer. The pictures are older than
the arm pose stored beside them; the script measures by how much and corrects
the answers. Then it trains the model and scores it only on episodes that
model never saw, three ways:
- in 5 groups of episodes, each read by a model trained on the other four;
- trained on episodes 0–69, read on 70–99, where the box stood elsewhere;
- each episode read by two models that share no training episode.

Scored is one reading per episode, what the tactile model would be given: the
median of the last 5 estimates before 8 mm from the latch, held from there, as
in simulation. Beside it stand two guesses that need no camera: the usual spot
(where the latch mostly was) and straight ahead of the fingertips.

**Two traps, and what the report does about them.**
- *You aimed well.* Near the latch the arm was already lined up with it, so a
  model can learn to say where the arm is heading and still score well. It
  would then be wrong whenever GR00T comes in beside the latch. The episodes
  whose first try came down beside the latch show it: the report says how much
  of the way there the reading went (`lean`), and gives the reading held from
  15, 30 and 60 mm too.
- *You did not always touch the same point of the latch.* The score counts
  that as the camera's miss. It cannot make two models disagree that share no
  episode, so what those two differ by is the least the camera can be off.
  Only the least: what both get wrong alike does not show.

**What it cannot give.** Whether GR00T itself finds the latch, and how the
camera does on views the recordings lack.

**The machine.** The original GPU PC, with its GPU. Read-only on the dataset:
it writes a printout and a JSON file in `outputs`. It needs torch, torchvision
and PyAV, which lerobot already uses, and sheet 27's marked JSON. The first
run downloads a public ImageNet model (45 MB) to start from. In memory a
picture takes about 0.5 MB, so a few thousand take a few GB.

1. Get the newest code. The last line names the commit that last changed the
scripts: `274d16a` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/latch_camera_check.py crisp_gym/scripts/latch_approaches.py crisp_gym/scripts/latch_finder.py
```

2. Is everything there? It should print three versions, then `GPU: True`.

```bash
python -c "import torch, torchvision, av; print(torch.__version__, torchvision.__version__, av.__version__, 'GPU:', torch.cuda.is_available())"
```

3. Sheet 27's marked JSON should be there too. If not, run sheet 27 step 5.

```bash
ls -la /workspace/team/anglica/outputs/latch_presses_marked.json
```

4. A trial with one pass of training, to see that the pictures are read and
how long a pass takes.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/latch_camera_check.py /workspace/team/anglica/outputs/latch_presses_marked.json --test-from 70 --epochs 1
```

**Works:** `reading the pictures: …` lines, then nine lines `fitted on N
pictures and read M in S s`, then the report. Its errors mean nothing yet: one
pass is too few. Look at two lines: `left out: …` should name 22, 25 and 89
(no try at the latch) and 60 and 76 (the skins missed it), and `the pictures
lag the poses by N ms` should give a lag. If either says something else, stop
and paste the report. Step 5 takes up to 20 times the nine lines' seconds. `out
of memory` on the GPU: the run needs roughly 3 to 4 GB free (estimated), with
`--batch 32` about 2. `nvidia-smi` shows whether other programs hold it; then
wait for them.

5. The full run. The printout also goes to a file, every number to a JSON
file.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/latch_camera_check.py /workspace/team/anglica/outputs/latch_presses_marked.json --test-from 70 --json /workspace/team/anglica/outputs/latch_camera.json | tee /workspace/team/anglica/outputs/latch_camera.txt
```

**Works:** the same lines, and `wrote …/latch_camera.json` at the end.

6. *Only if* some readings are far off: the wrist camera at the tries of those
episodes, one picture each. Put the numbers from `worst readings` after
`--episodes`.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/latch_frames.py /workspace/team/anglica/outputs/latch_presses_marked.json --out /workspace/team/anglica/outputs/latch_worst --episodes 12 40 77
```

### How to read it

Every error is `median (p90)` in mm: half the episodes are under the first
number, nine in ten under the second. `sideways` is across the fingertips,
`along` is along them.

| line | reads as | then |
|---|---|---|
| `the pictures lag the poses by N ms` | how old a picture is when it is stored; already taken out of the answers | the tactile model needs the same correction live: the arm's pose of N ms ago |
| `the camera`, first table | what the tactile model would be given, held from 8 mm. The scatter of your touches is in it | compare it with `harmless in sim`, in both the 5 groups and episodes 70–99 |
| `harmless in sim` | the bar: a latch position off by 2 mm (sigma) on each axis for a whole run cost about nothing in simulation (95.0 against 96.0 % released; Notion, the same log, 2026-12-27) | |
| the camera against `the usual spot` and `straight ahead`, held from 30 and 60 mm | whether it sees the latch at all. From 8 mm straight ahead is a good guess too | not clearly better than both there: it does not see the latch, whatever the first table says |
| `lean` | in the episodes whose first try came down 3 mm or more beside the latch: how much of the way there the camera's reading went. 0 says where you touched last, 1 where the arm was heading. *Corrected 2026-12-31:* read it with how far off the first tries were (sheet 30's Result). By a few millimetres: about 0.5 says nothing, touches scattered over the latch give that too. By 10 mm and more: a camera that sees the latch stays near 0 | extra error when GR00T comes in beside the latch: a lean of 0.4 at 5 mm is 2 mm. If it falls from 8 to 30 mm, the robot should hold the reading from 30. From fewer than about 5 episodes: too few to say |
| `single pictures the model was fitted on` | the same model where it was told the answer | large here too: the answers or the pictures are at fault (the lag, a mark). Small here but large on unseen episodes: too few different approaches, so more recordings would help |
| `the camera is off by at least`, last block | the part of the miss that cannot be your touches. Each of the two models learned from a third of the episodes | over the bar: not good enough, however your touches scatter. Under it: says little |
| the 5 groups against episodes 70–99 | the box stood elsewhere from 70 on | much worse on 70–99: the model leans on where the box used to stand, and new recordings should move the box more |
| `worst readings` | the episodes to look at first | their pictures: step 6 |

### Paste back

The whole of `/workspace/team/anglica/outputs/latch_camera.txt`. Keep the JSON
file there.

**Then:** the numbers go into this sheet's Result and ROADMAP F8.
- At or under the bar in both, with a small lean from 8 or from 30 mm: the
  latch position can come from the camera. Next is refitting the tactile model
  on these recordings (F8; ask first).
- Over the bar while `at least` is under it: the scatter of your touches, or a
  mistake all the models share. A slow touch on the robot with the camera's
  reading beside it would settle which (no sheet yet).
- Over the bar, but p90 under 8 mm: near enough to land the pads on the latch.
  In simulation, touching it, locating it from the skins, backing off and
  pressing again released 57 % with the position 8 mm off, against 67 % with
  no error (Notion, the same log, 2026-12-24). That routine is not built for
  the robot.
- Worse, or no better than the guesses: this model on these recordings cannot
  give the position. The worst episodes' pictures come next, before any new
  recording.

**Result (2026-12-30, owner, original GPU PC): by the rules above, not
accurate enough, but it does see the latch.** 95 episodes, 4,403 pictures
(426 × 320, from 640 × 480); 22, 25 and 89 have no try, the skins missed 60
and 76. The pictures lag the poses by 160 ms, by a weak peak (correlation
0.79, 0.76 without a lag). Step 5's first start stopped on a GPU that other
programs had filled.

| sideways error, mm: median (p90) | 5 groups (95 episodes) | 70–99, fitted on 0–69 (28) |
|---|---|---|
| the camera, held from 8 mm | 5.1 (11.4) | 8.7 (18.2) |
| the camera, held from 30 mm | 5.8 (12.7) | 12.4 (26.1) |
| the usual spot | 9.0 (21.2) | 16.0 (33.4) |
| straight ahead, from 8 mm | 7.9 (13.1) | 9.2 (16.0) |
| straight ahead, from 30 mm | 13.7 (29.4) | 22.6 (37.8) |
| the bar, harmless in sim | 2.4 (4.3) | 2.4 (4.3) |
| the camera within 2 mm, within 4 mm | 12 %, 34 % | 0 %, 29 % |
| `lean` from 8 mm, from 30 mm | 0.49, 0.37 (19 episodes) | 0.43, 0.01 (8) |
| single pictures the model was fitted on | 1.0 (6.0) | 1.6 (7.2) |

Along the fingertips the camera does no better than the usual spot: 2.3 (7.3)
against 1.9 (6.1) mm. Two models with 32 episodes each missed by 5.3 (11.0)
mm; the camera is off by at least 2.7 (5.8). Worst: episodes 82, 59, 74, 84
and 73, by 13.7 to 18.5 mm.

*Run again on 2026-12-31 (owner), the same commands: the same answer.* From
8 mm 5.1 (10.1) mm sideways in the 5 groups and 8.4 (15.4) on 70–99; from
30 mm 6.2 (13.4) and 10.7 (17.7); along the fingertips 2.8 (7.9); off by at
least 2.5 (6.2). Worst again 59, 82 and 74, now beside 39 and 78. The guesses
came out the same to the digit, the camera did not: its fits on the GPU do not
repeat exactly. So between two runs a median moves by up to 1.7 mm and a p90
by up to 8.4, and the `lean` on 70–99 from 30 mm (0.01 before, 0.30 now) says
nothing. `latch_camera.txt` and `.json` now hold this second run.

- *Which case.* Over the bar in both splits, `at least` over it too, p90 over
  8 mm: the last one. Held from 30 mm it is closer than both guesses, so it
  does see the latch.
- *How far off the camera itself is, this does not say:* 2.7 mm or more, up
  to the 5.1. Touches scattered by 3.9 mm (sigma) on each axis and a camera
  2.7 mm off would give 5.4 (9.3) together. A candidate; pictures of the
  touches would settle it.
- *More recordings like these gain little:* 32 episodes to learn from gave
  5.3 mm, 76 gave 5.1. From the small error on the pictures fitted on, the
  table above would have expected more.
- *Where the arm came in beside the latch, the reading went about halfway to
  the wrong spot* (corrected 2026-12-31; this said that `lean` says nothing
  here). The failed tries began a median 13.4 mm beside the one that worked
  (sheet 30's Result), far more than touches scattered over the latch. At
  those distances a camera that sees the latch would have a `lean` of 0 to
  0.13, at most about 0.30 by chance; this one has 0.49, and 0.37 from 30 mm.
  So the 5.1 mm holds where the arm comes in right. Beside the latch, about
  half the miss comes on top, and the reading cannot tell a miss from a hit.
- *The bar may be stricter than this design needs.* In its runs the planner
  read the wrong position as well. GR00T does not read it, only the tactile
  model does, and an error to that model alone was never run (ROADMAP F8).
- *Touch, locate, back off, press again* lost nothing at 8 mm with the chosen
  tactile model: `arm_r38_s1` released 73.8 % there and 74.0 % with no error
  (Notion, the same log, 2026-12-25). The 57 against 67 % above are an older
  model's.

**Next (2026-12-31).** The first touch cannot give the position either: the
first try often missed (owner; sheet 30). So the add-on gets no position. Sheet
35 refits it without one, and sheet 36 gives it the wrist picture for the
stage only: on the way, at the latch, or handle out. A simulation test of what
else could stand in for the position is written up (ROADMAP F8), not run.
Improving this camera reading, starting with step 6 for episodes 82, 59, 74,
84 and 73, is not needed for that.

**Tried before on made-up pictures** (2026-12-30: a box with a latch drawn in
perspective, 180 × 112 pixels, on a CPU; the drawing script is not in the
repository), with the default settings, 66 episodes to learn from and touches
scattered by 2 mm on each axis:
- the reading was 1.7 (2.6) mm off the latch, 2.2 (4.3) mm off the touch;
- with the arm coming in 5 mm beside the latch it was 1.7 (5.3) mm off the
  latch held from 8 mm (lean 0.43), 1.7 (3.8) mm held from 30 mm (lean 0.20);
- two models with 32 episodes each said "at least 0.6 mm" where the readings
  were 1.7 mm off the latch.

---

## Sheet 35 · The add-on refitted on your recordings: do the real skins help it press (original GPU PC; ROADMAP F8, step 3)

**Done (2026-12-31): nothing left to run here.** The add-on's training is sheet
38, `train_addon.py`. To run this sheet again as it was, add `--cap-mm 15`: the
default is 20 since 2027-01-01.

**Why (2026-12-31).** GR00T gets no touch, and the add-on, a small tactile
model on top of it, adds the push (owner). So far it was fitted in simulation
only, on simulated skins. Sheet 23 showed that the real skins add to what the
motion says, but at most half of its frames are tries at the latch. This
sheet fits the add-on on your recordings and scores it at the latch by
itself. Nothing moves.

**What it does.** It takes the 118 tries at the latch from sheet 27, with your
marks. On every frame the add-on gets what it would get on the robot: both
skins over the last 3 frames, the last 2 positions, and GR00T's next 4
targets. GR00T itself is not run: its targets are taken to be what it is
trained to output, where the arm really went next. The add-on has to say how
far ahead of the arm your command stood one frame later, held at 15 mm, as the
robot's cap will hold it. 1 mm is 0.4 N at 400 N/m. It is scored only on
episodes it never saw: 5 groups, and 3 times over with other groups.

The same test for others beside it:

| row | what gives the command |
|---|---|
| `nothing added` | GR00T's targets alone |
| `push at the cap` | a rule, nothing learned: 15 mm ahead whenever the skins touch |
| `cap unless plan backs off` | the same rule, until GR00T's targets go back by more than 1 mm |
| `no skins` | the same network without the skins |
| `touching or not` | the same network; of the skins it knows only whether they touch |
| `the skins` | the add-on |
| `the skins + moved` | the add-on, told also how far the fingertips have moved since the touch began |
| `the skins, no plan` | the add-on without GR00T's targets |

Two things it does not get. The latch position: the camera is not good enough
(sheet 34), and at the first touch the fingertips may stand beside the latch
(your misses, sheet 30). And how far the command leads the arm now: a model
could copy that and score well here without learning when to push.

**What it cannot show.**
- What happens when the add-on's own push changes what the skins feel next.
  Only the simulation or the robot shows that.
- Your pushes were not held at 15 mm, so the skins felt more here than they
  will on the robot.
- GR00T's targets are perfect here; on the robot it guesses them. The row
  `the skins, no plan` shows how much rests on them.

It writes no model file; sheet 36 does.

**The machine.** The original GPU PC, on the CPU with at most 4 cores: another
program on the GPU does not matter. Read-only on the dataset: it writes a
printout and a JSON file in `outputs`. It needs torch, which lerobot already
uses, and sheet 27's marked JSON.

1. Get the newest code. The last line names the commit that last changed the
script: `d7d3953` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/refit_corrector.py
```

2. Sheet 27's marked JSON should be there. If not, run sheet 27 step 5.

```bash
ls -la /workspace/team/anglica/outputs/latch_presses_marked.json
```

3. A trial with 2 rounds over the data per fit, to see that it reads the
recordings (under a minute; 21 seconds here, on 2 cores).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/refit_corrector.py /workspace/team/anglica/outputs/latch_presses_marked.json --passes 1 --epochs 2
```

**Works:** lines `fitting: …`, then the report. Its scores mean nothing yet.
Look at the counts: 100 episodes, 50,125 frames, and 118 tries at the latch.
If they say something else, stop and paste the report.

4. The full run (10 to 15 minutes: one of its 3 passes took 4.5 minutes here,
on 2 cores). The printout also goes to a file, every number to a JSON file.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/refit_corrector.py /workspace/team/anglica/outputs/latch_presses_marked.json --json /workspace/team/anglica/outputs/refit_corrector.json | tee /workspace/team/anglica/outputs/refit_corrector.txt
```

**Works:** the same lines, and `wrote …/refit_corrector.json` at the end.

### How to read it (set before the run)

`tries` is how far each row's command is from yours along the fingertips, at
the latch (RMS, mm): smaller is closer. A command more than 15 mm behind the
fingertips counts as 15, because there the arm no longer pushes. The lines
under the table say whether one row is closer than another, with a 95 %
interval over the episodes. A difference under 1 mm (0.4 N) does not count,
even a clear one: the arm's own push scatters by about 6 N (sheet 32).

| line | reads as | then |
|---|---|---|
| `the skins` against `no skins`, at the latch | closer by 1 mm or more: the real skins help the press | go on to the robot side (F8 step 4). If not: an add-on that feels has nothing over one that does not, so do not build it as it is |
| `the skins` against `touching or not` | closer by 1 mm or more: what the skins feel counts, not only that they touch | if not, one touch signal would do, and the add-on can be simpler |
| `the skins` against `push at the cap` and `cap unless plan backs off`, at the latch and in the other touches | closer than both by 1 mm or more, in both places | the press needs a learned add-on. If a rule does as well at the latch: use the rule there and learn nothing |
| `the skins + moved` against `the skins` | closer by 1 mm or more: worth giving it on the robot | if not, leave it out |
| `the skins` against `the skins, no plan` | much closer: the score rests on GR00T's targets being right | expect less on the robot, by up to that much |
| `rising`, `easing` | the mean error before and after a try's hardest push. Minus in `rising`: it pushes less than you did. Plus in `easing`: it still pushes when you had let go | a large plus in `easing` is the one to fear: it goes on pushing after the latch gave |
| `stands at that cap on N %` | how often your own command was at or over 15 mm in the tries | near 100 %: under this cap there is little to learn but when to stop |
| `adds where the cap does not hold it` | how far the add-on pushes sideways and pulls back at most | the robot's cap holds only the push along the fingertips; tens of mm here mean step 4 needs a limit there too |

### Paste back

The whole of `/workspace/team/anglica/outputs/refit_corrector.txt`. Keep the
JSON file there.

**Then:** the numbers go into this sheet's Result and ROADMAP F8. If the skins
beat both `no skins` and the rules at the latch, the next step is a plan for
the robot side (F8 step 4; ask first). If a rule does as well, the plan is the
rule under the cap instead.

**Result (2026-12-31, owner, original GPU PC): at the latch the skins are worth
their touch signal, and a simple rule does as well as the add-on.** Steps 3
and 4 ran, and the counts are right (100 episodes, 50,125 frames, 118 tries).
The skins touch on 4,605 frames (9.2 %). The tries have 2,600 frames: on 529
of them (20 %) the skins read nothing, and on 49 % your command stands at the
cap. The full run, mm (1 mm is 0.4 N):

| row | tries | rising | easing | sideways | other touches | sideways |
|---|---|---|---|---|---|---|
| nothing added | 12.8 | −12.5 | +5.5 | 19.0 | 39.6 | 45.4 |
| push at the cap | 14.9 | −0.7 | +17.5 | 19.0 | 55.9 | 45.4 |
| cap unless plan backs off | 9.2 | −1.0 | +6.9 | 19.0 | 40.6 | 45.4 |
| no skins | 13.1 | −12.4 | −6.9 | 18.2 | 13.0 | 27.7 |
| touching or not | 7.9 | −3.2 | −1.1 | 15.9 | 13.7 | 24.8 |
| the skins | 8.4 | −4.1 | −0.3 | 15.1 | 11.9 | 16.7 |
| the skins + moved | 8.1 | −4.1 | −0.2 | 15.0 | 13.0 | 17.1 |
| the skins, no plan | 9.7 | −5.4 | +0.7 | 16.0 | 15.8 | 19.2 |

By the marks above, at the latch:
- *The real skins help the press.* With them the add-on comes 4.7 mm closer to
  your command than without (95 %: 4.1 to 5.3).
- *What helps is that they touch, not what they feel.* The version that knows
  only whether they touch does as well (the skins' is 0.6 mm farther off,
  under the 1 mm that counts). One touch signal would do.
- *The press needs no learned add-on.* The rule "15 mm ahead while the skins
  touch, unless GR00T's targets go back" is as close: the add-on is 0.8 mm
  closer, no clear difference (−0.2 to +1.7). On the way up the rule pushes
  more like you (−1.0 mm, the add-on −4.1). After your hardest push it still
  pushes more than you did (+6.9 mm, 2.8 N; GR00T alone +5.5, the add-on
  −0.3). Without the look at GR00T's targets it does not let go (+17.5).
- *How far the fingertips have moved since the touch* adds nothing clear:
  leave it out.

In the other touches, the door's pull and other contact, it is the reverse:
- GR00T alone and the rule stay 40 mm off your command along the fingertips
  and 45 mm sideways (16 and 18 N), the add-on 12 and 17 mm.
- There what the skins feel seems to count: sideways 16.7 mm, against 24.8 with
  the touch signal alone and 27.7 without skins (no interval was computed).
- The add-on copies how far your command ran ahead there: up to 102 mm
  sideways on 99 % of the touching frames (154 at most) and 75 mm back (90),
  about 40 and 30 N. The cap holds neither, so it needs a limit there before
  it runs on the robot.

What this leaves open:
- *Whether GR00T's own targets go back in time.* Here they are where the arm
  really went. The rule needs them to let go; the add-on is 1.2 mm better at
  the latch with them. This report on the targets of a trained GR00T, in
  episodes it never saw, would show it.
- *Whether the door opens with GR00T and the rule,* which give none of that
  pull. Only the robot shows that.
- *Why what the skins feel does not help at the latch.* A candidate: the press
  lands on one end of the pads, where the reading follows the push only
  loosely (sheet 27). Sheet 25's known forces on the pads would show it.

**Next (owner, 2026-12-31): not the plain rule.** The fingertips sometimes stop
in front of the latch, where nothing touches yet, and the door's pull should
not get that much push. The add-on has to know which stage it is in, so it
gets the wrist picture too, and it is trained directly on the recordings:
sheet 36.

**Tried before on made-up recordings** (2026-12-31; two of 100 episodes and
124 tries, one pass each; the script that made them is not in the
repository):
- where the made-up skins say when to push, `the skins` came 1.8 mm closer at
  the latch than `no skins`, and 2.2 mm closer than `touching or not`;
- where they say nothing, it came out 0.6 and 0.3 mm farther off.

---

## Sheet 36 · Train the add-on to know the stage: wrist picture and skins (original GPU PC; ROADMAP F8, step 3)

**Run (2026-12-31): steps 1 to 4 are done.** The result is at the end of this
sheet. Do not run the add-on it saved on the robot: its push lets go (the check
there). The program has changed since: sheet 38 is the run to make, not this
one.

**Why (2026-12-31, owner).** Sheet 35's rule, 15 mm ahead while the skins
touch, is out. The fingertips sometimes stop in front of the latch, where
nothing touches yet, and the door's pull should not get that much push. The
add-on has to know which stage it is in, so it gets the wrist picture too, and
it is trained directly on your recordings. This sheet trains it, scores it on
episodes it never saw, and saves it. Nothing moves.

**What it does.** The add-on is two small models on top of GR00T. GR00T still
reads no touch and finds the latch by itself.
- The *stage reader* sees one wrist picture and says: on the way, at the
  latch, or handle out. It learns this from sheet 27's tries and your marks.
- The *push network* is sheet 35's: both skins, the last 2 positions and
  GR00T's next 4 targets. New: it is told whether the skins touch and whether
  the handle is out. It learns how far your command stood from GR00T's target.

The stage decides what the add-on may add:

| stage | how it knows | what it may add |
|---|---|---|
| on the way | the picture | nothing |
| in front of the latch | the picture says at the latch, the skins touch nothing | forward, as you did there; it never holds back |
| pressing | the skins touch, the handle is not out | the push, up to the robot's 15 mm cap; it may also let go |
| handle out, no touch | the picture | nothing |
| the door's pull | the handle is out, the skins touch | never a push, only sideways and back |

- Sideways and back it adds at most 15 mm, 6 N at 400 N/m (`--side-mm`).
- "Handle out" counts after 5 sure pictures in a row, a third of a second, and
  then until the episode ends. It is made to come late rather than early: in
  simulation a signal that came with the touch cost nearly every release, and
  half a second late cost nothing (Notion, back-off results log).
- "At the latch" is within 30 mm of where a try began (`--near-mm`). Farther
  out the add-on adds nothing. On the robot the fingertips stop within 3 cm of
  the latch (owner, 2026-12-31), so the default stays.

GR00T is not run: its targets are where the arm really went next, as in sheet
35. Every score is on episodes that neither model saw: 5 groups, and 3 times
over with other groups.

**What it cannot show.**
- What happens when the add-on's push changes what comes next. Only the robot
  shows that.
- What the add-on does in views your recordings lack.
- A press beside the latch stays a miss. The add-on does not steer the
  fingertips onto the latch; GR00T has to aim again.

**The machine.** The original GPU PC, with about 2 to 3 GB free on its GPU and
4 GB of memory for the pictures (both estimated). Read-only on the dataset: it
writes only into `outputs`. It needs what sheet 34 needed: torch, torchvision,
PyAV and the public ImageNet model (45 MB, downloaded again if it is gone).

1. Get the newest code. The last line names the commit that last changed the
script: `f2b4e22` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/train_addon.py
```

2. Sheet 27's marked JSON should be there (if not, run sheet 27 step 5), and
the GPU should have room. If other programs fill it, wait for them.

```bash
ls -la /workspace/team/anglica/outputs/latch_presses_marked.json; nvidia-smi
```

3. A trial with one round over the pictures, to see that it reads the
recordings (a few minutes, estimated). It saves nothing.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/train_addon.py /workspace/team/anglica/outputs/latch_presses_marked.json --test-from 70 --reader-epochs 1 --passes 1 --epochs 2
```

**Works:** `reading the pictures …`, seven lines `the stage reader …: learning
from N pictures`, then the report. Its scores mean nothing yet. Look at its
second line: 97 episodes, and `left out: no try that worked: 22, 25, 89`. If
it says something else, stop and paste the report. `out of memory` on the GPU:
add `--batch 32` here and in step 4.

4. The full run (roughly a quarter of an hour if the GPU is free, estimated
from sheet 34's speed and the timing here). The printout also goes to a file,
every number to a JSON file, the add-on to the folder `outputs/addon`.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/train_addon.py /workspace/team/anglica/outputs/latch_presses_marked.json --test-from 70 --json /workspace/team/anglica/outputs/addon.json --output /workspace/team/anglica/outputs/addon | tee /workspace/team/anglica/outputs/addon.txt
```

**Works:** the same lines, and `wrote …/addon.json and …/addon` at the end.
`… exists; choose a new --output`: an earlier run saved there already, so give
this one another name.

### How to read it (set before the run)

Is the stage right? These numbers come first, the rest rests on them.

| line | good | if not |
|---|---|---|
| `"handle out" too early in N of 97` | 3 or fewer. In such an episode the add-on stops helping before the latch gave | the pictures of the episodes it names come first |
| `never in N` | 5 or fewer. There it could still push during the door's pull | the same |
| `it came … s after the let-go` | 1 s or less in the median | the same |
| the same lines `from a reader of the episodes before 70 only` | at most 1 of 29 too early, at most 2 never. The box stood elsewhere from 70 on | the reader leans on where the box used to stand: new recordings should move the box more |

Is the command right? The table gives how far each row's command is from
yours. `+ the skins and the picture` is the add-on; `+ the skins` is sheet
35's under the same limits; `+ the skins and the true stage` is told the stage
from your marks, the best a picture could do. Under 1 mm (0.4 N) does not
count.

| line | good | if not |
|---|---|---|
| in front of the latch, the add-on against `GR00T's targets alone` | closer by 1 mm or more | the picture gives nothing there |
| pressing, the add-on against `+ the skins` | not farther off by 1 mm or more | the picture disturbs the press; compare with the row of the true stage to see whether a wrong stage does it |
| the door's pull, `still pushes`, the add-on's row | 5 % or less | the handle was read out late or never: the first table |
| `standing still in front of the latch` | 5 mm or more on over half of the frames: with the arm and GR00T's targets at rest it still pushes forward. How far that takes the arm, only the robot shows | it learned to push only while the arm moves. Then a slow forward move, until the skins touch, has to be built before the robot |
| pressing, the add-on against `the picture's, targets hidden` | no mark | much closer: the score rests on GR00T's targets being right, so expect less on the robot |

The first table is for you to choose from: in the door's pull, `sideways
(90 %)` and `ahead` say how far your own command stood away from the
fingertips. If 15 mm (6 N) is too little to open the door, or more than you
want, `--side-mm` sets it.

### Paste back

The whole of `/workspace/team/anglica/outputs/addon.txt`. Keep the JSON file
and the folder `addon` there.

**Then:** the numbers go into this sheet's Result and ROADMAP F8.
- All good: a plan for the robot side (F8 step 4; ask first), the add-on
  beside GR00T under the push cap, with the skins and the picture live.
- Only `standing still` not good: the slow forward move first.
- The stage not good: the named episodes' pictures before anything else.

**Tried before on a drawn recording** (2026-12-31; 12 short episodes with a
drawn latch and handle and made-up skins, on a CPU; the script that drew them
is not in the repository). The stage was read right on 98 % of the frames or
more and never too early. In mm off the drawn command, the add-on against
GR00T alone in front of the latch: +0.1 and −6.0; against the skins alone in
the press: 3.8 and 6.7, and in the pull: 1.0 and 10.4. Standing still it added
7 mm. Real pictures are harder.

**Result (2026-12-31, owner, original GPU PC): the picture tells the stage, but
in front of the latch the add-on does not go on by itself.** The trial and the
full run read 97 episodes, 48,717 frames; 22, 25 and 89 have no try that
worked. The full run by the marks above:

| line | mark | full run | |
|---|---|---|---|
| "handle out" too early | 3 or fewer of 97 | 0, none of the 16 that missed first either | good |
| never | 5 or fewer | 0 | good |
| after the let-go, median | 1 s or less | 0.6 s (10 to 90 %: −0.1 to 0.9), over 2 s in 78 | good |
| the reader of the episodes before 70 | at most 1 of 29 too early, 2 never | 2 too early (72 and 85), 0 never | missed by one; likely no error (the pictures, below) |
| in front, against GR00T's targets alone | 1 mm closer or more | no difference (0.0 mm, 95 %: −0.3 to +0.3) | missed |
| pressing, against the skins alone | not 1 mm farther off | 0.9 mm closer (0.6 to 1.2) | good |
| the door's pull, still pushes | 5 % or less | 2 % (the skins alone 15 %) | good |
| standing still in front | 5 mm on over half of the frames | +1.8 mm; 5 mm on 3 % | missed |

How far each row's command is from yours (RMS along the fingertips, mm), and
the pull's frames on which it still pushes:

| row | in the press | in the door's pull | still pushes |
|---|---|---|---|
| GR00T's targets alone | 12.6 | 10.8 | 0 % |
| + the skins | 8.0 | 4.7 | 15 % |
| + the skins and the picture | 7.1 | 5.3 | 2 % |
| + the skins and the true stage | 6.9 | 5.6 | 0 % |
| the picture's, targets hidden | 7.9 | 5.8 | 2 % |

Where your own command stood, seen from the fingertips (median, mm; 1 mm is
0.4 N):

| stage | frames | ahead (10 to 90 %) | sideways (90 %) |
|---|---|---|---|
| on the way | 13,095 | −5.5 (−9.6 to +5.3) | 2.3 (39.0) |
| in front of the latch | 3,290 | +0.5 (−22.7 to +8.8) | 10.6 (20.8) |
| pressing | 2,565 | +14.5 (−32.1 to +49.3) | 14.7 (26.7) |
| handle out, no touch | 27,347 | −11.2 (−51.1 to +18.0) | 21.1 (42.3) |
| the door's pull | 2,168 | −42.2 (−68.5 to +6.1) | 38.8 (76.2) |

- *The picture tells the stage.* On episodes it never saw it reads 99 to 100 %
  of the pictures right, and the press comes out as close as with the true
  stage. One round over the pictures (the trial) did as well: 0 too early,
  0.7 s after the let-go.
- *With the box in a new place* the reader of the episodes before 70 said
  "handle out" before the hardest push in 2 of 29 (72 and 85), and in 78 both
  readers said it over 2 s after the let-go. By the pictures (below) the labels
  are at fault there, not the reader.
- *In front of the latch it learned nothing of use.* You often held back there,
  which it may not do, and when the arm and GR00T's targets rest it adds
  1.8 mm. More training on these recordings does not change that: the targets
  here are where the arm really went next, so targets at rest always meant
  that you waited. As set before the run, a slow forward move until the skins
  touch has to be built before the robot.
- *The push hardly needs GR00T's targets.* Hidden from it, the command is
  0.8 mm (0.3 N) farther off in the press and 0.5 mm in the door's pull.
- *In the door's pull* your command stood 42 mm back and 39 mm sideways (17 and
  16 N); the add-on adds at most 15 mm (6 N), sideways and back together.
  `--side-mm` is yours to choose.

Open: does its push hold when GR00T's target stands behind the fingertips?
Here the targets are the arm's own next poses, at the fingertips. On the robot
they will stand farther back: at 400 N/m the arm runs ahead of its command (your
own stood 5.5 mm behind on the way) and rests 7.8 mm ahead of it (sheet 32). On
a small model of the arm (sheet 32's numbers, made-up presses and skins; not in
the repository) an add-on trained this way took a target 1 mm behind the
fingertips for a let-go, let go at the first touch and opened no latch.

**The check on the saved add-on (2026-12-31, owner): it lets go too.** Its
command on the recorded presses, with GR00T's targets moved back along the
fingertips (a one-off script, not in the repository). Medians, mm ahead of the
fingertips, held at the 15 mm cap:

| frames | yours | targets as recorded | 2 mm back | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| the first touch (257) | +13.4 | +10.4 | +1.2 | −12.1 | −19.8 | −29.9 |
| later in the press (1,050) | +15.0 | +13.9 | +5.9 | −11.4 | −22.5 | −33.2 |
| in front, the arm still (634) | −1.7 | +2.3 | +0.4 | −3.0 | −7.1 | −17.6 |

- With the target 5 mm farther back the command goes behind the fingertips in
  the middle of a press. On the robot the target stands 7.8 mm back when the
  arm just rests.
- In front of the latch it follows the target as well: with that 10 mm back it
  stands 7.1 mm behind, about where the arm rests (7.8 mm). It does not go on.
- The picture can end a push: when it was sure of the handle out (looked for
  from the hardest push on), the skins still touched in 19 of 97. In the others
  you had left already; over all 97 the fingertips were 16 mm (median; 1 to 36)
  from where they had pushed hardest.
- The latch can open with little lead. The tries that worked, by the farthest
  your command had been ahead on the way to the hardest push:

| farthest ahead | tries | their hardest push, N: median (least) |
|---|---|---|
| 10 mm or less | 7 | 11.0 (6.1) |
| 10 to 15 mm | 7 | 13.3 (7.4) |
| 15 to 20 mm | 8 | 16.7 (10.7) |
| 20 to 30 mm | 34 | 18.3 (15.5) |
| over 30 mm | 41 | 22.2 (17.4) |

So 14 of the 97 opened it within the 15 mm cap, and 11 to 13 N is about what a
press under it reaches, not the 14 to 19.5 N of sheet 32 (corrected there).
14 is the least: in the other 83 your command went past the cap, which does not
say that it had to. Whether 15 mm opens it every time: sheet 37's last part
(2027-01-01).

Held to the cap, your command stood 13.4 mm ahead at the first touch and 15.0
after it. So a push that learns from it will stand at the cap nearly all the
time; what is left to learn is when to push, sideways, and when to let go.

**The pictures of 72, 78 and 85 (2026-12-31, owner): the labels were wrong
there, not the reader.**
- In 72 and 85 the handle is already out at the hardest push, as in episode 0
  (in 29 it is still in; sheet 27's pictures). The latch gave before it, and
  the push then rose against what stops it behind. The labels take the handle
  to be in until the hardest push, and so did the count of "too early".
- In 78 the one try is a miss: at its hardest push the fingertips stand right
  of the red part. 0.5 s after it ends they are on the red part and the handle
  is still in; 2 s after it ends the handle is out. The press that opened it is
  not in the list of tries: by the joint torques it pushed under 5 N
  (`--press-n`) or for under 0.1 s, a candidate.

What held in the small model, with the slow forward move before it: a push
trained on how far your command went in each press, not on what it did at each
moment, and on targets moved back too. It opened every easy latch (giving at
4.5 to 7.5 N) and about half of the stiff ones (8 to 12 N), as many as the
plain 15 mm. Trained on each moment, with the targets moved back, it opened 30
to 64 % and 0 to 5 %. After the latch gave, both pushed 20 to 22 N against its
end stop for a moment. Your presses within 15 mm stayed at 11 to 13 N
(medians), so the model's stop may be too hard, a candidate.

**Next: built (2026-12-31, on the owner's go-ahead); sheet 37 trains again:**
- the slow forward move until the skins touch;
- a push that learns how far your command went in each press and does not follow
  GR00T's target, until the picture says that the handle is out;
- labels that claim nothing between a press's start and its let-go, since the
  handle comes out somewhere in between, and 78 marked as a miss.

---

## Sheet 37 · Train the add-on again: it goes on until it touches, and its push holds (original GPU PC; ROADMAP F8, step 3)

**Why (2026-12-31, owner: "Build all three").** Sheet 36's add-on knows the
stage, but its push lets go when GR00T's target stands behind the fingertips,
and in front of the latch nothing goes on. Both are built now, with better
labels. This sheet trains the add-on again and scores it on episodes it never
saw. Nothing moves.

**Run (2027-01-01): steps 1 to 5 are done**, step 6 is not needed any more. The
result is at the end of this sheet. By it the owner chose a 20 mm cap and a 1 s
wait: sheet 38 trains the add-on once more, and that one goes on the robot. To
run this sheet again, add `--cap-mm 15`; the slow move's lines then count with
the 1 s wait.

**What is new.**
1. *A slow forward move.* The picture says "at the latch", nothing touches and
   the fingertips have stood still for half a second: then the command goes
   forward, 15 mm a second, until the skins touch.
2. *A push that holds.* It counts from the fingertips, not from GR00T's target.
   How far it goes it learned from your presses: how far your command went in
   each, 15 mm at most (the robot's cap).
3. *Better labels.* The handle comes out somewhere between a press's start and
   its let-go, so the picture's model learns nothing from those frames. Episode
   78 counts as a miss.

What the command does in each stage (`addon_live.py`):

| stage | how it knows | what the command does |
|---|---|---|
| on the way; handle out, no touch | the picture | GR00T's target, nothing added |
| in front of the latch | the picture says at the latch, the skins touch nothing, the fingertips stand still | goes on 15 mm a second until the skins touch; for 3 cm or 5 s at most |
| pressing | the picture says at the latch, the skins touch | grows 2 mm a frame to the learned lead and stays there until the picture shows the handle out; 2 s at most. Sideways it adds what you added there, 15 mm at most |
| the touch is gone for a moment | under 0.3 s | waits at the fingertips; after a longer gap the push is over |
| a push or a move that reached nothing | its time or its 3 cm are over | GR00T's target, until the fingertips are 1 cm away: GR00T has to aim again |
| the door's pull | the handle is out, the skins touch | sideways and back over GR00T's target, 15 mm at most; never a push |

**What it cannot show.**
- What happens when the push or the slow move changes what comes next. Only the
  robot shows that.
- Where GR00T's own targets stand. Here they are where the arm really went.
- Whether 15 mm of lead opens the latch every time. It shows how far your
  command had gone when the handle was out; the scale says the rest (step 6).

**The machine.** As sheet 36: the original GPU PC, about 2 to 3 GB free on its
GPU, 4 GB of memory (both estimated). Read-only on the dataset. It writes only
into `outputs`, under new names: sheet 36's files stay.

1. Get the newest code. The last line names the commit that last changed the
script: `12fb287` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/train_addon.py
```

2. The marks of the three episodes whose pictures you sent: 72 and 85 opened
the latch, the try in 78 was a miss.

```bash
cd /workspace/team/anglica/outputs/addon_pictures && sed -i -E 's/^((72|85),([^,]*,){5}),/\11,/' attempts.csv && cat attempts.csv
```

**Works:** the lines of 72 and 85 end in `,1,`, the line of 78 in `,,`.

3. The tries again, with both marks files, into a new JSON.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/latch_presses.py /workspace/datasets/franka_electricbox/lerobot --success /workspace/team/anglica/outputs/latch_frames/attempts.csv /workspace/team/anglica/outputs/addon_pictures/attempts.csv --per-episode --json /workspace/team/anglica/outputs/latch_presses_marked2.json | tee /workspace/team/anglica/outputs/latch_presses_marked2.txt
```

**Works:** `the try that worked: your mark in 23 episodes`, and `marked as none
worked: [78]`.

4. A trial with one round over the pictures (a few minutes, estimated). It
saves nothing.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/train_addon.py /workspace/team/anglica/outputs/latch_presses_marked2.json --test-from 70 --reader-epochs 1 --passes 1 --epochs 2
```

**Works:** `reading the pictures …`, seven lines `the stage reader …: learning
from N pictures`, then the report. Its scores mean nothing yet. Look at its
second line: 96 episodes, and `left out: no try that worked: 22, 25, 78, 89`.
If it says something else, stop and paste the report. `out of memory` on the
GPU: add `--batch 32` here and in step 5.

5. The full run (no longer than sheet 36's quarter of an hour, estimated: the
same pictures, fewer fits of the push).

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/train_addon.py /workspace/team/anglica/outputs/latch_presses_marked2.json --test-from 70 --json /workspace/team/anglica/outputs/addon2.json --output /workspace/team/anglica/outputs/addon2 | tee /workspace/team/anglica/outputs/addon2.txt
```

**Works:** the same lines, and `wrote …/addon2.json and …/addon2` at the end.

6. Optional since 2027-01-01 (the result's last part). The scale on the latch,
sheet 25 step 11. No robot, any time. Five readings of the force at which the
handle pops out.

### How to read it (set before the run)

The stage from the picture:

| line | good | if not |
|---|---|---|
| `"handle out" too early in N of 96`: before the press that opened the latch | 3 or fewer | the pictures of the episodes it names come first |
| `never in N` | 5 or fewer | the same |
| `it came … s after the let-go` | 1 s or less in the median. Below 0 is good too: the handle was out while you still pressed | the same |
| the same lines `from a reader of the episodes before 70 only` | at most 1 of 28 too early, at most 2 never | the reader leans on where the box used to stand: new recordings should move the box more |

`the add-on run over the recordings`: the live rule on every frame, the arm
going on as you moved it.

| line | good | if not |
|---|---|---|
| `its push begins in N of the 96 presses` | 88 or more. In 60 and 76 the skins did not feel the press (sheet 27) | the picture says "at the latch" too late or never there, or the add-on still rested after a push or a slow move that reached nothing: the pictures of the episodes it names |
| `its push begins, s after the touch` | 0.3 s or less in the median | the same |
| `the hardest push came later than the push's 2 s in N` | 10 or fewer | the push has to last longer than 2 s |
| `over 10 mm beside`, of the slow move's starts before the press | a third or fewer. It goes on where you paused; one that starts beside the latch would press beside it | it has to wait longer than half a second. GR00T pauses elsewhere than you did, so this is a hint only |
| `until the picture saw the handle out in N of M`: your command had stayed within 15 mm | half or more: there 15 mm was enough | not the add-on's fault: more than 15 mm may be needed, and step 6 decides the cap |

The command against yours (the table; 1 mm is 0.4 N):

| line | good | if not |
|---|---|---|
| `falls short`, the add-on's row | 10 or fewer of the presses | it asks for less than you did: then every push goes to the cap, which needs no network |
| the push, the add-on against `+ every push to the cap` | closer, or `no clear difference`. The second is likely: in 83 of 97 presses your command went to 15 mm or past it | farther off: the same, every push to the cap |
| the pull, the add-on against `GR00T's targets alone` | closer by 1 mm or more | the network has learned nothing for the pull: leave that to GR00T |
| `still pushes`, the add-on's row | 5 % or less | the handle was read out late or never: the first table |

### Paste back

The whole of `/workspace/team/anglica/outputs/addon2.txt`, and the five
readings if you did step 6. Keep `addon2.json` and the folder `addon2` there.

**Then:** the numbers go into this sheet's Result and ROADMAP F8.
- All good: a plan for the robot side (F8 step 4; ask first).
- The line about 15 mm not good: the scale's readings before that plan.
- The stage not good: the named episodes' pictures before anything else.

**Tried before** (2026-12-31; not on the real recordings, not on the robot).

On sheet 36's drawn recording (12 short episodes, on a CPU) the whole program
ran and left the dataset untouched. The stage was right on 96 % of the frames
or more, never too early, and in one episode never "out". The push came 2.6 mm
from the drawn command, every push to the cap 7.3. The saved add-on, loaded
again and run frame by frame, did the same in every frame as the report's rule,
in 11 ms a frame on 4 CPU cores.

On the small model of the arm (sheet 32's numbers, made-up presses, skins and
latch; not in the repository), with this repository's rule in the loop:

| | a latch that gives at 4.5 to 7.5 N | at 8 to 12 N |
|---|---|---|
| GR00T's targets alone | opens 0 % | 0 % |
| with the add-on, 15 mm cap | 100 %, 0.7 s after the touch | 5 % |
| with the add-on, 20 mm cap | 100 % | 55 % |
| hardest push at 15 mm: median, 90 % | 10 and 18 N; over 20 N in 1 to 6 % | 8 and 9 N |

- It was the same whether GR00T stopped at the latch or 3, 10 or 20 mm in front
  of it, when GR00T went back after 1.5 s, and with 10 % of the pictures read
  wrong. When GR00T went back after 0.3 s already, it opened 64 to 90 %: the
  slow move waits for half a second of standing still.
- The trained push and "every push to the cap" opened as many.
- So the latch's own force decides whether 15 mm is enough: step 6 measures it.

**Result (2027-01-01, owner, original GPU PC): the add-on presses like you as
far as the 15 mm cap lets it, and it has learned the door's pull. The handle
was out when the picture ended a push. With the fingertips at the lower edge of
the red part 15 mm opens the latch about 8 times in 10, 20 mm more than 9 times;
higher up neither does (the last two parts).** Steps 2 to 5 read 96 episodes,
48,277 frames; 22, 25, 78 and 89 are left out. The full run by the marks above:

| line | mark | full run | |
|---|---|---|---|
| "handle out" too early | 3 or fewer of 96 | 5 (11, 13, 28, 35, 38), one of them with a miss first | the pictures: none too early |
| never | 5 or fewer | 0 | good |
| after the let-go, median | 1 s or less | 0.0 s (10 to 90 %: −0.6 to 0.7); in 44 while still pressing | good |
| the reader of the episodes before 70 | at most 1 of 28 too early, 2 never | 0 and 0 | good |
| its push begins in | 88 or more of 96 | 92; up to the hardest push the skins felt nothing in 3, 72, 74 and 76 | good |
| after the touch, median | 0.3 s or less | 0.0 s | good |
| the hardest push after the 2 s | 10 or fewer | 2 (75, 79) | good |
| the slow move over 10 mm beside | a third or fewer of its starts | 9 of 21 | missed, a hint only |
| your command within 15 mm until the handle was out | half or more | 9 of 95 (median 29.2 mm) | missed |
| falls short | 10 or fewer | 0 of 92 | good |
| the push, against every push to the cap | closer, or no clear difference | 0.1 mm farther off (95 %: 0.0 to 0.2) | as good, no better |
| the pull, against GR00T's targets alone | 1 mm closer or more | 5.5 mm closer (4.4 to 6.9) | good |
| still pushes | 5 % or less | 1 % | good |

How far each row's command is from yours (mm):

| row | the push | its mean | sideways | the pull | falls short | still pushes |
|---|---|---|---|---|---|---|
| GR00T's targets alone | 14.2 | −14.1 | 12.6 | 10.9 | 92 | 0 % |
| + every push to the cap | 3.4 | −0.3 | 12.6 | 10.9 | 0 | 1 % |
| + the add-on | 3.5 | −0.8 | 8.9 | 5.4 | 0 | 1 % |
| + the add-on, true stage | 1.7 | −0.2 | 8.8 | 5.5 | 0 | 0 % |

- *The push.* What it learned is the cap, as your command went past 15 mm in
  nearly every press. By the mark, every push to the cap would do as well, with
  no network. That is not the rule ruled out on 2026-12-31: the stage still
  says when. The network earns its place sideways and in the door's pull.
- *Too early in five: the labels again.* The count takes the press from the
  joint torques, and these begin late there: the skins touched 0.3 to 1.3 s
  before (0.5 s in the median of the others), and four of the five are among the
  12 weakest presses (11.0 to 14.2 N at their hardest; the median is 19.3). The
  pictures (below) show the handle out at the end of the add-on's push.
- *What the marks cannot see:* a wrong "out" in the middle of a press. The
  labels claim nothing there, and in 44 episodes that reading ends the push
  while you still pressed. The pictures (below) show that it was right.
- *15 mm.* By the time the picture saw the handle out your command had gone
  past 15 mm in 86 of 95. Your hand moves fast, so that does not say that the
  latch needs more; the push when it opened does (the last part).
- *The slow move* would have begun before the press in 19 episodes, 9.8 mm in
  front and 9.4 mm beside (medians), where you paused to aim. Over 10 mm beside
  it would press next to the latch. A longer wait avoids most of that (below).
- *Where the skins felt nothing* no push begins. In 72, 74 and 76, also in 15
  and 88, the slow move would have begun during the press instead: it goes on
  up to the same cap.
- The trial, with one round over the pictures: 2 too early (28, 38), 0.6 s after
  the let-go, 26 while still pressing.

**The pictures at the end of each push (2027-01-01, owner).** One check that
reads only (not in the repository) drew the 55 pushes that would have ended by
your let-go: the 5 and 44 above, and 6 that end on the frame of the let-go. Two
pictures each: the one before the first sure reading, and the one where the push
ends.

- *The handle was out in all 55*, in the five "too early" ones too. So the
  first mark of the table is met. (In 79 the latch stood outside the cut; the
  second check's full pictures, frames 170 and 172, show the handle out.) In the
  other 41 episodes the push would end after your let-go.
- *The reading comes late, not early:* in 30 of the 55 the handle was already
  out in the picture before the first sure one. In 23 it was still in, in 2 just
  coming out.
- *The handle is near-white only when it is out*: over 150 pixels of a tile of
  67 × 67, 15 or fewer when it is in. That finds the picture where it comes out
  without any network.
- *The skins' click is not that moment.* Against the first sure reading in those
  25 episodes (the pictures' 160 ms taken off), the click came 0.8 s before to
  0.7 s after (10 to 90 %), within 0.15 s in 3 of 24. So the 8.0 N at the click
  (sheet 27) is not the force that opens the latch.
- *The hardest push until the picture said "out"*, by the joint torques: 17.2 N
  in the median (9.1 to 24.1), at most 13 N in 28 of 96. Your hand pushed on and
  the reading comes late, so this is too high; the second check reads it at the
  right picture.

*The slow move's wait.* On your recordings, and on the small arm model (GR00T 3
to 20 mm short, a latch that gives at 4.5 to 7.5 N): the last four columns say
how often it opens when GR00T stays there for so long.

| it waits | starts before the press | over 10 mm beside | GR00T stays 0.5 s | 1 s | 1.5 s | 2 s or more |
|---|---|---|---|---|---|---|
| 0.5 s (this run) | 21 | 9 | 92 % | 100 % | 100 % | 100 % |
| 0.75 s | 12 | 5 | 48 % | 100 % | 100 % | 100 % |
| 1 s | 3 | 2 | 0 % | 98 % | 100 % | 100 % |
| 1.5 s | 0 | 0 | 0 % | 8 % | 92 % | 100 % |

A wait of 1 s looks best (`Rule.still_s`; it needs no new training). Decided and
set (owner, 2027-01-01).

**The push at the very picture where the handle comes out (2027-01-01,
owner).** A second check that reads only (not in the repository) found that
picture in all 96 episodes, by the near-white handle (right in all 30 pairs it
drew), and read the joint torques there, the pictures' 160 ms taken off. Set
before it ran, for the hardest push until then in the median of the slow presses
(rising by 15 N a second or less): up to 8 N, 15 mm is enough; 8 to 12 N, 20 mm
is better; over 12 N, 15 mm does not open it.

- *8.3 N, so 20 mm is better.* That is the median of the 49 slow presses (10 to
  90 %: 5.4 to 18.1 N); 23 needed at most 8 N, 36 at most 10, 41 at most 12. In
  all 96 it is 9.0 N (5.6 to 17.7). The command stood 22.7 mm ahead by then, the
  arm still moving; at most 15 mm in 8 of the 49.
- *Episodes 70 to 88 are another case:* 18.2 N (12.7 to 34.9), over 12 N in 16
  of the 18. The other 78: 8.6 N (5.5 to 11.7); the 42 slow ones among them
  7.4 N (5.3 to 10.2), never over 11.5.
- *Where the fingertips press makes the difference, a candidate.* At the lower
  edge of the red part, the end away from the handle, it opens easily. In most
  of 70 to 88 they stand higher up on it, or beside its middle. In the 38
  episodes whose pictures show it, the less red is seen above the fingertips,
  the harder the push (rank correlation −0.78): 1.7 to 9.4 N in the 17 with most
  of it in sight, 5.3 to 35.4 in 11 between, 14.5 to 46.8 in the 10 with less
  than half. In 84, of the hard block, they stand at the lower edge, and it
  opened at 7.8 N, which speaks against the box's new place as the cause. To
  settle it, press the red part with a finger, at its lower edge and higher up.

What a cap opens: by the push of sheet 32's holds coming forward, taken as
evenly spread over its range, against those 42 presses; and on the small arm
model with the same forces and a wait of 1 s.

| cap | its push, held still | opens, at the lower edge | on the arm model | over 20 N there | opens 70 to 88 |
|---|---|---|---|---|---|
| 15 mm (this run) | 7.6–11.7 N | 80 % | 85 % | 4 % | 6 % |
| 18 mm | 8.8–12.9 N | 92 % | 92 % | 6 % | 8 % |
| 20 mm | 9.6–13.7 N | 96 % | 96 % | 7 % | 10 % |
| 25 mm | 11.6–15.7 N | 100 % | 100 % | 8 % | 15 to 20 % |

- *20 mm* stays under your 20 N coming forward; after a pull back the arm held
  21.5 N there (sheet 32). Over 20 N in the model is the hit on the end stop
  when the latch gives. The learned lead ends at 15 mm, so 20 needs one more
  training. Decided (owner, 2027-01-01): 20 mm; sheet 38 is the training.
- *Higher up on the red part* hardly any press under your 20 N opens it. So the
  first robot runs need the box as in episodes 0 to 69 or 90 to 99, and new
  recordings the fingertips at the lower edge.
- *The scale is not needed for this any more* (step 6): the latch's push and the
  cap's are both read from the same joint torques.
- *The add-on's reading comes late:* its first sure "out" 0.3 s after that
  picture in the median, 0.8 s or more in 29 of 96. It would push on that long
  with the handle out.
- *The skins felt nothing in the 0.3 s before* in 11 episodes (3, 4, 15, 16, 19,
  60, 69, 72, 74, 76, 90). There the slow forward move would do the press, up to
  the cap.

---

## Sheet 38 · Train the add-on again, for the 20 mm cap (original GPU PC; ROADMAP F8, step 3)

**Why (2027-01-01, owner: "Build with 20 mm").** Sheet 37's add-on learned to
push 15 mm at most. The robot's cap is 20 mm now, so it has to learn again how
far your command went in each press, up to 20 mm. And the robot's loader (sheet
39) needs the pictures' size, which sheet 37's `addon2` did not save. Nothing
moves.

**What is new against sheet 37.** Two numbers: the cap, and the slow move's
wait, 1 s instead of half a second. The recordings, the labels and both models
are the same.

**What it cannot show.** As sheet 37. Also not whether 20 mm opens the latch:
"96 % of the good presses" is worked out from your joint torques (sheet 37).

**The machine.** As sheet 37: the original GPU PC, about 2 to 3 GB free on its
GPU (estimated). Read-only on the dataset. It writes only into `outputs`, under
new names.

1. Get the newest code. The last line names the commit that last changed the
script: `532365d` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/train_addon.py
```

2. The full run (a quarter of an hour at most, as sheet 36's; estimated). `out
of memory` on the GPU: add `--batch 32`.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/train_addon.py /workspace/team/anglica/outputs/latch_presses_marked2.json --test-from 70 --json /workspace/team/anglica/outputs/addon3.json --output /workspace/team/anglica/outputs/addon3 | tee /workspace/team/anglica/outputs/addon3.txt
```

**Works:** the report's second line says 96 episodes and `left out: no try that
worked: 22, 25, 78, 89`; its table says `at most 20 mm ahead`; the last line is
`wrote …/addon3.json and …/addon3`.

3. What it saved:

```bash
cd /workspace/team/anglica/outputs/addon3 && ls && python -c "import json; m = json.load(open('corrector.json')); print(m['rule']['cap_mm'], m['rule']['still_s'], m['picture'], m['camera'])"
```

**Works:** `corrector.json`, `model.pt`, `stage_reader.pt`, then
`20.0 1.0 [480, 640] observation.images.oakw_cam`.

### How to read it (set before the run)

| line | good | sheet 37 had |
|---|---|---|
| `"handle out" too early in N of 96` | none but 11, 13, 28, 35 and 38: their pictures show the handle out. Another episode: its pictures first | those 5 |
| `never in N` | 5 or fewer | 0 |
| `it came … s after the let-go` | 1 s or less in the median | 0.0 s |
| the same lines `from a reader of the episodes before 70 only` | at most 1 of 28 too early, at most 2 never | 0 and 0 |
| `its push begins in N of the 96 presses` | 88 or more | 92 |
| `the hardest push came later than the push's 2 s in N` | 10 or fewer | 2 |
| `the slow move starts N times before that press` | 5 or fewer: with the 1 s wait 3 are expected, 2 of them `over 10 mm beside` | 21, 9 of them beside |
| `its mean` beside the push, the add-on's row | −2.0 or nearer to 0. Farther below it asks for much less than you did, and the latch may need the whole 20 mm | −0.8 |
| `falls short`, the add-on's row | 10 or fewer of the presses | 0 |
| the push, the add-on against `+ every push to the cap` | not farther off by 1 mm (0.4 N) or more | 0.1 mm farther off |
| the pull, the add-on against `GR00T's targets alone` | closer by 1 mm or more | 5.5 mm closer |
| `still pushes`, the add-on's row | 5 % or less | 1 % |

`the operators' command stayed within 20 mm ahead in N` is a hint only: the push
at the moment the handle came out chose the cap (sheet 37).

### Paste back

The whole of `/workspace/team/anglica/outputs/addon3.txt`, and what step 3
printed. Keep `addon3.json` and the folder `addon3` there.

**Then:** all good: sheet 39, with the folder `addon3`. A line that is not good:
paste it before anything runs on the robot.

**Result:** not run yet.

---

## Sheet 39 · GR00T with the add-on on the robot (robot PC; ROADMAP F8, step 4)

**Why (2027-01-01).** The add-on has met only recordings. Here it runs on the
real arm on top of GR00T: first it only watches, then it helps. The question:
does the latch open more often with it than with GR00T alone?

**What runs.** GR00T drives as in every deployment and never gets the skins. 15
times a second the add-on reads the wrist picture and both skins. It may change
the place of GR00T's target, never its turning or the gripper. What it does in
each stage is the table in sheet 37, now with 20 mm and a wait of 1 s. Every
frame becomes a line in a CSV.

**What it cannot show.** How well your usual deployment does: here the arm is at
400 N/m, not 680, and GR00T's target leads the fingertips by 20 mm at most. So
compare these two only with each other.

**What it cannot mend.** GR00T sometimes presses beside the red part and stays
there (owner, 2027-01-02). The add-on does not see where the red part is: there
it pushes for 2 s, or goes slowly forward for 5 s if the skins feel nothing, and
then adds nothing until the fingertips are 1 cm away. So write down for every
episode where the first press stood (step 7).

**You need:**

- sheet 38's `addon3`, judged good;
- your new GR00T: SE3 mode, pictures of 480 × 640 (owner, 2027-01-02),
  **without the skins**; step 0 checks it. The settings below are those of
  `groot_se3_lerobot_policy` and fit it. The two of 2026-09-18 are in the
  default mode: the policy refuses them at the first frame, when the arm has
  homed and nothing more. Here GR00T runs on the robot PC itself. From a policy
  server? Say so before step 5: both new policy files need its address;
- the box as in episodes 0 to 69 or 90 to 99: the fingertips have to meet the
  lower edge of the red part. Where it stood in 70 to 88 the latch needs more
  than 20 mm gives (sheet 37).

**The machine.** As sheet 32: the robot PC, in the pixi environment
`crisp_gym:humble-lerobot`, the robot running as for recording.

- Never `git pull`, commit or push there. Step 2 fetches 17 files and adds one
  line to another one; nothing else there changes.
- Ask the owner before each step that moves the arm (7, 9 and 10). The owner
  keeps the stop button in reach and runs the commands in their own terminal.
- It runs only at 400 N/m without friction compensation, as in teleop. The
  policy reads both before every episode and stops if they are set otherwise.

**What moves.**

- The arm homes at the start and after every episode, as in every deployment.
  Clear the workspace and stop the teleop first.
- *Watching (step 7):* GR00T alone.
- *Helping (step 9):* in front of the latch the arm also goes slowly forward, 15
  mm a second, for 3 cm or 5 s at most. Where the skins touch it pushes, 20 mm
  ahead for 2 s at most.
- *The force.* Your limit is 20 N through the fingertips. At 20 mm the arm
  pushes 10 to 14 N held still, but up to 21.5 N if something pushed it back
  first (sheet 32): so nobody touches the arm while it presses. When the handle
  comes out, the fingertips can hit its stop. On the small arm model that was
  over 20 N for a moment in 1 to 6 % of the presses of an easy latch, and in 12
  to 15 % of a stiff one (8 to 12 N). Your own presses in the recordings: 19.3 N
  at their hardest in the median, 28.7 N or more in one of ten.
- **Press the stop button** if it pushes where nothing is, or if anything bends.

0. Is it the right GR00T? On the PC where you trained it; change the first path
if its `train_groot_server.sh` stands elsewhere. It only reads.

```bash
cd /workspace/team/anglica && python - <<'EOF'
import glob, json, os
import pandas as pd
found = glob.glob("output*/train/*/checkpoints/last/pretrained_model")
found = [p for p in found if json.load(open(f"{p}/config.json"))["type"] == "groot"]
path = max(found, key=lambda p: os.path.getmtime(f"{p}/config.json"))
model, run = (json.load(open(f"{path}/{name}.json")) for name in ("config", "train_config"))
inputs, data = model["input_features"], run["dataset"]["root"]
print("newest GR00T:", os.path.realpath(path))
print("SE3 mode:", not model["use_relative_actions"])
print("state:", inputs["observation.state"]["shape"])
print("camera:", {k.split(".")[-1]: v["shape"] for k, v in inputs.items() if "images" in k})
print("recordings:", data, json.load(open(f"{data}/meta/info.json"))["total_episodes"])
print("task words:", list(pd.read_parquet(f"{data}/meta/tasks.parquet").index))
EOF
```

**Works:** the folder is the new one's, the recordings are
`franka_electricbox`'s (100), and these three lines. The last line is the task
for steps 7 and 9.

```text
SE3 mode: True
state: [16]
camera: {'oakw_cam': [3, 480, 640]}
```

- `SE3 mode: False` and `[10]`: it was trained in the default mode. `SE3=1`
  works with `train_groot_server.sh` only; `train_groot.sh` wants `--se3` and
  passes over `SE3=1` without a word. Paste it and stop.
- `True` and `[10]`: trained with `WRT_START=0`. Any other number: the
  recordings' state held more than the pose and the gripper. Paste it and stop.
- `max() iterable argument is empty`: no GR00T in this folder.
- `check_trained_groot.sh`, which the launcher names at its end, says `FAIL` for
  every GR00T in SE3 mode: it knows the default mode only. Do not train again
  because of it.

1. Look; nothing changes.

```bash
cd /workspace/crisp_gym && git log --oneline -1; git status --short | head -40; grep -c "pad_missing_images" crisp_gym/policy/relative_lerobot_policy.py; git diff --stat -- crisp_gym/policy/__init__.py crisp_gym/util crisp_gym/scripts crisp_gym/config/policy
```

**Works:** the number alone on its line is 1 or more. If it is 0, this PC's
GR00T policy is too old for the new settings: paste everything and stop. Paste
it also if the last lines name a file of step 2: that file was changed by hand
here, and step 2 would overwrite it.

2. Get the files. The second command makes the new policy known: one line at the
end of a file, added once.

```bash
cd /workspace/crisp_gym && git fetch origin claude/determined-faraday-1z6rx0 && git checkout FETCH_HEAD -- crisp_gym/policy/addon_policy.py crisp_gym/config/policy/groot_addon_policy.yaml crisp_gym/config/policy/groot_addon_watch_policy.yaml crisp_gym/util/press_events.py crisp_gym/scripts/addon_run.py crisp_gym/scripts/addon_log.py crisp_gym/scripts/addon_live.py crisp_gym/scripts/addon_stages.py crisp_gym/scripts/addon_picture.py crisp_gym/scripts/latch_finder.py crisp_gym/scripts/tactile_corrector.py crisp_gym/scripts/command_correction.py crisp_gym/scripts/push_cap_readings.py crisp_gym/scripts/audit_command_residual.py crisp_gym/scripts/rest_offset_live.py crisp_gym/scripts/rest_offset_readings.py crisp_gym/scripts/rest_offset_summary.py && git show FETCH_HEAD:RUN_SHEETS.md > /tmp/RUN_SHEETS.md
```

```bash
cd /workspace/crisp_gym && { grep -q addon_policy crisp_gym/policy/__init__.py || echo "from crisp_gym.policy import addon_policy  # noqa: E402, F401 - RUN_SHEETS sheet 39" >> crisp_gym/policy/__init__.py; }; grep -n addon_policy crisp_gym/policy/__init__.py
```

**Works:** it prints a line that names `addon_policy`.

3. Copy two folders to this PC, the way you copy checkpoints:

- `/workspace/team/anglica/outputs/addon3` from the original GPU PC, to
  `/workspace/crisp_gym/outputs/addon3`;
- the `pretrained_model` that step 0 names, to
  `/workspace/crisp_gym/outputs/groot_se3/pretrained_model`. The
  `training_state` beside it is not needed. Is that GR00T on this PC already?
  Then do not copy it: put its folder after `--path` in steps 7 and 9.

```bash
ls -l /workspace/crisp_gym/outputs/addon3 /workspace/crisp_gym/outputs/groot_se3/pretrained_model
```

**Works:** `corrector.json`, `model.pt` and `stage_reader.pt` in the first;
`config.json`, `train_config.json`, `model.safetensors` and the `policy_…`
files in the second.

4. The env config: your tactile recording config with absolute targets and
GR00T's 10 numbers as the state, in a new file. It adds the step limit and the
push cap if this PC's code knows them.

```bash
cd /workspace/crisp_gym && python - <<'EOF'
from pathlib import Path
envs = Path("crisp_gym/config/envs")
text = (envs / "dric_oakcam_franka_umi_tactile.yaml").read_text()
for line in ("\nuse_relative_actions: true", "\n  has_effort_feedback: true"):
    assert text.count(line) == 1, f"not there exactly once: {line!r}"
    text = text.replace(line, line.replace("true", "false"))
text = text.rstrip("\n") + "\n\n# RUN_SHEETS sheet 39: GR00T's state is the pose and the gripper.\n"
text += "observations_to_include_to_state:\n  - observation.state.cartesian\n  - observation.state.gripper\n"
limits = {"max_target_step_m": 0.03, "max_target_step_deg": 5.0, "max_push_lead_m": 0.020}
known = Path("crisp_gym/envs/manipulator_env_config.py").read_text()
text += "".join(f"{k}: {v}\n" for k, v in limits.items() if f"\n    {k}:" in known)
(envs / "dric_oakcam_franka_deploy_addon.yaml").open("x").write(text)
EOF
diff crisp_gym/config/envs/dric_oakcam_franka_umi_tactile.yaml crisp_gym/config/envs/dric_oakcam_franka_deploy_addon.yaml
```

**Works:** two lines went from `true` to `false`, and the new lines stand at the
end. `FileExistsError` means that the file is there already: go on.

5. Does all of it fit together? Nothing moves.

```bash
cd /workspace/crisp_gym && python - <<'EOF'
import inspect
from pathlib import Path
import yaml
from crisp_gym.envs.manipulator_env_config import make_env_config
from crisp_gym.policy import addon_policy as ap
env = make_env_config("dric_oakcam_franka_deploy_addon")
print("absolute targets:", not env.use_relative_actions)
print("GR00T's state:", [k.split(".")[-1] for k in env.observations_to_include_to_state])
print("sensors:", [s.name for s in env.sensor_configs])
print("camera:", [(c.camera_name, list(c.resolution)) for c in env.camera_configs])
print("stiffness file:", env.cartesian_control_param_config)
asks, usual = (
    yaml.safe_load(Path(f"crisp_gym/config/policy/{name}.yaml").read_text())
    for name in ("groot_addon_policy", "groot_se3_lerobot_policy")
)
known = {k for c in (ap.AddonPolicy, ap.RelativeLerobotPolicy) for k in inspect.signature(c.__init__).parameters}
print("settings unknown here:", sorted(set(asks) - known - {"name"}))
print("otherwise in your GR00T's config:", {k: v for k, v in usual.items() if k != "name" and asks.get(k) != v})
_, _, rule, meta = ap._scripts()[0].restore(asks["addon"], device="cpu")
print("add-on:", rule.cap_mm, "mm,", rule.still_s, "s,", meta["camera"], meta["picture"])
EOF
```

**Works:** these lines, perhaps with warnings before them. Anything else: paste
it and stop.

```text
absolute targets: True
GR00T's state: ['cartesian', 'gripper']
sensors: ['ext_torque', 'tactile_left', 'tactile_right']
camera: [('oakw_cam', [480, 640])]
stiffness file: None
settings unknown here: []
otherwise in your GR00T's config: {}
add-on: 20.0 mm, 1.0 s, observation.images.oakw_cam [480, 640]
```

6. The controller as it is now (nothing moves):

```bash
for p in task.k_pos_x task.k_pos_y task.k_pos_z use_friction; do ros2 param get /cartesian_impedance_controller $p; done
```

**Works:** `400.0` three times, then `False`. After a deployment of yours it is
680 N/m: bring it back as you did for sheet 32's runs C and D.

7. **Watch: 5 episodes, GR00T drives alone.** After the owner's yes (the arm
moves). The task has to be in step 0's words, letter by letter. Other options of
your usual command, such as `--async-inference`, stay.

```bash
cd /workspace/crisp_gym && python -m crisp_gym.scripts.deploy_policy --env-config dric_oakcam_franka_deploy_addon --policy-config groot_addon_watch_policy --path outputs/groot_se3/pretrained_model --task 'open the electric box' --repo-id franka/addon_watch_1 --env-namespace '' --fps 15 --num-episodes 5
```

- **Works:** a line `The add-on's log of this run: outputs/addon_runs/…`, and
  then the arm homes. An error before that line: nothing has moved, paste it.
- `r` and Enter starts an episode, `r` and Enter again stops it and the arm goes
  home, `s` and Enter keeps it. Keep every episode, the bad ones too: then the
  numbers are the log's.
- It ends at the first `r` with `the cartesian controller is set otherwise`:
  step 6 again.
- `The repo_id already exists`: a name after `--repo-id` works once. Give it a
  new one.
- In an episode's first second nothing may touch the fingertips: that is the
  skins' zero.
- Stop an episode when the handle is not out 20 s after the fingertips first
  stood at the latch. The same in step 9, or the two cannot be compared.
- After each episode write down where the first press stood, **on the red part
  or beside it**, whether the handle came out, and in which try.
- If GR00T does not go to the latch at all, that is GR00T, not the add-on:
  stop, and paste the lines with `[RelInference]`.

8. What it saw. Nothing moves; it can run in a second terminal.

```bash
cd /workspace/crisp_gym && python crisp_gym/scripts/addon_log.py outputs/addon_runs
```

**Go on to step 9 only if all of this is so.** If not, paste it and stop.

| line | has to say |
|---|---|
| `… a second, the longest gap …` | no line `not its rate` under it; the gap 0.5 s or less (GR00T thinks meanwhile) |
| `the add-on took N ms a frame` | 30 or less |
| `the latch in the picture after … s` | about when the fingertips came within 3 cm of it; not `never` |
| `the handle out after … s` | `never`, or not before it was out |
| `touched in N frames, M of them on the way` | M is 0 |
| `slow move after …`, `push after …` | what it would have done: only within 3 cm of the latch. Beside the red part counts as that too. Here a slow move ends with `it gave up`, as nothing goes on |
| `nothing added in N frames` | no such line |
| `the hardest push` | 20 N or less |

9. **Help: 5 episodes, GR00T with the add-on.** After the owner's yes, hand on
the stop button. After the first episode (`s` and Enter) the script waits: read
step 8's command in the second terminal. Go on only if `the hardest push` is
20 N or less; if not, `q` and Enter, and paste it.

```bash
cd /workspace/crisp_gym && python -m crisp_gym.scripts.deploy_policy --env-config dric_oakcam_franka_deploy_addon --policy-config groot_addon_policy --path outputs/groot_se3/pretrained_model --task 'open the electric box' --repo-id franka/addon_help_1 --env-namespace '' --fps 15 --num-episodes 5
```

10. **Both once more**, steps 7 and 9 with `_2` in the names: then it is 10
episodes each, and what changes over the day falls on both. The box and the
start the same for both. Step 8's command after each run.

### How to read it (set before the run)

How often the handle came out, in 10 and 10 episodes:

| with the add-on | reads as | then |
|---|---|---|
| 5 or more times more often than GR00T alone | it helps (by chance in fewer than 1 of 10 such comparisons) | more places of the box, then the UMI |
| 2 to 4 more | a candidate | 10 more of each |
| 1 more to 1 fewer | no difference seen | the next table: what went wrong where it stayed shut |
| 2 or more fewer | perhaps it gets in the way | paste the logs before another run |
| GR00T alone opens 9 or 10 | nothing left to gain here | a harder place of the box |

Then count again without the episodes whose first press stood beside the red
part. That is what the add-on itself can do; the first count also holds GR00T's
misses, which it cannot mend. Read it by the same table once each side has 10
such episodes; with fewer it is a hint.

An episode with the add-on that stayed shut:

| its lines in the log | reads as | then |
|---|---|---|
| the latch in the picture `never`, though the fingertips stood there | the picture's reader fails on this box or light | that episode's pictures |
| no `slow move`, and no touch | GR00T did not stand still in front of it for 1 s, or stood over 3 cm away | the wait, or GR00T |
| `slow move … then it gave up` | 3 cm further on nothing was touched: it stood beside the latch | GR00T's aim; the add-on cannot mend that |
| `push … 20 mm ahead … then it gave up` | 2 s at the cap did not open it. Your note says which: beside the red part, or on it and too weak | beside: GR00T's aim. On it: how high on the red part the fingertips stood |
| `push … then the handle was out`, but it was not | the picture's reader is wrong | stop, paste |
| `push … then the touch was gone` | the fingertips slipped off, or the skins lost it | that episode's pictures |

### Paste back

Steps 0, 1 and 5's output; step 8's output for every run; for each episode where
the first press stood, whether the handle came out, and in which try. Keep
`outputs/addon_runs` and the recorded episodes, and copy both to the original
GPU PC.

**Tried before** (2027-01-01 and 02; on stand-ins, not on the robot):

- *These commands*, on a pretend robot PC: the code version this PC most likely
  has, the configs you pasted, and stand-ins for ROS, the camera, the skins and
  GR00T; the arm is the small model. Steps 1 to 6 printed what stands here, and
  steps 7 to 9 ran through the real `deploy_policy.py`. GR00T stopped 10 mm
  short of a latch that gives at 6.5 N. Watching: shut in 2 of 2. Helping: open
  in 1 of 2, and every time with a latch at 5 N. (That add-on had learned from
  drawn recordings and asked for 10 to 13 mm only.) A controller at 680 N/m was
  refused.
- *The same as in training.* A whole recording played back through the robot's
  code: on every frame the same touch and the same act as in the training's own
  replay, in about 20 ms a frame on 2 CPU threads.
- *A GR00T in SE3 mode* (2027-01-02): lerobot's own GR00T code with a small
  random network in place of the 3B one, trained by the SE3 launcher on 8
  made-up recordings (straight on or sideways, by the picture's colour) and
  saved. Through the robot's worker and this policy, at a pose and a turn it had
  never seen, a chunk's 40th target stood 80 mm ahead (recordings: 80) or 56 mm
  sideways (60). The add-on's push came on top: up to the 12 mm it asked for,
  then GR00T alone after 2 s. It says nothing of how good your GR00T is.
- *The force in the log is read once a frame*, so it misses part of a short hit:
  14.5 N in the log, 18.6 N in the model.

**Result:** not run yet.

---

## Sheet 40 · Would the skins' full rate help the add-on: 1 reading a frame against all 15 (original GPU PC; ROADMAP F8)

**Why (2027-01-02, owner: "Write skin comparison").** You recorded at 15 Hz
because a LeRobot dataset has one rate for everything in it. So each frame holds
1 reading of each skin, the newest. The skins send about 220 a second, and the
CSV files beside the dataset hold them all, about 15 a frame. The add-on learned
from the 1 and reads 1 on the robot. Would it push better with all of them?

Only a little is expected. In simulation a model trained on the means released
the latch in 89.5 % of the runs with 1 reading a frame, in 92.0 % with the mean,
and in 93.2 % when it ran 240 times a second, with more short pushes over 18 N
(Notion, back-off results log). In your recordings the skins' fast changes did
not tell a good try from a miss (sheet 27).

**What it does.** It trains the add-on's push network (sheet 38, without the
pictures) three times on the same frames of your presses and door pulls. Only
what it reads of the skins differs, always over the last 3 frames (0.2 s) and
never later than the frame:

| version | of each skin |
|---|---|
| `1 reading a frame, the newest` | 3 readings: what the add-on reads now |
| `the mean of each frame's 15` | 3 means, for the same network |
| `all 15 of each frame` | 45 readings; only the network's first layer grows |

Each is then scored against your own commands, twice: on every episode, by fits
that never saw it, and on episodes 70 to 99, by fits of the episodes before 70.

**What it cannot show.**

- Whether the latch opens more often. Only the robot can.
- A push that changes faster than 15 times a second: the CSV files hold skins
  only, no command, no arm position and no picture.
- What another kind of network, made for long series, would get out of them.

**The machine.** The original GPU PC; CPU only, at most 4 cores, no GPU. About
10 minutes (estimated from the times here). It only reads your recordings and
writes two files into `outputs`. It changes nothing in the add-on and nothing on
the robot, so the add-on's own test (sheets 38 and 39) does not wait for it. Not
at the same time as sheet 38's training: both want the CPU.

1. Get the newest code. The last line names the commit that last changed the
script: `4d721ee` or a later one.

```bash
cd /workspace/team/anglica/crisp_gym && git pull && git log --oneline -1 -- crisp_gym/scripts/compare_skin_rates.py
```

2. The run.

```bash
cd /workspace/team/anglica && python crisp_gym/crisp_gym/scripts/compare_skin_rates.py /workspace/team/anglica/outputs/latch_presses_marked2.json --test-from 70 --json /workspace/team/anglica/outputs/skin_rates.json | tee /workspace/team/anglica/outputs/skin_rates.txt
```

**Works:** the report's second line says 96 episodes and `left out: no try that
worked: 22, 25, 78, 89`, the last line is `wrote …/skin_rates.json`.

- `the files run on another clock`: it stopped because the CSV files do not hold
  the frames' own readings. Sheet 27 found them in 99.9 % of the frames, so this
  should not come: paste it.
- `no raw skins: …` behind `left out`: these episodes have no CSV files. Fine
  for a few; every version leaves them out.

### How to read it (set before the run)

First two lines that say whether the run is sound:

| line | good | else |
|---|---|---|
| `N of the 15 readings a frame are different ones` | 10 or more | the skins came in bursts or stalled, and `all 15` holds the same reading several times: say so beside the result |
| the row `1 reading a frame, the newest`, first table | within 1 mm of sheet 38's row `+ the add-on, true stage` in push, sideways and pull: the same network on nearly the same frames. Sheet 38 not run yet: sheet 37 had 1.7, 8.8 and 5.5 with its 15 mm cap, so a little more is fine | paste it before reading the rest |

Then the answer, in the last lines. `worth building` means: in one of the four
numbers clearly closer to your commands by 1 mm or more (0.4 N at 400 N/m), on
episodes 70 to 99 closer too, and in no other number clearly farther off by as
much.

| the last lines say | reads as | then |
|---|---|---|
| `not worth building`, both | 1 reading a frame is enough for this add-on | it stays as it is |
| `worth building`, the mean only | single readings flicker, and the mean takes that out | plan the robot's side (below) with the mean |
| `worth building`, all 15 only | how the skins change within a frame says more | the same, with all readings |
| `worth building`, both | the same gain in two ways | the mean, it is simpler; all 15 only if it is another 1 mm closer in the same number |

*The robot's side.* The robot keeps only the newest reading now
(`tactile_sensor.py` on the robot PC). It would have to keep all that come in
between two frames and hand them to the add-on, which then has to be trained on
them. That is a change on the robot PC: plan it first, ask.

### Paste back

The whole of `/workspace/team/anglica/outputs/skin_rates.txt`. Keep
`skin_rates.json` there.

**Tried before** (2027-01-02, on made-up recordings, not on yours): the real
network on 60 episodes with 15 readings a frame, three times, each with a known
answer. It gave the right one each time:

| what the made-up skins did | the mean | all 15 |
|---|---|---|
| one reading tells it all | not worth building | not worth building |
| single readings up to 95 % off, their mean right | worth it, 1.5 mm closer | worth it, 1.5 mm closer |
| only the change within a frame tells it | not worth building | worth it, 2.8 mm closer |

**Result:** not run yet.
