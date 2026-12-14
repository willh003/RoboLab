# DSRL in-context search on RoboLab: test-time language change and lighting change (2026-12-11)

Branch `dsrl-search`. Port of the ManiSkill DSRL clutter recipe (`~/research/ManiSkill/docs/claude/experiments/2026-12-11-dsrl-clutter.md`)
to a more realistic Isaac Lab / RoboLab scene.

## Question
Train-time corruption of the cue makes the target ambiguous; at test time the cue is clean but shifted (held-out commands,
held-out lighting). Does a history-conditioned DSRL noise policy, which learned to search under train-time ambiguity,
generalize better across the train/test shift than a Markov one?
The test-time task is always an MDP: every test cue identifies exactly one object. Ambiguity only comes from the
train-time corruption kernel.

## Scene (`icl/make_scene.py` -> `assets/scenes/icl_fruits_bin.usda`)
- Table + grey bin + 6 unique fruits: lemon, lime, orange, avocado, red_onion, apple.
- Chosen to be pairwise confusable: citrus (lemon/lime/orange), red-round (apple/onion), green (avocado/lime).
- Positions shuffled and jittered per episode by the training env.
- Task: put the target in the bin; success = target in bin (RoboLab container predicate), gripper released.

## Shared structure (DSRL)
1. **Oracle:** scripted pick-and-place from GT poses (relative IK actions, `FrankaRelIKActionCfg`). Used for demos only.
2. **Flow policy:** pi(a | s), cue-blind, trained on oracle demos of picking every object. Multimodal over targets. Frozen.
3. **Noise policy:** pi(w | s, cue, h), trained with PPO. Steers the flow's noise per action chunk.
   K = 4 attempts, exact restore of the start state between attempts.
   Feedback token per attempt: [moved-object one-hot | no-lift | success].
4. **Variants** (as in ManiSkill): dsrl-hist-corrupt (main), dsrl-markov-corrupt, dsrl-markov-clean.

## Experiment 1: language change
- **Cue:** command embedding from a frozen text encoder. State slots are in a fixed object order.
- **Commands:** about 30-50 referring expressions per object, LLM-generated and hand-checked to be unique in this scene.
  Types: name or synonym, category, attribute, function, relation.
- **Split:** train on some expression types; test on held-out types (shift), plus held-out paraphrases (iid).
- **Corruption kernels:**
  - (a) embedding noise e~ = normalize((1-a)e + a*eps), a ~ U(0, a_max) with a ramp;
  - (b) text-level content-word masking before encoding.
- **Gate (before any RL):** a command -> object classifier trained on train commands should get roughly .5-.8 top-1
  on the held-out types. If it gets about 1.0, there is no shift to search over.

## Experiment 2: lighting change
- **Target:** fixed (one object), so the cue is the scene image.
- **Anonymity:** object slots are shuffled per episode and the state carries no identity. The noise policy gets
  per-slot crops (GT-projected boxes) from a frozen vision encoder, so it must recognise the target from appearance.
- **Train:** default lighting, plus image corruption (noise blend a, then photometric jitter).
- **Test:** held-out RoboLab lighting presets, rendered cleanly. Drop presets under which a human cannot identify the target.

## Steps
- [x] Scene file generated
- [x] Lean Isaac Lab env with GT-state obs, many envs, no cameras; throughput measured (below)
- [x] Screenshot the scene; check the objects are graspable; exact restore
- [x] Scripted oracle; success rate per object (94% at 64 envs; see `icl/README.md`)
- [x] Demos -> flow pretraining -> steerability diagnostic (as in ManiSkill)
- [x] Language commands + classifier gate (results below)
- [ ] DSRL PPO with K attempts (language)
- [ ] Lighting: cameras + crops + presets

## Step: demos (`icl/collect_demos.py`) — 2026-12-13
- **Episodes.** Single attempts, T_att = 200 control steps (13.3 s), uniform random target, 256 envs, 8 substeps.
- **Noise.** The scripted oracle runs with exec noise 0.3 on its normalised arm actions; labels are the clean actions.
- **Result.** 13,974 episodes at success .859 under that noise. Failures are timeouts: wrong-fruit placements are ≈0.
- **Saved.** 12k successful episodes (1.44M steps; 1,200 val) at `output/icl/data/fruits_demos_s0.npz`.
  - Episode length: mean 120, p95 150. Arm-action saturation 12%.
  - Obs is 57-d (cue-blind): arm joints, gripper, flange pos + quat, and the 6 fruit centroids + quats in fixed order.
- **Throughput.** About 1,260 env-steps/s; 25 min in total.
- **Startup.** Isaac failed twice at 256 envs (one hang, one `malloc(): invalid size`) before the third try started;
  `icl/launch_retry.sh` handled it.

## Step: flow pretraining (`icl/train_flow.py`)
- **Model.** Same as ManiSkill no-LoLip: residual MLP 512×4, rectified-flow CFM, H = 4 chunks, 10 Euler steps.
- **Training.** 60k iterations, batch 2048, EMA. Takes 76 s on the 5090.
- **Loss.** Val CFM .096 (ManiSkill clutter no-LoLip: .082).
- **Checkpoint.** `output/icl/runs/flow-fruits-s0/`.

### Steerability (`icl/eval_flow.py`)
Setup: 256 envs in groups of 16 sharing a layout, single 200-step attempts, random target.

| flow | w policy | any fruit placed | success | distinct fruits / layout |
|---|---|---|---|---|
| H=4 | random w per chunk | .21–.26 | .04 | 2.1–2.5 |
| H=4 | one random w per attempt | .06 | .02 | 0.75 |
| H=4 | w = 0 | .10 | .01 | 0.1 |
| H=4 | oracle-steered, best of 16 by first action | .69 | .64 | 4.8 |
| **H=4** | **oracle-steered, best of 64** | **.94** | **.93** | **5.6** |
| H=8 | oracle-steered, best of 16 | .47 | .34 | 3.6 |

- **The H=4 flow is fully steerable to oracle level** (scripted oracle without noise: .94).
- **Unguided, it rarely finishes.** An attempt is about 30 chunk decisions (vs about 6 on PickClutter).
- **Holding one w for the whole attempt is worse still**, because the w-to-fruit mapping depends on the state.
- **Consequence for PPO.** The init policy is the random-w flow, so init perf ≈ .04: low, as for the LoLip-50 flow on
  PickClutter. The Φ shaping has to carry early learning.
- **H=8 loses steerability**, so H=4 is kept.

## Step: DSRL (`icl/meta_env.py`, `icl/dsrl.py`) — 2026-12-13
- **Port.** Ported from `dsrl_clutter.py`: SMDP PPO over chunk decisions, asymmetric critic (true target), probe, forced K = 4.
- **Reward.** r = Φ per step + (success + Φ_end at a failed last attempt) / (1 − γ), with γ = .98.
  Φ = (reach + lift + lift·over-bin) / 3 towards the true target.
- **Cue encoder.** Frozen MiniLM embedding → learned MLP (384 → 256 → 128). History: TFEnc over the feedback tokens
  [placed-fruit one-hot | timeout | success].
- **Eval.** Deterministic (w = mean), clean cues, all envs × K attempts, on train / test (knowledge) / test_shift (foreign).
- **Smoke test** (64 envs, 92k steps): runs end to end; perf ≈ .05 at init.
- **Main run.** `dsrl-fruits-hist-corrupt-mask-s0`: 512 envs, 50M steps, kernel = text masking.
  Masking was picked over embedding noise because the gate shows it creates real ambiguity over the whole α range.

## Step: language cues + gate (`icl/commands.py`, `icl/cue_bank.py`)
- **Expressions.** 5 per fruit per type, each wrapped in 8 instruction templates.
  - Types: name, appearance, knowledge (culinary use, idioms, facts) and foreign (es/fr/de/it/ja).
  - "green" alone and "red" alone are never used: they are ambiguous between lime/avocado and apple/onion.
- **Split.** Train = name + appearance (480 commands). Test = knowledge (240). test_shift = foreign (240).
- **Encoder.** Frozen `all-MiniLM-L6-v2`, mean-pooled and L2-normalised (384-d).
- **Gate:** a linear probe trained on train embeddings.

| split | probe top-1 | nearest centroid |
|---|---|---|
| train | 1.00 | |
| test (knowledge) | **.525** (orange .12, red onion 1.0) | .558 |
| test_shift (foreign) | .387 | .396 |

  Test sits at the bottom of the planned .5–.8 band; test_shift is the bigger shift.
- **Corruption informativeness** (clean-trained probe on corrupted train cues):

| α | .25 | .5 | .75 | .9 |
|---|---|---|---|---|
| text masking | .71 | .40 | .26 | .21 |
| embedding noise (ε ~ N(0, I/384)) | 1.00 | .98 | .60 | .22 |

  Masking degrades smoothly. Embedding noise barely matters below α ≈ .7, because random directions are nearly orthogonal
  in 384-d. With α ~ U(0, 1), noise therefore makes fewer episodes truly ambiguous than masking does.

## Env throughput (`icl/bench_env.py`, RTX 5090, random small actions, 15 Hz control)
| config | envs | env-steps/s | notes |
|---|---|---|---|
| RoboLab default (37 pairwise contact sensors, recorders), 8 substeps | 16 / 64 | 139 / 471 | 256 hung at sim start |
| lean: gripper batch contact sensor only, no recorders, 8 substeps | 64 | 727 | |
| lean, 4 substeps (dt 1/60) | 64 / 256 | 1337 / 4258 | |
| lean, 4 substeps, no contact sensors | 512 | 6232 | clean physics in the bench, but **4 substeps is unstable**: the Robotiq finger joint explodes during grasps |
| lean, **8 substeps**, no contact sensors | 256 / **512** | 2458 / **4288** | stable grasps; **use this**. Startup at 512 is flaky: 1 of 3 runs succeeded (1 malloc crash, 1 hang) |
| same | 1024 | 7695 | 704/1024 envs drop fruits through the table, silently, deterministic, not env spacing |
| same | 2048 | — | `malloc(): invalid size` at sim start |

- Profile at 64 envs (RoboLab default): PhysX fetch_results 53%, contact sensors 25%, recorders 12%.
- The gripper-vs-fruits filtered contact sensor crashes PhysX setup at >=512 envs (`malloc(): invalid size`), so there are
  no contact sensors. Grasp and lift are detected from gripper closure + object height.
- PhysX GPU buffers are scaled with num_envs. Before that, 1024 envs overflowed the patch buffer (~450 patches/env).
- Grasp stability: at 4 substeps the finger joint blew up (about −1e6 rad) in roughly 1 in 64 oracle rollouts and threw
  fruits kilometres away. At 8 substeps there were no blow-ups in 64×4 rollouts. **Use 8 substeps.**
- The 512-env startup is flaky (malloc crash or hang at "Starting the simulation"), independent of substeps.
  Training launchers must watchdog startup (kill after ~3 min without a first step) and retry, or use 256 envs.
- Exact restore (`icl/restore.py`): poses match exactly right after a restore. Replaying the same oracle reproduces
  95–100% of outcomes, with a median final-position difference of about 2e-5 m (grasp contacts are chaotic).

## Side run
pi0.5 on `RubiksCubeAndBananaTask` (user request): `output/rubiks_banana_pi05_test/`.

### Run 1 (level shaping) failed: reward hack — 2026-12-13
`dsrl-fruits-hist-corrupt-mask-s0-rlevel` (ManiSkill-style level shaping `r = Phi(s')` + `Phi_end/(1-gamma)` on failed ends):
training perf@1 drifted .045 -> .004 while Phi rose .06 -> .13 and timeouts .67 -> .96; eval at 9.8M steps was 0.000 on every
split. Holding the target over the bin until timeout earns about as much as placing it (and never risks dropping a wrong
fruit). Fix: potential-based shaping `r = (1[success] + gamma*Phi(s') - Phi(s)) / (1-gamma)`, Phi(terminal)=0, with s' the
post-restart state, so a timeout loses the accumulated Phi (`--reward diff`, now the default).
Also: PhysX logged "Contact buffer overflow ... at least 1050438" (23x) at 512 envs (cap was 2^20); the two CUDA
illegal-memory-access crashes are probably this. Contact/patch buffers doubled (per_env 4096 -> 2^21); no overflow since.
Relaunched as `dsrl-fruits-hist-corrupt-mask-s0` (commit 21415c5).

### Run 2 (diff shaping, from scratch): flat — 2026-12-13
No hack (timeouts steady ~.70, Phi ~.055) but perf@1 stayed at the random-w floor (~.05) through 5.2M steps; eval at 4.9M:
train/test/test_shift perf@1 .047/.066/.053. Stopped.

### BC warm start (`icl/bc_init.py`) + Run 3
Invert each demo chunk through the frozen flow (fixed-point backward Euler; reconstruction L1 .003, .049 after clipping
w to ±2; 19% of w entries clipped, w std 1.76), then regress the actor mean onto w* from [flow cond, clean train-split
command, fake failure history]. Offline val action L1: BC .093 vs w=0 .142 vs random w .156 (gripper agreement .968).
`dsrl-fruits-hist-corrupt-mask-bc-s0` (`--init ... --init_logstd -1`), eval at step 0 (deterministic):

| split | perf@1 | perf@4 | timeout |
|---|---|---|---|
| train | .203 | .174 | .80 |
| test (knowledge) | .035 | .035 | .91 |
| test_shift (foreign) | .021 | .020 | .91 |

Mostly timeouts; the cue encoder fitted the train phrasings but does not transfer to held-out ones yet. If RL does not
lift train perf, next: oracle-steered w labels collected in sim (best-of-M by oracle action distance) for a cleaner BC.

### Run 4 (decode-BC warm start) and the steered-label collection
- `bc_init --mode decode` (backprop through the frozen sampler): offline action L1 .083 (vs .093 invert), but in sim
  deterministic train perf@1 only .082 at step 0 (vs .203 for invert). Stopped (`-bcdec` suffix).
- `collect_steered.py` (closed-loop oracle-steered w labels): success fell .92 -> .65 and round time 34 -> 84 s over 19
  rounds, then a PhysX illegal-memory-access crash; the process hung after the crash (the launcher only catches exits),
  labels lost (saved only at the end).

### Within-process sim degradation: dynamic table / bin — FIXED 2026-12-14
`icl/diag_drift.py`: 256 envs replay the SAME layouts and targets with the scripted oracle for 15 rounds. Start state
is restored bit-exactly every round, yet (RoboLab scene, table 24 kg and bin dynamic):

| round | 1 | 2 | 5 | 10 | 15 |
|---|---|---|---|---|---|
| dynamic: success | .961 | .785 | .863 | .820 | .859 |
| dynamic: ms/step | 168 | 176 | 199 | 252 | 308 |
| kinematic: success | .953 | .941 | .949 | .941 | .961 |
| kinematic: ms/step | 158 | 180 | 175 | 158 | 154 |

With the dynamic table/bin, from round 2 some env's table and bin move right after a restore (table .07 m, bin .18 m in
5 zero-action steps; .56 m by round 6) and step time grows steadily. This explains the 2x sps decay in every DSRL run,
the rising blowup counts, and likely the PhysX illegal-memory-access crashes. Fix: `assets/scenes/icl_fruits_bin_static.usda`
(`physics:kinematicEnabled = 1` on table and grey_bin; RoboLab then loads them as non-rigid scene geometry), default via
`ICL_STATIC=1`. All DSRL / BC results above were obtained in the degrading sim and are superseded. Demos and the flow were
also collected in it (successful episodes only, so they stay usable; demo success .859 vs .94 fresh-process oracle).
