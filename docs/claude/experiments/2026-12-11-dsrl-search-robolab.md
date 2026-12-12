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
- [ ] Demos -> flow pretraining -> steerability diagnostic (as in ManiSkill)
- [ ] Language commands + classifier gate
- [ ] DSRL PPO with K attempts (language)
- [ ] Lighting: cameras + crops + presets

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
