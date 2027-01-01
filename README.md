# jepa — solving a dual-arm RGB manipulation benchmark with a heuristic policy

[中文文档](README-ZH.md)

> A **zero-dependency, zero-neural-network, zero-demonstration** pure-Rust policy that reads only
> 240×320 RGB frames and completes 5 contact-rich dual-arm tasks via analytic IK + color
> segmentation + per-task choreography with closed-loop visual verification. Python + MuJoCo
> provide independent evaluation and auditing. Current build: **dev 100% / standard 100% /
> perturbed 99.6%** (200 episodes/task), audit unit tests **5/5** passing.

## What problem this solves

The JEPA benchmark requires a policy to drive two 6-DOF arms + grippers through 5 contact-rich
tasks using **pixels only** — no joint angles, no object poses, no privileged state — and to keep a
high success rate on **unseen randomized layouts** and **widened perturbations**. The hard part is
not speed; it is doing the task *without* the information a learned policy would normally rely on:

- no state access → object poses must be **reconstructed from RGB**;
- no learning → must use **interpretable heuristics** (geometry + choreography), not trained weights;
- generalization → perturbations widen initial poses, lighting, mass and friction, so the policy
  cannot depend on specific numbers.

Reference implementations: [brian-muen/2265](https://github.com/brian-muen/2265),
[HaochenZhao/myjepa](https://github.com/HaochenZhao/myjepa),
[ziangit/5kb-robot](https://github.com/ziangit/5kb-robot),
[CoreSheep/code-to-jepa-without-nn](https://github.com/CoreSheep/code-to-jepa-without-nn).

## Approach in one line

**pixels → median-normalized color segmentation → planar back-projection to world XY → analytic
planar 5-DOF IK → PCA orientation estimate → per-task choreography with closed-loop visual
verification**, with no learning and no external crates.

```
 RGB frame (240x320x3)
   │  median_normalize()  per-channel median (lighting-jitter robust)
   ▼
 color classify / threshold scan
   │  project_to_plane()  pinhole back-projection onto a height plane → world XY cloud
   ▼
 centroid + PCA orientation (solid-blob principal axis)
   │  planar_ik()  analytic planar 5-DOF inverse kinematics (fixed arm bases)
   ▼
 joint targets [f64;14] ──smooth interpolation──► MuJoCo step
   └─ wrist-camera FK projection for visual-servo re-localization / verification
```

## The five tasks

| Task | Goal | Success criterion (independent scoring) |
|---|---|---|
| `jepa` | Place J/E/P/A letter blocks into target slots | position err <5 mm, yaw <5°, lifted >50 mm |
| `jepa_perturbation` | Same, but a scripted hand displaces blocks **twice** mid-episode | same + exactly 2 displacement responses |
| `cube_turn` | Bimanually flip a cube 90° | turn=90±5°, both arms holding, XY drift <10 mm |
| `marker_insertion` | Insert black/red pens into a cup | rel. to cup <26 mm, z∈(64,74), upright |
| `airpods_insertion` | Seat earbud + mate and close the lid | rel. to case <2.5 mm, seat height, lid <5° |

## Results

### Official splits (5 tasks × 200 = 1000 episodes each)

`lb95` is the one-sided 95% Clopper–Pearson lower bound.

| Split | Overall | Notes |
|---|---|---|
| dev | **100.0%** (1000/1000) | every task 200/200 |
| standard | **100.0%** (1000/1000) | every task 200/200 |
| perturbed | **99.6%** (996/1000) | airpods 198/200, marker 198/200, rest 200/200 |

### Held-out validation (perturbed, 1000 episodes/task, master seed 987654321)

| Task | Success | Rate | lb95 |
|---|---|---|---|
| jepa | 1000/1000 | 100.0% | 99.70% |
| jepa_perturbation | 997/1000 | 99.7% | 99.23% |
| marker_insertion | 998/1000 | 99.8% | 99.37% |
| cube_turn | 988/1000 | 98.8% | 98.06% |
| airpods_insertion | 992/1000 | 99.2% | 98.56% |

Audit unit tests `benchmark.test_benchmark` **5/5 passing**: source-constraint audit, isolated
subprocess playback SHA-256 equality, black-frame/static/stale-frame negative controls, camera/step
boundary checks, and split/statistical-bound validation.

### Closed-loop improvements (this revision)

The biggest gains came from upgrading open-loop choreography to **sense → act → verify → retry**:

- **marker (98.3% → 99.8%)**: the second pen was carried over the cup still swinging and knocked the
  already-placed first pen. Fix: lift vertically at the grasp spot and let the pendulum settle
  *before* translating over the cup (applied only to the second pen).
- **jepa_perturbation (99.4% → 99.7%)**: the head camera's ~3 mm yaw-dependent parallax bias could
  hide a 5 mm placement error. Fix: bias-correct the head measurement before the confidence gate,
  then wrist-verify borderline letters and re-place when wrist error >3 mm.

### Episode duration (sim seconds, dev mean)

| Task | mean | max |
|---|---|---|
| airpods_insertion | 8.9 s | 9.5 s |
| marker_insertion | 10.7 s | 12.0 s |
| cube_turn | 11.3 s | 17.6 s |
| jepa | 26.3 s | 41.0 s |
| jepa_perturbation | 33.0 s | 49.8 s |

### Known limitations (honest)

- **cube_turn (98.8%)** and **airpods_insertion (99.2%)** have not yet cleared the 99% lb95 bar.
  Root causes isolated: cube fails mainly at the *right-arm face grasp* (the cube slips in the left
  gripper during the lift); airpods fails because the bud is not fully uprighted before insertion
  (a grasp-roll / wrist-kinematics limitation). The confirmed fix direction is closed-loop visual
  servoing (the blue face / bud tilt is detectable in the wrist camera), which is a structural
  choreography change rather than parameter tuning.
- **jepa / jepa_perturbation are servo-limited**: with the fixed pure-PD position actuators the
  joints lag a moving target, so precise placement needs settling holds. Velocity feedforward would
  speed this up but changes the dynamics the choreography is calibrated against (it regresses
  accuracy unless re-calibrated per yaw), so it is not enabled.

## Design notes: reference comparison & pitfalls

The reference is [HaochenZhao/myjepa](https://github.com/HaochenZhao/myjepa) (cloned for study):
a transparent **custom workcell** with a 4,335-byte RGB-only heuristic policy, reporting
**24,980/25,000 (99.92%)** held-out (cube 100%, marker 99.98%, buds 99.98%, jepa 99.90%,
push 99.74%). It honors the core challenge constraint — a tiny RGB-only policy with **no privileged
state, no demonstrations, no learning** — and is explicit that it is "not an official benchmark".

**Why it reaches 99.9% and we currently do not is largely an interface / physics design difference,
not a heuristic limit.** The reference policy emits **Cartesian tool poses** `(x,y,z,yaw,grip)`×2 arms;
the *environment* does IK, velocity feedforward and 5 substeps, with stiffer servos
(arm big joints `kp=2400/2600/1700`, `kv=62/68/36` vs our uniform `400/14` — ~6× on the big
joints; the `6000/80` figure is the reference's *old Cartesian* `scene.py` baseline, **not** the
RGB rig that scores 99.9%). Our benchmark instead passes **14 joint targets** straight into
**pure-PD position actuators** (`ctrl==target`, no feedforward, single step), so the policy must do its
own IK and calibrate open-loop choreography against laggy dynamics. `ctrl==target` is a self-imposed
audit assertion here, **not** a challenge requirement, and is removable.

Pitfalls we hit, and how the reference's design avoids each:

| Pitfall (our build) | Why the reference avoids it |
|---|---|
| airpods bud not uprighted before insertion (grasp-roll / wrist-kinematics limit) | it inserts the bud **directly with one arm** (downward tool) — **no left→right transfer** to introduce roll |
| cube right-arm face-grasp miss (hardcoded joint configs `ca_`/`cr`) | choreography is **object-relative Cartesian poses**; env IK adapts to the actual layout instead of assuming a fixed presentation |
| servo lag → long settling holds, dynamics-sensitive calibration | **velocity feedforward + stiff servos + 5 substeps** give tight, smooth tracking |
| reachability / joint-limit failures under wide perturbation | **`az()` wrist-yaw branch search** over ±2π picks the min-rotation, in-limit solution |
| jepa grasp failures | **`present()` wrist-camera grasp verification + up to 5 retries** (we adopted this; it works) |

Note the comparison is not apples-to-apples: the reference's stiffer servos + feedforward make its
environment easier to control. Catching up legitimately means adopting the same env design
(feedforward, optionally stiffer servos, env-side IK) **and** re-calibrating the choreography to it,
then re-auditing and re-reporting.

**Catch-up plan:** (1) airpods — drop the transfer, insert the bud directly; (2) cube/airpods —
object-relative Cartesian choreography instead of hardcoded joints; (3) env — add velocity
feedforward and re-calibrate; (4) wrist-yaw branch optimization for reachability.

### Empirical test of the stiffness hypothesis (and the workcell gap)

We reproduced the reference env and measured (dev / held-out perturbed):

| Config | dev airpods | dev cube | dev marker | perturbed overall |
|---|---|---|---|---|
| our soft servo (400/14) | 99.2% | 98.8% | 99.8% | **99.5%** |
| stiff only (2400/2600/1700…) | 99.5% | 0.5% | 71% | — |
| stiff + feedforward | 100% | 98.5% | 36.5% | — |
| stiff + feedforward + 5 substeps | 100% | 100% | 95→100% | **99.26%** |

Stiffness **is** a major precision factor (dev airpods/cube hit 100%), but with our
soft-calibrated choreography the stiff env is *slightly worse* on held-out perturbed
(99.26% vs 99.5%) and *slower* (substeps make each policy step 5× longer). The reference's
99.9% comes from its choreography being **designed for** the stiff env, not stiffness alone.

**Critical workcell difference:** reference arm bases are **±114 mm, −337 mm**; ours are
**±220 mm, −260 mm**. The reference's arms sit close enough to center that arm-0 inserts the
bud directly (no transfer). In our layout arm-0→case is **mean 421 mm / max 505 mm (55% beyond
the ~415 mm reach limit)**, so the no-transfer airpods is infeasible without moving the arms.
Catching up to 99.9% therefore means aligning the workcell (arm bases + stiff env + substeps)
**and** porting the reference's Cartesian, no-transfer choreography — a full rebuild, not a
parameter tweak.

**Camera resolution — we follow the official spec; the reference deviates.** The original
INTACT-Zero observation is **three 320×240 RGB cameras** (head + left/right wrist). Our benchmark
feeds exactly that: all three cameras render at **240×320** (H×W = 320×240 W×H), inherited from
[brian-muen/2265](https://github.com/brian-muen/2265) — our `scene.py`/`rig.py` are a direct fork
(identical `mj.Renderer(height=240, width=320)`, head-camera pose and `240*320*3` FFI contract),
and 2265's `rig.py` states the pose is estimated from *"INTACT-Zero's 320x240 head view."*
The reference myjepa instead renders its overhead camera at **2048×1152** (wrist 144×192) —
**~28× more pixels than the official spec**, a deliberate deviation. More pixels do ease pose
estimation, so the reference's 99.9% is partly on a **non-spec, easier observation setup**; our
99.5% is on the **official-resolution** workcell (also wider arms + soft servo). The two are not
directly comparable — and our resolution is *not* a knob we lowered, it **is** the spec itself.

## Constraints & FFI protocol

- **Pure Rust, zero external crates** (`Cargo.toml` `[dependencies]` is empty); no
  `std::fs/env/net/process`, no `include_bytes!/include_str!`.
- **RGB-only input**: across the FFI only a 230400-byte frame goes in; camera index / 14-DOF joint
  vector / done come out.
- C ABI: `policy_new() -> *Policy`, `policy_step(p, rgb, out) -> i32`, `policy_free(p)`.
  - returns `0/1/2`: request head/wrist0/wrist1 camera frame (passed as `rgb` next call);
  - returns `3`: `out[14]` is the joint target, advance one sim step;
  - returns `4`: done.
- The policy runs on its own thread and exchanges frames/actions over a synchronous channel,
  guaranteeing deterministic playback.

## Running

```bash
cargo build --release                                  # build the policy .so
.venv/bin/python -m benchmark.generate                 # generate dev/standard/perturbed (fixed master seed)
.venv/bin/python -m benchmark.evaluate --split dev --jobs 24 --out reports/dev.json
.venv/bin/python -m benchmark.evaluate --split standard --jobs 24 --out reports/standard.json
.venv/bin/python -m benchmark.evaluate --split perturbed --jobs 24 --out reports/perturbed.json
.venv/bin/python -m unittest benchmark.test_benchmark -v   # audit
.venv/bin/python misc/record_videos.py                   # record 5-task videos into media/
```

Evaluation deps: `mujoco`, `numpy` (videos additionally need `imageio-ffmpeg`, `pillow`).

Helper/diagnostic scripts live in `misc/` (they bootstrap the repo root onto `sys.path`, so run them
as `python misc/<script>.py` from the repo root):

```bash
.venv/bin/python misc/diagnose.py <seed> [...]        # dump full success-criterion detail for seeds
.venv/bin/python misc/snap.py <seed> [steps...]       # render head-camera snapshots at sim steps
.venv/bin/python misc/survey_cube.py [trace <seed>]   # cube drift distribution over dev
.venv/bin/python misc/calib_wrist.py [task] [cam]     # wrist-camera object-centroid calibration
```

## Layout

```
src/lib.rs            pure-Rust policy (vision/kinematics primitives + Controller + C ABI)
benchmark/            Python eval harness: scene/rig/glyphs/generate/evaluate/rust_bridge/test_benchmark
reports/              dev/standard/perturbed reports (per-episode results + code/input SHA-256)
media/                5-task demo videos
misc/                 helper scripts: record_videos / diagnose / snap / survey_cube / calib_wrist
runs/                 validation manifests (val_trials) and iteration reports
```
