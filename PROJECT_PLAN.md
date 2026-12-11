# Project plan: whole-body table wiping

EECS C106A final project, Fall 2026, with Gradient Robotics on the Hexfellow Maver X4. Team: Bryan Huang, Eva Yao, Liam Imagawa, Varun Chakka. This file is the source of truth for scope, tasks and deadlines; update it when they change. Last updated 2026-12-10. For what the code can and can't do today, see `docs/KNOWN_ISSUES.md`.

## Goal
The robot senses a table and wipes its surface with one hand. Only the hand's path is specified. Whole-body IK moves the base around the table so the hand can keep wiping, and the base never goes under the table.

Deliverables: a demo on the real robot (Dec 10-11; 10 min talk, 3 min Q&A) and a website report (due Dec 18, 11:59 pm). A sim-only demo is not an acceptable final result.

## Demo levels
| Level | Demo |
|---|---|
| Must have | Wipe one long side of the table continuously, with the base keep-out enforced |
| Target | Full lap of the table, corners included |
| Stretch | Pick, hold and replace one object during wiping. Dropped from the demo on 2026-12-10: the left gripper's (003L) left tip load cell reads its ADC rail (4092 counts, zero 2254) with nothing touching, so grip mode can't run (see Pick code below) |

Throughout, the table is sensed from ArUco markers on its corners using the head camera, and a fixed wiping path is projected onto the sensed surface.

## Stretch goals, in order
1. **Object in the path:** sense an object on the table, pick it up with the other hand before the path reaches it, wipe underneath, then put it back. One object at a time; a cube first, then an empty can.
2. **Objects that can't be picked up:** decide whether an object can be moved (for example, a desktop PC can't). If not, replan the wipe path online to cover the table around it.
3. **Marker-free table detection:** for example, RANSAC plane fitting on head camera depth.
4. **Vertical surface:** wipe a vertical rectangle.

Wiping with both hands is dropped for now.

## Evaluation
- **Comparison:** the same table wiped three ways: base locked, drive-stop-wipe, and full whole-body.
- **Metrics:**

| Metric | Why |
|---|---|
| Completion time | Main comparison between the three |
| Surface area covered, as a fraction of the table | Sim coverage score from the pad's path |
| Hand-to-path error, including height | Whether the pad actually touches the surface |
| Minimum base-to-table distance, and keep-out violations | Must stay above zero, with no violations |
| Base path length and smoothness | Shows how whole-body motion differs from the baselines |

- On hardware, success is judged visually for now. Sim runs log all the metrics above.

## Assumptions
- The table is rectangular, level, and has about 0.7 m of clear floor on all sides.
- Its size is sensed, not known in advance. The center of a large table may be out of reach; covered area is maximized, not required to be 100%.
- The lift is locked during wiping at the height it rises to at power-on, 0.422 m (its upper limit). It does move on the robot (2026-12-05); its tracking and height accuracy aren't checked yet.
- The pad is held tilted 30-45° toward the far edge; pointing straight down, the hand reaches only about 0.2 m in from the edge (`scripts/wipe_reach.py`).
- The base footprint is to be measured, and is treated as a circle for the keep-out.
- The wiping medium is not chosen yet. Liquids aren't allowed in Cory 105, so cans for the stretch goal must be empty.

## Decisions
- **Table collision is a hard constraint.** The base stays outside the table footprint, inflated by the base's size plus a margin.
- **Base path is soft.** A recommended base trajectory around the table guides the solver through a soft reference. The base is never commanded directly.
- **Controller:** Bryan's GP80 whole-body adapter (`control/whole_body_ik.py`, `docs/WHOLE_BODY.md`). It models the GP80, which is no longer on the robot (see Risks); it takes the base pose from odometry, and runs on the deployment stack that leads to the hardware.
- **Simulator truth only for scoring.** The true table and base pose may check results, never feed control.
- **Classical first.** Each part gets a working classical version first. Learned methods are welcome after that, to improve on it or replace it.
- **Workflow:** no PRs. Each person works on their own branch (`bryan`, `eva`, `liam`, `varun`), merges `main` into it often, and merges it into `main` once it runs.
- **Out of scope:** obstacle avoidance beyond the table keep-out (no control barrier functions, Hamilton-Jacobi reachability or velocity obstacles); moving obstacles or people.

## Components and interfaces
Everything reads one shared table description, `configs/scenes/wipe_table.yaml`: table size, surface height, pose in the odometry frame (the base pose at startup), and the ArUco dictionary, marker IDs, sizes and corner positions. Until the detector works, its nominal values stand in for sensing.

| Data | From → to | Contents |
|---|---|---|
| Table description | Table sensing → keep-out, wipe path | Corners and surface height in the odometry frame, with a timestamp |
| Wiping trajectory | Wipe path → whole-body IK | Hand pose, twist and acceleration as functions of time, in the odometry frame |
| Base reference | Keep-out and base trajectory → whole-body IK | Base x, y, yaw as a function of time, plus how strongly to follow it |
| Keep-out constraint | Keep-out → whole-body IK | Table polygon, margin, base footprint radius |

The controller gets the base pose from wheel odometry, never from simulator truth; in sim, odometry is simulated. Markers seen during a run can correct its drift relative to the table.

## Open questions
| Question | Suggested default |
|---|---|
| How does the keep-out behave where the base swings around a corner? | Settle in sim during week 1 |
| Contact: there's no force sensor | Aim slightly below the surface and let a soft pad compress, with the arm's servo stiffness as the spring. Needs table height to a few mm |
| Who sets wiping speed: the path or the solver? | The path gives a nominal speed that slows at corners; the solver reports where it can't keep up |
| Tolerances for table sensing and path tracking | Set once the wiping medium is chosen |

## Risks
| Risk | Impact |
|---|---|
| Head camera calibration is provisional; error is estimated at roughly 1.5 cm per metre of range, not measured | Table height error may decide whether the pad touches |
| The table is described in the odometry frame, and odometry drifts | The table's position relative to the robot degrades over a run unless markers re-anchor it |
| The solver only knows about self-collision | Arm-to-table contact isn't modeled |
| Self-collision is off today | Must be on before both arms work together (stretch goal) |
| The ZED head camera needs an NVIDIA GPU; the team desktop that runs the robot has none (`docs/ROBOT_DAY.md`) | No table or object sensing on the robot until the camera runs somewhere |
| The robot now carries the UMI grippers 003L/003R (Gradient Robotics, shared with other groups); the GP80s are not coming back. The eraser is taped to the gripper (decided 2026-12-05), so wiping needs no grip mode and the servos can stay unpowered; the driver runs only the left gripper, for the object stretch goal, where grip mode faults after 60-120 s of contact and every fault drops the object. The sim and IK still model the GP80; one gripper weighs about 0.4-0.5 kg (handheld version with a Meta controller instead of servos: 370 g) | Hand position on hardware is off by the unknown TCP difference until the gripper is modeled. Limp fingers can swing, so the eraser must be taped to a rigid part |
| Late command resends brake the robot: 3 of 13 runs on 2026-12-01, once with the desktop idle; the loop runs at 78-84 Hz, not 100 (`docs/ROBOT_REFERENCE.md`) | A full lap may be cut short by a fault; nothing else may run on the desktop during a run |


## Roadmap
Tasks after week 1 are assigned as they come up.

### Order of work
```mermaid
flowchart LR
    M[Merge the whole-body<br/>stack into main] --> F[Shared table description<br/>wipe_table.yaml]
    F --> K[Keep-out and<br/>base trajectory]
    F --> W[Wipe path]
    F --> IK[Whole-body IK<br/>tracks a trajectory]
    F --> S[Table scene and<br/>ArUco table pose]
    K --> E[End-to-end sim]
    W --> E
    IK --> E
    S --> E
    E --> H[Wipe on hardware]
    B[Hardware measurements<br/>once the robot arrives] --> H
    H --> V[Evaluation]
```
Everything starts from the shared table description. Until sensing works, the other tasks use its nominal values.

### Timeline
| Week | Dates | Course deadline | Work | Done when |
|---|---|---|---|---|
| 12 | Nov 9-13 | Check-In 1 (15-30 min with a GSI) | Merge the whole-body stack; shared table description; the four week 1 sim tasks | Each week 1 task meets its "done by Friday" |
| 13 | Nov 16-20 | Material purchases close Nov 20, 12 pm | Integration in sim; robot access and first hardware measurements; orders in by Nov 18 | Must-have demo works in sim; robot measured |
| 14 | Nov 23-27 | Check-In 2 (Thanksgiving Nov 26) | First wipe on hardware, one long side; object pickup in sim | Must-have demo on the robot; pickup works in sim |
| 15 | Nov 30-Dec 4 | ISG help ends Dec 4 | Full lap; object pickup on hardware; trial runs for the metrics | Target demo on the robot; metrics collected |
| 16 | Dec 7-11 | Demos Dec 10-11 | Code freeze Dec 8; rehearse; backup video | Demo given |
| Finals | Dec 14-18 | Website report Dec 18, 11:59 pm | Videos, results, design write-up | Report submitted |

### Remaining, Dec 5-8
Phases 4-6 overlap now. In order of priority:
1. Head camera running on the robot computer, and the table sensed from the real markers
2. One long side, then the full lap, on the robot
3. Object pickup in sim, then on the robot
4. Metrics for the three methods, in sim and from robot logs

## Tasks
In order, by phase. Pick up any open task in the current phase.

### 1. Setup
- [x] Decide the controller: Bryan's whole-body stack
- [x] Merge `bryan/whole-body-drag` into `main`
- [x] Merge the week 1 branches (`bryan/trajectory` with Eva's `eva/collision-check`, and Varun's `head-camera`) into `main` (2026-11-11)
- [x] Write `configs/scenes/wipe_table.yaml` with nominal table values
- [ ] Agree the four interfaces above
- [x] Merge Zi Wang's lab robot config (upstream `1195136`) and `eva/collision-check` into `main` (2026-12-01)
- [x] Set up a robot computer with two checkouts: our `main` for sim, Zi's `1195136` for the robot. Done on the team desktop instead of a laptop (2026-12-01, `docs/ROBOT_DAY.md`)

### 2. Week 1 sim tasks
These four run in parallel from the nominal table values.

**Week 1 task 1: base keep-out and recommended base trajectory** (Eva)
To reproduce the items below, run the wipe lap: `.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --wipe --speed 3`.

- [x] Hard keep-out in the IK: each tick, keep the base on the outer side of the nearest table edge, with a margin and the footprint as a circle. A braking-distance limit on closing speed toward the nearest edge (`wiping/keepout.py`, `docs/BASE_REFERENCE.md`)
- [x] Recommended base trajectory around the table, followed as a soft reference
- [ ] Test in an interactive viewer: drag targets across the table, out of reach and around corners
- [ ] Report the minimum base-to-table distance, a short video of a corner, and what breaks
- [x] Include heading in the recommended base trajectory, not just position. On a full lap the base heading lags the path by 20-30°, and the right wrist roll hits its limit at the third corner. Cause: the sim scene capped base yaw at ±180° and 0.25 rad/s; `--whole-body` now matches the IK (±360°, 0.5 rad/s), and the full lap runs without a fault
- [x] Check the keep-out at the short-side corners. Without it, the base clipped about 2 cm under the table edge going around the first corner. Full lap with the keep-out: the base stays at least 51 mm from the table

**Week 1 task 2: wiping path** (Liam)
- [x] Generator: table corners and height to a moving hand pose, with small circles along a covering path, plus twists (`wiping/path.py`; twists by numerical differentiation in `trajectory/`)
- [x] Check reach: how far in from the table edge the hand reaches, pointing down at surface height, with the lift locked and the base outside the keep-out
- [x] Coverage score in sim: fraction of the tabletop the pad passed over
- [x] Run along one long side; report peak and final hand error and coverage

**Week 1 task 3: table pose from ArUco** (Varun)
- [x] Build the shared sim table scene with ArUco markers on its corners
- [x] Render the head camera (`policy_rgb`), detect the markers, and convert the table pose to the robot frame (`wiping/table_sensing.py`, `--sense-table`)
- [ ] Check what the head and wrist camera calibrations are good for
- [ ] Report pose and height error from several robot positions, and which markers stay visible as the robot moves
- [x] If time: detect the cube on the table (`wiping/object_detection.py`, `--detect-objects`)

**Week 1 task 4: whole-body IK follows a general trajectory** (Bryan)
- [x] Track time-parameterized hand trajectories (pose plus velocity) smoothly: `trajectory/` module, YAML segments, `--trajectory` in the viewer, `scripts/run_trajectory.py` (`docs/TRAJECTORIES.md`)
- [x] Add the base reference input and the hook for the keep-out constraint (Eva's `set_base_reference` and `set_base_keepout`; plus a base reference computed from any hand path)
- [x] Reduce faults and base yaw oscillation; add odometry delay compensation. Reference yaw cost 500 takes yaw reversals on a full lap from 118 to 1; `delay_compensation` recovers the no-delay error at 60 and 100 ms
- [x] Track a circle moving along a line beyond arm reach, with no faults: `moving_circle.yaml`, 7.4 mm peak, 2.6 mm RMS
- [x] Option to hold a free arm in joint space instead of tracking its hand target. The left arm's joints swing up to 50° while the base wobbles under it. `idle_arm: hold_in_base` holds the hand relative to the base: swing 50° -> 5°
- [x] Let the pad's rotation about its own axis be free, since a round pad doesn't care. Then the wrist roll doesn't need to follow every corner. `free_pad_roll`, off by default: no measured gain since Eva's yaw-limit fix, and a roll cost of 0.05 or less faults
- [x] Keep the base gliding while the arm makes the strokes. On one long side of zigzag the base travels 12.7 m for a 1.9 m side, following every stroke, with 30 mm peak hand error (`scripts/wipe_run.py`). Cause: 3 s strokes need the elbow at 1.63 rad/s, over the 1.2 rad/s arm cap, so the solver borrowed base motion; the arm alone can reach every stroke. `configs/trajectories/wipe_lap.yaml` now uses 6 s strokes and a stiffer base: full lap with no faults, base ripple 0.035 -> 0.003 m/s, 1.8 mm RMS, but about 6 minutes instead of 3 (`docs/TRAJECTORIES.md`)

**Shared by Friday**
- [ ] Check-In 1 slides, one per task
- [ ] Ask the GSI: is the Hexfellow approved, and is simulating until it arrives fine?
- [ ] Message the robot owners: access dates and gantry, whether the robot and camera calibrations match the repo, base limits with the arms on

### 3. Integration in sim
- [x] Pass the sensed table description to the keep-out and path automatically: `--sense-table --wipe`, and `run_trajectory.py --sense-table` headless; the lap starts on the side the robot faces (`docs/BASE_REFERENCE.md`)
- [ ] Fix the first-stroke fault when the table is sensed more than about 4 mm too low: the tilted gripper jaws touch the tabletop; 5 cm clearance removes it in sim. Sensing reads 2-9 mm low (`docs/BASE_REFERENCE.md`)
- [ ] Sense the full size of long tables: on 0.9 x 2.4 m only the markers at one end were used
- [x] Experiment (Eva): let part of the base go under the table, as long as the robot's body clears the table's side and the base clears the legs. In sim: the band reaches 0.35 m in instead of 0.28 m, and a 0.9 m deep table goes from 74% to 86% coverage; needs measured legs and robot geometry before hardware (`docs/BASE_REFERENCE.md`)
- [ ] Follow the full wipe path with the keep-out and base reference active; fix the parts the solver can't follow
- [ ] Tune the distance from the table edge so the hand covers as much of the table as possible
- [ ] One script that runs sensing, keep-out, path and IK end to end
- [ ] Log the evaluation metrics above for every run
- [x] Baselines on the same table: base locked, and drive-stop-wipe (`wiping/baselines.py`; `--baseline` in the viewer). `scripts/wipe_benchmark.py` runs each (`--whole-body`, `--drive-stop-wipe`, `--base-locked`; all three by default). Full lap: whole-body 357 s, 98.5% coverage, 1.8 mm RMS; drive-stop-wipe 451 s, 98.3%, 3.4 mm RMS; base locked one 0.18 m station, 6.6%. With the base parked, the arm hits wrist limits on stations longer than about 0.18 m
- [ ] Orders in by Nov 18: pad or sponge and a printed GP80 mount, printed markers, cube, empty cans

### 4. Hardware: first wipe
The 2026-12-01 sessions ran arm-only on Zi's checkout (`docs/ROBOT_REFERENCE.md`). By 2026-12-05 the base and arms moved together on the robot under our whole-body code, on a small wiping trajectory. The GP80s were removed on 2026-12-01 and are not coming back; the hands carry the UMI grippers 003L/003R, which other groups also use.
- [x] First session with Zi: power on, E-stop, preflight, arm-only mouse drag, save the logs (2026-12-01; 13 runs, `docs/ROBOT_REFERENCE.md`)
- [x] Run our whole-body code on the robot with the base moving (`configs/hardware/wbik_robot/`, `scripts/rebind_research.py`); small wiping trajectory by 2026-12-05
- [ ] Check lift tracking and height against a tape measure; it moves on the robot, but controller and height errors are unknown, and the mapping's lift direction and zero are unverified
- [ ] Get the head camera running on the robot computer: the ZED SDK needs an NVIDIA GPU, and the team desktop only has a stub
- [ ] Measure odometry delay and drift, and base deceleration on the gantry
- [ ] Check the head camera's view of the real markers, and sensed height against a tape measure
- [x] Confirm 003L is the left gripper: torque-on startup moved the left hand; its contact angle reset to -2.99 deg (2026-12-05)
- [ ] Get the UMI gripper 3D files (requested 2026-12-05), mass, `umi_mount.json` and handoff doc from the owners; ask whether grip mode may hold longer than 120 s
- [x] Model the UMI gripper for the IK: `x7-umi-whole-body-sim-v1`, per-arm TCP, fingers closed, mass estimated (2026-12-05)
- [ ] Switch `configs/hardware/wbik_robot/` to the UMI profile and re-sign the binding (`scripts/rebind_research.py`)
- [ ] Replace the sim plant's GP80 jaws with the UMI fingers (two revolute joints per gripper) for pickup in sim
- [x] Copy the gripper driver into the repo without its GitHub run-log push, and an eraser-hold script with re-grips (`src/hexfellow_deploy/umi_gripper/`, `scripts/umi_hold.py`); software board only (2026-12-05)
- [ ] After each re-tape of the eraser, redo Bryan's contact calibration (`configs/wiping/eraser.yaml`) and check the felt touches along its whole length; photos can't register it to a few mm (tried 2026-12-05)
- [ ] Confirm which gripper is on the left hand: `facts.py` names 003L and 003R after the board, not the arm. Read-only: move a finger by hand and watch which board's encoder changes
- [ ] Re-anchor the table to odometry from markers during a run
- [ ] Confirm the keep-out at slow speed next to the real table
- [ ] Wipe one long side on the robot, slow first

### Pick code to leave out of main (decided 2026-12-10)
The pick is not in the demo. Its code stays on `liam` for now; leave these out when merging into `main`, unless the pick comes back:
- Scripts: `plan_pick_place.py`, `plan_pick_wipe.py`, `plan_trace_pick.py`, `make_pick_place.py`, `make_pick_wipe.py`, `umi_pick.py`, `back_up.sh`, `sim_check.py`, `green_object_eval.py`, `mono_objects_eval.py`, `detect_object_zed.py`
- Modules: `umi_gripper/force_close.py`, the `grip_squeeze` switch in `umi_gripper/config.py` and `grip.py`, `wiping/mono_objects.py`
- Tests: `test_pick_wipe.py`, `test_trace_pick.py`, `test_mono_objects.py`
- Bryan's `scrub_pick.py` (`trace_line.sh --pick-fraction`) imports `make_pick_place` and `make_pick_wipe`; `make_trace_plan.py` loads it only when a `--pick-*` option is given, so the line trace runs without these files. Drop its `--pick-*` options with them.
- Keep: the UMI gripper driver and `umi_hold.py` (on `main` since 2026-12-05), Varun's `wiping/object_detection.py` and `pickup.py`.

### 5. Object pickup in sim
Runs alongside phase 4.
- [ ] Turn self-collision on for two-arm work
- [x] Detect the cube on the sim table from the head camera (`wiping/object_detection.py`, `--detect-objects`)
- [x] Check whether the wipe path crosses it, and when the hand will reach it (`wiping/pickup.py`, `--pick-obstacles`)
- [x] Pick it up with the left hand before the path arrives, while the right hand keeps wiping (sim, one long side)
- [x] Hold it clear of the right arm while the area underneath is wiped, then put it back: `pickup.py` backs the base up to the spot and places it (sim viewer, no fault). Robot version (Liam): `scripts/make_pick_wipe.py` precomputes both hands' segments around one wiped side, `scripts/umi_pick.py` fires the UMI gripper on the trajectory clock; sim 5.5 mm left peak, 79 s hold, arms at least 0.41 m apart
- [ ] Repeat with an empty can. The demo object is now an empty 500 mL green bottle (21.5 cm, 6.5 cm wide), grasped by its 3 cm cap

### 6. Hardware: full lap and object
- [ ] Full lap of the table, corners included
- [ ] Detect the real object on the head camera: `scripts/detect_object_zed.py` (green HSV, no depth; sim 4 mm with a tape-measured table height, 15 mm with the sensed one); not yet run on the ZED
- [ ] Pick, wipe underneath and replace on the robot, slow first
- [ ] Trial runs: whole-body against both baselines

### 7. Freeze, demo and report
- [ ] Code freeze Dec 8
- [ ] Rehearse; record a backup video
- [ ] Website report with videos, results and design write-up
