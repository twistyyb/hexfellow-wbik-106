# Hexfellow Deploy (handover copy)

> **Team note:** the scope, tasks and deadlines for our project (whole-body table wiping) are in [PROJECT_PLAN.md](PROJECT_PLAN.md).
> Read [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) first. It lists what has been verified and where these docs are out of date.

Deployment runtime for the **Hexfellow Maver X4** mobile manipulator (swerve base, lift,
two 7-DoF arms, GP80 grippers, ZED 2i head camera): robot model, IK, control stack and a
MuJoCo simulator with mouse-draggable IK targets. The same controller drives the
simulator and the real robot; only the device adapters differ.

This is a snapshot of `main` of `ZiWang1105/hexfellow-deploy` (commit `ac7da9d`, 2026-10-17).
The original, more detailed README is in [docs/DETAILED_README.md](docs/DETAILED_README.md).

## Guide

Work through these steps in order. Everything up to step 4 runs in simulation only.

1. **Install** on your own Ubuntu computer: [Quick start](#quick-start-simulation), then the
   robot SDK (see [Real robot](#real-robot)).
2. **Learn the robot**: [robot model](#1-robot-model-urdf), [hardware specifications](#hardware-specifications),
   [IK](#2-ik) and the [control stack](#3-control-stack). The control path is: paired left/right
   TCP pose targets -> IK -> joint references -> MIT motor commands. Simulation and the real robot
   share the same controller; only the device adapter differs.
3. **Drag the arms in simulation** with the [interactive simulator IK](#4-interactive-simulator-ik).
   Then plot `runs/<name>/control.jsonl` (reference vs. measured motion) to see how the arms track
   a target.
4. **Real robot** (only with a supervisor present for your first sessions):
   [Real robot](#real-robot). In this mode only the arms move: the lift holds its startup height,
   the base stays still and the grippers are braked.
5. **Read further**: IK in `src/hexfellow_deploy/robotics/control/ik_core.py` and
   `docs/GENERAL_IK.md`; architecture in `docs/ARCHITECTURE.md`; grippers in
   `docs/GRIPPER_CONTROL.md`.

### Safety rules for the real robot

* Someone must stand at the **physical E-stop** whenever the robot is powered and controlled.
  Space / R / Q in the viewer are software controls, not an E-stop.
* Clear the robot's motion area before launch. Never launch while a gripper holds an object.
* Drag slowly. The IK accepts targets up to 2.0 m/s and 4.0 rad/s; the mouse is not slowed down.
* The lift rises to its top position when the robot is powered on.
* Do not edit `configs/hardware/lab_robot/` or the robot code in `src/`. Any edit makes the
  preflight fail with "source binding mismatch"; that is intended. Never edit the binding or
  disable the check to get past it.
* Never exceed the manufacturer limits below.

## Quick start (simulation)

Ubuntu, with `build-essential`, `libeigen3-dev` and [`uv`](https://github.com/astral-sh/uv):

```bash
git clone https://github.com/twistyyb/hexfellow-wbik-106.git
cd hexfellow-wbik-106
./scripts/setup_sim.sh          # Python 3.10 .venv, simulation deps, builds the native extension
```

Then open the interactive IK simulator (see below). Nothing in the simulation commands
opens hardware.

## Quick start (macOS, Apple Silicon)

The upstream runtime (`hexfellow-deploy --interactive-ik`) relies on Linux process
forking and can't open its viewer on macOS. On a Mac, use the single-process script
`scripts/mac_interactive_ik.py` instead: it runs the same PinkIK controller and MIT
MuJoCo plant, just in one process. The benchmarks (`hexfellow_deploy.benchmark.*`)
are already single-process and run natively.

**1. Prerequisites (once)**

```bash
xcode-select --install
brew install eigen uv
```

**2. Build** (equivalent to `scripts/setup_sim.sh`, which is Ubuntu-only)

```bash
uv python install 3.10
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python 'setuptools>=68,<82' wheel 'pybind11>=2.11,<4' 'hpp-fcl==2.4.4' 'numpy>=1.26,<2'
CPLUS_INCLUDE_PATH="$(brew --prefix eigen)/include/eigen3" \
  uv pip install --python .venv/bin/python --no-build-isolation -e '.[sim,dev]'
```

**3. Self-test (no window).** The right hand traces a 6 cm circle. Expect ~2 mm
error while moving, <1 mm at the end, ~1.5 ms per IK solve:

```bash
.venv/bin/python scripts/mac_interactive_ik.py --headless 6
```

**4. Interactive viewer.** Must be launched with `mjpython` (MuJoCo's macOS viewer
requirement):

```bash
.venv/bin/mjpython scripts/mac_interactive_ik.py              # add --auto-reset to recover from IK faults automatically
```

* **Double-click** a red sphere to select the left or right TCP target.
* **Ctrl + right-drag** moves it, **Ctrl + left-drag** rotates it.
* **R** or **Space**: reset the targets to the current hands, and clear an IK fault.
* **Q**: quit.

If a target asks for something infeasible, the IK reports `NoSolutionFound` and
**latches a fault by design**: it stops issuing new commands and the motor servos
hold the last good pose until you press **R** (or use `--auto-reset`).
Base is stationary and the lift is locked, as in the default profile
(`x7-gp80-general-trajectory-sim-v2`).

**Whole-body (base moves).** Add `--whole-body` to the viewer or the self-test. The base
drives when the arms need help, its pose comes from simulated wheel odometry
(`--odom-*` options add delay, drift and noise), and the lift stays locked. See
[docs/WHOLE_BODY.md](docs/WHOLE_BODY.md).

```bash
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body
.venv/bin/python scripts/mac_interactive_ik.py --whole-body --headless 0    # 1 m forward/back/sideways, 90° turn
```

**Hand trajectories.** `--trajectory FILE` plays a timed hand trajectory (YAML segments, or the
wiping lap) with velocities, a base reference and switchable options; `8` pauses it.
`scripts/run_trajectory.py FILE` runs one headless and saves metrics and a plot. Examples are in
`configs/trajectories/`; see [docs/TRAJECTORIES.md](docs/TRAJECTORIES.md).

```bash
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --trajectory configs/trajectories/moving_circle.yaml
.venv/bin/python scripts/run_trajectory.py configs/trajectories/wipe_lap.yaml --table
```

**Table wiping (our project).** `--table` adds the table from `configs/scenes/wipe_table.yaml`, with
ArUco markers on its corners. `--wipe` drives the right hand around it and paints the area the sponge
covered green, with the percentage on screen. `--speed` plays back faster than real time.

```bash
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table                       # drag targets next to the table
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --wipe --speed 3      # zigzag lap
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --wipe circles --sides 3
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --trajectory configs/trajectories/wipe_lap.yaml --baseline drive-stop-wipe --speed 3
.venv/bin/python scripts/wipe_reach.py --tilt-deg 30                                        # reach in from the table edge
.venv/bin/python scripts/wipe_benchmark.py --sides 4                                        # whole-body vs both baselines
```
`--sides 1-4` sets how many sides to wipe. `--baseline drive-stop-wipe` or `base-locked` replays the lap with
the base parked while the hand wipes. `wipe_benchmark.py` runs whole-body and both baselines headless
(`--whole-body`, `--drive-stop-wipe`, `--base-locked` to pick) and prints the metrics table.

The head camera view, ArUco table sensing and cubes on the table are in
[Head camera, table sensing and objects](#head-camera-table-sensing-and-objects-simulation) below.

**5. Benchmarks** run as documented in `docs/GENERAL_IK.md`, e.g.:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m hexfellow_deploy.benchmark.run \
  --profile robot_resources/config/control/motion_profiles/x7-gp80-general-trajectory-sim-v2.yaml \
  --trajectory-spec configs/benchmarks/generalization/shoulder_sweep.json \
  --speed 1.805 --derivatives --output "runs/baseline_sweep_$(date +%Y%m%d_%H%M%S)"
```

**macOS changes in this repo** (Linux behaviour is unchanged):

* `runtime/components/comms/shm_comm.py`: hashed short shared-memory/semaphore
  names (macOS caps them at 31 chars) and polled timed lock waits (macOS has no
  `sem_timedwait`).
* `scheduling.py`: skips Linux-only `os.sched_*` calls.
* `scripts/mac_interactive_ik.py`: single-process interactive IK and self-test.

Not supported on macOS: the multi-process runtime (`hexfellow-deploy`, including
`--interactive-ik`) and anything touching hardware. Use a Linux machine for those.

## Head camera, table sensing and objects (simulation)

Perception for the wiping task, added to `scripts/mac_interactive_ik.py`. Everything is simulation
only; the camera image and the detections are display and estimation output and **do not feed the
controller** yet. Launch viewer runs with `mjpython` on macOS (plain `python` on Linux); headless
runs use `python`.

```bash
# 1. The robot's head camera in a second window (during any run, e.g. the wipe lap)
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --wipe --head-camera

# 2. Find the table from the ArUco markers on its corners
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --sense-table
.venv/bin/python   scripts/mac_interactive_ik.py --whole-body --table --sense-table --headless 0   # prints the result

# 3. Put 5 cm cubes on the table (random, or at chosen spots in the table frame)
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --cubes 3 --head-camera
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --cube 0 0.3 --cube -0.1 -0.5

# 4. Sense the table, then detect the objects on it
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --cubes 4 --sense-table --detect-objects
.venv/bin/python   scripts/mac_interactive_ik.py --whole-body --table --cubes 4 --sense-table --detect-objects --headless 0

# 5. Sense, then wipe while detecting cubes: back off and sense, then the planned lap around the sensed table.
#    The elbow-down lap has the stiff, damped base and holds the right elbow down; --wipe uses the lap's default options.
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --cubes 3 --sense-table --detect-objects --trajectory configs/trajectories/wipe_lap_elbow_down.yaml --speed 3
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --cubes 3 --sense-table --detect-objects --wipe --speed 3

# 6. ...and pick up a cube that is in the wiping path with the left hand, while the right hand keeps wiping
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --cube -0.12 -0.2 --sense-table --detect-objects --pick-obstacles --trajectory configs/trajectories/wipe_lap_elbow_down.yaml --speed 3
```

| Flag | Needs | What it does |
|---|---|---|
| `--head-camera` | viewer | Second window with the head camera (`policy_rgb`, calibrated ZED intrinsics, 640x360). With `--table`, ArUco markers are outlined. |
| `--head-camera-fps HZ` | | Camera window frame rate (default 30); also used by `--sense-table` |
| `--head-camera-scale X` | | Window size as a multiple of 640x360 (default 0.75: 480x270); also used by `--sense-table` |
| `--head-camera-pos X Y` | | Window's top-left corner in screen points (default: top-right corner of the screen) |
| `--sense-table` | `--whole-body --table` | The robot backs away from the table and estimates its pose, size and height from the corner markers. With `--wipe` or `--trajectory` it then plans around the sensed table (see `docs/BASE_REFERENCE.md`). Not combinable with `--head-camera` (it opens its own camera window). |
| `--sense-backoff M` | `--sense-table` | How far the robot backs away to see all four corners (default 0.7 m) |
| `--sense-rate HZ` | `--sense-table` | Sensing frames per second (default 5) |
| `--cubes N` | `--table` | N cubes at random, clear of the edges, the markers and each other |
| `--cube X Y` | `--table` | One cube at X, Y m in the table frame (origin at the tabletop centre, x away from the robot, y left); repeatable, combinable with `--cubes` |
| `--cube-seed S` | `--cubes` | Random layout seed (default 0); same seed, same layout |
| `--detect-objects` | `--sense-table` | Detect objects on the table from head-camera depth |
| `--pick-obstacles` | `--sense-table --detect-objects`, a wipe | Pick up an object in the wiping path with the left hand before the pad reaches it, then hold it (see below) |
| `--pick-only` | `--pick-obstacles` | Keep holding the picked-up object for the rest of the lap instead of putting it back |
| `--depth-noise C` | `--detect-objects` | Stereo-like depth noise, sigma = C x range^2 (C = 0.005 is about 1 cm at 1.5 m) |

**What you see.** The camera window is a small 480x270 window in the top-right corner of the
screen, beside MuJoCo's centred viewer; it floats above other windows and leaves the keyboard to
the viewer. It renders the head camera at 30 fps, anti-aliased, with MuJoCo's overlay font. Sensing runs separately on the exact calibrated image (no anti-aliasing,
1920x1080 for `--sense-table`), so it does not slow the picture down; its results are drawn as
3D overlays: green marker outlines with red/green/blue axes, magenta boxes around detected
objects. The bottom-left panel shows the preview and sensing rates, the markers seen and the
number of objects; enlarge the window (450 pt tall or more) to also see each marker's distance
and each object's size. In the main viewer, the sensed table is
drawn in orange over the real one and the detected objects in magenta, with the current
estimate and its error on screen.

**Output files** (in the run folder, `runs/mac_wbik_<time>/` unless `--output` is given):

| File | Contents |
|---|---|
| `sensed_table.yaml` | The sensed table, in the same schema as `configs/scenes/wipe_table.yaml` (odometry frame), plus a `sensed:` block with the corners and the markers used |
| `sensed_objects.yaml` | Detected objects: centre (odometry frame), size, yaw, number of frames |
| `table_sensing.json` | Every sighting per frame, the estimates, and the error against the simulated table and cubes |
| `cubes.yaml` | The cubes' starting poses (simulator truth, for scoring) |

**How it works.**

* *Table from ArUco markers* (`src/hexfellow_deploy/wiping/table_sensing.py`): detect the
  AprilTag 36h11 corner markers named in `wipe_table.yaml`; `solvePnP` (IPPE_SQUARE) per marker;
  camera to base frame by forward kinematics of the joints; base to odometry frame by wheel
  odometry. Marker centres are averaged per ID across frames (sightings over 1.8 m away or with a
  flipped normal are dropped), then a rectangle is fitted: pose by a 2D rigid fit, length and
  width from the marker spacing plus their known inset from the edges, height from the marker
  heights. Known in advance: the marker dictionary, size, IDs, corners and insets. Sensed: pose,
  size and height.
* *Objects on the table* (`src/hexfellow_deploy/wiping/object_detection.py`): no RANSAC and no
  colour. The plane comes from the markers above, then the depth image does the rest. Back-project
  depth pixels to 3D; keep points over the sensed tabletop and 1.5-40 cm above its surface; drop
  points on the robot (its geometry posed by forward kinematics, padded 3 cm); grid the rest at
  1 cm on the table plane and split into connected blobs. Each blob is one object: height from the
  95th percentile of point heights, footprint (centre, size, yaw) from the top-face points.
  Detections are fused across frames in the odometry frame; an object is reported after 3 frames.
  Tracks follow pushed objects (a detection up to 12 cm from a track that was not matched moves it);
  a track is dropped after 5 s in the camera's view with nothing detected there, and kept while out of
  view. The main viewer draws tracks not seen in the last second dimmer: that is the object's last known
  place.
* *Cubes* (`src/hexfellow_deploy/wiping/obstacles.py`): the existing 5 cm, 0.15 kg free cube
  (`src/hexfellow_deploy/sim/assets/objects/cube/cube.xml`, the one `configs/scenes/cube_on_table.yaml`
  uses), added once per cube. Cubes can be pushed or picked up; a wiping hand will push them.
* *Camera window* (`src/hexfellow_deploy/sim/head_camera_window.py`): runs as its own process,
  because under `mjpython` only the main thread may open windows and the project uses
  headless OpenCV. The sensing camera renders at exposure 0.5: the scene's lights clip the white
  marker borders, which made markers look farther away and put the table about 5 cm off.

**Results in sim** (headless, robot backing off 0.5-0.7 m; measured on Linux, not yet on a Mac):

| | Error vs the simulated table or cubes |
|---|---|
| Table position / yaw | 9-11 mm / under 0.1° |
| Table height | -3 to -4 mm |
| Table length / width | -3 to 0 mm / +13 to +17 mm |
| Cubes, perfect depth | 5 of 5 found, no false detections, 2-4 mm |
| Cubes, `--depth-noise 0.005` | 5 of 5 found, no false detections, 8-12 mm; length over-estimated by 1-2 cm |

**Limits.** At 640x360 the head camera cannot resolve the 10 cm markers, so sensing renders at
1920x1080. Cubes touching each other merge into one object; anything within 3 cm of the robot is
removed with it; a cube hidden from the camera is kept only if it was seen earlier. The depth
noise model is per pixel; real stereo error is patchier, so expect worse on hardware.

**Sense, then wipe.** `--sense-table --wipe` (or `--trajectory FILE`) plans the keep-out, the wiping
lap and the recommended base trajectory from `sensed_table.yaml` once sensing is done, and plays it
with the trajectory's options. Use `--trajectory configs/trajectories/wipe_lap_elbow_down.yaml`: it has
the stiff, damped base and holds the right elbow 50-55 degrees from straight down (after sensing; in sim).
`wipe_lap.yaml` has the same base settings but no arm rest pose, so the elbow swings up to horizontal
on every stroke, and plain `--wipe` also keeps the lap's default 3 s strokes and no base damping
(`docs/TRAJECTORIES.md`). With `--detect-objects`, sensing keeps running during the lap so cubes are
tracked while wiping; the table estimate is frozen at the one the plan used. Headless, use
`scripts/run_trajectory.py --wipe zigzag --table --sense-table` (no cube detection there). Details and
results are in `docs/BASE_REFERENCE.md`.

**Picking up an object in the path** (`--pick-obstacles`, `src/hexfellow_deploy/wiping/pickup.py`). Every
0.5 s, each well-tracked object is checked against the planned right-pad path (90 s ahead): if the pad
would pass within 9 cm of it, it is in the way. The lap always moves toward the robot's left, so the object
is on the left hand's side. The pickup is timed with the lap's planned base trajectory so that the hand
reaches the object when it is about straight ahead of the base: the base sits at the table keep-out,
turned toward the travel direction, which swings the left shoulder back, so straight ahead is the
shortest reach, and the right pad is still ~30 cm away. If there is not enough time, the lap pauses until
the object is lifted. The left hand then: moves above the object with the gripper open (jaws across the
object's faces, tool tilted 40 degrees away from the robot for reach, like the wiping pad), descends to
3.2 cm above the sensed table, closes, checks the gripper's measured state, lifts 12 cm, checks with the
camera that the object is no longer on the table, and stows it 25 cm above the table on its left, held
relative to the base. A miss (gripper fully closed, or the object still on the table) opens, backs off,
returns the hand and leaves that object alone. Only the robot's own data is used: tracked objects, the
sensed table, the planned trajectory and base reference, the controller's base estimate and the gripper
state. In sim (one long side, `wipe_lap_elbow_down.yaml`): the cube is lifted 20 s before the pad
arrives, held to the end, the pad wipes where it stood, a cube outside the band is left alone, no IK
faults, right hand within 2.3 mm. Not done yet: putting the object back (after the pad passes, the spot
is to the right of the right hand, so the left arm would have to cross it), more than one object per run
(the first is held for the rest of the run), corners, and self-collision (still off in the IK).
`--wipe` (3 s strokes, no base damping) is untested with picking; use the elbow-down lap.

## 1. Robot model (URDF)

`robot_resources/urdf/`

| File | What it is |
| --- | --- |
| `maver_x4_asm_asm.urdf` | Maver X4 as delivered: base, lift, two 7-DoF arms, no grippers |
| `maver_x4_gp80.urdf` | + a GP80 gripper on each arm |
| `maver_x4_gp80_zed.urdf`, `maver_x4_gp80_zed_<N>deg.urdf` | + the ZED 2i head camera at a pitch of N deg (32/40/42/55) |
| `vendor/hexfellow_gp80/xpkg_urdf_gp80.urdf` | the vendor's GP80 description |

Meshes are in `robot_resources/urdf/meshes/`. Notes:

* The GP80 is a **single rigid body** (`robot_base`, `robot2_base`); the URDF has no finger
  joints. The grippers are driven open/closed by the gripper controller (section 3).
* The URDF has **no TCP frame**: the IK adds it at load time from `tcp_offset_m` in the robot
  model config (`src/hexfellow_deploy/robotics/control/robot_model.py`).
* The default runtime config `configs/hardware/desktop.yaml` uses
  `maver_x4_gp80_zed_40deg.urdf`.

## Hardware specifications

Manufacturer values for the Maver X4. Joints are numbered 1-7 from the shoulder to the wrist.

**Arm joints**

| Joints | Max speed | Peak torque | Continuous torque | MIT kp | MIT kd |
| --- | --- | --- | --- | --- | --- |
| 1-2 | 6 rad/s | 52 Nm | 20 Nm | 250 | 10 |
| 3-4 | 6 rad/s | 28 Nm | 9 Nm | 200 | 5.0 |
| 5-7 | 12.56 rad/s | 6.8 Nm | 3 Nm | 150 | 2.5 |

The MIT kp/kd values are the manufacturer's recommendation with a GP80 gripper as the end
effector. Control the gripper itself through the gripper position-control interface
(`docs/GRIPPER_CONTROL.md`), not through MIT arm commands.

**Lift**: max speed 0.24 m/s, rated payload 25 kg.

**Chassis (base)**: max speed 2.9 m/s.

These are hardware ceilings. The deployment configs here run well below some of them (for example
the lab config limits the lift to 0.025 m/s and the base to 0.4 m/s).

## 2. IK

Differential IK with [Pink](https://github.com/stephane-caron/pink) on Pinocchio, solved as a
QP each control tick, with joint, velocity, acceleration, jerk, effort and self-collision
constraints. Default profile: `x7-gp80-general-trajectory-sim-v2` at 100 Hz (2.0 m/s,
4.0 rad/s target limits). **That profile has self-collision disabled, a fixed base and a
locked lift.** Whole-body control uses a different adapter and profiles; see
[known issues](docs/KNOWN_ISSUES.md).

| Where | What |
| --- | --- |
| `src/hexfellow_deploy/robotics/control/ik_core.py` | the IK controller (entry point) |
| `.../control/qp_pipeline.py`, `posture.py`, `posture_policy.py` | QP tasks and posture regularisation |
| `.../control/self_collision.py`, `collision_kernel.cpp` | self-collision checks (native C++ kernel) |
| `.../control/motion_profile.py`, `target_timing.py` | target trajectories and timing |
| `configs/controller/` | controller profiles (`x7_general_trajectory_sim.yaml`, `umi_pink*.yaml`, ...) |
| `docs/GENERAL_IK.md`, `docs/IK_BENCHMARK.md` | design notes and benchmarks |

## 3. Control stack

```
policy / operator request (paired left/right TCP poses, grippers, base velocity)
  -> IK (PinkIK, above)            joint references
  -> MIT command                   position/velocity/torque + gains per joint
  -> backend process               validation, ownership, command health
  -> device adapter                MuJoCo simulator  |  Hexfellow SDK (real robot)
  <- feedback (encoders, camera)   checked for freshness, order and consistency
```

| Where | What |
| --- | --- |
| `src/hexfellow_deploy/robotics/control/` | MIT commands (`mit.py`, `mit_command.py`), limits (`command_limits.py`), following error, feedback policy, faults |
| `src/hexfellow_deploy/robotics/hardware/` | real robot: SDK endpoint (`hexfellow_endpoint.py`, `x7.py`), whole-body mapping (`whole_body.py`), realtime loop, sessions |
| `src/hexfellow_deploy/backend.py`, `native.py`, `actuation.py`, `control_topics.py` | the process/topic runtime between controller and devices |
| `src/hexfellow_deploy/sim/` | MuJoCo scene builder, sensors, simulated transport |
| `src/hexfellow_deploy/gripper_sdk.py`, `gripper_contract.py` | GP80 open/close control (`docs/GRIPPER_CONTROL.md`) |
| `configs/hardware/`, `configs/robot/`, `configs/scenes/` | runtime, robot and scene configs |
| `docs/ARCHITECTURE.md` | architecture and ownership rules |

## 4. Interactive simulator IK

A MuJoCo window with draggable red TCP targets; the arms follow through the same IK and
control path as the real robot (no policy, no API calls, no hardware):

![Interactive IK in simulation](docs/media/interactive_ik.gif)

*A scripted drag through the same request path as the mouse (red spheres: targets): both
hands up to a work pose, a 6 cm circle, a 30° rotation, both arms together and a fast 10 cm
flick. While a target moves the TCP lags it by up to ~3 cm and settles within ~3-5 mm; at
the end both targets are just beyond reach and the arms hold steadily ~28 mm short.*

To open the window:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/hexfellow-deploy \
  --interactive-ik --no-camera \
  --output "runs/interactive_ik_$(date +%Y%m%d_%H%M%S)"
```

* **Double-click** a red sphere to select the left or right TCP.
* **Ctrl + right-drag** translates it, **Ctrl + left-drag** rotates it.
* **Space** or **R**: hold and reset the handles to the measured TCP poses.
* **Q** or close the window to quit.
* A web dashboard runs at <http://127.0.0.1:8765/>.
* `runs/<name>/interactive.jsonl` records the input, `control.jsonl` the measured and reference motion.

Code: `src/hexfellow_deploy/interactive.py`.

## Real robot

The same mouse dragging on the real robot is `src/hexfellow_deploy/hardware_interactive.py`,
documented in [docs/HARDWARE_INTERACTIVE_IK.md](docs/HARDWARE_INTERACTIVE_IK.md).
`configs/hardware/lab_robot/` is the lab robot's deployment config (robot addresses, grippers,
mapping, research binding). Every path in it points inside this repository, so it works from
a fresh clone on any Ubuntu computer.

One-time setup on your computer (after `./scripts/setup_sim.sh`):

```bash
uv pip install --python .venv/bin/python --no-build-isolation -e '.[hardware]'   # robot SDK
```

Connect your computer to the robot with an Ethernet cable, then find the name of that wired
interface (`ip -br link`, e.g. `enp3s0`, `eno1`, `enx...` for a USB adapter) and export it.
The robot uses IPv6 link-local addresses, which need this interface name:

```bash
export HEXFELLOW_NET_INTERFACE=enp3s0      # your wired interface
```

```bash
# 1. File-only check, opens no devices; must print "passed": true
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m hexfellow_deploy.cli \
  --interactive-ik --no-camera --preflight \
  --set deployment_config=configs/hardware/lab_robot/desktop.yaml \
  --set timing.control_period_s=0.01 \
  --output "runs/preflight_$(date +%Y%m%d_%H%M%S)"

# 2. Real robot: motion area clear, someone at the physical E-stop
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m hexfellow_deploy.cli \
  --interactive-ik --no-camera --execute --confirm-onsite-ready \
  --set deployment_config=configs/hardware/lab_robot/desktop.yaml \
  --set timing.control_period_s=0.01 \
  --output "runs/interactive_real_$(date +%Y%m%d_%H%M%S)"
```

The research binding (`configs/hardware/lab_robot/research_release.json`) hashes the robot
source and config files. Editing any of them makes preflight fail with "source binding
mismatch"; that is intended. Do not edit the binding or disable the check to get past it.
Simulation results do not qualify hardware safety.

## Tests

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest tests -q
```

## Licenses

Source lineage and preserved license terms: [NOTICE.md](NOTICE.md), `licenses/`.
