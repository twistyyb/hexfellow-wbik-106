# Following a general hand trajectory

Status: simulation only, on branch `bryan/trajectory` (main plus Eva's keep-out and base reference).
Verified on one Apple Silicon Mac on 2026-11-11.

The whole-body IK follows a hand trajectory given as pose, velocity and acceleration over time. A
trajectory comes from a YAML file of timed segments or from a Python function (Liam's `wipe_lap` is one).
The viewer plays it live; a headless runner saves metrics and a plot.

## Run it

```bash
# Viewer (mjpython on macOS). 8 pauses/resumes the trajectory; other controls as before.
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --trajectory configs/trajectories/moving_circle.yaml
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --trajectory configs/trajectories/wipe_lap.yaml --speed 3

# Headless: result.json, trace.npz and plot.png in runs/traj_<name>_<time>/
.venv/bin/python scripts/run_trajectory.py configs/trajectories/moving_circle.yaml
.venv/bin/python scripts/run_trajectory.py configs/trajectories/wipe_lap.yaml --table
.venv/bin/python scripts/run_trajectory.py --wipe zigzag --sides 1 --table --free-pad-roll
```

`--wipe PATTERN` (viewer and runner) is the same as a `source: wipe_lap` file with default options and a
10 s lead-in; `configs/trajectories/wipe_lap.yaml` is the tuned version (slower strokes, stiffer base).
In the viewer, the orange line is the right hand's target path for the next 6 s and the blue line is
where the right pad actually went. The on-screen text shows trajectory time and the active options.

**Other tables:** `--table FILE` takes any table description; every part (scene, keep-out, path, base
reference, coverage) reads it. Change `size_m`, the marker corners, and the center `x = 0.6 + depth/2`
so the near edge stays 0.6 m out; otherwise the base starts inside the keep-out.
`configs/scenes/wipe_table_square.yaml` is a 1 x 1 m example. Tuned lap on it: no faults, 4.5 mm peak,
1.4 mm RMS, 84.8% coverage (the middle is out of reach), base 3 cm outside the keep-out at closest.

## Writing a trajectory

```yaml
name: moving_circle
frame: start            # 'to' positions relative to each hand's start; 'world' = absolute (odometry frame)
hands:
  right:
    - {type: hold, duration: 1.0}
    - {type: line, by: [0.0, 0.0, -0.10], duration: 2.0}                     # or to: [x, y, z]
    - {type: circle, radius: 0.06, normal: [0, 0, 1], turns: 8, duration: 24.0, ramp: 1.5, drift: [1.2, 0, 0]}
    - {type: line, to: [0.0, 0.0, 0.0], duration: 12.0, rotate: {axis: [0, 0, 1], angle_deg: 0}}
  left: hold             # or a segment list, or {follow: right}
options: {idle_arm: hold_in_base}
```

| Segment | Parameters | Motion |
|---|---|---|
| `hold` | `duration` | Stays put |
| `line` | `to` or `by`, `duration`, optional `rotate: {axis, angle_deg}` (world axis) | Straight line, quintic in time |
| `circle` | `radius`, `duration`, `turns`, `normal`, `toward` (center direction), `ramp` (s), `drift` (m) | Circles from the current point, speeding up and down over `ramp`; `drift` moves the whole circle over the segment |

Every segment starts and ends at rest, so segments join with continuous velocity and acceleration.
Derivatives are analytic. `{follow: right}` keeps the left hand rigidly at its starting offset from the
right. Examples: `configs/trajectories/` (`segment_examples.yaml` shows every type).

From Python, any `pose(t) -> {side: (position, rotation)}` becomes a trajectory with
`FunctionTrajectory(pose, duration)` (central differences). `trajectory_from_spec` and `load_trajectory`
build one from a document or file; `source: wipe_lap` with `wipe_lap: {...}` arguments wraps Liam's lap.

## How it reaches the IK

Each tick `TrajectoryPlayback` (in `scripts/mac_interactive_ik.py`) samples the trajectory, applies the
options (`trajectory/follow.py`), sets the hand targets, and passes the velocities and accelerations to
`WholeBodyPinkIK.track()` as pad-centre body twists, which the IK uses as feedforward. It also sets the
soft base reference each tick. Nothing here reads simulator truth; the runner uses it only to score.

## Options

Set them under `options:` in the file, or override on the command line. Defaults are in
`trajectory/options.py`; the example files carry the tuned values.

| Option (flag) | Default | What it does |
|---|---|---|
| `feedforward` (`--[no-]feedforward`) | on | Sends the trajectory's velocity and acceleration with each pose |
| `base_reference` (`--[no-]base-reference`) | on | Soft base reference: Eva's recommended trajectory for wiping laps, otherwise one computed from the hand path (`trajectory/base_reference.py`) |
| `base_reference_cost`, `base_reference_yaw_cost` (`--reference-costs P Y`) | 200, 50 | How strongly the base follows the reference |
| `base_reference_window_s` (`--reference-window`) | 3 s | Hand-path reference: averaging window, so circles and strokes are left to the arm |
| `base_reference_lead_s` (`--reference-lead`) | 0 s | Hand-path reference: evaluate it this far ahead |
| `base_reference_sideways_from_s` | 0 s | With sideways only: hold forward position and heading from this time on |
| `base_reference_sideways_only` | off | Hand-path reference keeps the start's forward position and heading; the base only slides sideways along the edge and the arm does the reaching |
| `base_damping_linear`, `base_damping_yaw` (`--base-damping L Y`) | 0, 0 | Cost on base speed and yaw rate (`PinkIKCore.set_base_damping`) |
| `idle_arm` (`--idle-arm`) | `trajectory` | `hold_in_base`: the left hand stays where it is relative to the base, so its joints stay still |
| `free_pad_roll` (`--[no-]free-pad-roll`) | off | Lowers the cost on the right pad's rotation about its own axis to `pad_roll_cost` (`PinkIKCore.set_free_tool_roll`) |
| `pad_roll_cost` (`--pad-roll-cost`) | 0.5 | With `free_pad_roll`; the normal orientation cost is 2.1 |
| `arm_speed_cap_rad_s` (`--arm-speed-cap`) | adapter's 1.2 | Arm joint speed cap for this trajectory only (the controller is built with it); narrows, never widens, the profile limits |
| `arm_posture_scale` (`--arm-posture-scale`) | 1 | Multiplies the arms' pull toward their rest pose, acting only where the hands stay put (the elbow swivel) |
| `right_arm_rest_rad` | profile's | Right arm rest pose (7 joint angles). The profile's has the elbow out past horizontal, so on a lap the elbow flips up on most strokes. `wipe_lap_elbow_down.yaml` sets an elbow-down pose with scale 5: elbow 65-75° from straight down all lap, 240 s, no faults, 98.4% coverage, 14 / 2.4 mm. Fully down is out of reach with a 30° pad tilt: the wrist hits its limits |
| `delay_compensation` (`--[no-]delay-compensation`) | off | Predicts the base pose over the odometry delay from commanded base velocity (`control/base_estimate.py`) |
| `assumed_odometry_delay_s` (`--assumed-delay`) | none | With delay compensation, use this delay instead of the reports' timestamps (for hardware) |

## Results (simulation, one run each)

**Moving circle** (`moving_circle.yaml`: 6 cm circles drifting 1.2 m forward, then back), right hand:

| Setting | Peak / RMS error | Final | Faults |
|---|---|---|---|
| No base reference | 58 / 23 mm | 3.2 mm | 0 |
| Hand-path base reference, 3 s window (default) | 7.4 / 2.6 mm | 0.3 mm | 0 |
| Same, 1 s lead | 14 / 3.7 mm | 0.4 mm | 0 |
| Same, 6 s window and 1 s lead | 23 / 6.1 mm | 0.2 mm | 0 |
| No base reference, feedforward off | 60 / 24 mm | 3.3 mm | 0 |

Without a reference the base stays parked (the v3 dead zone) until the arm strains, then lurches once per
circle; each lurch is a 30 mm error spike. The reference lets the base move steadily ahead of the hand.

**One long side of the zigzag wipe** (`--wipe zigzag --sides 1 --table`):

| Setting | Peak / RMS | Coverage | Base path | Base turning | Yaw reversals | Left arm swing |
|---|---|---|---|---|---|---|
| Defaults (feedforward, Eva's reference 200/50) | 16 / 6.7 mm | 60% | 3.7 m | 332° | 46 | 50° |
| Feedforward off | 30 / 18 mm | 64% | 4.9 m | 577° | 46 | 49° |
| Base reference off | 11 / 3.0 mm | 61% | 10.3 m | 745° | 47 | 71° |
| Base damping 200 / 50 | 13 / 5.1 mm | 60% | 3.4 m | 259° | 43 | 56° |
| `idle_arm: hold_in_base` | 15 / 6.0 mm | 60% | 3.6 m | 329° | 65 | 5.5° |
| Reference yaw cost 500 | 19 / 7.5 mm | 60% | 3.9 m | 30° | 0 | — |
| Yaw cost 500 + damping 200 / 500 | 15 / 5.7 mm | 60% | 3.5 m | 29° | 0 | — |
| Damping 200 / 500 alone, or 500+ | fault | — | — | — | — | — |

The base's yaw oscillation (it re-turns on every stroke) comes from the weak yaw pull toward the
reference; a yaw cost of 500 removes it. Heavy damping alone makes the base lag so far that the arms overrun
their limits and the solver faults.

**Full lap, four sides with corners** (`wipe_lap.yaml` tuned options vs plain defaults):

| Setting | Fault | Coverage | Peak / RMS | Base path | Base turning | Yaw reversals | Left arm swing |
|---|---|---|---|---|---|---|---|
| Plain defaults | none | 98.5% | 29 / 7.8 mm | 11.0 m | 1096° | 118 | 50° |
| Tuned (`wipe_lap.yaml`) | none | 98.5% | 36 / 7.6 mm | 10.6 m | 304° | 1 | 5° |
| Tuned + free pad roll, cost 0.5 or 1.0 | none | 98.5% | 36 / 7.6 mm | 10.6 m | 304° | 1 | — |
| Tuned + free pad roll, cost 0.2 | none | 98.5% | 46 / 7.7 mm | 10.6 m | 307° | 3 | — |
| Tuned + free pad roll, cost 0.05 or 0 | fault in 5 s | — | — | — | — | — | — |

Free pad roll gives no measured gain now: the wrist-roll fault it targeted went away when Eva matched the
sim scene's base yaw limits to the IK. With too little roll cost the wrist spins and overspeeds. An earlier
version that copied the IK's current roll into the target held the roll fixed in the world instead, and
faulted at the first corner.

**Odometry delay** (simulated), with and without `delay_compensation`:

| Run | No delay | 60 ms | 60 ms, compensated | 100 ms | 100 ms, compensated |
|---|---|---|---|---|---|
| Moving circle, peak / RMS | 7.4 / 2.6 mm | 12.7 / 5.6 mm | 7.4 / 2.6 mm | 19.9 / 8.5 mm | 7.4 / 2.6 mm |
| One wipe side, peak / RMS | — | 20.2 / 8.4 mm | 19.5 / 7.5 mm | 33.4 / 10.3 mm | 19.4 / 7.5 mm |

In simulation the estimator uses the reports' exact timestamps. On the robot, measure the delay and set
`assumed_odometry_delay_s` if the timestamps aren't reliable.

## Base ripple while wiping: is base motion needed?

With 3 s strokes the base moved in and out with every stroke (velocity ripple 0.035 m/s RMS against
its reference, up to 3 cm off it). Making the base stiffer (reference cost 1000-10000, or damping
1000-3000) faulted in 6 of 7 runs: a right wrist joint ran out of speed, acceleration or torque headroom.

**Kinematic check with the base pinned** to Eva's recommended trajectory (first long side, right arm
solved alone by damped least squares; rerun with `scripts/pinned_base_study.py`):

| Base pinned at / strokes | Reachable | Fastest joint needed | Closest joint limit |
|---|---|---|---|
| 0.62 m out (default), 3 s strokes, 30° tilt | 100% | elbow j4 1.63 rad/s, over the 1.2 cap | wrist roll j7 at its limit |
| 0.55 m out, 3 s | 100% | j4 1.63 rad/s | j7 1° |
| 0.70 m out, 3 s | 46% (misses up to 37 cm) | — | several at limits |
| 0.62 m out, 6 s strokes | 100% | j4 0.82 rad/s, under the cap | j7 at its limit |
| 0.62 m out, 3 s, 45° tilt | 99.6% | j3 3.3 rad/s | j7 at its limit |

So base motion on every stroke is **not needed for reach**. It is forced by:
1. **Arm speed:** 3 s strokes need the elbow at 1.63 rad/s; the adapter caps arm joints at 1.2 rad/s
   (chosen to keep hand dragging fault-free), so the solver borrows base motion for the rest.
2. **Wrist headroom:** the right wrist joints (j5-j7, ±0.79-0.87 rad, 6.8 Nm) carry the stroke's rotation
   and run out of acceleration and torque headroom first when the base is held stiff.

In the kinematic study the wrist roll (j7) sat at its limit, but freeing the pad roll changed nothing in
the closed-loop runs (ripple 0.035 either way), so it is not the binding constraint there.

Other constraints on the base: the keep-out (base origin at least 0.449 m from the table edge; the
reference stays 3 cm outside that), reach (at 0.70 m out the band's far edge is out of reach), base speed
0.4 m/s and 0.5 rad/s, and the reference itself (soft).

**Fixes, one side** (zigzag, stiffer base = reference cost 1000 and damping 1000/500):

| Setup | Ripple (m/s RMS) | Peak / RMS hand error | Base path | Time | Faults |
|---|---|---|---|---|---|
| 3 s strokes, previous tuned options | 0.035 | 15.3 / 5.9 mm | 3.55 m | 69 s | 0 |
| 3 s strokes, arm cap 1.8, stiffer base | 0.0035 | 6.5 / 2.9 mm | 2.67 m | 69 s | 0 |
| 6 s strokes, previous tuned options | 0.0033 | 3.2 / 1.5 mm | 2.68 m | 133 s | 0 |
| 6 s strokes, stiffer base | 0.0019 | 3.2 / 1.5 mm | 2.67 m | 133 s | 0 |
| Free pad roll, 3 s strokes | 0.035 | 15.3 / 5.9 mm | 3.55 m | 69 s | 0 |

**Full lap:**

| Setup | Faults | Coverage | Ripple | Peak / RMS | Base path | Peak base speed | Time |
|---|---|---|---|---|---|---|---|
| Previous tuned (3 s strokes, 4 s lead-in) | none | 98.5% | 0.035 | 36 / 7.6 mm | 10.6 m | 0.36 m/s | 193 s |
| **6 s strokes, stiffer base, 10 s lead-in (`wipe_lap.yaml`)** | none | 98.5% | 0.0034 | 12.4 / 1.8 mm | 8.1 m | 0.17 m/s | 357 s |
| 3 s strokes, arm cap 1.8, stiffer base, 10 s lead-in | at 94 s, first short side (wrist j6) | — | — | — | — | — | — |
| 3 s strokes, arm cap 1.8, previous tuned base, 10 s lead-in | at 94 s, first short side (wrist j7) | — | — | — | — | — | — |

The slower lap is the default: ten times less ripple, four times less RMS hand error, and no faults, at
nearly twice the time. Faster wiping with a raised arm cap works on a long side but runs out of wrist
headroom on the short side.

## Start of a wipe

The lead-in moves the hand (and Eva's base reference, with the same timing) about 0.7 m to the first
stroke. With `wipe_lap`'s 4 s it peaked at 0.36 m/s; 8 s gives 0.21 m/s, 12 s 0.14 m/s. `--wipe` and
`wipe_lap.yaml` now use 10 s (0.17 m/s on the full lap). Set `lead_in_s` under `wipe_lap:` to change it.

## Known limits

- Peak hand error on the default lap is 12.4 mm, partway round the first corner (about 145 s in).
- The kinematic pinned-base check is offline and ignores torque; its joint speeds are for the reference
  pose, not the closed loop.
- The viewer's drawn paths were checked to run, not inspected in a screenshot.
