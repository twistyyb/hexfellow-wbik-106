# Whole-body IK: base moving with the arms

Status: works in simulation on the GP80 stack, with the draggable Mac viewer and a headless self-test.
Not run on hardware. The lift is locked. Verified on one Apple Silicon Mac on 2026-11-06.

## Try it

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/mac_interactive_ik.py --whole-body --headless 0
```

The viewer works as before (double-click a red sphere, Ctrl+right-drag to move, Ctrl+left-drag to rotate,
R to reset). With `--whole-body` the two targets are linked by default: dragging one moves both rigidly,
so you can carry the pair; press 9 to drag them independently (or start with `--no-linked`).
Small drags move only the arms. Drag the pair well out of reach and the base drives; the camera follows.
To see the base move: the floor has a 0.5 m grid with posts every metre (gold at the origin), a gold disc
and arrow mark the start pose, a green arrow shows the base heading, and the base's path is drawn in green.
The on-screen text shows the odometry pose and the base command.

## How it works

```
dragged targets (world) -> odometry frame (the base pose at startup)
  -> WholeBodyPinkIK (control/whole_body_ik.py)
       state = [odometry x, y, yaw, lift (locked), 14 arm joints]
       same smoother + QP as the fixed-base controller, 18 coordinates
       the whole-body allocator decides how much the base helps (docs: anchor costs below)
  -> arm MIT command (as before) + base velocity [vx, vy, wz] in the body frame
  -> SimulationPlant drives arms and base
  <- encoders (as before) + simulated wheel odometry (separate channel)
```

| Piece | File |
|---|---|
| Profile: default GP80 profile with the base enabled, base capped at 0.4 m/s and 0.5 rad/s | `robot_resources/config/control/motion_profiles/x7-gp80-whole-body-sim-v1.yaml` |
| Schema 24 = schema 23 + base coordinates | `robotics/control/motion_profile.py` |
| Simulated wheel odometry | `sim/odometry.py`, read with `SimulationPlant.read_odometry()` |
| Whole-body adapter | `control/whole_body_ik.py`, config `configs/controller/whole_body_sim.yaml` |
| Viewer and self-test | `scripts/mac_interactive_ik.py --whole-body` |
| Tests | `tests/test_whole_body.py` |

Rules this keeps:
- **No simulator truth in control.** The base pose reaches the controller only through odometry, in the same
  convention as the hardware endpoint (`robotics/hardware/hexfellow_endpoint.py`): pose relative to startup,
  unwrapped yaw, body velocity. Simulator truth is used only to score errors in the self-test and the viewer text.
- **The policy sensor packet is unchanged.** Odometry is a separate channel.
- **The fixed-base path is unchanged.** `UMIPinkIK` still rejects base-enabled profiles, and the default Mac
  self-test gives the same result as before.

When the base moves: the allocator keeps it parked (anchor cost 120) until both hands move together, an arm
nears a joint limit or singularity, or hand error persists; then the anchor cost drops (about 4.5) and the
anchor follows at up to 0.3 m/s. These are the default profile's allocator values, not retuned for this.

On an IK fault the arms hold their last good reference and the base is commanded to zero velocity.
In simulation the base stops instantly; on hardware this needs a deceleration ramp (see "Not done").

## Self-test results (ideal odometry)

Both targets move together; each move takes 6 s and then holds 3 s. Errors are from simulator truth.

| Move | Peak hand error | Final hand error | Base |
|---|---|---|---|
| 1 m forward | 2.8 mm | 0.5 mm | 0.90 m |
| 1 m back | 3.3 mm | 0.3 mm | 1.02 m |
| 1 m sideways | 3.4 mm | 0.5 mm | 0.96 m |
| 90° turn about the base | 9.5 mm | 0.4 mm | turned 71° |

No faults. The arms take whatever the base does not.

## Odometry settings

All default to ideal. Each is meant to be replaced by a value measured on the robot.

| Option | Meaning |
|---|---|
| `--odom-delay S` | Report latency |
| `--odom-rate HZ` | Report rate (0 = every physics step) |
| `--odom-xy-scale K` | Distance scale error, e.g. 1.02 reads 2% long; accumulates as drift |
| `--odom-yaw-scale K` | Heading scale error |
| `--odom-xy-noise M`, `--odom-yaw-noise RAD` | White noise on each report |

What they do in the same self-test (one run each, no compensation yet):

| Setting | Peak hand error | Final hand error | Notes |
|---|---|---|---|
| Ideal | 3–10 mm | under 0.5 mm | |
| 60 ms delay | 24–29 mm | under 0.5 mm | settles once the base stops |
| 2% distance scale | 19–23 mm | 17–19 mm | final error equals odometry drift |
| 50 Hz + 5 mm noise | 37–100 mm | 4–6 mm | base yaws up to 45° off; needs filtering |

The adapter rejects odometry older than 0.1 s as a fault. `WholeBodyPinkIK(base_estimate=...)` is the hook
for a delay-compensating, filtering estimator; the default passes the latest report through.

## Not done yet

- **Lift (next to build).** The lift is hard-locked, as in the fixed-base controller. Allowing it means
  unlocking it in the adapter (`LOCKED_JOINTS`), giving it a speed limit, and checking the lift servo model:
  the one real-lift log shows slow motion against a 25 mm/s reference
  (`evidence/20261005_firmware_timeout/`), so its behaviour needs characterising first. The allocator already
  has lift costs and thresholds (`lift_*` in the profile).
- **Odometry compensation:** a `base_estimate` that predicts forward over the delay and filters noise, plus a
  sweep of delay × drift × noise before and after.
- **Measured odometry values:** delay, rate and drift come from the robot. Plan for the first hardware day:
  step a base velocity on the gantry and time the odometry response; drive 1–2 m and turn 360° against a
  tape measure.
- **Self-collision** for the GP80 (off here, as in the default profile).
- **Planner base reference:** let a planner set the base anchor and its weight.
- **Base deceleration and tipping:** base limits are placeholders; on hardware, stop with a ramp, test on the gantry.
- **Linux runtime** (`hexfellow-deploy --interactive-ik`) and hardware command path (`set_vehicle_speed`).
