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
| Profile (default): v2 plus a base dead zone, see Tuning | `robot_resources/config/control/motion_profiles/x7-gp80-whole-body-sim-v3.yaml` |
| Profile v2: v1 with slower target limits | `.../x7-gp80-whole-body-sim-v2.yaml` |
| Profile v1, kept for comparison: default GP80 profile with the base enabled, base capped at 0.4 m/s and 0.5 rad/s | `.../x7-gp80-whole-body-sim-v1.yaml` |
| Schema 24 = schema 23 + base coordinates | `robotics/control/motion_profile.py` |
| Simulated wheel odometry | `sim/odometry.py`, read with `SimulationPlant.read_odometry()` |
| Whole-body adapter | `control/whole_body_ik.py`, config `configs/controller/whole_body_sim.yaml` (v3, 1.2 rad/s arm cap) |
| Combined base speed cap for schema 24 | `robotics/control/ik_core.py` (existing `PlanarResultantVelocityLimit`) |
| Viewer and self-test | `scripts/mac_interactive_ik.py --whole-body` |
| Tests | `tests/test_whole_body.py` |

Rules this keeps:
- **No simulator truth in control.** The base pose reaches the controller only through odometry, in the same
  convention as the hardware endpoint (`robotics/hardware/hexfellow_endpoint.py`): pose relative to startup,
  unwrapped yaw, body velocity. Simulator truth is used only to score errors in the self-test and the viewer text.
- **The policy sensor packet is unchanged.** Odometry is a separate channel.
- **The fixed-base path is unchanged.** `UMIPinkIK` still rejects base-enabled profiles, and the default Mac
  self-test gives the same result as before.

When the base moves (v3): it stays parked (anchor cost 6000) until the allocator engages it, then the anchor
cost drops to about 4.5 and the anchor follows at up to 0.3 m/s. It engages when any of these holds:
- both hands have moved together more than 7 cm from where they started (`base_enter_distance_m`; it
  releases below 3 cm, `base_exit_distance_m`);
- the hands' shared turn exceeds 0.25 rad, about 14° (`common_yaw_enter_rad`);
- an arm is more than 0.23 rad from its preferred posture (`posture_assist_enter_rad`), near a singularity,
  or has a joint near its limit.

In practice, linked drags up to about 10 cm move only the arms; one hand far on its own, a 15° shared turn
or a 20 cm+ shared drag brings the base in.

On an IK fault the arms hold their last good reference and the base is commanded to zero velocity.
The fault message names the arm joint and the two hard limits that contradicted, e.g.
`right arm joint 3: JerkLimit needs >= 2.16 but JerkEffortPreviewLimit allows <= 2.11`.
In simulation the base stops instantly; on hardware this needs a deceleration ramp (see "Not done").

## Self-test results (ideal odometry)

Both targets move together; each move takes 6 s and then holds 3 s. Errors are from simulator truth.

| Move | Peak hand error | Final hand error | Base |
|---|---|---|---|
| 1 m forward | 4.6 mm | 0.5 mm | 0.87 m |
| 1 m back | 5.2 mm | 0.3 mm | 1.03 m |
| 1 m sideways | 5.3 mm | 0.5 mm | 0.96 m |
| 90° turn about the base | 9.8 mm | 0.7 mm | turned 71° |

No faults (v3). The arms take whatever the base does not. (With v1, peaks were 2.8–9.5 mm: the slower target
limits since v2 make the hands lag a fast drag slightly more.)

## Tuning: faults and base behaviour

**Why the solver faulted (v1).** Scripted linked drags reproduced the viewer's `NoSolutionFound` faults (17 in
180 moves). Each was two hard limits contradicting on one arm joint moving fast: the jerk limit against the
effort preview (the joint can't brake within its torque headroom), or the stop-before-joint-limit rule against
the acceleration or jerk limit. Targets could move at 2 m/s while the base is capped at 0.4 m/s, so the arms
absorbed fast drags at up to 2.3 rad/s, then the base lurched to catch up.

**The knobs** (80 scripted random linked drags each, plus 1 m and 60° step tests; simulation, one run each):

| Knob | Where | Faults / 80 drags | Base behaviour |
|---|---|---|---|
| v1 settings | | 16–22 | Clean steps; 2.1 base reversals per metre in drags |
| Target limits 2 → 1 m/s (and 12 → 4 m/s², 240 → 60 m/s³; 4 → 1.5 rad/s, 20 → 8 rad/s², 320 → 100 rad/s³) with tracking bandwidth 16 → 8 s⁻¹ | profile `target_limits`, `controller_tuning.target_tracking_bandwidth_s_inv` | 4 | Overshoot ≤ 2 mm |
| Arm runtime cap 1.2 rad/s | adapter `arm_velocity_limit_rad_s` | 8 | Overshoot ≤ 8 mm |
| **Both (v2 default)** | | **1–2** | Overshoot ≤ 7–10 mm; 0.8 reversals per metre |
| Base takes more of the shared motion (`base_common_translation_share` 0.22 → 0.6) | allocator | 13 alone, 4 with slower targets | Little change |
| Gentler base acceleration and jerk | `body_limits` | **40** | Much worse: arms absorb even more |
| Target limits 0.5 m/s without lowering the bandwidth | profile | 0 | **Broken:** a fast drag stalls; the smoother can't track |

Lower target limits and the tracking bandwidth must change together. The arm cap can add a
"measured overspeed" fault if a joint is already faster than the cap; seen with the cap alone, not with v2.

**Combined base speed.** v1 capped x and y separately, so diagonal motion reached 0.51 m/s. Schema-24
profiles now use the core's existing 16-gon resultant limit, so the combined speed stays at 0.36 m/s
(0.4 m/s × the 0.9 reference fraction). Overspeed recovery is unchanged.

**Base dead zone (v3).** In v1 and v2 almost any drag moved the base, for three reasons: (1) every tick
the allocator shifted the base anchor by a constant share of the hands' shared motion (22% of translation,
12.5% of turn), engaged or not, so a 5 cm linked drag moved the base 11 mm; (2) the engagement thresholds
above; (3) the parked-base cost of 120 is in metres while hand errors are normalised by 5 mm, so the solver
gave up base position cheaply to keep the arms near their preferred posture. v3 sets both shares to 0 and
the parked cost to 6000. Linked drags, base travel, v2 → v3: 5 cm 11 → 0 mm; 10 cm 0.5 → 2 mm;
20 cm 49 → 31 mm; 40 cm 292 → 251 mm; right hand alone 15 cm 52 → 28 mm. Random-drag faults 1 → 2 per 80
(within run-to-run spread); step-test overshoot 3–7 mm → 0. A shared turn of about 15° still engages the
base, because it crosses `common_yaw_enter_rad`.

**Oscillation.** Not reproduced in clean step tests. Likely sources and their knobs: the base engaging and
releasing near its threshold (`base_enter_distance_m` 0.07, `base_exit_distance_m` 0.03, `release_dwell_s`);
fault stops and resets; per-axis saturation (now fixed). Base direction reversals per metre of travel in
random drags fell from 2.1 to 0.8 with v2, but that measure includes legitimate direction changes.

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
