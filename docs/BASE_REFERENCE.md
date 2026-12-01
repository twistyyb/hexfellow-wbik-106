# Base keep-out and recommended base trajectory

Week 1 task 1 (Eva), in sim only. Commits `c437178`, `adb81db` and `0b2c1a0` on `eva/collision-check`. Nothing here has run on the robot.

Labels follow `docs/KNOWN_ISSUES.md`: [ran] executed and observed, [code] read in code, not run.

## Summary
- **The table is a hard limit.** The whole-body IK keeps the base outside the table. The table is inflated by a 0.399 m circle covering the base footprint, plus a 0.05 m margin.
- **A recommended base trajectory guides the base around the table.** It is a soft reference, and the hand tasks still take priority.
- **Full lap results.** The base travels 13.6 m instead of 32.3 m, and coverage stays at 99.6%. There are no faults, and the base circle never comes closer than 53 mm to the table. [ran]
- **The third-corner fault came from the simulator.** Base yaw was capped at ±180° and 0.25 rad/s; the IK assumes unbounded yaw at 0.5 rad/s. With `--whole-body` the sim now matches the IK. [ran]

## What is implemented

### Keep-out geometry: `src/hexfellow_deploy/wiping/keepout.py`, `footprint.py`
- **The table model.** `TableKeepOut` is the table rectangle inflated by `radius + margin`, which gives a rectangle with rounded corners.
  - `clearance(xy)` is the signed distance from the base origin to that shape.
  - `constraint(xy)` returns `(n, b)` with `n @ xy - b == clearance(xy)`. This is the half-plane the IK uses each tick.
- **The footprint radius.** `base_footprint_radius()` measures the radius from the robot's base geometry below table height: 0.399 m, set by the back corners of the 0.635 × 0.46 m base. The front edge is only 0.309 m from the origin.
- **The table description.** It comes from `configs/scenes/wipe_table.yaml`, never from simulator truth.

### Hard keep-out in the IK: `robotics/control/ik_core.py`
- **Turning it on.** `PinkIKCore.set_base_keepout(keepout)`, reached through `WholeBodyPinkIK(..., base_keepout=...)`.
- **What it adds each tick.** Two directional velocity rows, one at the measured base pose and one at the IK's own reference pose. They limit how fast the base can close on the keep-out line to a speed it can still stop from, given base acceleration and jerk limits and the reaction time.
- **Why the rows hold.** They join the measured-collision limits, so braking retries keep them.
- **The approximation.** The rows are a straight-line approximation of the rounded rectangle. They are exact at the current point and on the safe side elsewhere.
- **Reporting.** `core.last_base_keepout_clearance` and `adapter.report["base_keepout"]` report the result.

### Recommended base trajectory: `src/hexfellow_deploy/wiping/base_reference.py`
`base_reference(pose, start_xy_yaw, keepout, settings)` returns `reference(t) -> [x, y, yaw]` in the odometry frame for a `wipe_lap` path.

| Setting | Default | Meaning |
|---|---|---|
| `behind_m` | 0.62 | Base origin distance out from the stroke centre, away from the table |
| `ahead_m` | 0.25 | Distance along the direction of travel |
| `yaw_offset_rad` | 26° | Heading offset from facing the side squarely (what the IK chose by itself) |
| `min_clearance_m` | 0.03 | The reference is pushed out to at least this far beyond the keep-out line |

- **Sides.** The pose is fixed in the frame of the current stroke centre (the middle of the band the hand zigzags across). It doesn't follow the individual strokes.
- **Corners.** The pose swings around the table corner, interpolating angle and radius between the poses before and after. It turns the same way as the hand and never cuts across.
- **Lead-in.** The pose blends from the start pose with the same timing as the hands.
- **The keep-out clamp is what sets the distance on the sides.** At 0.62 m behind, the base origin would be 0.465 m from the table edge. That is inside the 0.449 + 0.03 m clamp, so the reference sits 0.479 m from the edge, which is 0.634 m from the stroke centre. [ran]
- **Wipe path addition.** `wipe_lap` gained `pose.stroke_frame(t)` (stroke centre, turn, lead-in fraction and corner details) and `pose.inward0`.

### How the IK follows it
- **The interface.** `WholeBodyPinkIK.set_base_reference(xy_yaw, position_cost=200, yaw_cost=50)`, called every tick. `None` turns it off.
- **Two mechanisms:**
  - A separate `FrameTask` on the base pulls it toward the reference whenever the allocator has the base engaged.
  - The allocator's base anchor target is moved to the reference, so a parked base also settles there.
- **What stays in charge.** Hard limits, the keep-out included, still apply.

### Simulator fix: `scripts/mac_interactive_ik.py`
With `--whole-body`, the scene's base x range is widened to ±9 m (it started at -1 m), and its yaw range to ±360°, and its yaw speed is raised from 0.25 rad/s to the IK's limit (0.5 rad/s). The shared scene YAML and the fixed-base benchmark are unchanged.

### Tools and options
```bash
.venv/bin/python scripts/wipe_run.py --sides 4                       # full lap, keep-out and reference on
.venv/bin/python scripts/wipe_run.py --sides 4 --no-base-reference   # IK alone
.venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --wipe --speed 3
```
- **`wipe_run.py` options:**
  - Reference: `--behind`, `--ahead`, `--reference-cost`, `--reference-yaw-cost`, `--no-base-reference`
  - Keep-out: `--keepout-margin`, `--no-keepout`
- **The viewer** takes `--no-base-reference`, `--keepout-margin` and `--no-keepout`.
- **`wipe_run.py` output:**
  - Coverage, hand error peak, RMS and final, base path length, minimum clearance
  - Reference deviation, mean and max, and the share of time on the reference (within 5 cm)

### Tests
- **`tests/test_keepout.py`:** geometry, plus the footprint radius on a MuJoCo box.
- **`tests/test_base_reference.py`:** start pose, speeds, offsets on a side, keep-out clearance all the way round, hand within reach, the corner swing and input checks.
- **`tests/test_whole_body.py`:**
  - the IK stops the base short of the table, and without the keep-out the base drives into it
  - the base follows a soft reference while the hands hold still

## Planning from the sensed table and the robot's position
Sim only. Nothing here has run on the robot.

- **The table comes from sensing.** `--sense-table --wipe` (viewer) or `run_trajectory.py --sense-table` (headless) first backs the robot off and senses the table from its ArUco markers (Varun's `wiping/table_sensing.py`). Then, from `sensed_table.yaml`:
  - the keep-out moves to the sensed table (`plan_around_table()` in `mac_interactive_ik.py` restarts the controller with it)
  - the wiping lap and the recommended base trajectory are built from the sensed pose, size and height
  - metrics (coverage, clearance, hand error) are still scored against the simulated table
- **The robot's position.** All three start from the base's odometry pose, never simulator truth:
  - `wipe_lap(..., base_xy_yaw=...)` starts on the side the base is outside of (`facing_side()`), not always the table's -x side, and turns the hands during the lead-in by the base's heading relative to that side.
  - `base_reference` starts at that pose.
  - With the base square in front of the near side (the nominal start), the lap is unchanged. A test checks this.
- **Lead-in fix.** The reference used to blend toward a target that was itself still moving with the hand, so the base covered about a² of the way while the hand covered a. From the nominal start nobody noticed. After a 0.85 m back-off the base trailed the hand by up to about 0.25 m and the arm ran out of reach. The base now blends straight to its first-stroke pose with the hand's timing.
- **Left arm.** `--wipe` now holds the left arm still relative to the base (`idle_arm: hold_in_base`, as `configs/trajectories/wipe_lap.yaml` already did). `wipe_lap`'s left target keeps the hand's starting depth, which puts it behind the base whenever the robot starts away from the first side.

### Results (one long side, zigzag, keep-out and reference on) [ran]
| Table, start | Sensing error | Fault | Coverage | Right hand peak / RMS | Base path | Closest to the keep-out line of the true table (margin 50 mm) |
|---|---|---|---|---|---|---|
| Nominal, no sensing | | none | 60.2% | 14 / 5.8 mm | 3.6 m | 20 mm |
| Nominal, sensed, 0.7 m back-off | 10.5 mm, 0.03°, 3.7 mm height | none | 61.1% | 20 / 7.6 mm | 4.2 m | 10 mm |
| Turned 90° to the robot's left, no sensing | | none | 59.6% | 33 / 8.1 mm | 3.6 m | 10 mm |
| Shifted and turned 20°, sensed, 0.5 m back-off | 11.4 mm, 0.06°, 3.3 mm height | none | 60.9% | 19 / 7.3 mm | 4.3 m | 10 mm |
| Shifted and turned 20°, sensed, 0.7 m back-off | 17.1 mm, 0.57°, 5.2 mm height | right wrist (joint 6) speed at the first stroke | 0.6% | | | |

Full laps (4 sides, about 200 s), same cases; top views in `docs/media/wipe_plan_top_views.png` and, for table sizes, `docs/media/wipe_plan_table_sizes.png`:

| Table, start | Fault | Coverage | Right hand peak / RMS | Base path |
|---|---|---|---|---|
| Nominal, no sensing | none | 98.5% | 28 / 7.1 mm | 10.7 m |
| Nominal, sensed, 0.7 m back-off | none | 98.2% | 32 / 9.8 mm | 11.7 m |
| Turned 90° to the robot's left, no sensing | none | 98.5% | 28 / 7.2 mm | 10.8 m |
| Shifted and turned 20°, sensed, 0.5 m back-off | none | 98.4% | 31 / 8.4 mm | 11.5 m |
| 1 × 1 m, no sensing | none | 85.1% | 28 / 8.9 mm | 9.0 m |
| 1 × 1 m, sensed (height 8 mm low) | first-stroke fault | 0.4% | | |
| 0.9 × 2.4 m, sensed | none | 75.0% | 20 / 6.6 mm | 13.6 m |
| Shifted and turned 20°, sensed, 0.7 m back-off | same first-stroke fault | 0.6% | | |

The 90° lap first stuck at x = -1.0 m: the scene's `base_bounds.x_m` starts there. `--whole-body` now widens it to ±9 m, like the yaw range.

These are single runs; the sensed nominal one-side run repeated identically. Before the lead-in and left-arm fixes, the sensed nominal run faulted with up to 166 mm of left-hand error, and the 90° case reached only 20% coverage.

### What still breaks
- **A table sensed more than about 4 mm too low.** The first stroke then faults on the right wrist (joint 6 can't brake in time). Across 12 sensed runs this split cleanly: −2.2 to −4.0 mm, all 7 clean; −4.9 to −9.4 mm, all 5 faulted. On the 1 × 1 m table, planning around the true table from the same backed-off start was clean. So was keeping the sensed pose and size but using the true height; only the sensed height faulted. Back-off distance only seemed to matter (0.6–0.7 m faulting on the skewed table) because each back-off senses a slightly different height. Sensing always read low here, by 2–9 mm. The mechanism is gripper contact. The 30°-tilted GP80 jaws hang more than 25 mm below the hand point, so with the default 30 mm clearance a few mm of height error puts them on the tabletop. In the 1 × 1 m sensed run they touched for 2.2 s before the fault. Raising `clearance` to 0.05 m removes the contact (see "Going partly under the table"); otherwise fix the sensing bias.
- **Table size is only partly sensed on long tables.** On 0.9 × 2.4 m, the head camera accepted only the two markers at one end, so the depth was measured but the 2.4 m width came from the description. That run used the true width, so it didn't show.
- **The lap direction is fixed.** It always goes the same way round, starting at the right-hand end of the side the robot faces, so a robot near the left end first drives the length of the side.
- **Odometry frame only.** The sensed table is fixed once planned. Drift isn't corrected, and re-anchoring to markers is a later task.

## Going partly under the table
Sim only, rough: one run per case, nominal posture geometry.

### Geometry (measured on the sim model)
| Part | Height | Radius covering it at any heading |
|---|---|---|
| Wheeled chassis | 0–0.26 m | 0.399 m (today's keep-out footprint) |
| Torso/lift column | 0.24–0.82 m | 0.255 m |
| Tabletop slab | 0.72–0.75 m | |
| Legs | 5 cm squares, centres 5 cm in from each corner | |

- **What has to stay out.** The chassis fits under the tabletop; only the column is at tabletop height. So the column stays off the table edge and the chassis stays off the legs.
- **The keep-out.** `UnderTableKeepOut` (`wiping/keepout.py`) models exactly that: the table inflated by the column radius plus margin, and each leg inflated by the chassis radius plus margin. Each query uses the nearest of these, so the IK's half-plane each tick comes from the closest obstacle. The column radius comes from `base_radius_between()` over the slab heights, and the legs from `leg_centers()` (`wiping/table.py`), the sim table's layout. The table description doesn't record legs yet.
- **How close the base gets.** On the sides it can now stand 0.335 m from the edge (0.255 + 0.05 margin + 0.03 reference clearance) instead of 0.479 m, 0.144 m closer.
- **What that's worth.** With the base still, the hand reaches 0.66 m ahead of the base origin (pad tilted 30°, `wipe_reach.py`), so reach grows centimetre for centimetre.

### How to run it
```bash
.venv/bin/python scripts/run_trajectory.py FILE.yaml --table --under-table
```
- **The trajectory file:** sets the band and how far the base stands, for example:
  ```yaml
  source: wipe_lap
  wipe_lap: {pattern: zigzag, sides: 4, lead_in_s: 10.0, clearance: 0.05, band: [0.03, 0.35], stroke_period_s: 3.8}
  base_reference: {behind_m: 0.525}
  options: {idle_arm: hold_in_base}
  ```
- **`base_reference:`** sets `BaseReferenceSettings` per trajectory.
- **Contacts:** `run_trajectory.py` now reports `table_contact_s` and which robot bodies touched the table.
- **Not wired in:** the viewer doesn't take `--under-table`.

### Results [ran]
One long side of the 0.5 × 2.0 m table, pad 5 cm above the surface unless noted:

| Case | Fault | Coverage | Hand peak / RMS | Base path | Gripper on the table |
|---|---|---|---|---|---|
| Today, band to 0.28 m, 3 cm clearance | none | 60.2% | 14.3 / 5.8 mm | 3.6 m | 5.9 s |
| Today, band to 0.28 m | none | 58.4% | 9.4 / 3.8 mm | 3.3 m | 0 s |
| Under, band to 0.28 m | none | 60.0% | 9.3 / 4.0 mm | 2.9 m | 0 s |
| Today, band to 0.35 m | none | 60.5% | 48 / 15.9 mm | 5.7 m | 0 s |
| Under, band to 0.35 m | none | 71.6% | 43 / 9.0 mm | 3.5 m | 0 s |
| Under, band to 0.42 m | fault at 25 s | | | | 7.3 s |

Full lap on the 0.9 × 2.4 m table (`docs/media/under_table_comparison.png`):

| Case | Fault | Coverage | Time | Hand peak / RMS | Base path |
|---|---|---|---|---|---|
| Today, band to 0.28 m | none | 74.4% | 252 s | 23 / 3.8 mm | 12.0 m |
| Under, band to 0.35 m | none | 85.8% | 308 s | 52 / 9.5 mm | 12.7 m |

Under the table, the base origin came within 0.335 m of the edge (today 0.468 m). The chassis circle went up to 64 mm under the tabletop and stayed 59 mm from the nearest leg. The column stayed 80 mm from the edge.

### What it gives
- **Reach: about 7 cm more, not 14.** The band can go to 0.35 m in (from 0.28 m) and still be followed. Without going under, the same band leaves the hand short: 60.5% instead of 71.6% on one side, and the base lunges, travelling 5.7 m. At 0.42 m the gripper hits the tabletop and the IK faults, so the arm, not the base, limits reach beyond about 0.35 m.
- **Deep tables gain coverage:** 74.4% to 85.8% on 0.9 m deep.
- **About as efficient per minute.** The wider band uses slower strokes (3.8 s instead of 3 s, to keep the hand's speed), so the lap takes 22% longer. Coverage per minute is about the same: 16.7 against 17.7 %/min.
  - With the same band, standing closer is easier on the arm: 9.3 / 4.0 mm hand error against 14.3 / 5.8 mm at 3 cm clearance, and the base travels 12% less.
  - The 0.5 m table is already about 98% covered per lap, so it gains nothing in coverage.
- **Short sides gain nothing on narrow tables.** With legs 0.8 m apart, their keep-outs overlap and the base stays further out than today. The base also wobbles where the keep-out switches between a leg and the edge.

### Gripper contact
The 30°-tilted GP80 jaws hang more than 25 mm below the hand point, so today's 30 mm clearance leaves only a few mm.
- **Today's lap:** the jaw touched the tabletop 8% of the time on one side, whenever the hand dipped about 5 mm.
- **Sensed-too-low faults:** the same contact explains the first-stroke faults on tables sensed too low.
- **The fix in sim:** 5 cm clearance removed it and improved tracking.
- **On hardware:** the real pad and its mount will set the right value.

### Before trusting it
- **Leg positions are assumed.** They use the sim table's layout (a leg at each corner). A real table needs measured legs, and table sensing doesn't find them.
- **Geometry is from the sim model.** Measure the real column and chassis, and check the cables, bumpers and the lift at its locked height. Check what is under a real table too: crossbars and drawers.
- **Arm-to-table contact isn't in the IK.** The gripper's clearance above the table is the only protection.
- **One run per case.** The viewer isn't wired up.

## Results (full zigzag lap, 4 sides, 193 s, keep-out on) [ran]
| | IK alone | With reference |
|---|---|---|
| Faults | none | none |
| Coverage | 99.9% | 99.6% |
| Hand error peak / RMS | 33 / 15.4 mm | 30 / 17.3 mm |
| Final hand error | 0.14 mm | 0.16 mm |
| Base path | 32.3 m | 13.6 m |
| Closest base circle to table | 51 mm | 53 mm |
| Base distance from table while wiping | 50-280 mm | 50-140 mm |
| Reference deviation, mean / max | | 24 / 60 mm, 11° yaw |

Before the sim yaw fix, the IK-alone lap faulted at about 175 s, at the third corner.

## Still to tune: following the trajectory
1. **The reference weight.** Position cost 200 and yaw cost 50 are the defaults. On one long side, before the yaw fix: [ran]

   | Position cost | Coverage | Base path |
   |---|---|---|
   | none | 65.3% | 12.47 m |
   | 100 | 64.2% | 7.40 m |
   | 200 | 63.2% | 4.96 m |
   | 400 or more | QP faults | |

   Re-sweep with the yaw fix in place. A cost that varies with time could help, for example lower in corners and higher on the sides.
2. **The base still sways with each stroke.** On the sides it moves about 5-10 cm in and out with each stroke. The allocator engages the base whenever the hand moves enough (`base_enter_distance` 0.07 m, plus posture and manipulability triggers), and then the arm's posture preferences pull against the reference. Options:
   - raise `base_enter_distance` while wiping
   - give the arm more posture freedom (Bryan's week 1 items: hold the free arm in joint space, free the pad's roll)
   - raise the cost only along the table normal, not along the side
3. **Hand error trade-off.** RMS error is about 2 mm worse with the reference. With the hands held still and the base pulled 15 cm aside, the hands drift up to 8 mm. Check that height error stays within what a compressible pad tolerates once the pad is chosen.
4. **Lead-in speed.** The first 4 s ask for up to 0.44 m/s, over the IK's 0.4 m/s limit, because the base moves about 0.85 m to its first pose. The IK's speed limit absorbs it. A longer lead-in in `wipe_lap` would remove it.
5. **Yaw offset.** 26° is what the IK chose by itself. It hasn't been swept. A smaller offset brings the shoulder closer to the table; a larger one may help the wrist roll.
6. **Corners.** The 10 s corner time and the radius blend haven't been tuned. Check the reference against the keep-out on the short-side corners on the real table size.
7. **Odometry.** The reference and the table are in the odometry frame, so drift moves both relative to the real table. It hasn't been tested with `OdometrySettings` noise, delay or scale error. Re-anchoring to markers is a later task.
8. **Margins on hardware.** The 0.05 m margin and 0.03 m reference clearance are sim choices. Set them from the measured base deceleration and odometry error on the gantry.

## Getting more reach on the table
On the long sides the keep-out sets how close the base can come, so most reach gains come from moving the keep-out line in. Reach measured with the base held still, the pad tilted 30° and the lift locked: [ran]

| Base origin out from the stroke centre | Hand at the far band end (0.28 m in) |
|---|---|
| 0.62 m | reached, under 1 mm error |
| 0.634 m (today's reference on the sides) | between the rows above and below; not measured directly |
| 0.66 m | 17 mm short |
| 0.70 m (where the IK sits by itself on average) | 72 mm short |

### Option 2: keep-out from the real base rectangle, not a circle
- **Today, Option 1.** A 0.399 m circle covers the base at every heading. It is simple and safe, but facing the table the front edge is only 0.309 m from the origin. That wastes 90 mm on every side the base faces squarely.
- **Option 2.** The keep-out distance depends on heading: 0.309 m facing the table, more when turned and the front corner swings toward it, and 0.230 m side-on. The base would always stop exactly the margin from the table.
- **How to build it:**
  - Distance needed toward the table along normal `n` = `h(n, yaw) = max over the four footprint corners c of n · R(yaw) c`.
  - The keep-out becomes `n · xy - b(yaw) >= h(n, yaw) + margin`, which depends on x, y and yaw.
  - Linearize it each tick the same way as now, but the row gains a yaw term: `dh/dyaw`, taken from the corner that sets the max.
  - Changes go in `TableKeepOut` (pass the footprint corners, return the yaw term from `constraint`) and in `_base_keepout_limit` in `ik_core.py`, which sets `row[2]`, and the closing speed must use angular as well as linear limits.
  - Near the table corners, check the case where two footprint corners tie.
- **The gain.** When the base faces a side squarely, the keep-out line and the reference could move up to 90 mm closer. Today the base sits at a 26° yaw offset, where the front corner sticks out further, so the real gain is smaller. The corner extent at 26° and the resulting reach haven't been computed or run.
- **The cost.**
  - The limit becomes nonlinear in yaw, so there is more to test.
  - The base could still rotate its corner into the table between ticks if yaw speed isn't also limited near the line.
  - Arm-to-table contact still isn't modeled.

### Other levers, roughly cheapest first
| Lever | Where | Effect | Caveat |
|---|---|---|---|
| Lower `min_clearance_m` (0.03 → 0) | `BaseReferenceSettings` | Reference up to 30 mm closer on the sides | Base sits right on the hard line; more braking activity |
| Lower the keep-out margin (0.05 → 0.03) | `--keepout-margin` | 20 mm closer | Margin must cover odometry error and stopping distance on hardware |
| Measure the real footprint | `base_footprint_radius` on the real robot | The radius may shrink if the sim's bounding boxes are conservative | Needs a tape measure on the robot |
| Smaller `yaw_offset_rad` | `BaseReferenceSettings` | Shoulder nearer the edge; with Option 2, less corner sticking out | May cost wrist roll range |
| More pad tilt (30° → 45°) | `wipe_lap(tilt_deg=...)` | The hand reaches further in from the same base pose | Pad contact angle; plan says 30-45° |
| Widen the band (`band=(0.03, 0.28)`) | `wipe_lap` | More area per pass, once the base can come closer | Re-check reach statically (the method in the module docstring) |
| A second inner pass | `wipe_lap` | Covers more of a wide table's middle | Longer run |
| Unlock or lower the lift | Profile | Different reach envelope | Plan keeps the lift locked |

After changing any of these, re-run the static reach check and a full lap, and keep `test_stays_close_enough_for_the_hand_to_reach_the_band` in line with the new numbers.
