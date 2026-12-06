# Table-aware wiping: stages once the ArUco corners are known

Today the table is measured by hand and entered as `--lift` and `--forward` (`scripts/wipe_side.sh`). This is the plan for when the head camera reports the table's four ArUco corners. Not built yet.

## Stages (what the run panel will show)
| # | Stage | What happens | Gate before the next stage |
|---|---|---|---|
| 1 | Connect | Preflight, devices, odometry zero where the robot stands | preflight passes |
| 2 | Recognize the table | The four corner markers give the table polygon, height and the near edge in the odometry frame | all 4 corners seen, size within 3 cm of a tape check, height stable over 10 frames |
| 3 | Plan | Lift = H + 0.03 − 0.474 m (allowed 0.002–0.420); start pose: base front 3 cm from the near edge, facing it squarely, at one end of the edge; wipe length = edge length − margins. Panel draws the table, the start pose and the planned path | operator types GO |
| 4 | Adjust lift | Lift moves with the arms hanging, then is braked | lift within 1 mm |
| 5 | Raise arms | Carry pose (arms up, hands ~14 cm above the table) | carry complete |
| 6 | Approach the start pose | One motion with every joint: base drives and turns to the start pose while the wrist turns to 49° and the arm lowers (as `wipe_side.sh` does today along x; this adds y and yaw) | base within 3 cm / 2° of the start pose |
| 7 | Verify | Re-read the markers from the start pose; correct the small odometry error with one short move | marker error < 2 cm |
| 8 | Wipe | The planned trajectory: strokes from the arm, base sliding along the edge only | |
| 9 | Retract | Lift the hand 10 cm, back the base 30 cm off the table | |

The planned trajectory (stage 8) is drawn from stage 3 on, so it is visible before anything moves.

## Interface
Table sensing writes `runs/table.json`: `{"corners_xy": [[x, y] × 4], "height_m": H, "timestamp_s": t}` in the odometry frame (base pose at startup). The planner reads it; the panel draws it. Robot code never reads simulator truth.

## Needed before building it
- Camera: the ZED has no SDK on this desktop, so its image is used as a webcam; its intrinsics and head-camera extrinsics need calibrating (the current ones are provisional, ~1.5 cm per metre).
- Printed markers of known size at the corners (Varun's detector: `wiping/table_sensing.py`).
- A keep-out around the table during stage 6 (`wiping/keepout.py` exists but the runtime doesn't use it yet).
- Decide how to start at the correct end of the edge (left end, wiping right).

## Wiping methods
| Method | What moves | Status |
|---|---|---|
| Zigzag strokes with sideways creep | arm strokes in/out, base slides along the edge | on the robot (`scripts/wipe_side.sh`) |
| Circles drifting along the edge | arm circles, base slides along the edge | replay only (2026-12-05): base held in x/yaw, slid 36 cm; wrist J7 margin 2.8 deg at 8-10 cm radius, 5.5 deg at 5 cm |
| Raster along the edge | long strokes along the edge by the base, arm steps in depth | not built |
| Repeat pass (there and back) | any of the above, reversed | not built, small |

Circles use the same runtime and posture as the zigzag; what is left is a `--pattern circles --radius` option in `scripts/make_wipe_side.py`, a desktop sim run, then a robot run. The sim's `wipe_lap` circles use a 30 deg tilt and don't transfer as they are.

## Area planner
Inputs: table corners and height (`runs/table.json`), the area to wipe as a rectangle in table coordinates (u along the near edge from its left corner, v in from the edge), eraser footprint and mount offset.

Fixed by the posture (2026-12-05, GP80 grasp point): the grasp point sweeps 0.47-0.67 m ahead of the base centre; the base front is 0.31 m ahead. With the base front a gap g from the table edge, the arm covers v from 0.157 - g to 0.357 - g (g >= 0.02).

| Knob | Range | Set from |
|---|---|---|
| lift = H + hover - 0.474 | 0.002-0.420 m (tables 0.45-0.86 m at 3 cm hover) | table height |
| gap g | 0.02-0.16 m | area's depth position: g = 0.357 - v_max |
| stroke length / circle radius | up to 0.20 m / 0.10 m | area depth v_max - v_min |
| passes in depth | 1 if the area is under 0.20 m deep, 2 to reach v = 0-0.34 | area depth |
| start along the edge | hand sits 0.245 m right of the base centre | u_min |
| wipe length | area width u_max - u_min | area |
| sideways per stroke | below the eraser width (default 1.2 cm) | eraser, how stubborn the surface is |
| pattern, stroke period, pitch (40-52 deg), repeat passes | | operator |

Beyond v = 0.34 m the area cannot be reached from this side; the planner should say so and show the uncovered part. It should draw the table, the area, the base path and the swept eraser footprint with a coverage percentage before GO.

To build: area input (command line first, drag on the panel later), approach with sideways and turning motion (`scripts/jog.sh` already turns about the base centre), strokes rotated into the table's heading, runtime keep-out, coverage drawing.

Measure before relying on it: eraser size and offset from the grasp point, which board corners the markers sit on, marker size, camera calibration.

## Rows at different depths, with the chassis under the tabletop
Sim model geometry facing the table (2026-12-05): chassis (below 0.26 m) reaches 0.309 m ahead of the base centre, half width 0.23 m; the lift column (0.24-0.82 m, so at tabletop height) reaches only 0.168 m. So the chassis can go under the top by up to 0.14 m before the column meets the edge; keeping 3 cm gives **0.11 m under**.

With gap g (table edge minus chassis front; negative = under) the grasp point covers v = 0.157 - g to 0.357 - g in from the edge:

| Row | g | v covered (grasp point) | direction |
|---|---|---|---|
| far | -0.11 (under) | 0.27-0.47 m | right |
| middle | +0.02 | 0.14-0.34 m | left |
| near | +0.16 | 0.00-0.20 m | right |

Rows overlap 6-7 cm; the 11.5 cm pad adds about 5 cm at each end if it presses evenly. The base steps out 0.13-0.14 m between rows, perpendicular to the edge.

Approach order: stay at least 0.30 m back for the carry; drive and turn to face the edge while still at g >= 0.10 (turning swings the 0.40 m corners); then go straight in. Never turn while under the table.

Legs limit the under-table row: the chassis (half width 0.23 m) has to pass inside them. With the sim table's 5 cm legs inset 5 cm and 3 cm clearance, the base centre stays about 0.33 m from each end of the table, so the right hand (0.245 m right of centre) can't wipe about the left 0.55 m of the far row.

Must be measured on the real table before going under: tabletop underside height, any apron, drawer or crossbar between 0.05 and 0.82 m, and leg positions.

To build:
1. An explicit base path in the trajectory file (the sideways-only reference holds just one forward distance).
2. A multi-row generator: area, rows, directions, steps between rows.
3. The under-table keep-out (`UnderTableKeepOut`) in the runtime; it is only in the sim today.
4. Table pose input and drawing the table, legs and rows on the panel.
