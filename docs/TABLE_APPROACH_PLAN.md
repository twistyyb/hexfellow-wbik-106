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
