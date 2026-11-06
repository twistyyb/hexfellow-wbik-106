# Project plan: whole-body table wiping

EECS C106A Fall 2026 final project. Team: Bryan Huang, Eva Yao, Liam Imagawa, Varun Chakka.
This file is the source of truth for scope, owners and deadlines. Update it when any of them change.
Last updated 2026-11-06.

## The project

The Hexfellow Maver X4 wipes a rectangular table. The right hand holds a sponge or towel; its target is a
pose that moves in small circles just above the tabletop, along a path that covers the table. The base is
never commanded directly: the whole-body IK moves it around the table so the hand can keep wiping. The only
base rule is a hard constraint that it stays out from under the table. ArUco markers on the table corners
give the table's pose and surface height.

Stretch goal: one movable object (a cube first, then an empty can) sits on the table. The left arm picks it
up before the wiping path reaches it, holds it while the right hand wipes underneath, and puts it back once
that area is clear. Only one movable object at a time.

Why this project: the base's motion comes entirely from the IK, with the hand pose as the only target and the
table as a hard constraint. That is the feature we want to show.

### Demo levels

| Level | Demo |
|---|---|
| Must have | Wipe one long side of the table continuously; base keep-out enforced |
| Target | Full lap of the table, corners included |
| Stretch | Pick, hold and replace one object during wiping: cube, then an empty can |

### How we show it worked

- **Coverage:** dry-erase marker on a whiteboard surface; percentage erased, from a camera before and after.
- **Comparison:** the same table wiped three ways: base locked, drive-stop-wipe, full whole-body.
  Compare coverage, time and base path smoothness, and show the base never crossed the table edge.

## Deadlines

| Week | Dates | Course deadline | Our gate |
|---|---|---|---|
| 12 | Nov 9–13 | Check-In 1 (15–30 min with a GSI) | Week 1 sim tasks below |
| 13 | Nov 16–20 | Material purchases close **Nov 20, 12 pm** | Robot access expected; first hardware measurements |
| 14 | Nov 23–27 | Check-In 2 (Thanksgiving Nov 26) | First wipe on hardware, one long side |
| 15 | Nov 30–Dec 4 | ISG help ends Dec 4 | Full lap; object if time; trial runs and metrics |
| 16 | Dec 7–11 | **Demos Dec 10–11** (13 min: 10 talk, 3 Q&A) | Code freeze Dec 8; rehearse; backup video |
| Finals | Dec 14–18 | **Website report Dec 18, 11:59 pm** | Videos, results, design write-up |

The robot is expected about two weeks into development. Until then all work is in simulation.

## Week 1 (Nov 9–13): simulation tasks

Everyone branches from `main` after the whole-body branch (`bryan/whole-body-drag`) is merged. One branch per
task; merge through a PR. Simulator truth (the true table and base pose) may be used to check results, never
as an input to control (see `AGENTS.md`).

### Shared table description (day 1)

One file all four tasks read: `configs/scenes/wipe_table.yaml`, with the table's size, surface height, pose in
the odometry frame (the base pose at startup), ArUco dictionary, marker IDs, sizes and corner positions.
Until Varun's scene and detector land, everyone uses the nominal values in this file.

### 1. Base keep-out and recommended base trajectory: Eva

Branch `wbik/table-keepout`.

- A hard constraint in the IK that keeps the base out from under the table, given the table's corners. The
  table is a non-convex keep-out region; a starting approach is, each tick, to constrain the base to the
  outer side of the nearest table edge with a margin, treating the base footprint (604 × 455 mm) as a circle.
- A recommended base trajectory around the table that the IK can follow as a soft reference (Bryan provides
  the input).
- Test in the draggable viewer: drag targets across the table, out of reach and around corners.

Done by Friday: the base never crosses a table edge in sim, including at corners and with unreachable
targets; a short video of a corner; the minimum base-to-table distance; a list of what breaks.

### 2. Wiping path: Liam

Branch `wbik/wipe-pattern`.

- A generator that turns the table's corners and surface height into a moving 3D hand pose: small circles
  along a path that covers the table, with velocities (the adapter accepts target twists).
- Check reach: can the hand reach the table surface with the lift locked, and at which lift and table heights?
- A coverage score in sim: the fraction of the tabletop the pad passed over.

Done by Friday: a run along one long side with peak and final hand error and the coverage percentage.

### 3. Table pose from ArUco: Varun

Branch `perception/aruco-table`.

- Build the shared sim table scene: the table at the agreed size and height with ArUco marker textures on
  its corners.
- Render the simulated head camera (`policy_rgb`, from the ZED calibration), detect the markers with OpenCV
  (`cv2.aruco`), estimate the table pose in the camera frame and convert it to the robot frame.
- Camera calibration: check the head and wrist camera calibrations in `calibration/` and what they are good for.
- If time: detect the movable object (cube) on the table.

Done by Friday: table pose and surface height from the simulated camera, with error against the true pose from
several robot positions; which markers stay visible as the robot moves.

### 4. Whole-body IK: follow a general trajectory: Bryan

Branch from `main` once `bryan/whole-body-drag` is merged.

- Make the whole-body IK track time-parameterised hand trajectories (pose plus velocity) smoothly, so Liam's
  wiping path drops in.
- Provide the inputs the others need: a soft base reference (Eva's recommended trajectory) and the hook where
  the keep-out constraint plugs in.
- Reduce remaining faults and base oscillation (base yaw reverses often in interactive sessions), and add
  odometry delay compensation through the estimator hook.

Done by Friday: a general trajectory (for example a circle that moves along a line beyond arm reach) tracked
with no faults, and the base-reference input ready for Eva.

### Interfaces to agree on day 1

| Data | Producer → consumer | Contents |
|---|---|---|
| Table description | Varun (later the detector) → Eva, Liam | Corners and surface height in the odometry frame; timestamp |
| Wiping trajectory | Liam → Bryan | Hand pose, twist and acceleration as functions of time, in the odometry frame |
| Base reference | Eva → Bryan | Base x, y, yaw as a function of time, plus how strongly to follow it |
| Keep-out constraint | Eva → Bryan | Table polygon, margin, base footprint radius |

### Shared by Friday

- Check-In 1 slides: one per task (what was answered, what's next).
- Ask the GSI: is the Hexfellow approved for the project, and is simulating until it arrives fine?
- Send the robot owners one short message (access dates and gantry; whether the robot is set up as this repo
  describes and the camera calibrations are still valid; base limits they use with the arms on).

## After week 1

- Week 2 (Nov 16): robot access. Measure odometry delay and drift, base deceleration on the gantry, camera
  view of the markers, the GP80 holding the pad. Orders in by **Nov 18** (purchases close Nov 20): sponge or
  pad and a printed GP80 mount, whiteboard sheet, printed ArUco markers, cube, empty cans.
- Week 3 (Nov 23): first wipe on hardware along one long side. Check-In 2 evidence.
- Week 4 (Nov 30): full lap; object pick, hold and replace if time; trial runs for the metrics.
- Week 5 (Dec 7): freeze, rehearse, demo.

## Open questions

Settle these in sim during week 1:

1. **Corners:** how the keep-out constraint behaves where the base swings around a table corner.
2. **Contact:** there is no force sensor. Likely approach: aim the hand slightly below the surface and let a soft
   pad compress, with the arm's servo stiffness acting as a spring. Needs the table height to a few millimetres.
3. **Reach:** whether the hand reaches table height with the lift locked (the lift is locked today; see
   `docs/WHOLE_BODY.md` on the branch).

Also: about 0.7 m of clear floor around the table; liquids are not allowed in Cory 105, so cans must be empty;
self-collision is off today and must be on once both arms work together (stretch goal).
