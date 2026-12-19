# Box pickup between the table and a platform under it

Simulation only, 2026-12-18. The robot squeezes a 20 cm (8 in) tagged box between the flat sides of its two hands, backs away from the table, changes height mostly with the lift, drives back in and puts the box down. The jaws stay closed and never grip.

```bash
PYTHONPATH=src .venv/bin/python .venv/bin/mjpython scripts/box_pickup.py --from table      # table -> platform
PYTHONPATH=src .venv/bin/python .venv/bin/mjpython scripts/box_pickup.py --from platform   # platform -> table
```

Add `--headless` and leave out `.venv/bin/mjpython` for pictures and a report in `runs/box_pickup/` without a window. `--from` only places the box; the robot works out the direction from the tags.

## How it works
| Step | What happens |
|---|---|
| Look | The head camera reads the four table tags and the box's tags (four per face, AprilTag 36h11). The box's height decides the direction |
| Approach | Hands take their holding posture relative to the shoulders while the lift moves, then the base drives straight in beside the box |
| Squeeze | Each hand closes until it presses with about 40 N and lies flat on its face |
| Carry | Lift, base and arms move together: the lift is still only for the first or last 2 s, at the platform, while the base backs the box out 5 cm past the edge and drives it in again. The base waits only while the box passes the tabletop's height |
| Release, retreat, check | Hands open, base backs out, and the camera checks that the box is within 3 cm of its goal |

- Scene: `configs/scenes/box_pickup.yaml`. Code: `src/hexfellow_deploy/box/`. Tests: `tests/test_box_pickup.py`.
- Solver: our whole-body IK (`control/whole_body_ik.py` on `ik_core.py`), as `LiftingWholeBodyIK`. It frees the lift, which stays locked everywhere else, and adds two soft tasks: one for the lift height, one for the elbows-back posture. It solves base, lift and both arms together at 100 Hz. The planner (`box/plan.py`) supplies the hand path plus a base path and lift height as strong soft references, so the split between base, lift and arms is mostly the planner's, not the solver's.
- Timing: each base and box move starts as soon as the planned clearance stays at 4 cm. Going up is the same path run backwards. The lift runs at 0.022 m/s, under the robot's 0.025 m/s cap, and sets the length of the carry.
- Squeeze force is estimated from how far the arm joints are pushed off their references. No force sensor, and no simulator truth in control; truth is used only for the report.

## Results [ran, one run each]
| | Table to platform | Platform to table |
|---|---|---|
| Total time | 51 s | 58 s |
| Carry, with base and lift moving together for about 60% of it | 21 s | 21 s |
| Final position error, true | 4 mm | 13 mm (7 mm of it height, from the sensed table height) |
| Least clearance, box to table or platform | 31 mm | 33 mm |
| Squeeze force, true | 32-46 N | 29-50 N |
| Largest box tilt | 1.8 deg | 1.0 deg |
| Unwanted contacts | none | none |

## What fails
| Case | Result |
|---|---|
| **Box on the floor** | **Can't be done.** With the lift down, the hands can't hold anything lower than about 0.28 m in front of the chassis, and the box is only 0.20 m tall. Refused at the start. The scene uses a 0.20 m high platform under the table instead |
| Box more than about 0.20 m in from the edge (centre) | Refused: the chassis would hit the platform |
| Box turned more than 22 deg on the table, 8 deg on the platform | Refused. Under the table, 15 deg ran into a wrist limit mid-carry and 20 deg touched the tabletop with an elbow. 20 deg on the table works |
| 2.5 kg box | Table to platform works with 9 deg of tilt; platform to table arrives but tilts 18 deg and scrapes the table, and the robot reports success |
| 4 kg box | Slips out early in the carry; the robot stops |
| Friction 0.15 (0.5 is nominal) | Arrives both ways with 5-6 deg of tilt, but scrapes the table edge going up, unnoticed. 0.25 works both ways |
| Box gone when the hands close | Stops: "no box between them" |
| 2% odometry scale error | Works both ways |

1.5 kg works both ways, with under 3 deg of tilt and at least 26 mm clearance. Starts 22-25 cm off centre also work, though the arm then passes a table leg at 27 mm.

**The robot can't see the box tilting or sliding in its hands.** It only notices when the squeeze force drops or the final camera check fails.

## Problems fixed on the way
- **Moves ran one after another.** One overlap setting covered every move, so base and lift moved together for only 8% of the carry. Each move is now timed separately: about 60%, and the carry is 21 s instead of 27 s.
- **Box tilted 9-12 deg when the lift moved during lift-off from the platform.** The arms are nearly straight there. The lift now starts just after the box is up.
- **Box swung between the hands.** The hands touched at one edge of the wrist housing. They are now toed in 10.6 deg to press along a line, and lean against the arms' measured bend.
- **Lift lagged by up to 80 mm.** The IK restarts the lift from its measured height each step; the lift servo now gets the planned height directly.
- **Weak grip under the table.** 25 N let heavier or turned boxes tip over. It is now 40 N, and the box isn't raised until the hands are flat.
- **Elbow swung into the tabletop.** Low down, arm joints 3 and 5 can spin against each other without moving the hand. A stronger pull toward the elbows-back posture holds them.
- **False success.** One run braked without a fault and still reported success with the box 24 cm off. Quiet stops and the placement error are now checked.

## Before trying it on the robot
- The simulation has GP80 hands. The robot carries the UMI grippers, whose shape and stiffness differ, so the contact point, toe-in and reach limits must be measured again.
- The head camera needs an NVIDIA GPU, which the team desktop doesn't have.
- The lift has not been checked while carrying, and self-collision avoidance is off in this profile.
- Force estimates rely on simulated servo stiffness; check them against a scale first.
