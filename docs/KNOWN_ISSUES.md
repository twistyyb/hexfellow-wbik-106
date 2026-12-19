# Known issues and verified status

Team reference for people and coding agents. Verified at commit `b5513f7` on 2026-11-03, on one Apple Silicon Mac; whole-body GP80 entries updated on branch `bryan/whole-body-drag` on 2026-11-06. Update this file when something changes.

**How to read the labels:** [ran] executed and observed; [log] found in a recorded log in this repo; [code] read in code, not run. If something has no label here, treat it as unverified. Most other docs in this repo were written for earlier work, so check claims against the code.

## Most important facts
1. **The default stack is fixed-base.** Profile `x7-gp80-general-trajectory-sim-v2`, the runtime, the benchmark and `scripts/mac_interactive_ik.py` all keep the base still and the lift locked. `control/umi_ik.py:60` rejects base-enabled profiles. [code] The exception is `--whole-body` (next item). [ran]
2. **Self-collision is off in that default profile.** [ran] Fixed-base benchmark results say nothing about self-collision. `docs/GENERAL_IK.md` says the same; the handover README implied otherwise.
3. **Whole-body GP80 control runs in the default simulator with `--whole-body`.** `control/whole_body_ik.py` runs the same core in planar mode with profile `x7-gp80-whole-body-sim-v3` (schema 24) at 100 Hz; base pose comes only from simulated wheel odometry. Lift locked, self-collision off, not run on hardware. See `docs/WHOLE_BODY.md`. [ran]
   The box pickup is the one exception to the locked lift: it frees the lift through `locked_joints=()` (`docs/BOX_PICKUP.md`). [ran]
   **An older whole-body path also exists.** `robotics/control/ik.py` (`MaverX4PinkController`) solves base, lift and arms in one QP, using `x7-mit-highspeed-v10-base*` profiles at 50 Hz. [ran] It reads base pose directly from the MuJoCo state, which the robot doesn't have. [code]
4. **Only the whole-body profiles model the GP80 with a base:** `x7-gp80-whole-body-sim-v3` (default), `-v2` and `-v1`. The `x7-mit-highspeed-v10-base*` profiles use the old gripper. [ran]
5. **Nothing logged shows the base moving on the real robot.** Every `base_velocity_body` in this repo's recorded JSON is zero. [ran] Logs of runs elsewhere may exist; ask the robot's owners.
6. **All 14 mappings in `robot_resources/config/hardware/` carry `read_only_candidate`.** [ran] Local deployment configs aren't in this repo by design.
7. **The lab robot config (`configs/hardware/lab_robot/`, from Zi Wang on 2026-12-01) is arm-only and source-bound.** The lift holds, the base stays still and both grippers are `null` (removed). `research_release.json` hashes 271 files; our `main` changes five of them (`ik_core.py`, `motion_profile.py`, `simulation.py`, `scheduling.py`, `shm_comm.py`), so its preflight fails there by design. Use Zi's commit `1195136` for robot runs (`docs/ROBOT_DAY.md`). [ran: hash check]
8. **The robot's grippers are not the GP80.** Since 2026-12-01 the hands carry the UMI grippers 003L/003R, driven by their own USB host driver, copied into `src/hexfellow_deploy/umi_gripper/` on 2026-12-05 (`docs/UMI_GRIPPER_PROVENANCE.json`); `scripts/umi_hold.py` holds the eraser with one gripper, run on the software board only so far. Every URDF, sim scene, TCP site and profile here still models the GP80, and `gripper_sdk.py` doesn't apply to them. Grip mode faults after 60 s of contact (120 s at most), and every fault releases both grippers; on the driver's software board, a 0.5 s re-grip restarts the timer. [code; sim board ran]
9. **No target detection, tracking, localization or state filter exists.** [ran: code search]

## Status
| Capability | Status | Basis |
|---|---|---|
| Fixed-base arm tracking, one benchmark case | works in sim: 3.056 mm RMS, 1.774 m/s | [ran] |
| Whole-body, slow straight moves | works in sim: under 1 cm peak, no faults | [ran] |
| Whole-body, slow turning or one hand moving independently | works in sim: 16-29 mm peak, no faults | [ran] |
| Whole-body, hands spreading 0.3 m each | doesn't converge: about 20 mm, 15 deg off; may be unreachable | [ran] |
| Whole-body, fast motion and reversals | weak: 80-254 mm peak, base overshoots | [ran] |
| Whole-body with GP80 | works in sim (`--whole-body`): 1 m moves and a 90° turn under 10 mm peak, under 0.5 mm final, no faults; self-collision off, lift locked | [ran] `docs/WHOLE_BODY.md` |
| Whole-body random linked drags | v1: 16-22 QP faults per 80; v2 and v3: 1-2 | [ran] `docs/WHOLE_BODY.md` Tuning |
| Whole-body small drags | v3: linked drags up to about 10 cm leave the base parked (v1/v2 moved it on almost every drag) | [ran] |
| Box squeezed between both hands and moved between the table and a 0.20 m platform under it, using the lift | works in sim both ways (`scripts/box_pickup.py`); a box on the floor is out of reach, and tilting in the hands goes unnoticed | [ran] `docs/BOX_PICKUP.md` |
| Whole-body with GP80 under odometry error | 60 ms delay: 24-29 mm peak; 2% scale: about 18 mm final; 5 mm noise at 50 Hz: up to 100 mm peak, base yaw wanders; no compensation yet | [ran] |
| Old-gripper whole-body with GP80 settings | raises on the gravity hash, then on collision frames | [ran] |
| General hand trajectories (YAML segments, wipe lap) with feedforward, hand-path base reference and switchable options | works in sim (on main since 2026-11-11): moving circle beyond reach 7.4 mm peak; full tuned wipe lap 98.5% coverage, no faults | [ran] `docs/TRAJECTORIES.md` |
| Odometry delay compensation | works in sim with exact report timestamps; hardware needs a measured delay | [ran] `docs/TRAJECTORIES.md` |
| Base ripple while wiping | fixed in sim by 6 s strokes (`wipe_lap.yaml`): 0.035 -> 0.003 m/s; 3 s strokes need the elbow over the 1.2 rad/s arm cap, and raising the cap to 1.8 faults on the short side | [ran] `docs/TRAJECTORIES.md` |
| Task priorities, relative-hand task | missing | [code] |
| Swerve or wheel model | missing; base is 3 ideal velocity joints | [code] |
| Base state in runtime topics | wheel odometry now travels in the `feedback` topic (sim and robot backends); the runtime runs the whole-body IK for base-enabled configs and plays `--trajectory` YAMLs. Sim: runtime executor matches the Mac script (moving circle 7.37 mm peak); not run on the robot | [ran] |
| Vendor odometry | read only in `robotics/hardware/` session paths; accuracy unmeasured | [code] |
| Whole-body benchmark | missing; existing metrics are base-relative | [code] |
| Real lift | one 0.27 s log window shows slow motion against a 25 mm/s reference | [log] `evidence/20261005_firmware_timeout/` |
| Real arm streaming | 2026-10-05 logged runs all ended in faults. 2026-12-01: arm-only mouse drags ran up to 3 min, at 78-84 Hz instead of 100; faults from a late resend, a joint limit and the E-stop (`docs/ROBOT_REFERENCE.md`) | [ran] |

## Two simulators
They're independent, and results from one don't carry over.

| | `simulation.py` `SimulationPlant` | `robotics/` scene + `MaverX4PinkController` |
|---|---|---|
| Used by | Runtime, benchmark, Mac script (incl. `--whole-body`) | Liam's whole-body scenarios |
| IK | `UMIPinkIK`, fixed-base, 100 Hz; `WholeBodyPinkIK`, 18 variables, 100 Hz | 18 variables, 50 Hz |
| Base pose | Simulated wheel odometry | MuJoCo truth |
| Lift | Bounded PI servo | Plain position spring (see below) |
| Grippers | GP80 | A different linkage gripper |

`PolicySimCore` (`robotics/runtime/core.py`) can't start: its task YAMLs aren't in this repo. [ran]

## Traps
- **Quiet stops:** `measured_overspeed` sets a brake and hold with `diagnostics.fault = None` (`ik_core.py:3271`). A run can end far from its target with no fault. Check `status` and `stop_reason`. [ran]
- **False lift overspeed in the whole-body scene:** its lift is underdamped (kp 1200 N/m, damping 45 N s/m), and fast motion stalls up to 870 mm from target. Raising lift damping to 270 N s/m removed the stalls. That is a test workaround, not a model of the real lift. `docs/VALIDATION.md` describes the same issue, fixed only in `SimulationPlant`. [ran]
- **Sim base yaw limits:** `configs/scenes/apple_on_table.yaml` limits the plant base to ±180° yaw and 0.25 rad/s, while the whole-body IK assumes unbounded yaw at 0.5 rad/s. A full table lap stalled at −180° and faulted at the third corner. `scripts/mac_interactive_ik.py` now widens both for `--whole-body`. [ran]
- **Wall-clock deadline:** `ControlDeadlineExceeded` depends on machine load, so it can fire on a busy laptop. Rerun before treating it as a solver failure. [ran]
- **Misleading filenames:** `docs/validation/hardware_*` and `general_ik_hardware_*` used the sim backend, with `hardware_qualified: false`. [log]
- **Target limits aren't speeds:** "2.0 m/s, 4.0 rad/s" are target limits. Measured figures depend on the path. [code]
- **Model mismatch:** +/-10% mass fails the 1 mm final-position gate in 8 of 8 checks. [log] `docs/GENERAL_IK.md`
- **`MUJOCO_GL=egl` fails on Macs:** `cli.py:224` and `calibration.py:43` default to it. Use `cgl` or leave it unset. [ran]

## Stale documentation
| Doc | Issue |
|---|---|
| `ARCHITECTURE.md` | Says 50 Hz and 20 ms; the default is 100 Hz and 10 ms |
| `VALIDATION.md` | Test counts are historical; the operator-reported error-free run has no log |
| `DETAILED_README.md` | Clone URL and `~/projects` paths refer to the original repo |
| Several | Reference `docs/hexfellow_hardware_parameters.md`, `third_party/UMI_Hardware`, `experiments/hand_v15_integration_20261009`, `configs/agent/rgbd_full.yaml`, `robot_resources/config/tasks/`, none of which are in this repo |

Not fully audited: most of `calibration/docs/`, `HAND_V15_SKILLS.md`, and the later parts of `VALIDATION.md` and `IK_BENCHMARK.md`.

## macOS
- **Works:** IK, single-process sim and the benchmark case above. Headless self-test passes. [ran]
- **Moved checkout:** a `.venv` moved to another folder breaks its scripts (`mjpython`, `pytest`) and the package install. Run from the repo root with `PYTHONPATH=src .venv/bin/python .venv/bin/mjpython ...` and `PYTHONPATH=src .venv/bin/python -m pytest`, or recreate it. [ran]
- **Tests:** expect 447 passed (432 before `tests/test_whole_body.py`), 21 failed, 3 skipped, plus 4 files that can't be collected without `hex_device`. The failures come from the missing SDK, spawn pickling and 16 KB shared-memory page rounding, not the IK. [ran] Do not spend time on these.
  On 2026-12-05 (`b0cd9b9`): 511 passed, 36 failed, 3 skipped. 22 failures are the Mac causes above. The other 14 fail on any OS: `tests/test_manual_base.py` and `tests/test_scan_pulse.py` build `PoseExecutor` with `object.__new__` and don't set `whole_body`, which `d7d0b83` added (`control/executor.py:38`), so they raise `AttributeError` before checking anything. The runtime always runs the constructor and is unaffected. Fix: `obj.whole_body = False` in both fixtures; Bryan may already have it locally. [ran]
- **Full runtime:** fails stock. With fork, `MUJOCO_GL=cgl` and stubbed Linux scheduler calls, it ran headless in sim but slowly (83-86 Hz instead of 100), measured in a few short runs on a loaded machine. [ran] Those workarounds aren't in the repo.
- **Hardware and ROS 2:** use Linux.

## Try whole-body motion
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/whole_body_scenarios.py runs/whole_body \
  --lift-damping 270 x7-mit-highspeed-v10-base-lift-v4
.venv/bin/python scripts/show_whole_body_results.py runs/whole_body/planar_scenarios_lift_damped.json
```
Results use sim-truth base pose, with one run per scenario. This is exploration, not a benchmark.
