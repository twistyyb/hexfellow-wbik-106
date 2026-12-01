#!/usr/bin/env python3
"""Single-process interactive IK (works on macOS; run the viewer with mjpython).

Runs the repo's own PinkIK controller and the MIT MuJoCo plant in ONE process,
stepped in lockstep at the profile's control rate, with draggable red TCP
targets. Same controller + plant as benchmark/run.py, minus the multi-process
runtime (which relies on Linux fork and can't open a viewer on macOS).

Default (fixed base): UMIPinkIK -> ik_core with profile
x7-gp80-general-trajectory-sim-v2. The base is commanded stationary and the lift
stays locked.

--whole-body: WholeBodyPinkIK -> the same ik_core with planar base coordinates
(profile x7-gp80-whole-body-sim-v3). The base drives when the arms need help;
its pose comes only from the plant's simulated wheel odometry, configurable with
the --odom-* options. The lift stays locked. See docs/WHOLE_BODY.md.

Simulation only; opens no hardware.

  .venv/bin/mjpython scripts/mac_interactive_ik.py                       # viewer
  .venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body          # viewer, base moves
  .venv/bin/python   scripts/mac_interactive_ik.py --headless 6          # no window, self-test
  .venv/bin/python   scripts/mac_interactive_ik.py --whole-body --headless 0   # whole-body self-test
  .venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --wipe --head-camera
                                                    # plus a second window: the robot's head camera

--head-camera opens a second window with the simulated head camera (policy_rgb,
the calibrated ZED intrinsics at 640x360), rendered in its own process from the
plant's state. With --table, ArUco markers found in that image are outlined and
listed. Display only; the image and detections do not feed the controller.

--sense-table (needs --whole-body --table) simulates the robot finding the table
from the ArUco markers on its corners. The hand targets back away from the table
(--sense-backoff, default 0.7 m) so the base reverses and the head camera can see
all four corners. Throughout, the head camera is rendered at the ZED's native
1920x1080; each marker gets a PnP pose, goes to the base frame by forward
kinematics and to the odometry frame by the simulated wheel odometry, and the
sightings are fused into a table pose, size and height
(hexfellow_deploy.wiping.table_sensing). The camera window shows the detections;
the viewer draws the sensed table in orange over the real one. The result is
written to <run>/sensed_table.yaml (same schema as configs/scenes/wipe_table.yaml)
and <run>/table_sensing.json, which also holds the error against the simulated
table (evaluation only; the truth never enters the estimate).

  .venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --sense-table
  .venv/bin/python   scripts/mac_interactive_ik.py --whole-body --table --sense-table --headless 0

With --wipe (or --trajectory), --sense-table then plans around sensed_table.yaml instead of the nominal
table: the keep-out, the wiping lap (starting on the side the robot is outside of, from its odometry
pose) and the recommended base trajectory. Headless, use scripts/run_trajectory.py --sense-table.

  .venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --sense-table --wipe --sides 1

--cubes N (needs --table) puts N 5 cm cubes on the table at random, seeded with
--cube-seed, clear of the edges, the markers and each other. --cube X Y puts one
at X, Y metres in the table frame (origin at the tabletop centre, x away from
the robot, y left); repeat it for more, and combine it with --cubes. Cubes are
free bodies: they can be pushed or picked up. Their starting poses are written
to <run>/cubes.yaml (simulator truth, for scoring).

  .venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --cubes 3 --head-camera
  .venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --cube 0 0.3 --cube -0.1 -0.5

--detect-objects (with --sense-table) finds objects on the table, such as the
cubes, from the head camera's depth image and the sensed table
(hexfellow_deploy.wiping.object_detection): depth pixels become 3D points
(intrinsics, then forward kinematics to the base frame); points over the sensed
tabletop and 1.5-40 cm above its surface are kept; points on the robot itself
are removed using its geometry posed by forward kinematics; the rest are
gridded at 1 cm on the table plane and split into connected blobs, each fitted
with a minimum-area rectangle (centre, size, yaw) and a height. Detections are
fused across frames in the odometry frame. Boxes are drawn in magenta in both
windows and saved to <run>/sensed_objects.yaml; with cubes, table_sensing.json
also scores them against the simulated cubes (evaluation only).
--depth-noise C adds stereo-like depth noise with sigma = C * range^2.

  .venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table --cubes 4 --sense-table --detect-objects

Viewer controls: double-click a red sphere to select it; Ctrl+right-drag moves,
Ctrl+left-drag rotates. 9: link the targets, so dragging one moves both rigidly
(on by default with --whole-body; --no-linked turns it off). R / Space: reset
targets to the current hands, and clear an IK fault if one is latched. Q: quit.
With --whole-body the floor shows a 0.5 m grid, posts every metre (gold at the
origin), a gold marker at the start pose, a green heading arrow on the base and
the base's path in green.

IK faults (e.g. NoSolutionFound when a target is unreachable) LATCH by design in
ik_core: the controller refuses to move again until explicitly reset, and the
plant's motor servos hold the last good reference meanwhile (the base is
commanded to stop). Here a reset builds a fresh controller seeded from the
measured (stationary) robot state, exactly like startup. --auto-reset does this
automatically after a short hold.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import argparse
import json
import threading
import queue
import time
from datetime import datetime
from pathlib import Path

import qpsolvers  # noqa: F401  Required shared-library initialization order (see benchmark/run.py).
import numpy as np
import yaml
import mujoco

from hexfellow_deploy.robot.joints import JOINTS, SIDES, BASE
from hexfellow_deploy.robot.upstream import PROJECT_ROOT
from hexfellow_deploy.robotics.control.motion_profile import controller_config_for_profile, load_motion_profile
from hexfellow_deploy.benchmark.run import initial_state, scene_for_run
from hexfellow_deploy.interactive import make_display_model
from hexfellow_deploy.sim.odometry import OdometrySettings

PROFILE_DIR = PROJECT_ROOT / 'robot_resources/config/control/motion_profiles'
DEFAULT_PROFILE = PROFILE_DIR / 'x7-gp80-general-trajectory-sim-v2.yaml'
WHOLE_BODY_PROFILE = PROFILE_DIR / 'x7-gp80-whole-body-sim-v3.yaml'
WHOLE_BODY_CONFIG = PROJECT_ROOT / 'configs/controller/whole_body_sim.yaml'
URDF = PROJECT_ROOT / 'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf'
ASSEMBLY = PROJECT_ROOT / 'configs/robot/maver_gp80.yaml'


# --------------------------------------------------------------------------- setup
def build(output: Path, profile_path: Path, posture: str, whole_body=False, odometry=None, table=None,
          keepout_margin=None, arm_velocity_limit=None, cubes=(), under_table=False):
    """keepout_margin: with whole_body and a table, the IK keeps the base outside the table inflated by
    the base footprint radius plus this margin (m); None turns the keep-out off. under_table: let the chassis
    go under the tabletop; only the column (what is at tabletop height) stays out, and the chassis keeps
    clear of the legs."""
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    from hexfellow_deploy.control.whole_body_ik import WholeBodyPinkIK
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.simulation import SimulationPlant

    profile = load_motion_profile(profile_path)
    config = controller_config_for_profile(profile, lift_position_margin=0.)
    adapter_config = output / 'controller.yaml'
    settings = dict(measured_pose_tracking=False, arm_velocity_limit_rad_s='profile', lift_velocity_limit_m_s=.025)
    if whole_body:   # the shipped whole-body adapter settings, including its arm speed cap
        settings = yaml.safe_load(WHOLE_BODY_CONFIG.read_text())
    if arm_velocity_limit is not None:   # e.g. a trajectory's arm_speed_cap_rad_s
        settings['arm_velocity_limit_rad_s'] = float(arm_velocity_limit)
    adapter_config.write_text(yaml.safe_dump(dict(settings, motion_profile=str(profile_path))))
    kinematics = Kinematics(URDF, load_assembly(ASSEMBLY))
    adapter_type = WholeBodyPinkIK if whole_body else UMIPinkIK

    planning = {}   # 'keepout', set below once the plant exists; read when the adapter is made

    def make_adapter():
        if planning.get('keepout') is None:
            return adapter_type(kinematics, adapter_config)
        return adapter_type(kinematics, adapter_config, base_keepout=planning['keepout'])
    make_adapter.plan_keepout = None
    dt = config.control_dt
    scene_path = scene_for_run(output, initial_state(posture), dt)
    scene = yaml.safe_load(scene_path.read_text())
    if whole_body:
        # Match the IK's base: a full lap turns the base past 180 degrees, faster than the scene's 0.25 rad/s.
        scene['robot']['base_bounds']['yaw_rad'] = [-2 * np.pi, 2 * np.pi]
        # The scene's x range starts at -1 m, a wall a lap around a table beside the robot runs into.
        scene['robot']['base_bounds']['x_m'] = [-9., 9.]
        scene['robot']['base_actuation']['angular_velocity_limit_rad_s'] = config.base.angular_velocity_limit
    if table:
        from hexfellow_deploy.wiping.table import table_entity
        scene['entities'].append(table_entity(output, table))
        if cubes:
            from hexfellow_deploy.wiping.obstacles import cube_assemblies, write_cube_truth
            assemblies = cube_assemblies(table, cubes)
            scene.setdefault('assemblies', []).extend(assemblies)
            write_cube_truth(output / 'cubes.yaml', table, cubes, assemblies)
    scene_path.write_text(yaml.safe_dump(scene, sort_keys=False))
    plant = SimulationPlant(scene_path, output / 'plant', profile=profile, odometry=odometry,
                            effort_limits=profile.mit_servo.torque_limit_nm, realtime=False)
    plant.acquire()
    mujoco.mj_forward(plant.model, plant.data)
    if whole_body and table and keepout_margin is not None:
        from hexfellow_deploy.wiping.footprint import base_footprint_radius, base_radius_between
        from hexfellow_deploy.wiping.keepout import TableKeepOut, UnderTableKeepOut
        from hexfellow_deploy.wiping.table import TOP_THICKNESS_M
        # Robot geometry and the nominal table description; no simulator pose truth.
        surface = yaml.safe_load(Path(table).read_text())['table']['surface_height_m']
        origin = planar_pose(plant.data)[:2]
        radius = base_footprint_radius(plant.model, plant.data, surface, origin)
        column = base_radius_between(plant.model, plant.data, surface - TOP_THICKNESS_M - .02, surface + .02, origin)

        def plan_keepout(table_path):
            """Keep the base out of this table description, nominal or sensed, from the next adapter on."""
            planning['keepout'] = (UnderTableKeepOut.from_config(column, radius, keepout_margin, path=table_path)
                                   if under_table else TableKeepOut.from_config(radius, keepout_margin, path=table_path))
            return planning['keepout']
        plan_keepout(table)
        make_adapter.plan_keepout = plan_keepout
        if under_table:
            print(f'Base keep-out under the table: column radius {column:.3f} m off the table, chassis radius '
                  f'{radius:.3f} m off the legs, margin {keepout_margin:.3f} m', flush=True)
        else:
            print(f'Base keep-out: footprint radius {radius:.3f} m + margin {keepout_margin:.3f} m', flush=True)
    return make_adapter, plant, dt


def packet(measured):
    """Encoder feedback in the adapter's sensor-packet format."""
    return dict(timestamp_s=measured['timestamp_s'],
                joint_positions={n: float(measured['joint_positions'][n]) for n in JOINTS},
                joint_velocities={n: float(measured['joint_velocities'][n]) for n in JOINTS},
                gripper_state=dict(left='closed', right='closed'))


# --------------------------------------------------------------------------- frames
def site_world(data, side):
    site = data.site(side + '_tcp')
    return site.xpos.copy(), site.xmat.reshape(3, 3).copy()


def body_frame(data):
    base = data.body(BASE)
    return base.xpos.copy(), base.xmat.reshape(3, 3).copy()


def into_frame(frame, position, rotation):
    origin, frame_rotation = frame
    return frame_rotation.T @ (position - origin), frame_rotation.T @ rotation


def rotation_error_deg(a, b):
    cos = np.clip((np.trace(a.T @ b) - 1) / 2, -1., 1.)
    return float(np.degrees(np.arccos(cos)))


def planar_pose(data):
    position, rotation = body_frame(data)
    return np.r_[position[:2], np.arctan2(rotation[1, 0], rotation[0, 0])]


# --------------------------------------------------------------------------- controller
class Loop:
    def __init__(self, make_adapter, plant, dt, auto_reset_s=None, whole_body=False):
        self.make_adapter, self.plant, self.dt = make_adapter, plant, dt
        self.auto_reset_s = auto_reset_s
        self.whole_body = whole_body
        # Targets live in the world (what the operator drags). The fixed-base
        # adapter takes them in the base frame; the whole-body adapter in the
        # odometry frame, which is the base pose at startup. That startup pose is
        # part of the scene definition, read once before anything moves.
        self.odometry_frame = body_frame(plant.data)
        self.step_index = 0
        self.faults = 0
        self.fault = None            # latched fault message, or None
        self.fault_time = 0.
        self.status = 'starting'
        self.solve_ms = 0.
        self.base_command = np.zeros(3)
        self.last_command = None     # (command, mit) of the last good tick
        # Optional trajectory velocities sent with the targets: ({side: body twist}, {side: body acceleration}).
        self.target_derivatives = None
        # Called with each new adapter (startup and fault reset), e.g. to apply trajectory options.
        self.configure_adapter = None
        self.start_controller()

    def start_controller(self):
        """Fresh controller seeded from the measured state (startup and fault reset)."""
        self.reset_targets()
        self.target_derivatives = None
        self.adapter = self.make_adapter()
        if self.configure_adapter is not None:
            self.configure_adapter(self.adapter)
        self.adapter.track(self.adapter_targets())
        if self.whole_body:
            self.adapter.initialize_reference(packet(self.plant.read()), self.plant.read_odometry())
        else:
            self.adapter.initialize_reference(packet(self.plant.read()))
        self.fault = None
        self.status = 'TRACKING'

    def reset(self):
        """R key: clear a latched fault if any, and snap targets to the hands."""
        if self.fault is not None:
            try:
                self.start_controller()
                print('Controller reset; tracking resumed.', flush=True)
            except (RuntimeError, ValueError) as error:   # e.g. robot still moving
                self.status = f'reset refused: {error}'
                print(self.status, flush=True)
        else:
            self.reset_targets()

    def adapter_targets(self):
        frame = self.odometry_frame if self.whole_body else body_frame(self.plant.data)
        return {s: into_frame(frame, *self.targets[s]) for s in SIDES}

    def reset_targets(self):
        self.targets = {s: site_world(self.plant.data, s) for s in SIDES}

    def hold_base(self):
        """After a fault: keep the last good arm reference, command the base to stop."""
        if not self.whole_body or self.last_command is None:
            return
        command, mit = self.last_command
        self.base_command = np.zeros(3)
        self.plant.submit(self.step_index, dict(command, base_velocity_body=[0., 0., 0.]), mit)

    def tick(self):
        if self.fault is not None:
            # Latched: send nothing new; the plant's servos hold the last good reference.
            if self.auto_reset_s is not None and self.plant.data.time - self.fault_time >= self.auto_reset_s:
                self.reset()
            if self.step_index > 0:      # the plant only steps after its first reference
                self.plant.advance(self.dt)
            return
        measured = self.plant.read()
        if self.target_derivatives is None:
            self.adapter.track(self.adapter_targets())
        else:
            twists, accelerations = self.target_derivatives
            self.adapter.track(self.adapter_targets(), body_twists=twists, body_accelerations=accelerations,
                               sample_timestamp_s=measured['timestamp_s'])
        began = time.perf_counter()
        try:
            if self.whole_body:
                joints, base_command, _ = self.adapter.step(packet(measured), self.plant.read_odometry())
            else:
                joints, _ = self.adapter.step(packet(measured))
                base_command = [0., 0., 0.]
        except RuntimeError as error:
            self.faults += 1
            self.fault = str(error)
            self.fault_time = self.plant.data.time
            self.status = 'FAULT (press R to reset)' if self.auto_reset_s is None else 'FAULT (auto-reset)'
            print(f'IK fault: {error}', flush=True)
            self.reset_targets()
            self.target_derivatives = None
            self.hold_base()
            if self.step_index > 0:
                self.plant.advance(self.dt)
            return
        self.solve_ms = (time.perf_counter() - began) * 1000
        result = self.adapter.last_result
        self.status = result.diagnostics.status
        self.step_index += 1
        self.base_command = np.asarray(base_command, dtype=float)
        command = dict(joint_positions=joints, base_velocity_body=list(base_command),
                       gripper_open=dict(left=None, right=None))
        self.last_command = (command, result.mit)
        self.plant.submit(self.step_index, command, result.mit)
        self.plant.advance(self.dt)

    def errors(self):
        """Hand errors in the world, from simulator truth: evaluation and display only."""
        out = {}
        for s in SIDES:
            position, rotation = site_world(self.plant.data, s)
            target_position, target_rotation = self.targets[s]
            out[s] = (1000 * np.linalg.norm(target_position - position),
                      rotation_error_deg(target_rotation, rotation))
        return out


# --------------------------------------------------------------------------- modes
def run_headless(loop, seconds):
    """Scripted self-test: right target traces a 6 cm circle, then holds."""
    center, rotation = loop.targets['right']
    steps = int(seconds / loop.dt)
    worst = 0.
    for i in range(steps):
        t = i * loop.dt
        phase = min(t / max(seconds - 1.5, 1e-6), 1.) * 2 * np.pi
        loop.targets['right'] = (center + .06 * np.array([0., np.sin(phase), 1 - np.cos(phase)]), rotation)
        loop.tick()
        if i > 50:
            worst = max(worst, loop.errors()['right'][0])
        if i % 100 == 0:
            e = loop.errors()
            print(f't={t:5.2f}s  status={loop.status:<10}  right err {e["right"][0]:6.2f} mm '
                  f'{e["right"][1]:5.2f} deg  solve {loop.solve_ms:5.2f} ms', flush=True)
    e = loop.errors()['right']
    print(f'\nDone: worst tracking error {worst:.1f} mm, final {e[0]:.2f} mm / {e[1]:.2f} deg, '
          f'IK faults {loop.faults}')


def _smooth(t, duration):
    a = np.clip(t / duration, 0., 1.)
    return a * a * a * (a * (6 * a - 15) + 10)


def _rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


WHOLE_BODY_MOVES = {
    # name: (move duration s, function(start position, start rotation, base origin, fraction) -> pose)
    'forward_1m': (6., lambda p, r, c, a: (p + [a, 0., 0.], r)),
    'back_1m': (6., lambda p, r, c, a: (p + [-a, 0., 0.], r)),
    'sideways_1m': (6., lambda p, r, c, a: (p + [0., a, 0.], r)),
    'turn_90deg': (6., lambda p, r, c, a: (c + _rz(a * np.pi / 2) @ (p - c), _rz(a * np.pi / 2) @ r)),
}


def run_whole_body_moves(loop, settle_s=3.):
    """Whole-body self-test: both hand targets move together far beyond arm reach.

    Each move starts from where the previous one ended. Errors and the true base
    pose come from simulator truth and are used for scoring only.
    """
    results = {}
    for name, (duration, pose) in WHOLE_BODY_MOVES.items():
        start = {s: loop.targets[s] for s in SIDES}
        base_start = planar_pose(loop.plant.data)
        center = np.r_[base_start[:2], 0.]
        worst = 0.
        faults_before = loop.faults
        steps = int((duration + settle_s) / loop.dt)
        for i in range(steps):
            fraction = _smooth(i * loop.dt, duration)
            loop.targets = {s: pose(start[s][0], start[s][1], center, fraction) for s in SIDES}
            loop.tick()
            if loop.fault is not None:
                break
            worst = max(worst, *(e[0] for e in loop.errors().values()))
        errors = loop.errors()
        truth = planar_pose(loop.plant.data)
        odom = np.asarray(loop.plant.read_odometry()['odom'])
        start_xy, start_rotation = loop.odometry_frame[0][:2], loop.odometry_frame[1][:2, :2]
        truth_in_odom = np.r_[start_rotation.T @ (truth[:2] - start_xy), truth[2] - planar_pose_from(loop.odometry_frame)]
        results[name] = dict(
            worst_mm=worst, final_mm=max(e[0] for e in errors.values()),
            final_deg=max(e[1] for e in errors.values()),
            base_travel_m=float(np.linalg.norm(truth[:2] - base_start[:2])),
            base_turn_deg=float(np.degrees(truth[2] - base_start[2])),
            odom_error_mm=float(1000 * np.linalg.norm(odom[:2] - truth_in_odom[:2])),
            faults=loop.faults - faults_before, fault=loop.fault, status=loop.status)
        r = results[name]
        print(f'{name:<12} hand worst {r["worst_mm"]:6.1f} mm  final {r["final_mm"]:5.2f} mm / {r["final_deg"]:4.2f} deg  '
              f'base moved {r["base_travel_m"]:.2f} m, turned {r["base_turn_deg"]:5.1f} deg  '
              f'odom err {r["odom_error_mm"]:.1f} mm  faults {r["faults"]}  {r["status"]}', flush=True)
        if loop.fault is not None:
            break
    return results


def planar_pose_from(frame):
    return float(np.arctan2(frame[1][1, 0], frame[1][0, 0]))


# --------------------------------------------------------------------------- trajectories
class TrajectoryPlayback:
    """Plays a trajectory into a Loop: hand targets with velocities, and the base reference, every tick.

    Call before_tick() before loop.tick() and after_tick() after it. Time stops while paused or faulted.
    """

    def __init__(self, loop, trajectory, options, reference=None, name='trajectory'):
        from hexfellow_deploy.trajectory.follow import TrajectoryFollower
        self.loop, self.trajectory, self.options, self.reference, self.name = loop, trajectory, options, reference, name
        self.follower = TrajectoryFollower(trajectory, options, loop.odometry_frame)
        self.time, self.paused = 0., False
        loop.configure_adapter = self.configure
        self.configure(loop.adapter)

    def configure(self, adapter):
        """Applied to every new controller: startup and each fault reset."""
        options = self.options
        adapter.set_base_damping(options.base_damping_linear, options.base_damping_yaw)
        adapter.set_free_pad_roll('right', options.free_pad_roll, options.pad_roll_cost)
        adapter.set_arm_posture_scale(options.arm_posture_scale)
        if options.right_arm_rest_rad is not None:
            adapter.set_arm_rest_pose('right', options.right_arm_rest_rad)
        if options.delay_compensation:
            from hexfellow_deploy.control.base_estimate import PredictedBaseEstimate
            adapter.base_estimate = PredictedBaseEstimate(options.assumed_odometry_delay_s)
        self.follower.left_in_base = None

    @property
    def done(self):
        return self.time >= self.trajectory.duration

    def before_tick(self):
        if self.paused or self.loop.fault is not None:
            self.loop.target_derivatives = None
            return
        poses, twists, accelerations = self.follower.targets(self.time, self.loop.adapter)
        self.loop.targets = poses
        self.loop.target_derivatives = None if twists is None else (twists, accelerations)
        if self.reference is not None:
            self.loop.adapter.set_base_reference(self.reference(min(self.time, self.trajectory.duration)),
                                                 position_cost=self.options.base_reference_cost,
                                                 yaw_cost=self.options.base_reference_yaw_cost)

    def after_tick(self):
        if not self.paused and self.loop.fault is None:
            self.time += self.loop.dt

    def path_ahead(self, side='right', seconds=6., step=.1):
        """Upcoming target positions, for drawing."""
        times = self.time + np.arange(0., seconds + step / 2, step)
        return [self.trajectory.sample(min(t, self.trajectory.duration))[side].position for t in times]


def trajectory_options(source, **overrides):
    """(document, FollowOptions) for a trajectory file or document, with command-line overrides. Read
    before building the controller, since some options (the arm speed cap) shape it."""
    from hexfellow_deploy.trajectory import FollowOptions
    document = source if isinstance(source, dict) else yaml.safe_load(Path(source).read_text())
    return document, FollowOptions.from_dict(document.get('options')).updated(**overrides)


def load_playback(loop, source, table=None, baseline=None, baseline_settings=None, **overrides):
    """source: a trajectory YAML path or an already parsed document; for a wiping lap, its optional
    base_reference: section sets BaseReferenceSettings (e.g. behind_m). table: the table description to plan
    around, nominal or sensed. overrides: FollowOptions fields (None leaves the file's value). With
    base_reference on, wiping laps use Eva's recommended base trajectory and other trajectories one
    computed from the hand path. Both start from the base's odometry pose, never simulator truth.
    baseline: 'drive-stop-wipe' or 'base-locked' replays a wiping lap with the base parked while the hand
    wipes (wiping/baselines.py)."""
    from hexfellow_deploy.trajectory import trajectory_from_spec
    document, options = trajectory_options(source, **overrides)
    keepout = loop.adapter.core._base_keepout
    base = np.asarray(loop.plant.read_odometry()['odom'], dtype=float)
    if baseline is not None:
        from hexfellow_deploy.wiping import baselines
        from hexfellow_deploy.wiping.table import TABLE_CONFIG
        settings = baseline_settings or baselines.BaselineSettings()
        document = baselines.baseline_document(baseline, document, table or TABLE_CONFIG, settings)
        trajectory, reference, wiping = baselines.baseline(
            baseline, trajectory_from_spec(document, dict(loop.targets), table, base_xy_yaw=base), base,
            keepout, baselines.lap_parameters(document), settings)
        options = options.updated(base_reference_cost=settings.lock_cost, base_reference_yaw_cost=settings.lock_cost / 2)
        playback = TrajectoryPlayback(loop, trajectory, options, reference, f"{document.get('name', 'wipe')}_{baseline}")
        playback.wiping = wiping
        return playback
    trajectory = trajectory_from_spec(document, dict(loop.targets), table, base_xy_yaw=base)
    reference = None
    if options.base_reference and callable(getattr(trajectory, 'stroke_frame', None)):
        from hexfellow_deploy.wiping.base_reference import BaseReferenceSettings, base_reference
        reference = base_reference(trajectory, base, keepout, BaseReferenceSettings(**document.get('base_reference', {})))
    elif options.base_reference:
        from hexfellow_deploy.trajectory.base_reference import auto_base_reference
        reference = auto_base_reference(trajectory, base, window_s=options.base_reference_window_s,
                                        lead_s=options.base_reference_lead_s, keepout=keepout)
    name = document.get('name') or (Path(source).stem if not isinstance(source, dict) else 'trajectory')
    return TrajectoryPlayback(loop, trajectory, options, reference, name)


def add_option_arguments(parser):
    """Command-line overrides for FollowOptions; unset flags keep the trajectory file's values."""
    group = parser.add_argument_group('trajectory options (override the file\'s options: section)')
    group.add_argument('--feedforward', action=argparse.BooleanOptionalAction, default=None,
                       help='send trajectory velocities and accelerations with each pose')
    group.add_argument('--free-pad-roll', action=argparse.BooleanOptionalAction, default=None,
                       help='let the right pad turn freely about its own axis')
    group.add_argument('--pad-roll-cost', type=float, default=None, metavar='COST',
                       help='with --free-pad-roll, the remaining cost on the pad roll (default 0.5; normal 2.1)')
    group.add_argument('--idle-arm', choices=['trajectory', 'hold_in_base'], default=None,
                       help="left arm: follow the trajectory, or hold still relative to the base")
    group.add_argument('--base-damping', type=float, nargs=2, metavar=('LINEAR', 'YAW'), default=None,
                       help='damp base speed and yaw rate so it glides (0 0 = off)')
    group.add_argument('--arm-speed-cap', type=float, default=None, metavar='RAD_S',
                       help='arm joint speed cap for this trajectory (default 1.2 from the adapter config)')
    group.add_argument('--arm-posture-scale', type=float, default=None, metavar='X',
                       help='multiply the pull of the arms toward their rest pose (elbow down); 1 = profile')
    group.add_argument('--delay-compensation', action=argparse.BooleanOptionalAction, default=None,
                       help='predict the base pose over the odometry delay from commanded velocity')
    group.add_argument('--assumed-delay', type=float, default=None, metavar='S',
                       help='with --delay-compensation, assume this odometry delay instead of report timestamps')
    group.add_argument('--base-reference', action=argparse.BooleanOptionalAction, default=None,
                       help='guide the base with a soft reference (wiping: recommended trajectory; else from the hand path)')
    group.add_argument('--reference-costs', type=float, nargs=2, metavar=('POSITION', 'YAW'), default=None,
                       help='how strongly the base follows its reference (default 200 50)')
    group.add_argument('--reference-window', type=float, default=None, metavar='S',
                       help='hand-path base reference: averaging window, s')
    group.add_argument('--reference-lead', type=float, default=None, metavar='S',
                       help='hand-path base reference: look this far ahead, s')


def option_overrides(args):
    damping = args.base_damping or (None, None)
    reference_costs = args.reference_costs or (None, None)
    return dict(feedforward=args.feedforward, free_pad_roll=args.free_pad_roll, pad_roll_cost=args.pad_roll_cost,
                idle_arm=args.idle_arm,
                base_damping_linear=damping[0], base_damping_yaw=damping[1],
                arm_speed_cap_rad_s=args.arm_speed_cap, arm_posture_scale=args.arm_posture_scale,
                delay_compensation=args.delay_compensation, assumed_odometry_delay_s=args.assumed_delay,
                base_reference=args.base_reference, base_reference_cost=reference_costs[0],
                base_reference_yaw_cost=reference_costs[1], base_reference_window_s=args.reference_window,
                base_reference_lead_s=args.reference_lead)


def wipe_document(pattern, sides, lead_in_s=10.):
    """--wipe: the lap with a 10 s lead-in, so the base moves to its first pose at about 0.13 m/s
    instead of 0.36 m/s with wipe_lap's own 4 s. The left arm holds still relative to the base: wipe_lap's
    left target sits behind the base when the robot starts away from the first side (after sensing, or
    beside another side), and on the nominal start holding it is slightly better too."""
    return {'name': f'wipe_{pattern}_{sides}', 'source': 'wipe_lap',
            'wipe_lap': {'pattern': pattern, 'sides': sides, 'lead_in_s': lead_in_s},
            'options': {'idle_arm': 'hold_in_base'}}


def add_motion_references(display_path, base_start):
    """Display-only references for seeing the base move: a 0.5 m floor grid, short
    posts every metre, a marker at the start pose and a heading arrow on the base.
    Nothing here collides or exists in the plant."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(display_path)
    root = tree.getroot()
    asset = root.find('asset')
    ET.SubElement(asset, 'texture', name='reference_grid', type='2d', builtin='checker', mark='edge',
                  rgb1='.24 .27 .3', rgb2='.2 .23 .26', markrgb='.85 .85 .85', width='512', height='512')
    ET.SubElement(asset, 'material', name='reference_grid', texture='reference_grid',
                  texuniform='true', texrepeat='2 2', reflectance='0')
    ground = root.find(".//geom[@name='ground']")
    if ground is not None:
        ground.set('material', 'reference_grid')
        ground.attrib.pop('rgba', None)
    world = root.find('worldbody')
    for x in range(-3, 4):
        for y in range(-3, 4):
            ET.SubElement(world, 'geom', type='cylinder', size='.012 .09', pos=f'{x} {y} .09',
                          rgba='.95 .75 .2 1' if x == y == 0 else '.75 .75 .8 1',
                          contype='0', conaffinity='0', group='0')
    x, y, yaw = base_start
    ET.SubElement(world, 'geom', type='cylinder', size='.32 .002', pos=f'{x} {y} .003',
                  rgba='.95 .75 .2 .35', contype='0', conaffinity='0', group='0')
    ET.SubElement(world, 'geom', type='capsule', size='.012',
                  fromto=f'{x} {y} .006 {x + .45*np.cos(yaw)} {y + .45*np.sin(yaw)} .006',
                  rgba='.95 .75 .2 .8', contype='0', conaffinity='0', group='0')
    base = root.find(f".//body[@name='{BASE}']")
    if base is not None:
        ET.SubElement(base, 'geom', type='capsule', size='.015', fromto='0 0 .02 .55 0 .02',
                      rgba='.2 .9 .4 1', contype='0', conaffinity='0', group='0')
        ET.SubElement(base, 'geom', type='sphere', size='.035', pos='.55 0 .02',
                      rgba='.2 .9 .4 1', contype='0', conaffinity='0', group='0')
    tree.write(display_path, encoding='unicode')
    model = mujoco.MjModel.from_xml_path(str(display_path))
    return model, mujoco.MjData(model)


class BaseTrail:
    """Draws the base's path on the floor in the viewer's user scene."""
    def __init__(self, spacing_m=.03, max_points=1500):
        self.spacing, self.max_points = spacing_m, max_points
        self.points = []

    def __init__(self, spacing_m=.03, max_points=1500, height=.012, color=(.2, .9, .4, .9), width=.008):
        self.spacing, self.max_points = spacing_m, max_points
        self.height, self.color, self.width = height, np.array(color, dtype=np.float32), width
        self.points = []

    def update(self, position):
        point = np.array([position[0], position[1], self.height if self.height is not None else position[2]])
        if not self.points or np.linalg.norm(point - self.points[-1]) >= self.spacing:
            self.points.append(point)
            del self.points[:-self.max_points]

    def draw(self, scene):
        draw_polyline(scene, self.points, self.color, self.width)


def draw_polyline(scene, points, color, width):
    """Appends capsules joining the points to a user scene (callers reset scene.ngeom once per frame)."""
    color = np.asarray(color, dtype=np.float32)
    for start, end in zip(points, points[1:]):
        if scene.ngeom >= scene.maxgeom:
            break
        if np.linalg.norm(np.asarray(end) - start) < 1e-6:
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), color)
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(start, float),
                             np.asarray(end, float))
        scene.ngeom += 1


# --------------------------------------------------------------------------- table sensing
SENSED = np.array([1., .55, .1, 1.], dtype=np.float32)     # orange: what the robot believes
OBJECT = np.array([1., .1, 1., 1.], dtype=np.float32)      # magenta: objects it believes are on the table
STALE_OBJECT = np.array([.6, .35, .6, .6], dtype=np.float32)   # dim: not seen for over a second (last known place)
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


class TableSensing:
    """Head-camera table sensing driven from the control loop.

    Each request renders the head camera in the camera process at the current
    joint state and pairs the answer with the wheel-odometry pose read at the
    same instant. Only joint encoders and odometry go in; simulator truth is
    used in evaluation() only."""

    def __init__(self, loop, table_path, output, *, visible=True, window_scale=.75, window_position=None,
                 render_scale=3., exposure=.5, detect_objects=False, depth_noise=0.):
        from hexfellow_deploy.sim.head_camera_window import HeadCameraWindow
        from hexfellow_deploy.wiping import table_sensing
        self.ts, self.loop, self.output = table_sensing, loop, Path(output)
        self.table_path = Path(table_path)
        self.render_scale = render_scale
        self.layout = table_sensing.MarkerLayout.from_yaml(table_path)
        self.estimator = table_sensing.TableEstimator(self.layout)
        self.detect_objects = detect_objects
        if detect_objects:
            from hexfellow_deploy.wiping import object_detection
            self.od = object_detection
            self.tracker = object_detection.ObjectTracker()
        self.last_objects = None
        self.lock, self.answered = threading.Lock(), threading.Event()
        self.pending = {}               # seq -> (sim time, odometry pose)
        self.seq = 0
        self.last_seen = []
        self.log = []
        self.camera = HeadCameraWindow(loop.plant.scene, table=table_path, scale=window_scale, sense=True,
                                       render_scale=render_scale, exposure=exposure, visible=visible,
                                       on_result=self._on_result, base_body=BASE,
                                       detect_objects=detect_objects, depth_noise=depth_noise,
                                       position=window_position)

    def request(self, wait_s=None):
        """Ask for one frame at the current state; optionally wait for its answer."""
        self.seq += 1
        odom = list(self.loop.plant.read_odometry()['odom'])
        with self.lock:
            self.pending[self.seq] = (float(self.loop.plant.data.time), odom)
        self.answered.clear()
        table_base = self._table_in_base(odom) if self.detect_objects else None
        if not self.camera.send(self.loop.plant.data.qpos, self.seq, table_base, sense=True):
            return False
        if wait_s is not None:
            self.answered.wait(wait_s)
        return True

    def preview(self):
        """Show the current state in the camera window (no sensing)."""
        self.camera.send(self.loop.plant.data.qpos)

    def _table_in_base(self, odom):
        """Current table estimate in the base frame at this odometry pose; None until
        at least three markers have been fused (two can mislocate the far side)."""
        estimate = self.estimate()
        if estimate is None or len(estimate['markers_used']) < 3:
            return None
        x, y, yaw = odom
        tx, ty, tyaw = estimate['pose_odometry_xyyaw']
        c, s = np.cos(yaw), np.sin(yaw)
        return dict(pose_xyyaw=[c * (tx - x) + s * (ty - y), -s * (tx - x) + c * (ty - y), tyaw - yaw],
                    size_m=estimate['size_m'], surface_height_m=estimate['surface_height_m'])

    def _on_result(self, message):
        with self.lock:
            entry = self.pending.pop(message['seq'], None)
            for old in [s for s in self.pending if s < message['seq']]:
                del self.pending[old]      # skipped by the camera process; never answered
            if entry is None:
                return
            time_s, odom = entry
            self.last_seen = self.estimator.add(message['markers'], odom)
            objects = message.get('objects')
            if self.detect_objects and objects is not None:
                camera = message.get('camera_in_base')
                in_view = None if camera is None else self.od.in_camera_view(
                    camera['R'], camera['t'], message['k'], message['image_wh'], odom)
                self.tracker.add(objects, odom, time_s, in_view)
                self.last_objects = len(objects)
            self.log.append(dict(seq=message['seq'], time_s=time_s, odom=odom, used=self.last_seen,
                                 markers=message['markers'], process_ms=message.get('process_ms'),
                                 objects=[{k: o[k] for k in ('centre_base', 'size_m', 'yaw_base', 'points')}
                                          for o in objects or []]))
        self.answered.set()

    def estimate(self):
        with self.lock:
            return self.estimator.estimate()

    def objects(self):
        if not self.detect_objects:
            return []
        with self.lock:
            return self.tracker.objects()

    def cube_truth(self):
        """True cube centres in the odometry frame, from the simulator. Scoring only."""
        path = self.output / 'cubes.yaml'
        if not path.exists():
            return {}
        origin, rotation = self.loop.odometry_frame
        cubes = yaml.safe_load(path.read_text())['cubes']
        return {c['name']: (rotation.T @ (self.loop.plant.data.body(c['body']).xpos - origin)).tolist() for c in cubes}

    def object_evaluation(self):
        truth = self.cube_truth()
        if not self.detect_objects or not truth:
            return None
        from hexfellow_deploy.wiping.obstacles import CUBE_SIZE_M
        return self.od.compare_to_truth(self.objects(), truth, CUBE_SIZE_M)

    def evaluation(self, estimate):
        """Error against the simulated table. Scoring only."""
        return None if estimate is None else self.ts.compare_to_truth(estimate, self.table_path)

    def save(self, quiet=False):
        estimate = self.estimate()
        with self.lock:
            log = list(self.log)
            frames, rejected = self.estimator.frames, self.estimator.rejected
        objects = self.objects()
        object_eval = self.object_evaluation()
        if self.detect_objects:
            (self.output / 'sensed_objects.yaml').write_text(yaml.safe_dump(
                dict(source='head camera depth over the sensed table', frame='odometry',
                     objects=[{k: o[k] for k in ('centre_odometry', 'size_m', 'yaw_odometry', 'frames')} for o in objects]),
                sort_keys=False))
        report = dict(estimate=estimate, error_vs_simulated_table=self.evaluation(estimate),
                      objects=objects, object_error_vs_simulated_cubes=object_eval,
                      frames=frames, rejected_sightings=rejected, table_description=str(self.table_path),
                      camera=dict(resolution_wh=[int(round(v * self.render_scale)) for v in
                                                 self.loop.plant.scene.camera_size_wh]),
                      log=log)
        (self.output / 'table_sensing.json').write_text(json.dumps(report, indent=1, default=float))
        if estimate is not None:
            self.ts.write_table_description(estimate, self.layout, self.output / 'sensed_table.yaml')
        if not quiet:
            print(self.summary(estimate), flush=True)
            if self.detect_objects:
                print(self.object_summary(objects, object_eval), flush=True)
            print(f'Wrote {self.output / "sensed_table.yaml"} and table_sensing.json', flush=True)
        return estimate

    def summary(self, estimate):
        if estimate is None:
            return 'Table sensing: fewer than two markers seen; no estimate.'
        x, y, yaw = estimate['pose_odometry_xyyaw']
        e = self.evaluation(estimate)
        return (f'Sensed table: centre x {x:+.3f} m  y {y:+.3f} m  yaw {np.degrees(yaw):+.2f} deg  '
                f'height {estimate["surface_height_m"]:.3f} m  size {estimate["size_m"][0]:.3f} x {estimate["size_m"][1]:.3f} m '
                f'(markers {estimate["markers_used"]}, {estimate["frames"]} frames)\n'
                f'  error vs simulated table: position {e["position_mm"]:.1f} mm  yaw {e["yaw_deg"]:+.2f} deg  '
                f'height {e["height_mm"]:+.1f} mm  size {e["size_mm"][0]:+.1f} / {e["size_mm"][1]:+.1f} mm')

    def object_summary(self, objects, evaluation):
        lines = [f'Objects on the table: {len(objects)}']
        for o in objects:
            x, y, z = o['centre_odometry']
            l, w, h = o['size_m']
            lines.append(f'  centre x {x:+.3f} y {y:+.3f} z {z:.3f} m  size {100*l:.1f} x {100*w:.1f} x {100*h:.1f} cm  '
                         f'yaw {np.degrees(o["yaw_odometry"]):+.0f} deg  ({o["frames"]} frames)')
        if evaluation:
            lines.append(f'  vs simulated cubes: found {evaluation["found"]} of {evaluation["truth"]}, '
                         f'{evaluation["false_positives"]} false positives')
            for r in evaluation['per_object']:
                lines.append(f'    {r["name"]}: ' + ('missed' if not r['found'] else
                             f'position {r["position_mm"]:.1f} mm  centre height {r["centre_height_mm"]:+.1f} mm  '
                             f'size {"/".join(f"{v:+.0f}" for v in r["size_mm"])} mm'))
        return '\n'.join(lines)

    def text(self):
        estimate = self.estimate()
        lines = f'\nTable sensing: markers in view {self.last_seen or "none"}'
        if estimate is None:
            return lines + '  (no estimate yet)'
        x, y, yaw = estimate['pose_odometry_xyyaw']
        e = self.evaluation(estimate)
        lines += (f'  fused {estimate["markers_used"]}'
                  f'\nSensed table: x {x:+.3f} y {y:+.3f} m yaw {np.degrees(yaw):+.1f} deg h {estimate["surface_height_m"]:.3f} m'
                  f'  {estimate["size_m"][0]:.2f} x {estimate["size_m"][1]:.2f} m'
                  f'\nError (eval only): {e["position_mm"]:.0f} mm  {e["yaw_deg"]:+.1f} deg  height {e["height_mm"]:+.0f} mm')
        if self.detect_objects:
            in_view = 'waiting for 3 markers' if self.last_objects is None else f'{self.last_objects} in view'
            objects = self.objects()
            fresh = sum(o['age_s'] <= 1. for o in objects)
            lines += f'\nObjects on table: {len(objects)} tracked, {fresh} seen in the last second ({in_view})'
            evaluation = self.object_evaluation()
            if evaluation:
                found = [r for r in evaluation['per_object'] if r['found']]
                mean = np.mean([r['position_mm'] for r in found]) if found else float('nan')
                lines += (f'\nCubes (eval only): found {evaluation["found"]}/{evaluation["truth"]}, '
                          f'{evaluation["false_positives"]} false, mean error {mean:.0f} mm')
        return lines

    def draw(self, scene):
        """Sensed table outline and fused marker centres, in orange (display only)."""
        estimate = self.estimate()
        if estimate is None:
            return
        origin, rotation = self.loop.odometry_frame       # odometry frame in the world, for display
        def world(p):
            return origin + rotation @ np.asarray(p, dtype=float)
        height = estimate['surface_height_m'] + .004
        corners = [world([cx, cy, height]) for cx, cy in estimate['corners_odometry']]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), SENSED)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .008, a, b)
            scene.ngeom += 1
        with self.lock:
            centers = list(self.estimator.marker_centers().values())
        for center in centers:
            if scene.ngeom >= scene.maxgeom:
                return
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([.02, 0, 0]),
                                world(center), np.eye(3).ravel(), SENSED)
            scene.ngeom += 1
        for obj in self.objects():               # detected objects as magenta wire boxes, dim when stale
            corners = [world(c) for c in obj['corners_odometry']]
            colour = OBJECT if obj['age_s'] <= 1. else STALE_OBJECT
            for a, b in BOX_EDGES:
                if scene.ngeom >= scene.maxgeom:
                    return
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), colour)
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .002, corners[a], corners[b])
                scene.ngeom += 1

    def close(self):
        self.camera.close()


def look_trajectory(start_targets, backoff_m, move_s=6., hold_s=2.):
    """Both hand targets back away from the table together, then hold; the
    whole-body IK reverses the base so the head camera can frame the table.
    Returns (trajectory(t) -> targets or None once done, duration)."""
    def trajectory(t):
        if t > move_s + hold_s:
            return None
        a = _smooth(t, move_s)
        return {s: (start_targets[s][0] + np.array([-backoff_m * a, 0., 0.]), start_targets[s][1]) for s in SIDES}
    return trajectory, move_s + hold_s


def plan_around_table(loop, table_path):
    """Move the keep-out to a new table description (e.g. sensed_table.yaml) and restart the controller
    with it. Load the wiping playback from the same description afterwards."""
    if loop.make_adapter.plan_keepout is not None:
        loop.make_adapter.plan_keepout(table_path)
        loop.start_controller()


def run_sensing_headless(loop, sensing, backoff_m, rate_hz=5.):
    trajectory, duration = look_trajectory(dict(loop.targets), backoff_m)
    every = max(1, round(1. / (rate_hz * loop.dt)))
    for i in range(int(duration / loop.dt) + 1):
        targets = trajectory(i * loop.dt)
        if targets is not None and loop.fault is None:
            loop.targets = targets
        loop.tick()
        if i % every == 0:
            sensing.request(wait_s=10.)
            if i % (every * 5) == 0:
                odom = loop.plant.read_odometry()['odom']
                print(f't={i * loop.dt:4.1f}s  base odom x {odom[0]:+.2f} m  markers in view {sensing.last_seen}  '
                      f'IK {loop.status}', flush=True)
    return sensing.save()


class SenseThenWipe:
    """--sense-table with --wipe: back away and sense the table, come back to the
    start pose, then wipe a lap of the table while sensing (and object detection)
    keep running. The lap follows the nominal table description, or with
    table_source='sensed' the sensed one (sensed_table.yaml) when there is one."""

    def __init__(self, loop, sensing, nominal_table, backoff_m, pattern, sides, table_source='nominal',
                 return_s=6., settle_s=1.):
        self.loop, self.sensing = loop, sensing
        self.nominal_table, self.pattern, self.sides, self.table_source = nominal_table, pattern, sides, table_source
        self.start = dict(loop.targets)
        self.look, self.look_s = look_trajectory(self.start, backoff_m)
        self.backed = {s: (self.start[s][0] + np.array([-backoff_m, 0., 0.]), self.start[s][1]) for s in SIDES}
        self.return_s = return_s
        self.wipe_at = self.look_s + return_s + settle_s
        self.wipe = self.wipe_s = self.table_used = None

    def phase(self, t):
        if t < self.look_s:
            return 'sensing (backing off)'
        if t < self.wipe_at:
            return 'returning to the table'
        return 'wiping' if self.wipe_s is None or t - self.wipe_at <= self.wipe_s else 'lap done'

    def _build(self):
        from hexfellow_deploy.wiping.path import wipe_lap
        estimate = self.sensing.save()
        sensed = self.sensing.output / 'sensed_table.yaml'
        if self.table_source == 'sensed' and estimate is not None and sensed.exists():
            self.table_used = sensed
        else:
            if self.table_source == 'sensed':
                print('No sensed table; wiping the nominal table instead.', flush=True)
            self.table_used = Path(self.nominal_table)
        self.wipe, self.wipe_s = wipe_lap(self.start, self.table_used, self.pattern, sides=self.sides)
        print(f'Wiping lap ({self.pattern}) on the {"sensed" if self.table_used != Path(self.nominal_table) else "nominal"} '
              f'table ({self.table_used}): {self.wipe_s:.0f} s', flush=True)

    def __call__(self, t):
        if t < self.look_s:
            return self.look(t)
        if t < self.wipe_at:
            a = _smooth(t - self.look_s, self.return_s)
            return {s: (self.backed[s][0] + a * (self.start[s][0] - self.backed[s][0]), self.start[s][1]) for s in SIDES}
        if self.wipe is None:
            self._build()
        return self.wipe(min(t - self.wipe_at, self.wipe_s))    # hold the end pose, as --wipe does

    @property
    def duration(self):
        return None if self.wipe_s is None else self.wipe_at + self.wipe_s


def run_sense_wipe_headless(loop, sensing, sequence, coverage, rate_hz=5.):
    """The --sense-table --wipe sequence without a window; prints progress and the result."""
    every = max(1, round(1. / (rate_hz * loop.dt)))
    i = 0
    while sequence.duration is None or i * loop.dt <= sequence.duration + 1.:
        t = i * loop.dt
        targets = sequence(t)
        if targets is not None and loop.fault is None:
            loop.targets = targets
        loop.tick()
        coverage.update(site_world(loop.plant.data, 'right')[0])
        if i % every == 0:
            sensing.request(wait_s=10.)
        if i % round(5. / loop.dt) == 0:
            evaluation = sensing.object_evaluation() if sensing.detect_objects else None
            cubes = '' if not evaluation else (f'  cubes tracked {len(sensing.objects())}, '
                                               f'found {evaluation["found"]}/{evaluation["truth"]}')
            print(f't={t:5.1f}s  {sequence.phase(t):<22}  covered {100 * coverage.fraction:4.1f}%{cubes}  '
                  f'IK {loop.status} faults {loop.faults}', flush=True)
        i += 1
    print(f'Table covered: {100 * coverage.fraction:.1f}%  IK faults {loop.faults}', flush=True)
    return sensing.save()


LINK_KEY = ord('9')   # every letter is already a MuJoCo viewer shortcut
PAUSE_KEY = ord('8')
PATH_AHEAD_COLOR = (1., .55, .1, .9)     # upcoming right-hand target path
HAND_TRACE_COLOR = (.25, .6, 1., .8)     # where the right pad actually went


def run_viewer(loop, output, linked=False, playback=None, speed=1., coverage=None, trajectory=None,
               head_camera=None, head_camera_fps=30., sensing=None, sensing_rate_hz=5., trajectory_s=None,
               after_sensing=None):
    """playback: a TrajectoryPlayback. trajectory: a scripted function t -> targets (None when over),
    used by --sense-table. after_sensing: called once the table is sensed; returns the playback to run next."""
    import mujoco.viewer
    model, data = make_display_model(output / 'plant' / 'plant.xml')
    if loop.whole_body:
        model, data = add_motion_references(output / 'plant' / 'interactive_display.xml',
                                            planar_pose(loop.plant.data))
    mocap = {s: model.body(f'{s}_drag_target').mocapid[0] for s in SIDES}
    handle_side = {model.body(f'{s}_drag_target').id: s for s in SIDES}
    handle_ids = set(handle_side)
    trail = BaseTrail()
    hand_trace = BaseTrail(spacing_m=.01, max_points=3000, height=None, color=HAND_TRACE_COLOR, width=.004)
    quat = np.zeros(4)

    def write_handles():
        for s in SIDES:
            position, rotation = loop.targets[s]
            data.mocap_pos[mocap[s]] = position
            mujoco.mju_mat2Quat(quat, rotation.reshape(-1))
            data.mocap_quat[mocap[s]] = quat

    def read_handles(selected):
        """Take the dragged handle's pose. When linked, move the other target rigidly with it."""
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix, data.mocap_quat[mocap[selected]])
        position, rotation = data.mocap_pos[mocap[selected]].copy(), matrix.reshape(3, 3)
        if linked:
            old_position, old_rotation = loop.targets[selected]
            turn = rotation @ old_rotation.T
            other = 'right' if selected == 'left' else 'left'
            other_position, other_rotation = loop.targets[other]
            loop.targets[other] = (position + turn @ (other_position - old_position), turn @ other_rotation)
        loop.targets[selected] = (position, rotation)

    def show_plant():
        data.qpos[:] = loop.plant.data.qpos
        data.qvel[:] = 0
        data.xfrc_applied[:] = 0
        mujoco.mj_forward(model, data)

    events = queue.SimpleQueue()
    show_plant()
    write_handles()
    render_every = max(1, round(speed * (1 / 60) / loop.dt))
    mode = 'whole-body PinkIK (base moves)' if loop.whole_body else 'single-process PinkIK + MIT plant'
    with mujoco.viewer.launch_passive(model, data, key_callback=events.put,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = data.body(BASE).xpos + np.array([.25, 0, .7])
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.7, 135, -20
        with viewer.lock():
            viewer.opt.geomgroup[5] = 1
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = False
        followed_base = data.body(BASE).xpos.copy()
        next_time = time.perf_counter()
        tick = 0
        camera_period = 1. / max(head_camera_fps, 1e-3)
        next_camera = 0.
        next_sense = 0.
        saved = False
        while viewer.is_running():
            while not events.empty():
                key = events.get()
                if key in (ord('Q'), 256):
                    return
                if key == LINK_KEY:
                    linked = not linked
                    print(f'Targets {"linked" if linked else "independent"}', flush=True)
                if key == PAUSE_KEY and playback is not None:
                    playback.paused = not playback.paused
                    print(f'Trajectory {"paused" if playback.paused else "resumed"} at {playback.time:.1f} s', flush=True)
                if key in (32, ord('R')):
                    loop.reset()
                    with viewer.lock():
                        write_handles()
            with viewer.lock():
                if loop.fault is not None:
                    viewer.perturb.active = 0   # ignore drags while faulted
                    write_handles()
                elif viewer.perturb.select in handle_ids:
                    read_handles(handle_side[viewer.perturb.select])
                else:
                    viewer.perturb.active = 0   # only the red handles are draggable
                if playback is not None:
                    playback.before_tick()
                elif trajectory is not None and loop.fault is None:
                    targets = trajectory(tick * loop.dt)
                    if targets is not None:     # None: the scripted motion is over; drags work again
                        loop.targets = targets
            loop.tick()
            if playback is not None:
                playback.after_tick()
            tick += 1
            hand_now = site_world(loop.plant.data, 'right')[0]
            if coverage is not None:
                coverage.update(hand_now)
            if playback is not None:
                hand_trace.update(hand_now)
            if head_camera is not None and time.perf_counter() >= next_camera:
                head_camera.send(loop.plant.data.qpos)
                next_camera = time.perf_counter() + camera_period
            if sensing is not None and playback is None and time.perf_counter() >= next_sense:
                sensing.request()
                next_sense = time.perf_counter() + 1. / max(sensing_rate_hz, 1e-3)
                next_camera = time.perf_counter() + camera_period
            elif sensing is not None and time.perf_counter() >= next_camera:
                sensing.preview()             # smooth picture between sensing frames
                next_camera = time.perf_counter() + camera_period
            if sensing is not None and not saved and trajectory_s is not None and tick * loop.dt > trajectory_s + .5:
                sensing.save()
                saved = True
                if after_sensing is not None:
                    playback, trajectory = after_sensing(), None
                    hand_trace = BaseTrail(spacing_m=.01, max_points=3000, height=None, color=HAND_TRACE_COLOR, width=.004)
            if tick % render_every == 0:
                e = loop.errors()
                with viewer.lock():
                    show_plant()
                    write_handles()
                    viewer.user_scn.ngeom = 0
                    if loop.whole_body:     # keep the camera on the robot as it drives
                        base_now = data.body(BASE).xpos.copy()
                        viewer.cam.lookat[:2] += (base_now - followed_base)[:2]
                        followed_base = base_now
                        trail.update(base_now)
                        trail.draw(viewer.user_scn)
                    if coverage is not None:
                        coverage.draw(viewer.user_scn)
                    if playback is not None:
                        draw_polyline(viewer.user_scn, playback.path_ahead(), PATH_AHEAD_COLOR, .005)
                        hand_trace.draw(viewer.user_scn)
                    if sensing is not None:
                        sensing.draw(viewer.user_scn)
                lines = (f'IK: {loop.status}  (solve {loop.solve_ms:.1f} ms, faults {loop.faults})\n'
                         f'Position error L/R: {e["left"][0]:.1f} / {e["right"][0]:.1f} mm\n'
                         f'Rotation error L/R: {e["left"][1]:.1f} / {e["right"][1]:.1f} deg')
                if loop.whole_body:
                    odom = loop.plant.read_odometry()['odom']
                    vx, vy, wz = loop.base_command
                    lines += (f'\nBase (odometry): x {odom[0]:+.2f} m  y {odom[1]:+.2f} m  yaw {np.degrees(odom[2]):+.0f} deg'
                              f'\nBase command: {np.hypot(vx, vy):.2f} m/s  {np.degrees(wz):+.0f} deg/s')
                if coverage is not None:
                    lines += f'\nTable covered: {100 * coverage.fraction:.1f}%'
                if playback is not None:
                    o = playback.options
                    lines += (f'\nTrajectory {playback.name}: {playback.time:.1f} / {playback.trajectory.duration:.1f} s'
                              f'{"  PAUSED (8)" if playback.paused else ""}'
                              f'\nOptions: feedforward {"on" if o.feedforward else "off"}, '
                              f'pad roll {"free" if o.free_pad_roll else "fixed"}, left arm {o.idle_arm}, '
                              f'base damping {o.base_damping_linear:g}/{o.base_damping_yaw:g}, '
                              f'delay comp {"on" if o.delay_compensation else "off"}, '
                              f'base ref {"on" if playback.reference is not None else "off"}')
                if hasattr(trajectory, 'phase'):
                    lines += f'\nPhase: {trajectory.phase(tick * loop.dt)}'
                if sensing is not None:
                    lines += sensing.text()
                controls = (f'Targets {"LINKED" if linked else "independent"} (9 toggles) | '
                            'R / Space: reset targets / clear fault | Q: quit')
                if playback is not None:
                    controls = '8: pause/resume trajectory | ' + controls
                viewer.set_texts([
                    (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                     f'SIMULATION | {mode}', lines),
                    (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                     'Double-click red sphere; Ctrl+right drag moves; Ctrl+left drag rotates', controls)])
                viewer.sync()
            next_time += loop.dt / speed
            lag = next_time - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
            elif lag < -.1:          # fell behind (e.g. window dragged): don't try to catch up
                next_time = time.perf_counter()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--whole-body', action='store_true',
                        help='let the base move as part of the IK (profile x7-gp80-whole-body-sim-v3)')
    parser.add_argument('--profile', type=Path, default=None)
    parser.add_argument('--table', type=Path, nargs='?', const=PROJECT_ROOT / 'configs/scenes/wipe_table.yaml', default=None,
                        help='add the wiping table from this description (default configs/scenes/wipe_table.yaml)')
    parser.add_argument('--speed', type=float, default=1., help='viewer playback speed; capped by how fast the sim runs')
    parser.add_argument('--sides', type=int, default=4, choices=range(1, 5), help='table sides to wipe with --wipe')
    parser.add_argument('--wipe', nargs='?', const='zigzag', choices=['zigzag', 'circles'],
                        help='right hand wipes a lap of the table in this pattern (needs --whole-body --table)')
    parser.add_argument('--keepout-margin', type=float, default=.05, metavar='M',
                        help='with --whole-body --table, the IK keeps the base this far beyond its footprint radius '
                             'from the table (default 0.05)')
    parser.add_argument('--no-keepout', action='store_true', help='turn the table keep-out off, for comparison')
    parser.add_argument('--trajectory', type=Path, default=None, metavar='FILE',
                        help='play a hand trajectory from a YAML file (needs --whole-body); see docs/TRAJECTORIES.md')
    parser.add_argument('--baseline', choices=['drive-stop-wipe', 'base-locked'], default=None,
                        help='replay the wiping lap with the base parked while the hand wipes (with --wipe or a wipe_lap --trajectory)')
    add_option_arguments(parser)
    parser.add_argument('--posture', default='nominal', choices=['nominal', 'extended', 'heldout', 'extended_offset'])
    parser.add_argument('--headless', type=float, metavar='SECONDS',
                        help='run a scripted self-test without a window (with --whole-body, SECONDS is ignored)')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--linked', action=argparse.BooleanOptionalAction, default=None,
                        help='dragging one target moves both rigidly (default: on with --whole-body); key 9 toggles')
    parser.add_argument('--head-camera', action='store_true',
                        help='open a second window with the robot head camera view (policy_rgb); '
                             'with --table, ArUco detections are drawn on it')
    parser.add_argument('--head-camera-fps', type=float, default=30., metavar='HZ',
                        help='head camera window frame rate (wall clock), also with --sense-table')
    parser.add_argument('--head-camera-scale', type=float, default=.75, metavar='X',
                        help='head camera window size as a multiple of 640x360 (default 0.75: 480x270); '
                             'also with --sense-table')
    parser.add_argument('--head-camera-pos', type=int, nargs=2, default=None, metavar=('X', 'Y'),
                        help='head camera window top-left corner in screen points '
                             '(default: top-right corner of the screen)')
    parser.add_argument('--cubes', type=int, default=0, metavar='N',
                        help='put N 5 cm cubes on the table at random (needs --table)')
    parser.add_argument('--cube', type=float, nargs=2, action='append', default=[], metavar=('X', 'Y'),
                        help='put a cube at X Y m in the table frame; repeat for more (needs --table)')
    parser.add_argument('--cube-seed', type=int, default=0, help='random seed for --cubes placement')
    parser.add_argument('--sense-table', action='store_true',
                        help='simulate finding the table from its ArUco markers with the head camera '
                             '(needs --whole-body --table); with --wipe, then wipe around the sensed table')
    parser.add_argument('--detect-objects', action='store_true',
                        help='with --sense-table: find objects (e.g. the cubes) on the table from head-camera depth')
    parser.add_argument('--depth-noise', type=float, default=0., metavar='C',
                        help='with --detect-objects: depth noise sigma = C * range^2 (C in 1/m; ZED-like ~0.005)')
    parser.add_argument('--wipe-table', choices=['nominal', 'sensed'], default='nominal',
                        help='with --sense-table --wipe: wipe the nominal table (default) or the sensed one. The '
                             'wipe path sits at a right-wrist joint limit: a table sensed ~5 mm low faults it')
    parser.add_argument('--sense-backoff', type=float, default=.7, metavar='M',
                        help='how far the robot backs away to frame the table with --sense-table')
    parser.add_argument('--sense-rate', type=float, default=5., metavar='HZ',
                        help='head camera frames per second used for table sensing')
    parser.add_argument('--auto-reset', type=float, nargs='?', const=.5, default=None, metavar='SECONDS',
                        help='automatically reset the controller this long after an IK fault (default 0.5 s)')
    odometry = parser.add_argument_group('simulated wheel odometry (--whole-body; defaults are ideal)')
    odometry.add_argument('--odom-delay', type=float, default=0., metavar='S', help='report latency in seconds')
    odometry.add_argument('--odom-rate', type=float, default=0., metavar='HZ', help='report rate; 0 = every physics step')
    odometry.add_argument('--odom-xy-scale', type=float, default=1., help='distance scale error, e.g. 1.02')
    odometry.add_argument('--odom-yaw-scale', type=float, default=1., help='heading scale error')
    odometry.add_argument('--odom-xy-noise', type=float, default=0., metavar='M', help='white noise per report on x and y')
    odometry.add_argument('--odom-yaw-noise', type=float, default=0., metavar='RAD', help='white noise per report on yaw')
    args = parser.parse_args()
    profile = (args.profile or (WHOLE_BODY_PROFILE if args.whole_body else DEFAULT_PROFILE)).resolve()
    settings = OdometrySettings(delay_s=args.odom_delay, rate_hz=args.odom_rate, xy_scale=args.odom_xy_scale,
                                yaw_scale=args.odom_yaw_scale, xy_noise_m=args.odom_xy_noise,
                                yaw_noise_rad=args.odom_yaw_noise)
    if not args.whole_body and not settings.ideal:
        parser.error('--odom-* options need --whole-body')
    if args.wipe and not (args.whole_body and args.table):
        parser.error('--wipe needs --whole-body and --table')
    if args.trajectory and not args.whole_body:
        parser.error('--trajectory needs --whole-body')
    if args.baseline and not (args.wipe or args.trajectory):
        parser.error('--baseline needs --wipe or a wipe_lap --trajectory')
    if args.trajectory and args.wipe:
        parser.error('use either --trajectory or --wipe')
    if args.head_camera and args.headless is not None:
        parser.error('--head-camera needs the viewer (no --headless)')
    if (args.cubes or args.cube) and not args.table:
        parser.error('--cubes / --cube need --table')
    if args.cubes < 0:
        parser.error('--cubes must be zero or more')
    cubes = [(x, y, 0.) for x, y in args.cube]
    if args.cubes:
        from hexfellow_deploy.wiping.obstacles import random_cube_positions
        try:
            cubes += random_cube_positions(args.table, args.cubes, seed=args.cube_seed, existing=cubes)
        except ValueError as error:
            parser.error(str(error))
    if cubes:
        from hexfellow_deploy.wiping.obstacles import cube_assemblies
        try:
            cube_assemblies(args.table, cubes)     # checks every cube is on the tabletop
        except ValueError as error:
            parser.error(str(error))
    if args.detect_objects and not args.sense_table:
        parser.error('--detect-objects needs --sense-table (it uses the sensed table)')
    if args.sense_table and not (args.whole_body and args.table):
        parser.error('--sense-table needs --whole-body and --table')
    if args.sense_table and args.head_camera:
        parser.error('--sense-table opens its own camera window; drop --head-camera')
    if args.sense_table and (args.wipe or args.trajectory) and args.headless is not None:
        parser.error('for a headless sense-then-wipe run use scripts/run_trajectory.py --sense-table')
    prefix = 'mac_wbik' if args.whole_body else 'mac_ik'
    output = (args.output or PROJECT_ROOT / 'runs' / f'{prefix}_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = wipe_document(args.wipe, args.sides) if args.wipe else args.trajectory
    options = trajectory_options(source, **option_overrides(args))[1] if source is not None else None
    make_adapter, plant, dt = build(output, profile, args.posture, args.whole_body, settings, args.table,
                                    keepout_margin=None if args.no_keepout else args.keepout_margin,
                                    arm_velocity_limit=options.arm_speed_cap_rad_s if options else None,
                                    cubes=cubes)
    print(f'Control rate {1 / dt:.0f} Hz; output in {output}', flush=True)
    for i, (x, y, yaw) in enumerate(cubes):
        print(f'cube_{i}: table frame x {x:+.3f} m  y {y:+.3f} m  yaw {np.degrees(yaw):+.0f} deg', flush=True)
    loop = Loop(make_adapter, plant, dt, auto_reset_s=args.auto_reset, whole_body=args.whole_body)
    head_camera = sensing = None
    try:
        if args.sense_table:
            sensing = TableSensing(loop, args.table, output, visible=args.headless is None,
                                   window_scale=args.head_camera_scale, window_position=args.head_camera_pos,
                                   detect_objects=args.detect_objects, depth_noise=args.depth_noise)
        if args.head_camera:
            from hexfellow_deploy.sim.head_camera_window import HeadCameraWindow
            head_camera = HeadCameraWindow(plant.scene, table=args.table, scale=args.head_camera_scale,
                                           position=args.head_camera_pos)
            head_camera.send(plant.data.qpos)
        if args.headless is not None and sensing is not None and args.wipe:
            from hexfellow_deploy.wiping.coverage import Coverage
            sequence = SenseThenWipe(loop, sensing, args.table, args.sense_backoff, args.wipe, args.sides, args.wipe_table)
            run_sense_wipe_headless(loop, sensing, sequence, Coverage(args.table), args.sense_rate)
        elif args.headless is not None and sensing is not None:
            run_sensing_headless(loop, sensing, args.sense_backoff, args.sense_rate)
        elif args.headless is not None and args.whole_body:
            run_whole_body_moves(loop)
        elif args.headless:
            run_headless(loop, args.headless)
        else:
            playback = trajectory = coverage = trajectory_s = after_sensing = None
            if args.table and args.whole_body and (sensing is None or source is not None):
                from hexfellow_deploy.wiping.coverage import Coverage
                coverage = Coverage(args.table)     # scored on the simulated table
            if sensing is not None and args.wipe:
                from hexfellow_deploy.wiping.coverage import Coverage
                coverage = Coverage(args.table)        # scored against the real table
                trajectory = SenseThenWipe(loop, sensing, args.table, args.sense_backoff, args.wipe, args.sides,
                                           args.wipe_table)
                print(f'Table sensing: backing off {args.sense_backoff:.2f} m, then returning to wipe '
                      f'the {args.wipe_table} table at t = {trajectory.wipe_at:.0f} s', flush=True)
            elif sensing is not None:
                trajectory, trajectory_s = look_trajectory(dict(loop.targets), args.sense_backoff)
                print(f'Table sensing: backing off {args.sense_backoff:.2f} m over {trajectory_s:.0f} s', flush=True)
            if sensing is not None and source is not None:
                def after_sensing():
                    sensed = output / 'sensed_table.yaml'
                    if not sensed.exists():
                        print('No table estimate, so no wiping plan', flush=True)
                        return None
                    plan_around_table(loop, sensed)
                    playback = load_playback(loop, source, sensed, args.baseline, **option_overrides(args))
                    print(f'Planned around the sensed table: {playback.name}, {playback.trajectory.duration:.0f} s, '
                          f'base reference {"on" if playback.reference is not None else "off"}', flush=True)
                    return playback
            elif source is not None:
                playback = load_playback(loop, source, args.table, args.baseline, **option_overrides(args))
                print(f'Trajectory {playback.name}: {playback.trajectory.duration:.0f} s; '
                      f'options {playback.options.describe()}; '
                      f'base reference {"on" if playback.reference is not None else "off"}', flush=True)
            run_viewer(loop, output, linked=args.whole_body if args.linked is None else args.linked,
                       playback=playback, speed=args.speed, coverage=coverage, trajectory=trajectory,
                       head_camera=head_camera, head_camera_fps=args.head_camera_fps,
                       sensing=sensing, sensing_rate_hz=args.sense_rate, trajectory_s=trajectory_s,
                       after_sensing=after_sensing)
    finally:
        if sensing is not None:
            if args.headless is None:
                sensing.save(quiet=True)    # final estimate, including sightings after the look
            sensing.close()
        if head_camera is not None:
            head_camera.close()
        plant.close()


if __name__ == '__main__':
    main()
