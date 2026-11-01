#!/usr/bin/env python3
"""Single-process interactive IK (works on macOS; run the viewer with mjpython).

Runs the repo's own PinkIK controller (UMIPinkIK -> ik_core) and the MIT MuJoCo
plant in ONE process, stepped in lockstep at the profile's control rate, with
draggable red TCP targets. Same controller + plant as benchmark/run.py, minus the
multi-process runtime (which relies on Linux fork and can't open a viewer on macOS).

Base is commanded stationary and the lift stays locked, matching the default
profile (x7-gp80-general-trajectory-sim-v2). Simulation only; opens no hardware.

  .venv/bin/mjpython scripts/mac_interactive_ik.py                # viewer
  .venv/bin/python   scripts/mac_interactive_ik.py --headless 6   # no window, self-test

Viewer controls: double-click a red sphere to select it; Ctrl+right-drag moves,
Ctrl+left-drag rotates. R / Space: reset targets to the current hands, and clear an
IK fault if one is latched. Q: quit.

IK faults (e.g. NoSolutionFound when a target is unreachable) LATCH by design in
ik_core: the controller refuses to move again until explicitly reset, and the
plant's motor servos hold the last good reference meanwhile. Here a reset builds a
fresh controller seeded from the measured (stationary) robot state, exactly like
startup. --auto-reset does this automatically after a short hold.
"""
from __future__ import annotations

import argparse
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

DEFAULT_PROFILE = (PROJECT_ROOT / 'robot_resources/config/control/motion_profiles/'
                   'x7-gp80-general-trajectory-sim-v2.yaml')
URDF = PROJECT_ROOT / 'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf'
ASSEMBLY = PROJECT_ROOT / 'configs/robot/maver_gp80.yaml'


# --------------------------------------------------------------------------- setup
def build(output: Path, profile_path: Path, posture: str):
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    from hexfellow_deploy.robot.kinematics import Kinematics
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.simulation import SimulationPlant

    profile = load_motion_profile(profile_path)
    config = controller_config_for_profile(profile, lift_position_margin=0.)
    adapter_config = output / 'controller.yaml'
    adapter_config.write_text(yaml.safe_dump(dict(
        motion_profile=str(profile_path), measured_pose_tracking=False,
        arm_velocity_limit_rad_s='profile', lift_velocity_limit_m_s=.025)))
    kinematics = Kinematics(URDF, load_assembly(ASSEMBLY))

    def make_adapter():
        return UMIPinkIK(kinematics, adapter_config)
    dt = config.control_dt
    scene_path = scene_for_run(output, initial_state(posture), dt)
    plant = SimulationPlant(scene_path, output / 'plant', profile=profile,
                            effort_limits=profile.mit_servo.torque_limit_nm, realtime=False)
    plant.acquire()
    mujoco.mj_forward(plant.model, plant.data)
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


def world_to_base(data, position, rotation):
    base = data.body(BASE)
    base_rotation = base.xmat.reshape(3, 3)
    return base_rotation.T @ (position - base.xpos), base_rotation.T @ rotation


def rotation_error_deg(a, b):
    cos = np.clip((np.trace(a.T @ b) - 1) / 2, -1., 1.)
    return float(np.degrees(np.arccos(cos)))


# --------------------------------------------------------------------------- controller
class Loop:
    def __init__(self, make_adapter, plant, dt, auto_reset_s=None):
        self.make_adapter, self.plant, self.dt = make_adapter, plant, dt
        self.auto_reset_s = auto_reset_s
        self.step_index = 0
        self.faults = 0
        self.fault = None            # latched fault message, or None
        self.fault_time = 0.
        self.status = 'starting'
        self.solve_ms = 0.
        self.start_controller()

    def start_controller(self):
        """Fresh controller seeded from the measured state (startup and fault reset)."""
        self.reset_targets()
        self.adapter = self.make_adapter()
        self.adapter.track(self.base_targets())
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

    def base_targets(self):
        return {s: world_to_base(self.plant.data, *self.targets[s]) for s in SIDES}

    def reset_targets(self):
        self.targets = {s: site_world(self.plant.data, s) for s in SIDES}

    def tick(self):
        if self.fault is not None:
            # Latched: send nothing new; the plant's servos hold the last good reference.
            if self.auto_reset_s is not None and self.plant.data.time - self.fault_time >= self.auto_reset_s:
                self.reset()
            if self.step_index > 0:      # the plant only steps after its first reference
                self.plant.advance(self.dt)
            return
        measured = self.plant.read()
        self.adapter.track(self.base_targets())
        began = time.perf_counter()
        try:
            self.adapter.step(packet(measured))
        except RuntimeError as error:
            self.faults += 1
            self.fault = str(error)
            self.fault_time = self.plant.data.time
            self.status = 'FAULT (press R to reset)' if self.auto_reset_s is None else 'FAULT (auto-reset)'
            print(f'IK fault: {error}', flush=True)
            self.reset_targets()
            if self.step_index > 0:
                self.plant.advance(self.dt)
            return
        self.solve_ms = (time.perf_counter() - began) * 1000
        result = self.adapter.last_result
        self.status = result.diagnostics.status
        self.step_index += 1
        command = dict(joint_positions=dict(zip(JOINTS, map(float, result.positions))),
                       base_velocity_body=[0., 0., 0.], gripper_open=dict(left=None, right=None))
        self.plant.submit(self.step_index, command, result.mit)
        self.plant.advance(self.dt)

    def errors(self):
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


def run_viewer(loop, output):
    import mujoco.viewer
    model, data = make_display_model(output / 'plant' / 'plant.xml')
    mocap = {s: model.body(f'{s}_drag_target').mocapid[0] for s in SIDES}
    handle_ids = {model.body(f'{s}_drag_target').id for s in SIDES}
    quat = np.zeros(4)

    def write_handles():
        for s in SIDES:
            position, rotation = loop.targets[s]
            data.mocap_pos[mocap[s]] = position
            mujoco.mju_mat2Quat(quat, rotation.reshape(-1))
            data.mocap_quat[mocap[s]] = quat

    def read_handles():
        for s in SIDES:
            matrix = np.zeros(9)
            mujoco.mju_quat2Mat(matrix, data.mocap_quat[mocap[s]])
            loop.targets[s] = (data.mocap_pos[mocap[s]].copy(), matrix.reshape(3, 3))

    def show_plant():
        data.qpos[:] = loop.plant.data.qpos
        data.qvel[:] = 0
        data.xfrc_applied[:] = 0
        mujoco.mj_forward(model, data)

    events = queue.SimpleQueue()
    show_plant()
    write_handles()
    render_every = max(1, round((1 / 60) / loop.dt))
    with mujoco.viewer.launch_passive(model, data, key_callback=events.put,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = data.body(BASE).xpos + np.array([.25, 0, .7])
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.7, 135, -20
        with viewer.lock():
            viewer.opt.geomgroup[5] = 1
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = False
        next_time = time.perf_counter()
        tick = 0
        while viewer.is_running():
            while not events.empty():
                key = events.get()
                if key in (ord('Q'), 256):
                    return
                if key in (32, ord('R')):
                    loop.reset()
                    with viewer.lock():
                        write_handles()
            with viewer.lock():
                if loop.fault is not None:
                    viewer.perturb.active = 0   # ignore drags while faulted
                    write_handles()
                elif viewer.perturb.select in handle_ids:
                    read_handles()
                else:
                    viewer.perturb.active = 0   # only the red handles are draggable
            loop.tick()
            tick += 1
            if tick % render_every == 0:
                e = loop.errors()
                with viewer.lock():
                    show_plant()
                    write_handles()
                viewer.set_texts([
                    (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                     'SIMULATION | single-process PinkIK + MIT plant',
                     f'IK: {loop.status}  (solve {loop.solve_ms:.1f} ms, faults {loop.faults})\n'
                     f'Position error L/R: {e["left"][0]:.1f} / {e["right"][0]:.1f} mm\n'
                     f'Rotation error L/R: {e["left"][1]:.1f} / {e["right"][1]:.1f} deg'),
                    (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                     'Double-click red sphere; Ctrl+right drag moves; Ctrl+left drag rotates',
                     'R / Space: reset targets / clear fault | Q: quit')])
                viewer.sync()
            next_time += loop.dt
            lag = next_time - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
            elif lag < -.1:          # fell behind (e.g. window dragged): don't try to catch up
                next_time = time.perf_counter()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', type=Path, default=DEFAULT_PROFILE)
    parser.add_argument('--posture', default='nominal', choices=['nominal', 'extended', 'heldout', 'extended_offset'])
    parser.add_argument('--headless', type=float, metavar='SECONDS', help='run a scripted self-test without a window')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--auto-reset', type=float, nargs='?', const=.5, default=None, metavar='SECONDS',
                        help='automatically reset the controller this long after an IK fault (default 0.5 s)')
    args = parser.parse_args()
    output = (args.output or PROJECT_ROOT / 'runs' / f'mac_ik_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    make_adapter, plant, dt = build(output, args.profile.resolve(), args.posture)
    print(f'Control rate {1 / dt:.0f} Hz; output in {output}', flush=True)
    loop = Loop(make_adapter, plant, dt, auto_reset_s=args.auto_reset)
    try:
        if args.headless:
            run_headless(loop, args.headless)
        else:
            run_viewer(loop, output)
    finally:
        plant.close()


if __name__ == '__main__':
    main()
