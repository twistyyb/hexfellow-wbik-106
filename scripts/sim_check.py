"""Check a planned run in the Mac sim before the robot: faults, hand errors, arm-to-arm distance, base return, pad pass.

  .venv/bin/python scripts/sim_check.py plan runs/pick_wipe.yaml    # carry startup, then a pick, pick-wipe or pick-place plan
  .venv/bin/python scripts/sim_check.py backup runs/back_up.yaml    # no carry startup, an explicit base path only
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pinocchio as pin
import yaml
from pink.tasks import FrameTask
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_interactive_ik as mik  # noqa: E402
import make_pick_wipe as pick  # noqa: E402
from hexfellow_deploy.robot.joints import LEFT, RIGHT  # noqa: E402
from hexfellow_deploy.sim.odometry import OdometrySettings  # noqa: E402
from hexfellow_deploy.trajectory import trajectory_from_spec  # noqa: E402
from hexfellow_deploy.trajectory.base_reference import path_reference  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROFILE = 'x7-gp80-whole-body-sim-v3'
SIM_LIFT_M = .30
MAX_HAND_PEAK_MM, MIN_ARMS_M, MAX_BASE_RETURN_M, MAX_PAD_OVER_M = 30., .05, .05, .03


def pad_over(document):
    top = np.array(document['pick']['object_top_m'][:2])
    p, R = pick.carry_pose(.365)
    trajectory = trajectory_from_spec(document, {'left': (p, R), 'right': (p * [1, -1, 1], R)}, base_xy_yaw=np.zeros(3))
    start, end = next((s[1], s[2]) for s in document['stages'] if s[0].startswith('Wipe'))
    return min(np.linalg.norm(trajectory.sample(t)['right'].position[:2] - top) for t in np.arange(start, end, .05))


def carry_startup(loop, dt):
    position, rotation = pick.carry_pose(SIM_LIFT_M)
    carry = {'left': (position, rotation), 'right': (position * [1, -1, 1], rotation)}
    start = dict(loop.targets)
    carry_stage = yaml.safe_load(pick.CARRY.read_text())['stages'][-1]
    elbow_tasks = []
    for side, names in (('left', LEFT), ('right', RIGHT)):
        task = FrameTask(names[3], position_cost=20., orientation_cost=5., gain=.5, lm_damping=1e-4)
        elbow = carry_stage[side]['elbow']
        task.set_target(pin.SE3(Rotation.from_quat(elbow['quaternion_xyzw']).as_matrix(), np.array(elbow['position_m'])))
        loop.adapter.core.tasks.append(task)
        elbow_tasks.append(task)
    for i in range(int(13 / dt)):
        a = mik._smooth(i * dt, 10.)
        loop.targets = {s: ((1 - a) * start[s][0] + a * carry[s][0],
                            start[s][1] @ pin.exp3(a * pin.log3(start[s][1].T @ carry[s][1]))) for s in ('left', 'right')}
        loop.tick()
        if loop.fault:
            raise SystemExit(f'FAIL: carry startup fault {loop.fault}')
    for task in elbow_tasks:
        loop.adapter.core.tasks.remove(task)
    for _ in range(int(2 / dt)):
        loop.tick()


def arm_chain(data, tag, tip):
    points = [data.body(f'maver_x4_asm_7_urdf_{tag}_link_{k}').xpos for k in (3, 4, 5, 6, 7)] + [tip]
    return np.array([a + (b - a) * u for a, b in zip(points[:-1], points[1:]) for u in np.linspace(0, 1, 8)])


def arm_distance(data):
    p, R = mik.site_world(data, 'left')
    left = arm_chain(data, 'SLDASM', p + R @ pick.FINGERTIP_IN_PAD_M)
    right = arm_chain(data, 'SLDASM2', mik.site_world(data, 'right')[0])
    return float(np.linalg.norm(left[:, None] - right[None], axis=2).min())


def simulate(document, carry):
    mik.WHOLE_BODY_CONFIG = ROOT / 'configs/hardware/wbik_robot/controller.yaml'
    options = mik.trajectory_options(document)[1]
    make, plant, dt = mik.build(Path(tempfile.mkdtemp()), mik.PROFILE_DIR / f'{PROFILE}.yaml', 'nominal', True, OdometrySettings())
    loop = mik.Loop(make, plant, dt, whole_body=True)
    if carry:
        loop.configure_adapter = lambda a: (a.set_arm_posture_scale(options.arm_posture_scale),
                                            a.set_arm_rest_pose('right', options.right_arm_rest_rad))
        loop.configure_adapter(loop.adapter)
        carry_startup(loop, dt)
    else:
        for _ in range(int(1 / dt)):
            loop.tick()
    base_start = mik.planar_pose(plant.data)
    playback = mik.load_playback(loop, document)
    if document.get('base'):
        playback.reference = path_reference(document['base'], np.asarray(loop.plant.read_odometry()['odom'], float))
    rows, fault = [], None
    began = time.perf_counter()
    for i in range(int((playback.trajectory.duration + 2) / dt)):
        playback.before_tick()
        loop.tick()
        t = playback.time
        playback.after_tick()
        if loop.fault is not None:
            fault = f'at t = {t:.2f}: {loop.fault}'
            break
        errors = loop.errors()
        row = dict(t=t, left=errors['left'][0], right=errors['right'][0],
                   left_deg=errors['left'][1], right_deg=errors['right'][1])
        if i % 5 == 0:
            p, R = mik.site_world(plant.data, 'left')
            row.update(arms=arm_distance(plant.data), tip=(p + R @ pick.FINGERTIP_IN_PAD_M).tolist(),
                       right_pad=mik.site_world(plant.data, 'right')[0].tolist(), base=mik.planar_pose(plant.data).tolist())
        rows.append(row)
    wall = time.perf_counter() - began
    plant.close()
    return rows, fault, base_start, playback.trajectory.duration, wall


def stage_peak(rows, key, start, end):
    return max((r[key] for r in rows if start <= r['t'] < end), default=float('nan'))


def summarize(document, rows, fault, base_start, duration, wall):
    result = dict(plan=document['name'], planned_s=round(duration, 1), simulated_s=round(rows[-1]['t'], 1) if rows else 0.,
                  wall_s=round(wall, 1), fault=fault)
    for side in ('left', 'right'):
        errors = np.array([r[side] for r in rows if r['t'] < duration])
        result[f'{side}_peak_mm'] = round(float(errors.max()), 2)
        result[f'{side}_rms_mm'] = round(float(np.sqrt(np.mean(errors ** 2))), 2)
        result[f'{side}_peak_deg'] = round(max(r[f'{side}_deg'] for r in rows if r['t'] < duration), 2)
    sampled = [r for r in rows if 'arms' in r]
    closest = min(sampled, key=lambda r: r['arms'])
    result['min_arm_to_arm_m'] = round(closest['arms'], 3)
    result['min_arm_to_arm_at_s'] = round(closest['t'], 2)
    result['base_start'] = np.round(base_start, 3).tolist()
    result['base_final'] = np.round(sampled[-1]['base'], 3).tolist()
    result['base_return_m'] = round(float(np.linalg.norm(np.array(result['base_final'][:2]) - base_start[:2])), 3)
    result['stages'] = {label.split(':')[0]: dict(
        left_peak_mm=round(stage_peak(rows, 'left', a, b), 2), right_peak_mm=round(stage_peak(rows, 'right', a, b), 2))
        for label, a, b in document.get('stages', [])}
    if 'pick' in document:
        events = pick.gripper_events(document)
        close_s = next(t for t, kind in events if kind == 'close')
        open_s = [t for t, kind in events if kind == 'open'][-1]
        top = np.array(document['pick']['object_top_m'])
        want = top - [0, 0, pick.GRASP_DEPTH_M]
        at = lambda t: min(sampled, key=lambda r: abs(r['t'] - t))
        result['fingertip_at_close_err_mm'] = (1000 * (np.array(at(close_s)['tip']) - want)).round(1).tolist()
        result['fingertip_at_open_err_mm'] = (1000 * (np.array(at(open_s)['tip']) - want - [0, 0, pick.PLACE_ABOVE_M])).round(1).tolist()
        held = [r for r in sampled if close_s + 3 <= r['t'] <= open_s]
        result['held_min_y_gap_tip_to_right_pad_m'] = round(min(r['tip'][1] - r['right_pad'][1] for r in held), 3)
        if any(s[0].startswith('Wipe') for s in document['stages']):
            result['pad_over_object_m'] = round(float(pad_over(document)), 3)
    return result


def verdict(result, drives_back):
    checks = {'no fault': result['fault'] is None,
              f'hand peak <= {MAX_HAND_PEAK_MM:.0f} mm': max(result['left_peak_mm'], result['right_peak_mm']) <= MAX_HAND_PEAK_MM,
              f'arms >= {MIN_ARMS_M} m apart': result['min_arm_to_arm_m'] >= MIN_ARMS_M}
    if drives_back:
        checks[f'base back within {MAX_BASE_RETURN_M} m'] = result['base_return_m'] <= MAX_BASE_RETURN_M
    if 'pad_over_object_m' in result:
        checks[f'pad over object within {MAX_PAD_OVER_M} m'] = result['pad_over_object_m'] <= MAX_PAD_OVER_M
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('plan', 'backup'))
    parser.add_argument('plan', type=Path)
    parser.add_argument('--json', type=Path, help='write the full result here')
    a = parser.parse_args()
    document = yaml.safe_load(a.plan.read_text())
    rows, fault, base_start, duration, wall = simulate(document, a.command == 'plan')
    if not rows:
        print(f'FAIL: fault before the first tick: {fault}')
        return 1
    result = summarize(document, rows, fault, base_start, duration, wall)
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))
    for key, value in result.items():
        print(f'{key}: {value}')
    drives_back = a.command == 'plan' and any(s[0].startswith('Drive back') for s in document.get('stages', []))
    checks = verdict(result, drives_back)
    for name, ok in checks.items():
        print(f'  {"PASS" if ok else "FAIL"}  {name}')
    print('PASS' if all(checks.values()) else 'FAIL')
    return 0 if all(checks.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
