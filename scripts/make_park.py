"""Get home after a run was stopped partway: lift the right hand, back the base off, return to where that run
started with the wrist straight, then lower both arms to the sides (the carry startup backwards).

Uses the stopped run's last odometry and joints, so the robot must not have been moved since.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from hexfellow_deploy.robot.assembly import load_assembly
from hexfellow_deploy.robot.joints import LIFT
from hexfellow_deploy.robot.kinematics import Kinematics

ROOT = Path(__file__).resolve().parents[1]
CARRY_XY, CARRY_Z_AT_LIFT_30 = np.array([.5059, -.2453]), .87837
CARRY_ROTATION = Rotation.from_quat([0.7071067811865476, 0, 0.7071067811865476, 0])


def last_state(run):
    row = None
    for line in (Path(run) / 'control.jsonl').open():
        try:
            candidate = json.loads(line)
        except ValueError:
            continue
        if candidate.get('odometry'):
            row = candidate
    if row is None:
        raise ValueError(f'{run} has no odometry rows')
    return row['measured']['joint_positions'], row['odometry']['odom']


def line(seconds, by=None, to=None, rotation=None):
    segment = {'type': 'line', 'duration': seconds}
    segment['by' if to is None else 'to'] = [round(float(v), 5) for v in (by if to is None else to)]
    if rotation is not None and np.linalg.norm(rotation) > 1e-6:
        segment['rotate'] = {'axis': [round(float(v), 6) for v in rotation / np.linalg.norm(rotation)],
                             'angle_deg': round(float(np.degrees(np.linalg.norm(rotation))), 4)}
    return segment


def hold(seconds):
    return {'type': 'hold', 'duration': seconds}


def build(joints, odom, back_m=.35):
    kinematics = Kinematics(ROOT / 'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf',
                            load_assembly(ROOT / 'configs/hardware/lab_robot/assembly.yaml'))
    kinematics.update(joints)
    hand = kinematics.pose('right')
    if hand.translation[2] < .7:
        raise ValueError(f'The right hand is already low ({hand.translation[2]:.2f} m): nothing to park from')
    x, y, yaw = odom
    c, s = math.cos(yaw), math.sin(yaw)
    home_xy = np.array([-(c * x + s * y), s * x - c * y])          # that run's start, seen from here
    home_turn = np.array([[c, s], [-s, c]])
    target = np.r_[home_xy + home_turn @ CARRY_XY, CARRY_Z_AT_LIFT_30 + joints[LIFT] - .30]
    turn = (Rotation.from_euler('z', -yaw) * CARRY_ROTATION * Rotation.from_matrix(hand.rotation).inv()).as_rotvec()
    back_s = round(max(4., back_m / .06), 2)
    home_s = round(float(max(8., np.linalg.norm(home_xy - (-back_m, 0.)) / .05)), 2)
    right = [hold(1.), line(3., by=(0, 0, .08)), line(back_s, by=(-back_m, 0, 0)),
             line(home_s, to=target - hand.translation, rotation=turn), hold(1.)]
    base = [hold(1.), hold(3.), line(back_s, by=(-back_m, 0, 0)),
            line(home_s, to=(*home_xy, 0), rotation=np.array([0., 0., -yaw])), hold(1.)]
    return dict(name='park', frame='start', no_carry=True, park=True,
                hands={'right': right, 'left': 'hold'}, base=base,
                options=dict(idle_arm='hold_in_base', base_reference_cost=1000, base_reference_yaw_cost=500,
                             base_damping_linear=1000, base_damping_yaw=500))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', help='the stopped run folder')
    parser.add_argument('--back', type=float, default=.35, help='first back straight off, m')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    joints, odom = last_state(args.run)
    Path(args.output).write_text(yaml.safe_dump(build(joints, odom, args.back), sort_keys=False))
    print(f'Park from {args.run}: lift hand 8 cm, back {args.back:.2f} m, drive to that run\'s start '
          f'(it was {math.hypot(*odom[:2]):.2f} m away, turned {math.degrees(odom[2]):+.1f} deg), arms down.')
    print(f'The lift stays at {joints[LIFT]:.3f} m.')


if __name__ == '__main__':
    main()
