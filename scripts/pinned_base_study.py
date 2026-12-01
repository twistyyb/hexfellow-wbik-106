"""Kinematic check: with the base pinned to the recommended base trajectory, can the right arm alone follow
one side of the zigzag wipe, and what joint speeds and accelerations would that need?

  .venv/bin/python scripts/pinned_base_study.py                       # 0.55 / 0.62 / 0.70 m out, 3 s strokes
  .venv/bin/python scripts/pinned_base_study.py --behind 0.62 --period 6 --tilt 30

Offline: damped least squares on the IK model, joint limits clamped, no dynamics or torque. Joint speeds are
for the pinned reference, not the closed loop. See docs/TRAJECTORIES.md.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import argparse
import importlib.util
import tempfile
from pathlib import Path

import qpsolvers  # noqa: F401  Required shared-library initialization order (see benchmark/run.py).
import numpy as np
import pinocchio as pin
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('mac_interactive_ik', ROOT / 'scripts/mac_interactive_ik.py')
mik = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mik)
from hexfellow_deploy.robot.joints import RIGHT  # noqa: E402
from hexfellow_deploy.trajectory import FunctionTrajectory  # noqa: E402
from hexfellow_deploy.wiping.base_reference import BaseReferenceSettings, base_reference  # noqa: E402
from hexfellow_deploy.wiping.path import wipe_lap  # noqa: E402
from hexfellow_deploy.wiping.table import TABLE_CONFIG  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--behind', type=float, nargs='+', default=[0.55, 0.62, 0.70], help='base out from stroke center, m')
    parser.add_argument('--period', type=float, default=3.0, help='stroke period, s')
    parser.add_argument('--tilt', type=float, default=30.0, help='pad tilt toward the far edge, deg')
    args = parser.parse_args()
    profile = yaml.safe_load(mik.WHOLE_BODY_PROFILE.read_text())
    acceleration_limit = np.asarray(profile['arm_limits']['acceleration_rad_s2'][7:], dtype=float)

    make_adapter, plant, dt = mik.build(Path(tempfile.mkdtemp()), mik.WHOLE_BODY_PROFILE, 'nominal', True, None,
                                        TABLE_CONFIG, keepout_margin=.05)
    loop = mik.Loop(make_adapter, plant, dt, whole_body=True)
    adapter, core = loop.adapter, loop.adapter.core
    model = core.model
    data = model.createData()
    frame = model.getFrameId('right_tcp')
    v_index = np.array([model.joints[model.getJointId(n)].idx_v for n in RIGHT])
    q_index = np.array([model.joints[model.getJointId(n)].idx_q for n in RIGHT])
    lower, upper = model.lowerPositionLimit[q_index], model.upperPositionLimit[q_index]
    speed_cap = model.velocityLimit[v_index]
    start, base0 = dict(loop.targets), mik.planar_pose(plant.data)
    pad_to_hand = adapter.policy_T_umi['right']

    for behind in args.behind:
        pose, duration = wipe_lap(start, TABLE_CONFIG, 'zigzag', sides=1, stroke_period_s=args.period, tilt_deg=args.tilt)
        trajectory = FunctionTrajectory(pose, duration)
        reference = base_reference(trajectory, base0, core._base_keepout, BaseReferenceSettings(behind_m=behind))
        q = core.configuration.q.copy()
        joints, misses = [], []
        times = np.arange(4.5, duration - 0.5, 0.02)
        for t in times:
            q[:3] = reference(t)
            position, rotation = trajectory.sample(t)['right'].pose
            target = pin.SE3(rotation, position) * pad_to_hand
            for _ in range(60):
                pin.framesForwardKinematics(model, data, q)
                error = pin.log6(data.oMf[frame].actInv(target)).vector
                if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-3:
                    break
                J = pin.computeFrameJacobian(model, data, q, frame, pin.LOCAL)[:, v_index]
                q[q_index] = np.clip(q[q_index] + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), error), lower, upper)
            pin.framesForwardKinematics(model, data, q)
            error = pin.log6(data.oMf[frame].actInv(target)).vector
            misses.append((1000 * np.linalg.norm(error[:3]), np.degrees(np.linalg.norm(error[3:]))))
            joints.append(q[q_index].copy())
        joints, misses = np.array(joints), np.array(misses)
        speed = np.abs(np.gradient(joints, 0.02, axis=0)).max(axis=0)
        acceleration = np.abs(np.gradient(np.gradient(joints, 0.02, axis=0), 0.02, axis=0)).max(axis=0)
        margin = np.minimum(joints - lower, upper - joints).min(axis=0)
        reached = 100 * np.mean((misses[:, 0] < 2) & (misses[:, 1] < 1))
        fastest, hardest = int(np.argmax(speed / speed_cap)), int(np.argmax(acceleration / acceleration_limit))
        print(f'behind {behind:.2f} m, {args.period:g} s strokes, {args.tilt:g} deg tilt: reached {reached:.1f}% '
              f'(worst miss {misses[:, 0].max():.0f} mm / {misses[:, 1].max():.1f} deg)\n'
              f'  fastest j{fastest + 1} {speed[fastest]:.2f} rad/s (cap {speed_cap[fastest]:.2f}); '
              f'hardest j{hardest + 1} {acceleration[hardest]:.1f} rad/s2 (limit {acceleration_limit[hardest]:.0f}); '
              f'closest limit j{int(np.argmin(margin)) + 1} {np.degrees(margin.min()):.0f} deg\n'
              f'  per-joint peak speed (rad/s) {np.round(speed, 2)}, margin (deg) {np.round(np.degrees(margin)).astype(int)}',
              flush=True)
    plant.close()


if __name__ == '__main__':
    main()
