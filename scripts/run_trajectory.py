"""Headless whole-body trajectory run: metrics as JSON and a plot.

  .venv/bin/python scripts/run_trajectory.py configs/trajectories/moving_circle.yaml
  .venv/bin/python scripts/run_trajectory.py configs/trajectories/wipe_lap.yaml --table --free-pad-roll
  .venv/bin/python scripts/run_trajectory.py --wipe zigzag --sides 1 --table

Option flags (--free-pad-roll, --idle-arm, --base-damping, --delay-compensation, ...) override the file's
'options:'. Output goes to runs/traj_<name>_<time>/: result.json, trace.npz and plot.png.
Errors, coverage and base motion come from simulator truth and are for scoring only.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import argparse
import importlib.util
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

import qpsolvers  # noqa: F401  Required shared-library initialization order (see benchmark/run.py).
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('mac_interactive_ik', ROOT / 'scripts/mac_interactive_ik.py')
mik = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mik)
from hexfellow_deploy.robot.joints import LEFT, RIGHT  # noqa: E402
from hexfellow_deploy.sim.odometry import OdometrySettings  # noqa: E402
from hexfellow_deploy.wiping.table import TABLE_CONFIG  # noqa: E402


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def run(source, table=None, settle_s=2.0, odometry=OdometrySettings(), keepout_margin=.05, overrides=None,
        baseline=None, baseline_settings=None):
    """Runs one trajectory to the end (or the first fault). Returns (result dict, trace dict).
    baseline: replay a wiping lap as 'drive-stop-wipe' or 'base-locked' (see mik.load_playback)."""
    options = mik.trajectory_options(source, **(overrides or {}))[1]
    make_adapter, plant, dt = mik.build(Path(tempfile.mkdtemp()), mik.WHOLE_BODY_PROFILE, 'nominal', True,
                                        odometry, table, keepout_margin=None if table is None else keepout_margin,
                                        arm_velocity_limit=options.arm_speed_cap_rad_s)
    loop = mik.Loop(make_adapter, plant, dt, whole_body=True)
    playback = mik.load_playback(loop, source, table, baseline, baseline_settings, **(overrides or {}))
    keepout = loop.adapter.core._base_keepout
    coverage = None
    if table is not None:
        from hexfellow_deploy.wiping.coverage import Coverage
        coverage = Coverage(table)
    trace = {k: [] for k in ('t', 'base', 'reference', 'target_right', 'hand_right', 'target_left', 'hand_left',
                             'error_right_mm', 'error_left_mm', 'error_right_deg', 'clearance', 'horizon_s',
                             'left_joints', 'right_joints', 'parked')}
    began = time.perf_counter()
    steps = int((playback.trajectory.duration + settle_s) / dt)
    for _ in range(steps):
        playback.before_tick()
        loop.tick()
        t = playback.time
        playback.after_tick()
        if loop.fault is not None:
            break
        base = mik.planar_pose(plant.data)
        errors = loop.errors()
        trace['t'].append(t)
        trace['base'].append(base)
        trace['reference'].append(playback.reference(min(t, playback.trajectory.duration))
                                  if playback.reference is not None else np.full(3, np.nan))
        for side in ('right', 'left'):
            trace[f'target_{side}'].append(loop.targets[side][0])
            trace[f'hand_{side}'].append(mik.site_world(plant.data, side)[0])
            trace[f'error_{side}_mm'].append(errors[side][0])
        trace['error_right_deg'].append(errors['right'][1])
        trace['clearance'].append(keepout.clearance(base[:2]) if keepout is not None else np.nan)
        trace['horizon_s'].append(getattr(loop.adapter.base_estimate, 'last_horizon_s', 0.))
        joints = plant.read()['joint_positions']
        trace['left_joints'].append([joints[n] for n in LEFT])
        trace['right_joints'].append([joints[n] for n in RIGHT])
        trace['parked'].append(bool(getattr(playback, 'wiping', lambda _: False)(t)))
        if coverage is not None:
            coverage.update(trace['hand_right'][-1])
    final = loop.errors()
    plant.close()
    trace = {k: np.asarray(v) for k, v in trace.items()}

    moving = trace['t'] < playback.trajectory.duration if len(trace['t']) else np.zeros(0, bool)
    base = trace['base']
    steps_xy = np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1) if len(base) > 1 else np.zeros(0)
    yaw_rate = np.diff(np.unwrap(base[:, 2])) / dt if len(base) > 1 else np.zeros(0)
    fast_yaw = yaw_rate[np.abs(yaw_rate) > np.radians(2)]
    yaw_reversals = int(np.sum(np.diff(np.sign(fast_yaw)) != 0)) if len(fast_yaw) > 1 else 0

    def stat(values, fn):
        return round(float(fn(values)), 2) if len(values) else None

    result = dict(
        trajectory=playback.name, planned_s=round(playback.trajectory.duration, 1),
        simulated_s=round(float(trace['t'][-1]) if len(trace['t']) else 0., 1),
        wall_s=round(time.perf_counter() - began, 1), fault=loop.fault, options=playback.options.describe(),
        base_reference=playback.reference is not None, odometry=odometry.__dict__,
        right_peak_error_mm=stat(trace['error_right_mm'][moving], np.max),
        right_rms_error_mm=stat(trace['error_right_mm'][moving], lambda v: np.sqrt(np.mean(np.square(v)))),
        right_peak_error_deg=stat(trace['error_right_deg'][moving], np.max),
        right_final_error_mm=round(final['right'][0], 2), left_peak_error_mm=stat(trace['error_left_mm'][moving], np.max),
        base_path_m=round(float(steps_xy.sum()), 2),
        base_peak_speed_m_s=round(float(steps_xy.max() / dt), 3) if len(steps_xy) else 0.,
        base_turned_deg=round(float(np.degrees(np.abs(np.diff(np.unwrap(base[:, 2]))).sum())), 1) if len(base) > 1 else 0.,
        base_peak_yaw_rate_deg_s=round(float(np.degrees(np.abs(yaw_rate).max())), 1) if len(yaw_rate) else 0.,
        base_yaw_reversals=yaw_reversals,
        left_arm_joint_swing_deg=round(float(np.degrees(np.ptp(trace['left_joints'], axis=0).max())), 1)
        if len(trace['left_joints']) else None,
        min_base_table_clearance_m=stat(trace['clearance'][~np.isnan(trace['clearance'])], np.min),
        **base_reference_metrics(trace, playback, dt),
        coverage_pct=round(100 * coverage.fraction, 1) if coverage is not None else None)
    return result, trace


def base_reference_metrics(trace, playback, dt):
    """Ripple: RMS of the base's planar velocity minus the reference's, over the run (after any wipe
    lead-in). Lead-in: peak base speed while a wiping lap's lead-in runs."""
    out = dict(base_ripple_rms_m_s=None, base_reference_deviation_max_m=None, base_peak_speed_lead_in_m_s=None)
    t, base, reference = trace['t'], trace['base'], trace['reference']
    if len(t) < 3:
        return out
    speed = np.r_[0., np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1) / dt]
    stroke_frame = getattr(playback.trajectory, 'stroke_frame', None)
    in_lead = (np.array([stroke_frame(min(x, playback.trajectory.duration))['lead'] < 1. for x in t])
               if callable(stroke_frame) else np.zeros(len(t), bool))
    if in_lead.any():
        out['base_peak_speed_lead_in_m_s'] = round(float(speed[in_lead].max()), 3)
    if np.all(np.isnan(reference)):
        return out
    after = ~in_lead & (t < playback.trajectory.duration)
    velocity = np.diff(base[:, :2], axis=0) / dt
    reference_velocity = np.diff(reference[:, :2], axis=0) / dt
    ripple = np.linalg.norm(velocity - reference_velocity, axis=1)[after[1:]]
    deviation = np.linalg.norm(base[:, :2] - reference[:, :2], axis=1)[after]
    if len(ripple):
        out['base_ripple_rms_m_s'] = round(float(np.sqrt(np.mean(ripple ** 2))), 4)
        out['base_reference_deviation_max_m'] = round(float(deviation.max()), 3)
    return out


def plot(trace, result, path, table=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, (top, errors, base_ax) = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    if table is not None:
        t = yaml.safe_load(Path(table).read_text())['table']
        x0, y0, yaw = t['pose_odometry_xyyaw']
        depth, width = t['size_m']
        c, s = np.cos(yaw), np.sin(yaw)
        corners = np.array([[-depth, -width], [depth, -width], [depth, width], [-depth, width], [-depth, -width]]) / 2
        corners = corners @ np.array([[c, s], [-s, c]]) + [x0, y0]
        top.fill(corners[:, 0], corners[:, 1], color='#d9d2c5', label='table')
    if len(trace['t']):
        top.plot(trace['target_right'][:, 0], trace['target_right'][:, 1], color='#f08c1a', lw=.8, label='right target')
        top.plot(trace['hand_right'][:, 0], trace['hand_right'][:, 1], color='#3b82f6', lw=.8, alpha=.8, label='right pad')
        top.plot(trace['base'][:, 0], trace['base'][:, 1], color='#16a34a', lw=1.4, label='base')
        if not np.all(np.isnan(trace['reference'])):
            top.plot(trace['reference'][:, 0], trace['reference'][:, 1], '--', color='#7c3aed', lw=1, label='base reference')
        step = max(1, len(trace['t']) // 25)
        for x, y, a in trace['base'][::step]:
            top.arrow(x, y, .12 * np.cos(a), .12 * np.sin(a), width=.004, color='#16a34a', alpha=.5)
    top.set_aspect('equal')
    top.set_title('Top view (simulator truth)')
    top.legend(fontsize=8, loc='best')
    top.grid(alpha=.3)
    errors.plot(trace['t'], trace['error_right_mm'], label='right hand', color='#3b82f6', lw=.8)
    errors.plot(trace['t'], trace['error_left_mm'], label='left hand', color='#9ca3af', lw=.8)
    errors.set_xlabel('trajectory time (s)')
    errors.set_ylabel('hand position error (mm)')
    errors.set_title('Hand error')
    errors.legend(fontsize=8)
    errors.grid(alpha=.3)
    if len(trace['t']) > 1:
        dt = np.diff(trace['t']).mean()
        speed = np.linalg.norm(np.diff(trace['base'][:, :2], axis=0), axis=1) / dt
        yaw_rate = np.degrees(np.diff(np.unwrap(trace['base'][:, 2]))) / dt
        base_ax.plot(trace['t'][1:], speed, color='#16a34a', lw=.8, label='speed (m/s)')
        twin = base_ax.twinx()
        twin.plot(trace['t'][1:], yaw_rate, color='#a855f7', lw=.6, alpha=.7, label='yaw rate (deg/s)')
        twin.set_ylabel('yaw rate (deg/s)')
    base_ax.set_xlabel('trajectory time (s)')
    base_ax.set_ylabel('base speed (m/s)')
    base_ax.set_title('Base motion')
    base_ax.grid(alpha=.3)
    summary = (f"{result['trajectory']}: right peak {result['right_peak_error_mm']} mm, RMS {result['right_rms_error_mm']} mm; "
               f"base path {result['base_path_m']} m, yaw reversals {result['base_yaw_reversals']}"
               + (f"; coverage {result['coverage_pct']}%" if result['coverage_pct'] is not None else '')
               + (f"; FAULT: {result['fault'][:80]}" if result['fault'] else ''))
    figure.suptitle(summary, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trajectory', type=Path, nargs='?', help='trajectory YAML file')
    parser.add_argument('--wipe', choices=['zigzag', 'circles'], help="instead of a file, Liam's wiping lap")
    parser.add_argument('--sides', type=int, default=4, choices=range(1, 5), help='table sides for --wipe')
    parser.add_argument('--table', type=Path, nargs='?', const=TABLE_CONFIG, default=None,
                        help='add the wiping table and its keep-out (default configs/scenes/wipe_table.yaml)')
    parser.add_argument('--keepout-margin', type=float, default=.05, metavar='M')
    parser.add_argument('--settle', type=float, default=2.0, help='hold at the end, s')
    parser.add_argument('--odom-delay', type=float, default=0., metavar='S', help='simulated odometry delay')
    parser.add_argument('--odom-xy-noise', type=float, default=0., metavar='M', help='simulated odometry noise')
    parser.add_argument('--output', type=Path, default=None, help='output folder')
    parser.add_argument('--no-plot', action='store_true')
    mik.add_option_arguments(parser)
    args = parser.parse_args()
    if bool(args.trajectory) == bool(args.wipe):
        parser.error('give a trajectory file or --wipe')
    if args.wipe and not args.table:
        parser.error('--wipe needs --table')
    source = mik.wipe_document(args.wipe, args.sides) if args.wipe else args.trajectory
    odometry = OdometrySettings(delay_s=args.odom_delay, xy_noise_m=args.odom_xy_noise)
    result, trace = run(source, args.table, args.settle, odometry, args.keepout_margin, mik.option_overrides(args))
    output = args.output or ROOT / 'runs' / f"traj_{result['trajectory']}_{datetime.now():%Y%m%d_%H%M%S}"
    output.mkdir(parents=True, exist_ok=True)
    (output / 'result.json').write_text(json.dumps(result, indent=2, default=str))
    np.savez_compressed(output / 'trace.npz', **trace)
    for key, value in result.items():
        if key not in ('options', 'odometry'):
            print(f'{key:28} {value}')
    if not args.no_plot:
        plot(trace, result, output / 'plot.png', args.table)
    print(f'\nSaved {output}')


if __name__ == '__main__':
    main()
