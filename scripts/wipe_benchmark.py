"""The same wiping lap three ways, with the evaluation metrics from PROJECT_PLAN.md.

  .venv/bin/python scripts/wipe_benchmark.py [--whole-body] [--drive-stop-wipe] [--base-locked] [--sides 1-4]

With no benchmark flag, all three run.

whole-body: configs/trajectories/wipe_lap.yaml as tuned, the base guided by the recommended base trajectory.
drive-stop-wipe: the base parks at stations along the recommended base trajectory. The hand wipes the stretch
  of the lap around each station, then holds still while the base drives to the next one.
base-locked: the base parks once, in the middle of the first side, and the hand wipes one station's stretch there.
The base is held by a stiff base reference, not a hard lock; base_moved_while_wiping_m shows how still it stays.
Output: runs/benchmark_<time>/<mode>/ (result.json, trace.npz, plot.png) and summary.json.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import argparse
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('run_trajectory', ROOT / 'scripts/run_trajectory.py')
rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt)
mik = rt.mik
from hexfellow_deploy.trajectory import FunctionTrajectory  # noqa: E402
from hexfellow_deploy.wiping.base_reference import BaseReferenceSettings, base_reference  # noqa: E402
from hexfellow_deploy.wiping.path import smooth  # noqa: E402
from hexfellow_deploy.wiping.table import TABLE_CONFIG  # noqa: E402

MODES = ('whole-body', 'drive-stop-wipe', 'base-locked')
LAP = ROOT / 'configs/trajectories/wipe_lap.yaml'


def blend(a, b, s):
    step = np.asarray(b, float) - a
    step[2] = rt.wrap(step[2])
    return a + smooth(s, 1.) * step


def staged(start, stations, lead_s, drive_speed):
    """stations: [(lap_start_s, lap_end_s, base_pose)]. Returns (duration, at(t) -> (lap_time, base_pose, wiping))."""
    phases = [(lead_s, lambda tau: tau, lambda tau: blend(start, stations[0][2], tau / lead_s), False)]
    for k, (a, b, pose) in enumerate(stations):
        phases.append((b - a, lambda tau, a=a: a + tau, lambda tau, p=pose: p, True))
        if k + 1 < len(stations):
            after = stations[k + 1][2]
            drive_s = max(2., np.linalg.norm(after[:2] - pose[:2]) / drive_speed, abs(rt.wrap(after[2] - pose[2])) / .3)
            phases.append((drive_s, lambda tau, b=b: b,
                           lambda tau, p=pose, q=after, d=drive_s: blend(p, q, tau / d), False))
    duration = sum(p[0] for p in phases)

    def at(t):
        for i, (length, lap, base, wiping) in enumerate(phases):
            if t <= length or i == len(phases) - 1:
                tau = min(t, length)
                return lap(tau), base(tau), wiping
            t -= length
    return duration, at


def replay(playback, stations, lead_s, args):
    pose, reference = playback.trajectory.pose, playback.reference
    duration, at = staged(reference(0.), stations, lead_s, args.drive_speed)
    trajectory = FunctionTrajectory(lambda t: pose(at(t)[0]), duration)
    options = playback.options.updated(base_reference_cost=args.lock_cost, base_reference_yaw_cost=args.lock_cost / 2)
    replayed = mik.TrajectoryPlayback(playback.loop, trajectory, options, lambda t: at(t)[1], playback.name)
    replayed.wiping = lambda t: at(t)[2]
    return replayed


def adjust_for(mode, args, lap):
    if mode == 'whole-body':
        return None
    lead_s, advance = lap['lead_in_s'], lap['stroke_spacing_m'] / lap['stroke_period_s']

    def adjust(playback):
        duration = playback.trajectory.duration
        reference = base_reference(playback.trajectory.pose, playback.reference(0.), playback.loop.adapter.core._base_keepout,
                                   BaseReferenceSettings(ahead_m=args.station_ahead))
        if mode == 'base-locked':
            return replay(playback, [(lead_s, duration, reference((lead_s + duration) / 2))], lead_s, args)
        chunk_s = args.station_m / advance
        edges = np.r_[np.arange(lead_s, duration, chunk_s), duration]
        stations = [(a, b, reference((a + b) / 2)) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1.]
        return replay(playback, stations, lead_s, args)
    return adjust


def extra_metrics(trace, result, playback):
    t = trace['t']
    moving = t < result['planned_s']
    height_mm = 1000 * (trace['hand_right'][:, 2] - trace['target_right'][:, 2])[moving] if len(t) else np.zeros(0)
    wiping = getattr(playback, 'wiping', None)
    parked = np.array([wiping(x) for x in t]) if wiping else np.zeros(len(t), bool)
    steps = np.linalg.norm(np.diff(trace['base'][:, :2], axis=0), axis=1) if len(t) > 1 else np.zeros(0)
    return dict(
        completion_s=result['planned_s'] if result['fault'] is None else None,
        right_height_rms_error_mm=round(float(np.sqrt(np.mean(height_mm ** 2))), 2) if len(height_mm) else None,
        right_height_peak_error_mm=round(float(np.abs(height_mm).max()), 2) if len(height_mm) else None,
        base_moved_while_wiping_m=round(float(steps[parked[1:]].sum()), 3) if wiping else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for mode in MODES:
        parser.add_argument(f'--{mode}', action='store_true', help=f'run the {mode} benchmark')
    parser.add_argument('--sides', type=int, default=1, choices=range(1, 5))
    parser.add_argument('--table', type=Path, default=TABLE_CONFIG)
    parser.add_argument('--station-m', type=float, default=.18, help='drive-stop-wipe: edge wiped per station, m')
    parser.add_argument('--station-ahead', type=float, default=.2,
                        help='parked base: distance ahead of the stretch center along the side, m')
    parser.add_argument('--drive-speed', type=float, default=.1, help='drive-stop-wipe: mean speed between stations, m/s')
    parser.add_argument('--lock-cost', type=float, default=1e4, help='base reference cost while parked or locked')
    parser.add_argument('--output', type=Path, default=None, help='output folder')
    mik.add_option_arguments(parser)
    args = parser.parse_args()
    document = yaml.safe_load(LAP.read_text())
    document['wipe_lap']['sides'] = args.sides
    lap = {'lead_in_s': 4., 'stroke_spacing_m': .09, 'stroke_period_s': 3., **document['wipe_lap']}
    output = args.output or ROOT / 'runs' / f'benchmark_{datetime.now():%Y%m%d_%H%M%S}'

    summary = {}
    for mode in [m for m in MODES if getattr(args, m.replace('-', '_'))] or MODES:
        print(f'--- {mode}', flush=True)
        captured = {}
        adjust = adjust_for(mode, args, lap)
        run_document = document
        if mode == 'base-locked':
            width = yaml.safe_load(args.table.read_text())['table']['size_m'][1]
            run_document = dict(document, wipe_lap=dict(document['wipe_lap'], sides=1,
                                                         end_margin=(width - args.station_m) / 2))

        def keep(playback, adjust=adjust):
            captured['playback'] = playback if adjust is None else adjust(playback)
            return captured['playback']
        result, trace = rt.run(run_document, args.table, overrides=mik.option_overrides(args), adjust=keep)
        result.update(mode=mode, sides=args.sides, **extra_metrics(trace, result, captured['playback']))
        folder = output / mode
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'result.json').write_text(json.dumps(result, indent=2, default=str))
        np.savez_compressed(folder / 'trace.npz', **trace)
        rt.plot(trace, result, folder / 'plot.png', args.table)
        summary[mode] = result

    keys = ('completion_s', 'fault', 'coverage_pct', 'right_rms_error_mm', 'right_peak_error_mm',
            'right_height_rms_error_mm', 'right_height_peak_error_mm', 'min_base_table_clearance_m', 'base_path_m',
            'base_peak_speed_m_s', 'base_yaw_reversals', 'base_moved_while_wiping_m', 'wall_s')
    print('\n| metric | ' + ' | '.join(summary) + ' |\n|---|' + '---|' * len(summary))
    for key in keys:
        print(f'| {key} | ' + ' | '.join(str(r.get(key)) for r in summary.values()) + ' |')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
    print(f'\nSaved {output}')


if __name__ == '__main__':
    main()
