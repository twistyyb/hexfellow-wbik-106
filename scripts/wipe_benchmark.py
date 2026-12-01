"""The same wiping lap three ways, with the evaluation metrics from PROJECT_PLAN.md.

  .venv/bin/python scripts/wipe_benchmark.py [--whole-body] [--drive-stop-wipe] [--base-locked] [--sides 1-4]

With no benchmark flag, all three run. whole-body is configs/trajectories/wipe_lap.yaml as tuned; the baselines
replay the same lap with the base parked while the hand wipes (src/hexfellow_deploy/wiping/baselines.py).
The base is held by a stiff base reference, not a hard lock; base_moved_while_wiping_m shows how still it stays.
To watch one: .venv/bin/mjpython scripts/mac_interactive_ik.py --whole-body --table
  --trajectory configs/trajectories/wipe_lap.yaml --baseline drive-stop-wipe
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
from hexfellow_deploy.wiping.baselines import BaselineSettings  # noqa: E402
from hexfellow_deploy.wiping.table import TABLE_CONFIG  # noqa: E402

MODES = ('whole-body', 'drive-stop-wipe', 'base-locked')
LAP = ROOT / 'configs/trajectories/wipe_lap.yaml'


def extra_metrics(trace, result):
    t = trace['t']
    moving = t < result['planned_s']
    height_mm = 1000 * (trace['hand_right'][:, 2] - trace['target_right'][:, 2])[moving] if len(t) else np.zeros(0)
    steps = np.linalg.norm(np.diff(trace['base'][:, :2], axis=0), axis=1) if len(t) > 1 else np.zeros(0)
    parked = trace['parked'][1:]
    return dict(
        completion_s=result['planned_s'] if result['fault'] is None else None,
        right_height_rms_error_mm=round(float(np.sqrt(np.mean(height_mm ** 2))), 2) if len(height_mm) else None,
        right_height_peak_error_mm=round(float(np.abs(height_mm).max()), 2) if len(height_mm) else None,
        base_moved_while_wiping_m=round(float(steps[parked].sum()), 3) if parked.any() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for mode in MODES:
        parser.add_argument(f'--{mode}', action='store_true', help=f'run the {mode} benchmark')
    parser.add_argument('--sides', type=int, default=1, choices=range(1, 5))
    parser.add_argument('--table', type=Path, default=TABLE_CONFIG)
    defaults = BaselineSettings()
    parser.add_argument('--station-m', type=float, default=defaults.station_m, help='edge wiped per station, m')
    parser.add_argument('--station-ahead', type=float, default=defaults.station_ahead_m,
                        help='parked base: distance ahead of the stretch center along the side, m')
    parser.add_argument('--drive-speed', type=float, default=defaults.drive_speed_m_s,
                        help='drive-stop-wipe: mean speed between stations, m/s')
    parser.add_argument('--lock-cost', type=float, default=defaults.lock_cost, help='base reference cost while parked')
    parser.add_argument('--output', type=Path, default=None, help='output folder')
    mik.add_option_arguments(parser)
    args = parser.parse_args()
    document = yaml.safe_load(LAP.read_text())
    document['wipe_lap']['sides'] = args.sides
    settings = BaselineSettings(args.station_m, args.station_ahead, args.drive_speed, args.lock_cost)
    output = args.output or ROOT / 'runs' / f'benchmark_{datetime.now():%Y%m%d_%H%M%S}'

    summary = {}
    for mode in [m for m in MODES if getattr(args, m.replace('-', '_'))] or MODES:
        print(f'--- {mode}', flush=True)
        result, trace = rt.run(document, args.table, overrides=mik.option_overrides(args),
                               baseline=None if mode == 'whole-body' else mode, baseline_settings=settings)
        result.update(mode=mode, sides=args.sides, **extra_metrics(trace, result))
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
