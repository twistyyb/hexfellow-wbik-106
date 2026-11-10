"""Headless wipe run: hand error, coverage and base metrics for one wiping pattern.

  .venv/bin/python scripts/wipe_run.py [--pattern zigzag|circles] [--sides 1-4] [--spacing M] [--output PATH]
      [--no-keepout] [--no-base-reference]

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
from hexfellow_deploy.sim.odometry import OdometrySettings  # noqa: E402
from hexfellow_deploy.wiping.base_reference import BaseReferenceSettings, base_reference  # noqa: E402
from hexfellow_deploy.wiping.coverage import Coverage  # noqa: E402
from hexfellow_deploy.wiping.footprint import base_footprint_radius  # noqa: E402
from hexfellow_deploy.wiping.keepout import TableKeepOut  # noqa: E402
from hexfellow_deploy.wiping.path import wipe_lap  # noqa: E402
from hexfellow_deploy.wiping.table import TABLE_CONFIG  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pattern', default='zigzag', choices=['zigzag', 'circles'])
    parser.add_argument('--sides', type=int, default=1, choices=range(1, 5))
    parser.add_argument('--spacing', type=float, default=0.09, help='stroke spacing along the edge, m')
    parser.add_argument('--table', type=Path, default=TABLE_CONFIG)
    parser.add_argument('--settle', type=float, default=2.0, help='hold at the end before the final error, s')
    parser.add_argument('--keepout-margin', type=float, default=.05, metavar='M',
                        help='IK keeps the base this far beyond its footprint radius from the table')
    parser.add_argument('--no-keepout', action='store_true', help='turn the table keep-out off (baseline)')
    parser.add_argument('--no-base-reference', action='store_true',
                        help='do not guide the base along the recommended base trajectory (baseline)')
    parser.add_argument('--behind', type=float, default=None, help='base reference: distance out from the stroke center, m')
    parser.add_argument('--ahead', type=float, default=None, help='base reference: distance ahead along the side, m')
    parser.add_argument('--reference-cost', type=float, default=200., help='base reference position cost')
    parser.add_argument('--reference-yaw-cost', type=float, default=50., help='base reference yaw cost')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    table = yaml.safe_load(args.table.read_text())['table']

    make_adapter, plant, dt = mik.build(Path(tempfile.mkdtemp()), mik.WHOLE_BODY_PROFILE, 'nominal', True,
                                        OdometrySettings(), args.table,
                                        keepout_margin=None if args.no_keepout else args.keepout_margin)
    loop = mik.Loop(make_adapter, plant, dt, whole_body=True)
    pose, duration = wipe_lap(dict(loop.targets), args.table, args.pattern, sides=args.sides,
                              stroke_spacing_m=args.spacing)
    lead_in_s = 4.0
    coverage = Coverage(args.table)
    radius = base_footprint_radius(plant.model, plant.data, table['surface_height_m'],
                                   mik.planar_pose(plant.data)[:2])
    keepout = TableKeepOut.from_table(table, radius)
    reference = None
    if not args.no_base_reference:
        overrides = {k: v for k, v in dict(behind_m=args.behind, ahead_m=args.ahead).items() if v is not None}
        reference = base_reference(pose, mik.planar_pose(plant.data), loop.adapter.core._base_keepout,
                                   BaseReferenceSettings(**overrides))
    deviation_m, deviation_rad, errors_mm = [], [], []
    peak_mm = peak_deg = 0.
    path_m, peak_speed, min_clearance = 0., 0., np.inf
    previous = mik.planar_pose(plant.data)
    began = time.perf_counter()
    steps = int((duration + args.settle) / dt)
    for i in range(steps):
        t = i * dt
        loop.targets = pose(t)
        if reference is not None:
            loop.adapter.set_base_reference(reference(min(t, duration)), position_cost=args.reference_cost,
                                            yaw_cost=args.reference_yaw_cost)
        loop.tick()
        if loop.fault is not None:
            break
        hand = mik.site_world(plant.data, 'right')[0]
        coverage.update(hand)
        if t > lead_in_s:
            error_mm, error_deg = loop.errors()['right']
            peak_mm, peak_deg = max(peak_mm, error_mm), max(peak_deg, error_deg)
            errors_mm.append(error_mm)
        base = mik.planar_pose(plant.data)
        if reference is not None and t > lead_in_s:
            goal = reference(min(t, duration))
            deviation_m.append(float(np.linalg.norm(base[:2] - goal[:2])))
            deviation_rad.append(abs(float(np.arctan2(np.sin(base[2] - goal[2]), np.cos(base[2] - goal[2])))))
        step = np.linalg.norm(base[:2] - previous[:2])
        path_m += step
        peak_speed = max(peak_speed, step / dt)
        min_clearance = min(min_clearance, keepout.clearance(base[:2]))
        previous = base
    final_mm, final_deg = loop.errors()['right']
    plant.close()

    result = dict(
        pattern=args.pattern, sides=args.sides, spacing_m=args.spacing, planned_s=round(duration, 1),
        simulated_s=round(i * dt, 1), wall_s=round(time.perf_counter() - began, 1),
        fault=loop.fault, coverage_pct=round(100 * coverage.fraction, 1),
        right_peak_error_mm=round(peak_mm, 1), right_peak_error_deg=round(peak_deg, 2),
        right_rms_error_mm=round(float(np.sqrt(np.mean(np.square(errors_mm)))) if errors_mm else 0., 2),
        right_final_error_mm=round(final_mm, 2), right_final_error_deg=round(final_deg, 2),
        base_path_m=round(path_m, 2), base_peak_speed_m_s=round(peak_speed, 2),
        min_base_table_clearance_m=round(min_clearance, 3), base_radius_m=round(radius, 3),
        keepout_margin_m=None if args.no_keepout else args.keepout_margin,
        base_reference=reference is not None,
        reference_costs=[args.reference_cost, args.reference_yaw_cost] if reference is not None else None,
        reference_deviation_mean_m=round(float(np.mean(deviation_m)), 3) if deviation_m else None,
        reference_deviation_max_m=round(float(np.max(deviation_m)), 3) if deviation_m else None,
        reference_yaw_deviation_max_deg=round(float(np.degrees(np.max(deviation_rad))), 1) if deviation_rad else None,
        on_reference_pct=round(100 * float(np.mean(np.asarray(deviation_m) < .05)), 1) if deviation_m else None)
    for key, value in result.items():
        print(f'{key:30} {value}')
    output = args.output or ROOT / 'runs' / f'wipe_run_{args.pattern}_{args.sides}_{datetime.now():%Y%m%d_%H%M%S}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(f'\nSaved {output}')


if __name__ == '__main__':
    main()
