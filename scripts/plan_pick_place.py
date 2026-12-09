"""Planner for a sensed run (scripts/sense_and_plan.py's PLAN_SCRIPT): find the object with the head camera against the
table just sensed in the run, then plan the left-hand pick-place with its drive in and out (scripts/make_pick_place.py).

  .venv/bin/python scripts/umi_pick.py --close-to-deg 12          # first, in its own terminal
  PLAN_SCRIPT=scripts/plan_pick_place.py scripts/robot_run.sh robot sense --lift 0.365

--object X Y skips the camera (simulation, or a tape-measured position); other arguments go to make_pick_place.py.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE_HEIGHT_M = .739       # tape-measured; the sensed height is several mm off
WIDE_GREY_HSV = ['0', '0', '0', '180', '70', '185']    # darker than the white board, barely coloured: both sides of the tube
#   (the 0-140 / S 45 range found only its lit half at 00:58 on 2026-12-09)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lift', type=float, required=True)
    parser.add_argument('--table-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--object', nargs=2, metavar=('X', 'Y'), help='skip the camera: object centre, odometry frame')
    parser.add_argument('--table-height', type=float, default=TABLE_HEIGHT_M)
    a, rest = parser.parse_known_args()
    where = ['--object', *a.object, '--object-height', '0.09'] if a.object else None
    if where is None:
        detected = a.table_file.with_name('detected_object.yaml')
        if subprocess.run([sys.executable, 'scripts/detect_object_zed.py', '--table', str(a.table_file),
                           '--lift-m', f'{a.lift:.4f}', '--surface-height-m', f'{a.table_height}',
                           '--hsv', *WIDE_GREY_HSV, '--out', str(detected)], cwd=ROOT).returncode:
            return 1
        where = ['--object-yaml', str(detected)]
    return subprocess.run([sys.executable, 'scripts/make_pick_place.py', *where, '--table', str(a.table_file),
                           '--table-height', f'{a.table_height}', '--lift', f'{a.lift:.4f}', *rest,
                           '--output', str(a.output)], cwd=ROOT).returncode


if __name__ == '__main__':
    raise SystemExit(main())
