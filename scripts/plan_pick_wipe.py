"""Planner for a sensed run (scripts/sense_and_plan.py's PLAN_SCRIPT): one row of eraser circles under an object the left
hand holds out of the way. Finds the object with the head camera against the table just sensed in the run, drives in
and sideways until the left hand reaches it, picks it, wipes toward the left past its spot with the right hand while
the base slides, slides back, puts it down and drives back out to the start (scripts/make_pick_wipe.py).

  .venv/bin/python scripts/umi_pick.py --close-to-deg 13          # first, in its own terminal
  PLAN_SCRIPT=scripts/plan_pick_wipe.py scripts/robot_run.sh robot sense --lift 0.365

--object X Y skips the camera (simulation, or a tape-measured position).
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pick_place as place  # noqa: E402
import make_pick_wipe as pick  # noqa: E402
import make_wipe_area as area  # noqa: E402
from hexfellow_deploy.trajectory import trajectory_from_spec  # noqa: E402
from plan_pick_place import TABLE_HEIGHT_M, WIDE_GREY_HSV  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OBJECT_HEIGHT_M = .09
SHEET_MARGIN_M = .03            # the eraser's swept edge stays this far inside the sheet
MAX_INWARD_M = .10              # the right hand may move this far toward the left hand (arms stay ~0.3 m apart)
WIPE_M, CREEP_M = -.45, .045   # the right pad starts ~0.46 m right of the object and passes its spot; 10 circles, 45 s


def outside_sheet(document, table, inset_m):
    """How far right of the sheet's inset right edge the eraser's wipe path reaches (m, 0 if inside)."""
    p, R = pick.carry_pose(document['pick']['lift_m'])
    trajectory = trajectory_from_spec(document, {'left': (p, R), 'right': (p * [1, -1, 1], R)}, base_xy_yaw=np.zeros(3))
    start, end = next((s[1], s[2]) for s in document['stages'] if s[0].startswith('Wipe'))
    x, y, yaw = table['table']['pose_odometry_xyyaw']
    across = np.array([-math.sin(yaw), math.cos(yaw)])          # the table's left
    half = table['table']['size_m'][1] / 2
    lefts = [(trajectory.sample(t)['right'].position[:2] - [x, y]) @ across for t in np.arange(start, end, .1)]
    return float(max(0., -half + inset_m - min(lefts)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lift', type=float, required=True)
    parser.add_argument('--table-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--object', type=float, nargs=2, metavar=('X', 'Y'), help='skip the camera: object centre, odometry frame')
    parser.add_argument('--table-height', type=float, default=TABLE_HEIGHT_M)
    parser.add_argument('--right', type=float, default=WIPE_M, help='sideways wipe, m; negative: toward the left')
    parser.add_argument('--creep', type=float, default=CREEP_M)
    a = parser.parse_args()
    if a.object:
        top = [*a.object, a.table_height + OBJECT_HEIGHT_M]
    else:
        detected = a.table_file.with_name('detected_object.yaml')
        if subprocess.run([sys.executable, 'scripts/detect_object_zed.py', '--table', str(a.table_file),
                           '--lift-m', f'{a.lift:.4f}', '--surface-height-m', f'{a.table_height}',
                           '--hsv', *WIDE_GREY_HSV, '--out', str(detected)], cwd=ROOT).returncode:
            return 1
        top = yaml.safe_load(detected.read_text())['grasp_point_odometry_m']
    table = yaml.safe_load(a.table_file.read_text())
    forward, lateral = place.approach(table, top, a.lift, slide_left_m=-a.right)
    eraser = yaml.safe_load(area.ERASER.read_text())
    drop, _ = area.touch_drop(table['table']['surface_height_m'], True, a.lift, eraser['wipe']['height_offset_m'],
                              eraser['wipe'].get('press_m', 0.))
    build = lambda inward: pick.build(
        top, a.lift, forward, a.right, a.creep, pattern='circles', tilt_deg=place.TILT_DEG, depth_m=place.DEPTH_M,
        table_height_m=a.table_height, lateral_m=lateral, correction_m=place.HAND_CORRECTION_M, drive_back=True,
        right_drop_m=drop, right_inward_m=inward)
    document = build(0.)
    short = outside_sheet(document, table, eraser['pad_size_m'][1] / 2 + pick.wipe.CIRCLE_RADIUS_M + SHEET_MARGIN_M)
    if short > MAX_INWARD_M:
        raise SystemExit(f'the eraser would start {100 * short:.0f} cm too far right for the sheet: move the object '
                         f'{100 * (short - MAX_INWARD_M) + 1:.0f} cm to the left')
    if short > 0:
        document = build(short)
    a.output.write_text(yaml.safe_dump(document, sort_keys=False))
    events = ', '.join(f'{kind} at {t:.1f} s' for t, kind in pick.gripper_events(document))
    print(f'pick-wipe: object at {[round(v, 3) for v in top]}, base {forward:.2f} m in and {lateral:+.2f} m left, wipe '
          f'{abs(a.right):.2f} m toward the left; {document["stages"][-1][2]:.0f} s; gripper {events}; held '
          f'{document["pick"]["contact_s"]:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
