"""How much of the marks a run cleaned: look at the sheet again and compare with the frame the plan was made from.

    .venv/bin/python scripts/verify_clean.py runs/robot_sensed_area_20261209_101500 [--lift 0.39]
    .venv/bin/python scripts/verify_clean.py runs/<run> --after-evidence <folder>     # an already captured frame

The robot must be where it can see the four tags (it is, after a run: back at the start, arms down). The new frame is
saved in <run>/after_evidence, registered onto the sheet by the tags like the first one, and the marks are compared on
the same grid. Writes <run>/verification.json and verification.png (before | after | result: green cleaned, red still
there, blue new).

cleared_pct: share of the original mark area, near the followed line, with no mark left within 6 mm.
cleared_length_pct: the same along the mark's centre line. all_marks_in_reach_pct: every mark the robot could reach.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

import dirt_map
import reach

ROOT = Path(__file__).resolve().parents[1]


def capture_after(run, lift_m, table, device):
    from sense_table_zed import extrinsics_file, sense
    folder = run / 'after_evidence'
    sense(str(table), lift_m, extrinsics_file(None), 3.0, device, folder)
    return folder


def region(view, grid, followed_radius_m=.02):
    """(everything the hand can reach, the part near the followed line) on the rectified grid."""
    u0, v0, shape = grid
    px = lambda uv: np.round((np.asarray(uv, float) - [u0, v0]) / dirt_map.RES_M).astype(np.int32)
    reachable = np.zeros(shape, np.uint8)
    for polygon in view.get('reach', []):
        cv2.fillPoly(reachable, [px(reach.to_uv(view, polygon))], 1)
    near = np.zeros(shape, np.uint8)
    if view.get('followed'):
        cv2.polylines(near, [px(reach.to_uv(view, view['followed']))], False, 1, 1)
        r = int(round(followed_radius_m / dirt_map.RES_M))
        near = cv2.dilate(near, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    return reachable > 0, (near > 0) if near.any() else (reachable > 0)


def picture(before, after, near, result_px):
    both = lambda found, color: np.where(found['mask'][..., None], np.array(color, np.uint8), found['rectified'])
    left = both(before, (40, 40, 220))
    middle = both(after, (40, 40, 220))
    right = before['rectified'].copy()
    b, a = before['mask'] & near, after['mask']
    grown = cv2.dilate(a.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    right[b & ~grown] = (60, 200, 60)
    right[b & grown] = (40, 40, 220)
    right[a & ~(cv2.dilate(b.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0)] = (220, 120, 40)
    out = np.hstack([left, middle, right])
    for i, label in enumerate(('before', 'after', 'cleaned green, left red, new blue')):
        cv2.putText(out, label, (10 + i * left.shape[1], 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
    cv2.putText(out, result_px, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--lift', type=float, help='the lift the run held (default: the run\'s ready.json)')
    parser.add_argument('--table', default='configs/scenes/whiteboard.yaml', help='tag layout to sense')
    parser.add_argument('--before-evidence', type=Path, help='default: <run>/sensed_table_evidence')
    parser.add_argument('--after-evidence', type=Path, help='use this captured frame instead of the camera')
    parser.add_argument('--device', default=None)
    parser.add_argument('--value-drop', type=float, default=30)
    parser.add_argument('--saturation', type=float, default=90)
    args = parser.parse_args()
    run = args.run.resolve()
    close = (run / 'plan_2.yaml').exists()          # two-plan run: the scrub plan and the close-up look are the second ones
    view = yaml.safe_load((run / ('plan_2.yaml' if close else 'plan.yaml')).read_text())['area_view']
    before_dir = args.before_evidence or run / ('sensed_table_close_evidence' if close else 'sensed_table_evidence')
    after_dir = args.after_evidence
    if after_dir is None:
        lift = args.lift if args.lift is not None else json.loads((run / 'ready.json').read_text())['lift_m']
        after_dir = capture_after(run, lift, ROOT / args.table, args.device)
    thresholds = dict(value_drop=args.value_drop, saturation=args.saturation)
    before = dirt_map.marks_from_evidence(before_dir, view, **thresholds)
    after = dirt_map.marks_from_evidence(after_dir, view, **thresholds)
    grid = (before['u0'], before['v0'], before['mask'].shape)
    reachable, near = region(view, grid)
    on_line = dirt_map.cleared(before['mask'], after['mask'], near)
    in_reach = dirt_map.cleared(before['mask'], after['mask'], reachable)
    result = dict(run=run.name, cleared_pct=on_line['cleared_pct'], cleared_length_pct=on_line['cleared_length_pct'],
                  all_marks_in_reach_pct=in_reach['cleared_pct'], before_mm2=round(on_line['before_px'] * 4., 1),
                  remaining_mm2=round(on_line.get('remaining_px', 0) * 4., 1), new_mark_mm2=round(on_line['new_mark_px'] * 4., 1),
                  registration_mm=dict(before=round(before['registration_mm'], 2), after=round(after['registration_mm'], 2)),
                  before_evidence=str(before_dir), after_evidence=str(after_dir), thresholds=thresholds)
    (run / 'verification.json').write_text(json.dumps(result, indent=1))
    if on_line['cleared_pct'] is None:
        print('No marks were found near the line in the first frame: nothing to compare.')
    else:
        text = f"Cleared {on_line['cleared_pct']:.0f}% of the marked area ({on_line['cleared_length_pct']:.0f}% along the line)"
        print(text + f"; {result['remaining_mm2']:.0f} of {result['before_mm2']:.0f} mm2 left, {result['new_mark_mm2']:.0f} mm2 new")
        cv2.imwrite(str(run / 'verification.png'), picture(before, after, near, text))
    print(f"tags registered to {result['registration_mm']['before']} mm (before), {result['registration_mm']['after']} mm (after); "
          f"wrote {run / 'verification.json'}")


if __name__ == '__main__':
    main()
