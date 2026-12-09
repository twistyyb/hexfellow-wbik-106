"""Day-of calibration of the eraser's holding angle and height offset from a hover test.

1. Sense the table and hover the pad 3 cm above where the plan expects it to touch, without wiping:
     scripts/wipe_area.sh robot --sense --liftoff 0.03 --hover-hold 120
2. While it holds, measure the gap between the table and the pad's back edge and its front edge (a ruler or a side
   photo level with the table), in metres. Front is the edge toward the far side of the table.
3. .venv/bin/python scripts/hover_calibrate.py --back 0.034 --front 0.041 [--liftoff 0.03] [--save]

The pad is tilted nose-up by atan((front - back) / pad length): pitch goes that much further down. The gap at the middle
(mean of the two) should equal --liftoff; the difference moves height_offset_m. --save writes both into
configs/wiping/eraser.yaml (wipe:) and appends the measurement to configs/wiping/calibration_log.jsonl. Then use
--press for the push past touch.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ERASER = ROOT / 'configs/wiping/eraser.yaml'
LOG = ROOT / 'configs/wiping/calibration_log.jsonl'
PITCH_RANGE_DEG = (40., 52.)    # the wrist limits (scripts/make_wipe_side.py)


def calibrate(back_m, front_m, liftoff_m, pitch_deg, offset_m, pad_length_m):
    """(new pitch, new height offset, tilt, middle gap) from the gaps under the pad's back and front edges."""
    tilt = math.degrees(math.atan2(front_m - back_m, pad_length_m))
    middle = (back_m + front_m) / 2
    return pitch_deg + tilt, offset_m - (middle - liftoff_m), tilt, middle


def set_value(text, key, value):
    updated, n = re.subn(rf'^(  {key}:\s*)[-0-9.]+', lambda m: f'{m.group(1)}{value:.4f}', text, flags=re.M)
    if n != 1:
        raise SystemExit(f'eraser.yaml has no single "{key}" under wipe:')
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--back', type=float, required=True, help='gap under the pad back edge, m')
    parser.add_argument('--front', type=float, required=True, help='gap under the pad front edge, m')
    parser.add_argument('--liftoff', type=float, default=.03, help='the hover height the plan used, m')
    parser.add_argument('--save', action='store_true', help='write the new values into eraser.yaml')
    args = parser.parse_args()
    eraser = yaml.safe_load(ERASER.read_text())
    wipe = eraser['wipe']
    pitch, offset, tilt, middle = calibrate(args.back, args.front, args.liftoff, wipe['pitch_deg'],
                                            wipe['height_offset_m'], eraser['pad_size_m'][0])
    print(f"pad edges {1000 * args.back:.0f} mm back, {1000 * args.front:.0f} mm front: tilted {tilt:+.2f} deg "
          f"({'nose up' if tilt > 0 else 'nose down'}); middle {1000 * middle:.1f} mm for a {1000 * args.liftoff:.0f} mm hover")
    print(f"pitch {wipe['pitch_deg']:.2f} -> {pitch:.2f} deg; height offset {wipe['height_offset_m']:.4f} -> {offset:.4f} m")
    if not PITCH_RANGE_DEG[0] <= pitch <= PITCH_RANGE_DEG[1]:
        raise SystemExit(f'{pitch:.1f} deg is outside the wrist range {PITCH_RANGE_DEG}: retape the eraser at a different angle')
    if not args.save:
        return print('Not saved; add --save to keep it.')
    ERASER.write_text(set_value(set_value(ERASER.read_text(), 'pitch_deg', pitch), 'height_offset_m', offset))
    with LOG.open('a') as file:
        file.write(json.dumps(dict(wall_s=time.time(), back_m=args.back, front_m=args.front, liftoff_m=args.liftoff,
                                   pitch_deg=pitch, height_offset_m=offset)) + '\n')
    print(f'saved to {ERASER.name}; logged in {LOG.name}')


if __name__ == '__main__':
    main()
