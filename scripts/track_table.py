"""Track the table with the ZED head camera during a sensed robot run, for the slip correction in the IK.

    TRACK_TABLE=1 scripts/robot_run.sh robot sense      # starts this instead of record_head.py

Waits, like record_head.py, until the run has sensed and planned (the camera can only be open once), reads the
lift from runs/<run>/ready.json, then for every frame fits the table to the tags it sees, in the base frame
(same pipeline as sense_table_zed.py), and writes the latest fit atomically to runs/<run>/table_seen.json with
the image's monotonic time. Every fit is also appended to table_seen.jsonl, and the view is recorded to head.mp4
at 720p. The run reads table_seen.json when the plan has table_tracking (sense_and_plan.py --track-table);
see hexfellow_deploy.control.table_tracking.
"""
import argparse
import json
import signal
import time

import cv2
import numpy as np

from calibrate_zed import ZedLeft
from record_head import active_run, stay_off_the_control_cores, stop
from sense_table_zed import extrinsics_file
from zed_floor_calibration import RobotModel
from zed_tags import load_intrinsics
from hexfellow_deploy.wiping.table_sensing import MarkerDetector, MarkerLayout, TableEstimator, markers_in_base


def table_in_base(found, layout, base_camera):
    markers = [m for m in markers_in_base(found, base_camera[:3, :3], base_camera[:3, 3])
               if m['id'] in layout.centers_table]
    table = TableEstimator(layout)
    table.add(markers, [0., 0., 0.])
    return table.estimate()


def track(folder, table_path, extrinsics_path, device, fps):
    lift = json.loads((folder / 'ready.json').read_text())['lift_m']
    base_mount, _ = RobotModel().at(lift)
    base_camera = base_mount @ np.array(json.loads(extrinsics_path.read_text())['T_mount_from_camera'])
    layout = MarkerLayout.from_yaml(table_path)
    find = MarkerDetector(layout)
    zed = ZedLeft(device, '1080')
    _, k, dist = load_intrinsics(None, zed.width, zed.height)
    maps = cv2.initUndistortRectifyMap(k, dist, None, k, (zed.width, zed.height), cv2.CV_16SC2)
    writer = cv2.VideoWriter(str(folder / 'head.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, 720))
    latest, log = folder / 'table_seen.json', (folder / 'table_seen.jsonl').open('a')
    print(f'Tracking the table into {latest} at lift {lift:.3f} m ({extrinsics_path.name})', flush=True)
    start, written, checked, fits = time.monotonic(), 0, 0., 0
    try:
        while True:
            try:
                image = zed.read()
            except RuntimeError as error:      # the run keeps its last correction meanwhile
                print(f'{error}; still trying', flush=True)
                if not ((now := active_run()) and now[0] == folder):
                    break
                continue
            stamp = time.monotonic()
            estimate = table_in_base(find.detect(cv2.remap(image, *maps, cv2.INTER_LINEAR), k), layout, base_camera)
            if estimate is not None:
                fits += 1
                sighting = dict(time_s=stamp, table_in_base_xyyaw=estimate['pose_odometry_xyyaw'],
                                markers=estimate['markers_used'], fit_residual_m=estimate['fit_residual_m'])
                draft = latest.with_suffix('.tmp')
                draft.write_text(json.dumps(sighting))
                draft.rename(latest)
                log.write(json.dumps(sighting) + '\n')
            elapsed = stamp - start
            if written < elapsed * fps:
                frame = cv2.resize(image, (1280, 720))
                while written < elapsed * fps:
                    writer.write(frame)
                    written += 1
            if elapsed - checked >= 5.:
                print(f'{elapsed:.0f} s: {fits} table fits', flush=True)
                checked = elapsed
                if not ((now := active_run()) and now[0] == folder):
                    break
    finally:
        writer.release()
        log.close()
        zed.cap.release()
        print(f'Saved {folder / "head.mp4"}: {written / fps:.0f} s, {fits} table fits', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--table', default='configs/scenes/whiteboard.yaml')
    parser.add_argument('--extrinsics', help='default: the newest zed_raw_left_floor_extrinsics_*.json')
    parser.add_argument('--device', help='default: the ZED, found by name')
    parser.add_argument('--fps', type=float, default=15.)
    args = parser.parse_args()
    stay_off_the_control_cores()
    signal.signal(signal.SIGTERM, stop)
    print('Waiting for a sensed run with the camera free...', flush=True)
    while not ((run := active_run()) and run[1] and (run[0] / 'ready.json').exists()):
        time.sleep(1.)
    try:
        track(run[0], args.table, extrinsics_file(args.extrinsics), args.device, args.fps)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
