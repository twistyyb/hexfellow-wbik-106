"""Record the ZED head camera's left view of a wipe to an mp4.

    .venv/bin/python scripts/record_head.py              # wait for the next run, record it, exit when it ends
    .venv/bin/python scripts/record_head.py --now 20     # record 20 s right away

scripts/robot_run.sh starts it for every robot run; by hand, start it in its own terminal. The camera can only be open once, so in a
sensed run it waits until the table has been sensed and planned, then records into runs/<run>/head.mp4. With --now
it holds the camera, so table sensing fails until it exits. Ctrl-C stops and saves.
"""
import argparse
import os
import signal
import subprocess
import time
from pathlib import Path

import cv2

from calibrate_zed import ZedLeft

ROOT = Path(__file__).resolve().parents[1]


def stay_off_the_control_cores():
    os.nice(15)
    if hasattr(os, 'sched_setaffinity') and os.cpu_count() >= 16:
        os.sched_setaffinity(0, range(12, 16))
    cv2.setNumThreads(1)


def active_run():
    """(folder, camera is free) for the run this checkout is executing now, else None."""
    for line in subprocess.run(['ps', '-eo', 'args='], capture_output=True, text=True).stdout.splitlines():
        words = line.split()
        if 'hexfellow_deploy.cli' not in words or '--preflight' in words or '--output' not in words[:-1]:
            continue
        folder = ROOT / words[words.index('--output') + 1]
        if folder.is_dir():
            if (folder / 'multi_phase').exists():     # two plans in one run: free only once the last look is done
                return folder, (folder / 'camera_free').exists()
            return folder, '--await-trajectory' not in words or (folder / 'plan.yaml').exists()


def open_camera(device, attempts=6):
    """The camera with a first good frame. The ZED sometimes comes up in a smaller USB mode right after another
    program let go of it (640x720 instead of 1280x720); opening it again fixes that."""
    for attempt in range(attempts):
        zed = ZedLeft(device, '720')
        try:
            return zed, zed.read()
        except RuntimeError as error:
            print(f'Camera not ready ({error}); opening it again', flush=True)
            zed.cap.release()
            time.sleep(1.)
    raise SystemExit(f'The camera gave no 1280x720 frame in {attempts} tries')


def record(path, device, fps, running):
    zed, first = open_camera(device)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (zed.width, zed.height))
    if not writer.isOpened():
        raise SystemExit(f'cannot write {path}')
    print(f'Recording {path}  (Ctrl-C to stop)', flush=True)
    start, written, checked = time.monotonic(), 0, 0.
    try:
        while True:
            try:
                image = zed.read()
            except RuntimeError:      # one bad frame must not end the recording
                time.sleep(.05)
                continue
            elapsed = time.monotonic() - start
            while written < elapsed * fps:
                writer.write(image)
                written += 1
            if elapsed - checked >= 1.:
                checked = elapsed
                if not running(elapsed):
                    break
    finally:
        writer.release()
        zed.cap.release()
        print(f'Saved {path}: {written / fps:.0f} s', flush=True)


def stop(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--now', type=float, metavar='SECONDS', help='record this long without waiting for a run')
    parser.add_argument('--device', help='default: the ZED, found by name')
    parser.add_argument('--fps', type=float, default=15.)
    args = parser.parse_args()
    stay_off_the_control_cores()
    signal.signal(signal.SIGTERM, stop)
    try:
        if args.now:
            path = ROOT / 'runs' / f'head_{time.strftime("%Y%m%d_%H%M%S")}.mp4'
            path.parent.mkdir(exist_ok=True)
            record(path, args.device, args.fps, lambda elapsed: elapsed < args.now)
            return
        print('Waiting for a run with the camera free...', flush=True)
        while not ((run := active_run()) and run[1]):
            time.sleep(1.)
        folder = run[0]
        record(folder / 'head.mp4', args.device, args.fps, lambda _: (now := active_run()) and now[0] == folder)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
