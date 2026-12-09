"""Runs beside a waiting robot run: once the lift is in place, sense the table with the head camera at the
measured lift height, plan the area wipe, ask for GO, and hand the plan to the run.

Started by scripts/robot_run.sh; extra arguments after -- go to scripts/make_wipe_area.py.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from run_events import log_event

ROOT = Path(__file__).resolve().parents[1]


def polite(command):
    """Keep sensing off the cores and priority the control loop uses."""
    pin = ['taskset', '-c', '12-15'] if shutil.which('taskset') else []
    return subprocess.run(['nice', '-n', '10', *pin, sys.executable, *command], cwd=ROOT,
                          env=dict(os.environ, HEXFELLOW_NO_TOOL_LOG='1')).returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('mode', choices=['sim', 'robot'])
    parser.add_argument('--table', default='configs/scenes/whiteboard.yaml', help='tag layout to sense')
    parser.add_argument('--camera-lift', type=float,
                        help="sim only: sense with the real camera, at the real robot's current lift")
    parser.add_argument('--wait-s', type=float, default=150.)
    parser.add_argument('--track-table', action='store_true',
                        help='correct odometry slip in the run from scripts/track_table.py (runs/<run>/table_seen.json)')
    args, plan_args = parser.parse_known_args()
    plan_args = [a for a in plan_args if a != '--']
    run = args.run.resolve()
    deadline = time.monotonic() + args.wait_s
    while not (run / 'ready.json').exists():
        if time.monotonic() > deadline:
            return print('The run never became ready to sense.', flush=True)
        time.sleep(.2)
    abort = lambda reason: (print(reason, flush=True), (run / 'abort').write_text(reason), log_event(run, 'aborted', reason=reason))
    lift = json.loads((run / 'ready.json').read_text())['lift_m']
    log_event(run, 'lift_ready', lift_m=lift)
    print(f'\nLift in place at {lift:.3f} m. The robot is holding still.', flush=True)
    if args.mode == 'sim' and args.camera_lift is None:
        table = ROOT / args.table      # no camera in simulation: the nominal description
    else:
        table = run / 'sensed_table.yaml'
        camera_lift = args.camera_lift if args.mode == 'sim' else lift
        log_event(run, 'sensing_started', camera_lift_m=camera_lift)
        if not polite(['scripts/sense_table_zed.py', '--table', args.table, '--lift-m', f'{camera_lift:.4f}',
                       '--out', str(table)]):
            return abort('Table sensing failed (see above).')
        log_event(run, 'sensing_done')
    pending = run / 'plan.pending.yaml'
    plan_script = os.environ.get('PLAN_SCRIPT', 'scripts/make_wipe_area.py')
    evidence = table.with_name(table.stem + '_evidence')
    extra = ['--evidence', str(evidence)] if 'trace' in plan_script and evidence.is_dir() else []
    if not polite([plan_script, '--lift', f'{lift:.4f}', *plan_args, *extra, '--table-file', str(table),
                   '--output', str(pending)]):
        return abort('No plan from that table position (see above).')
    if args.track_table:
        import yaml
        plan = yaml.safe_load(pending.read_text())
        plan['table_tracking'] = dict(file=str(run / 'table_seen.json'))
        pending.write_text(yaml.safe_dump(plan, sort_keys=False))
    log_event(run, 'plan_ready')
    preview = run.parent / 'preview.json'
    preview.write_text(json.dumps(dict(trajectory=str(pending), lift=lift, mode=args.mode)))
    if args.mode == 'robot':
        with open('/dev/tty') as tty:
            print(f"Check the table, tags and path on {os.environ.get('PANEL_URL', 'http://localhost:8080')}. E-stop person ready.\n"
                  'Type GO to move the arms and base: ', end='', flush=True)
            if tty.readline().strip() != 'GO':
                return abort('Operator did not confirm.')
            log_event(run, 'go_confirmed')
    pending.rename(run / 'plan.yaml')
    log_event(run, 'plan_handed')
    preview.unlink(missing_ok=True)
    print('Plan handed to the run. Ctrl-C stops it; also use Ctrl-C once it has finished.', flush=True)


if __name__ == '__main__':
    main()
