"""Runs beside a waiting robot run: once the lift is in place, sense the table with the head camera at the
measured lift height, plan the area wipe, ask for GO, and hand the plan to the run.

Started by scripts/robot_run.sh; extra arguments after -- go to scripts/make_wipe_area.py.
"""
import argparse
import json
import math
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


def last_row(run):
    """The newest control row the run has logged, or None."""
    try:
        with open(run / 'control.jsonl', 'rb') as file:
            file.seek(0, 2)
            size = file.tell()
            file.seek(max(0, size - 200_000))
            lines = file.read().splitlines()
    except FileNotFoundError:
        return None
    for line in reversed(lines):
        try:
            return json.loads(line)
        except ValueError:
            continue


def wait_finished(run, timeout_s):
    """Until the plan now running has played to its end (the run holds still after it). False on timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        row = last_row(run)
        if row and ((row.get('diagnostic') or {}).get('trajectory') or {}).get('finished'):
            return True
        time.sleep(.5)
    return False


def end_run(run):
    """What Ctrl-C does to the run: the runtime holds still and closes. The marker tells it this is the planned end, not a fault."""
    (run / 'finished_by_script').write_text('')
    subprocess.run(['pkill', '-INT', '-f', f'hexfellow_deploy.cli.*{run.name}'])


def sense_table(run, args, lift, name):
    """Sense the table with the head camera (the nominal description in simulation). Path of the table file or None."""
    if args.mode == 'sim' and args.camera_lift is None:
        return ROOT / args.table
    table = run / name
    camera_lift = args.camera_lift if args.mode == 'sim' else lift
    log_event(run, 'sensing_started', camera_lift_m=camera_lift, table=name)
    if not polite(['scripts/sense_table_zed.py', '--table', args.table, *([] if args.sense_height else ['--fixed-height']), '--lift-m', f'{camera_lift:.4f}', '--out', str(table)]):
        return None
    log_event(run, 'sensing_done', table=name)
    return table


def make_plan(run, table, lift, plan_args, pending):
    plan_script = os.environ.get('PLAN_SCRIPT', 'scripts/make_wipe_area.py')
    evidence = table.with_name(table.stem + '_evidence')
    extra = ['--evidence', str(evidence)] if 'trace' in plan_script and evidence.is_dir() else []
    return polite([plan_script, '--lift', f'{lift:.4f}', *plan_args, *extra, '--table-file', str(table), '--output', str(pending)])


def confirm(run, pending, final, lift, mode, prompt):
    """Show the plan on the monitor, ask for GO (the real robot), and hand the plan over. False if not confirmed."""
    preview = run.parent / 'preview.json'
    preview.write_text(json.dumps(dict(trajectory=str(pending), lift=lift, mode=mode)))
    if mode == 'robot':
        with open('/dev/tty') as tty:
            print(f"{prompt}\nCheck the table, tags and path on {os.environ.get('PANEL_URL', 'http://localhost:8080')}. "
                  'E-stop person ready.\nType GO to move the arms and base: ', end='', flush=True)
            if tty.readline().strip() != 'GO':
                preview.unlink(missing_ok=True)
                return False
    log_event(run, 'go_confirmed', plan=final.name)
    pending.rename(final)
    log_event(run, 'plan_handed', plan=final.name)
    preview.unlink(missing_ok=True)
    return True


def two_phase(run, args, lift, plan_args):
    """One command: on GO drive close to the table, look at the sheet again from there and plan the scrub, on the next GO
    do it and return to the robot's very first position. The run stays up between the two plans (plan.yaml, then
    plan_2.yaml), so its odometry origin is the first position throughout."""
    import yaml
    (run / 'multi_phase').write_text('')        # the camera recorder / tracker waits for camera_free
    abort = lambda reason: (print(reason, flush=True), (run / 'abort').write_text(reason), log_event(run, 'aborted', reason=reason))
    table = sense_table(run, args, lift, 'sensed_table.yaml')
    if table is None:
        return abort('Table sensing failed (see above).')
    pending = run / 'plan.pending.yaml'
    if not make_plan(run, table, lift, [*plan_args, '--approach-only', '--standoff', str(args.close)], pending):
        return abort('No approach plan from that table position (see above).')
    log_event(run, 'plan_ready', plan='approach')
    approach_s = max(g[2] for g in yaml.safe_load(pending.read_text())['stages'])
    if not confirm(run, pending, run / 'plan.yaml', lift, args.mode, f'Step 1 of 2: drive up to {args.close:.2f} m from the table edge.'):
        return abort('Operator did not confirm.')
    print('Approaching, then I will look at the sheet again and plan the scrub...', flush=True)
    if not wait_finished(run, approach_s + 90):
        return print('The approach did not finish; Ctrl-C to stop.', flush=True)
    time.sleep(2.)
    row = last_row(run)
    x, y, yaw = row['odometry']['odom']
    c, s = math.cos(yaw), math.sin(yaw)
    home = (-c * x - s * y, s * x - c * y, -yaw)    # the very first position, seen from here
    print(f'Close to the table (odometry {x:+.3f} {y:+.3f} m, {math.degrees(yaw):+.1f} deg). Looking at the sheet...', flush=True)
    table = sense_table(run, args, lift, 'sensed_table_close.yaml')
    if table is None:
        print('Sensing failed from here. The robot holds still; Ctrl-C to end, then scripts/back_off.sh robot 0.2.', flush=True)
        return
    # The camera's table height depends on how far away it looks (run 233535: 0.7098 m from the start, 0.7217 m from the
    # standoff). The touch offset belongs to one kind of reading: calibrate the hover from the standoff (trace_line.sh --hover)
    # and use the close reading (default, more accurate: the tags are bigger), or keep the start reading with --height-from start.
    import yaml as _yaml
    if args.height_from == 'start' and table.parent == run and (run / 'sensed_table.yaml').exists():      # (a nominal table in simulation is left alone)
        far = _yaml.safe_load((run / 'sensed_table.yaml').read_text())
        near = _yaml.safe_load(table.read_text())
        print(f"Table height {near['table']['surface_height_m']:.4f} m from here, {far['table']['surface_height_m']:.4f} m from the "
              'start: using the start reading, which the touch offset was calibrated on.', flush=True)
        near['table']['surface_height_m'] = far['table']['surface_height_m']
        table.write_text(_yaml.safe_dump(near, sort_keys=False))
    pending = run / 'plan_2.pending.yaml'
    if not make_plan(run, table, lift, [*plan_args, '--arms-up', '--home=' + ','.join(f'{v:.5f}' for v in home)], pending):
        print('No scrub plan from here (see above). The robot holds still; Ctrl-C to end, then scripts/back_off.sh robot 0.2.', flush=True)
        return
    plan = yaml.safe_load(pending.read_text())
    plan['origin_odom'] = [round(float(v), 4) for v in (x, y, yaw)]     # where this plan starts, in the run's odometry (the monitor draws it there)
    if args.track_table:
        plan['table_tracking'] = dict(file=str(run / 'table_seen.json'))
    pending.write_text(yaml.safe_dump(plan, sort_keys=False))
    log_event(run, 'plan_ready', plan='scrub', home=list(home))
    (run / 'camera_free').write_text('')        # the recorder and the table tracker may take the camera now
    if not confirm(run, pending, run / 'plan_2.yaml', lift, args.mode, 'Step 2 of 2: scrub the line, then return to the first position.'):
        print('Not confirmed: ending the run; the robot stays close to the table (scripts/back_off.sh robot 0.4).', flush=True)
        return end_run(run)
    document = yaml.safe_load((run / 'plan_2.yaml').read_text())
    total_s = max(g[2] for g in document['stages']) + 60
    if not wait_scrub_done(run, total_s + 120, bool(document.get('park'))):
        return print('The scrub did not report finishing; Ctrl-C to end the run.', flush=True)
    time.sleep(2.)
    print('Done: ending the run.', flush=True)
    end_run(run)


def wait_scrub_done(run, timeout_s, park):
    """Until the second plan has played and, if it parks the arms, they are down. The run reports the plan by name while
    it plays; with a park the plan is dropped for the arms' lowering, which ends in mode hold."""
    deadline = time.monotonic() + timeout_s
    seen = False
    while time.monotonic() < deadline:
        row = last_row(run) or {}
        diagnostic = row.get('diagnostic') or {}
        report = diagnostic.get('trajectory') or {}
        if report.get('name') not in (None, 'approach_close'):
            seen = True
            if report.get('finished') and not park:
                return True
        elif seen and diagnostic.get('mode') in ('hold', 'startup_complete'):    # the arms are down (park lowers them as a startup move)
            return True
        time.sleep(1.)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('mode', choices=['sim', 'robot'])
    parser.add_argument('--table', default='configs/scenes/sdh_table.yaml', help='tag layout to sense (and the table height, unless --sense-height)')
    parser.add_argument('--sense-height', action='store_true', help='use the camera\'s table height instead of the one in the table file')
    parser.add_argument('--camera-lift', type=float,
                        help="sim only: sense with the real camera, at the real robot's current lift")
    parser.add_argument('--wait-s', type=float, default=150.)
    parser.add_argument('--close', type=float, metavar='STANDOFF_M',
                        help='two plans in one run: drive up to this distance from the table, sense again, then scrub')
    parser.add_argument('--height-from', choices=('close', 'start'), default='close',
                        help='which look gives the table height for the scrub (with --close)')
    parser.add_argument('--retract', type=float, default=0., help='with --close: hold the hand this far back while the camera looks (m)')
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
    if args.close is not None:
        plan_args = [*plan_args, '--retract', str(args.retract)]
        return two_phase(run, args, lift, plan_args)
    if args.mode == 'sim' and args.camera_lift is None:
        table = ROOT / args.table      # no camera in simulation: the nominal description
    else:
        table = run / 'sensed_table.yaml'
        camera_lift = args.camera_lift if args.mode == 'sim' else lift
        log_event(run, 'sensing_started', camera_lift_m=camera_lift)
        if not polite(['scripts/sense_table_zed.py', '--table', args.table, *([] if args.sense_height else ['--fixed-height']), '--lift-m', f'{camera_lift:.4f}',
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
