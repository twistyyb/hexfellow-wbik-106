"""One-screen summary of a runtime run folder (robot or simulation), for debugging.

  .venv/bin/python scripts/summarize_run.py runs/<folder>        # one run
  .venv/bin/python scripts/summarize_run.py runs --last 5          # the newest five under runs/

Prints how it ended (fault text included), loop timing, feedback age, joint tracking, the trajectory's
progress, base commands and odometry travel, and device health from native_transport.json.
"""
import argparse
import json
import math
import statistics as st
from pathlib import Path


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summarize(folder):
    print(f'===== {folder.name}')
    invocation = load(folder / 'invocation.json') or {}
    overrides = invocation.get('overrides', [])
    print('  mode', 'robot' if 'interface.backend.backend=hardware' in overrides else 'simulation',
          '| trajectory', invocation.get('trajectory'), '| viewer', invocation.get('interactive_ik'))
    for name in ('control_final.json', 'backend_final.json', 'termination.json'):
        final = load(folder / name)
        if final is not None:
            ended = str(final.get('fault') or '').startswith('KeyboardInterrupt') and (folder / 'finished_by_script').exists()
            print(f"  {name}: phase {'finished' if ended else final.get('phase')} | fault {'none (ended by the run script after its last step)' if ended else final.get('fault') or final.get('reason')}"
                  f" | generated {final.get('generated')} accepted {final.get('accepted')}")
    rows = []
    path = folder / 'control.jsonl'
    if path.exists():
        for line in path.open():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    if len(rows) < 2:
        print(f'  {len(rows)} control rows')
        return
    duration = rows[-1]['started_s'] - rows[0]['started_s']
    intervals = [r['interval_ms'] for r in rows if r.get('interval_ms')]
    solves = [r['timing']['elapsed_ms'] for r in rows]
    ages = [1000 * (r['started_s'] - r['measured']['timestamp_s']) for r in rows]
    modes = {}
    for r in rows:
        modes[r['diagnostic'].get('mode')] = modes.get(r['diagnostic'].get('mode'), 0) + 1
    print(f'  {duration:.0f} s, {len(rows)} ticks, {len(rows) / duration:.1f} Hz | modes {modes}')
    print(f'  tick interval ms: median {st.median(intervals):.1f} p99 {percentile(intervals, .99):.1f} max {max(intervals):.1f}'
          f' | solve ms median {st.median(solves):.1f} max {max(solves):.1f}'
          f' | overruns {sum(1 for r in rows if r["timing"].get("budget_overrun"))}')
    print(f'  feedback age ms: median {st.median(ages):.1f} max {max(ages):.1f}')
    names = [n for n in rows[0]['measured']['joint_positions'] if n in rows[0]['reference']['joint_positions']]
    errors = [max(abs(r['reference']['joint_positions'][n] - r['measured']['joint_positions'][n]) for n in names)
              for r in rows]
    span = {n: max(r['measured']['joint_positions'][n] for r in rows) - min(r['measured']['joint_positions'][n] for r in rows)
            for n in names}
    worst = max(span, key=span.get)
    print(f'  joint tracking deg: median {math.degrees(st.median(errors)):.2f} p99 {math.degrees(percentile(errors, .99)):.2f}'
          f' max {math.degrees(max(errors)):.2f} | largest motion {math.degrees(span[worst]):.1f} deg ({worst[-24:]})')
    trajectories = [r['diagnostic']['trajectory'] for r in rows if r['diagnostic'].get('trajectory')]
    if trajectories:
        last = trajectories[-1]
        print(f"  trajectory {last.get('name')}: reached {last.get('time_s') or 0:.1f} of {last.get('duration_s') or 0:.1f} s,"
              f" finished {last.get('finished')}")
    base = [r['reference']['base_velocity_body'] for r in rows]
    print(f'  base command: max |v| {max(math.hypot(b[0], b[1]) for b in base):.3f} m/s, max |w| {max(abs(b[2]) for b in base):.3f} rad/s')
    odometry = [r['odometry']['odom'] for r in rows if r.get('odometry')]
    if odometry:
        far = max(math.hypot(o[0], o[1]) for o in odometry)
        print(f'  odometry: farthest {far:.3f} m from start, end {[round(x, 3) for x in odometry[-1]]}')
    transport = load(folder / 'native_transport.json')
    if transport:
        print('  priority', {k: transport.get('runtime', {}).get(k) for k in ('scheduler', 'priority')})
        for name, device in transport.get('devices', {}).items():
            health = device.get('latest_health') or {}
            print(f"  device {name}: parking_stop {health.get('parking_stop')} fault {device.get('transport_fault')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', type=Path, help='a run folder, or a folder of runs with --last')
    parser.add_argument('--last', type=int, default=None, help='summarize the newest N run folders under path')
    args = parser.parse_args()
    if args.last is None:
        summarize(args.path)
        return
    folders = sorted((p for p in args.path.iterdir() if (p / 'invocation.json').exists()), key=lambda p: p.stat().st_mtime)
    for folder in folders[-args.last:]:
        summarize(folder)


if __name__ == '__main__':
    main()
