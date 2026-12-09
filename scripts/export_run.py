"""Turn a run folder into data for figures: a time-series CSV, stage and event tables, plots and a replay video.

    .venv/bin/python scripts/export_run.py runs/robot_sensed_area_20261205_185453 [--every 4] [--video]

Writes runs/<run>/export/:
  timeseries.csv   one row per --every control ticks (default 4, about 20 Hz): time, stage, base odometry and
                   velocity, lift, both hands' measured and reference positions (forward kinematics of the logged
                   joints, in the odometry frame), loop timing
  stages.csv       each planned stage with the run time it started and ended
  events.json      events.jsonl (sensing, GO, ...) plus the stage changes and any fault
  summary.json     duration, loop rate and overruns, sensed table, how far the base ended from where it began
  path_topdown.png, hand_height.png, base_tracking.png, loop_timing.png
  replay.mp4       (--video) top view of the base, both hands and the table, at real speed
The head camera video, if recorded, is runs/<run>/head.mp4; its t=0 is when recording began, not control t=0.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def plan_stages(document):
    """[(label, start_s, end_s)] in trajectory time: the plan's own stages, else one per right-hand segment."""
    if document.get('stages'):
        return [tuple(s) for s in document['stages']]
    segments = (document.get('hands') or {}).get('right')
    if not isinstance(segments, list):
        return [('trajectory', 0., None)]
    stages, t = [], 0.
    for segment in segments:
        stages.append((f"{segment.get('type', '?')} {segment['duration']:g} s", t, t + segment['duration']))
        t += segment['duration']
    return stages


def stage_at(stages, t):
    return next((label for label, a, b in stages if b is None or t < b), stages[-1][0] if stages else '')


def kinematics():
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    return Kinematics(ROOT / 'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf',
                      load_assembly(ROOT / 'configs/hardware/lab_robot/assembly.yaml'))


def to_odometry(point, odom):
    x, y, yaw = odom
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * point[0] - s * point[1] + x, s * point[0] + c * point[1] + y, point[2]]


def read_rows(run, every, plan):
    from hexfellow_deploy.robot.joints import LIFT
    model = kinematics()
    stages = plan_stages(plan) if plan else []
    rows, t0, finished = [], None, False
    with (run / 'control.jsonl').open() as file:
        for index, line in enumerate(file):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not row.get('odometry') or index % every:
                continue
            t0 = row['started_s'] if t0 is None else t0
            odom = row['odometry']['odom']
            diagnostic = row.get('diagnostic') or {}
            progress = diagnostic.get('trajectory') or {}
            mode = diagnostic.get('mode', '')
            finished = finished or bool(progress.get('finished'))
            if mode == 'trajectory' and progress.get('time_s') is not None:
                stage = 'Finished: holding' if progress.get('finished') else stage_at(stages, progress['time_s'])
            elif mode.startswith('startup'):
                stage = 'Park: arms down' if finished else 'Startup: lift and carry pose'
            else:
                stage = mode or 'idle'
            out = dict(t_s=round(row['started_s'] - t0, 4), mono_s=row['started_s'], mode=mode, stage=stage,
                       traj_time_s=progress.get('time_s'), ik_status=diagnostic.get('ik_status'),
                       odom_x=odom[0], odom_y=odom[1], odom_yaw=odom[2],
                       body_vx=row['odometry']['body_velocity'][0], body_vy=row['odometry']['body_velocity'][1],
                       body_wz=row['odometry']['body_velocity'][2],
                       lift_m=row['measured']['joint_positions'].get(LIFT),
                       loop_interval_ms=row.get('interval_ms'),
                       solve_ms=round(1000 * (row['solved_s'] - row['started_s']), 3),
                       overrun=int(bool((row.get('timing') or {}).get('budget_overrun'))))
            for kind in ('measured', 'reference'):
                model.update(row[kind]['joint_positions'])
                for side in ('right', 'left'):
                    hand = to_odometry(model.pose(side).translation, odom)
                    for axis, value in zip('xyz', hand):
                        out[f'{side}_{kind}_{axis}'] = round(float(value), 5)
            rows.append(out)
    return rows


def read_events(run):
    file = run / 'events.jsonl'
    return [json.loads(l) for l in file.read_text().splitlines() if l.strip()] if file.exists() else []


def stage_table(rows):
    table = []
    for row in rows:
        if not table or table[-1]['stage'] != row['stage']:
            table.append(dict(stage=row['stage'], start_s=row['t_s'], mono_start_s=row['mono_s']))
        table[-1]['end_s'] = row['t_s']
    return table


def summarize(run, rows, plan, sensed, final, events):
    t = np.array([r['t_s'] for r in rows])
    interval = np.array([r['loop_interval_ms'] for r in rows if r['loop_interval_ms']])
    xy = np.array([[r['odom_x'], r['odom_y']] for r in rows])
    summary = dict(run=run.name, rows_exported=len(rows), duration_s=float(t[-1]) if len(t) else 0.,
                   loop_hz_mean=float(1000 / interval.mean()) if len(interval) else None,
                   loop_interval_ms_p99=float(np.percentile(interval, 99)) if len(interval) else None,
                   overrun_fraction=float(np.mean([r['overrun'] for r in rows])) if rows else None,
                   base_end_from_start_m=float(np.hypot(*xy[-1] - xy[0])) if len(xy) else None,
                   base_max_from_start_m=float(np.max(np.hypot(*(xy - xy[0]).T))) if len(xy) else None,
                   final_phase=final.get('phase'), fault=final.get('fault'), events=len(events),
                   plan=plan.get('name') if plan else None, head_video=(run / 'head.mp4').exists())
    if sensed:
        info = sensed.get('sensed', {})
        summary['sensed_table'] = dict(source=info.get('source'), markers_used=info.get('markers_used'),
                                       fit_residual_m=info.get('fit_residual_m'),
                                       surface_height_m=(sensed.get('table') or {}).get('surface_height_m'))
    return summary


def shade(ax, table):
    colors = ['#f2f2f2', '#e3ecf7']
    for i, s in enumerate(table):
        ax.axvspan(s['start_s'], s['end_s'], color=colors[i % 2], zorder=0)


def draw_plots(out, rows, table, plan, sensed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = np.array([r['t_s'] for r in rows])
    col = lambda name: np.array([np.nan if r.get(name) is None else r[name] for r in rows], dtype=float)
    view = (plan or {}).get('area_view') or {}

    fig, ax = plt.subplots(figsize=(7, 7))
    for key, style in (('table', dict(color='#8a6d3b', lw=2)), ('area', dict(color='#2a7fbf', lw=1.5, ls='--'))):
        if view.get(key):
            pts = np.array(view[key] + [view[key][0]])
            ax.plot(pts[:, 1], pts[:, 0], label=key, **style)
    for tag in view.get('tags', []):
        ax.plot(tag[2], tag[1], 's', color='k', ms=5)
    ax.plot(col('odom_y'), col('odom_x'), color='#555', lw=1.2, label='base')
    hand = ax.scatter(col('right_measured_y'), col('right_measured_x'), c=t, s=3, cmap='viridis', label='right hand')
    ax.plot(col('left_measured_y'), col('left_measured_x'), color='#c44', lw=.6, alpha=.6, label='left hand')
    fig.colorbar(hand, ax=ax, label='time (s)', shrink=.7)
    ax.set_xlabel('y, left (m)'); ax.set_ylabel('x, forward (m)'); ax.invert_xaxis(); ax.set_aspect('equal')
    ax.set_title('Top view in the odometry frame'); ax.legend(loc='best', fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'path_topdown.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    shade(axes[0], table); shade(axes[1], table)
    axes[0].plot(t, col('right_measured_z'), label='right hand measured'); axes[0].plot(t, col('right_reference_z'), label='right hand reference', alpha=.7)
    height = view.get('height')
    if height:
        axes[0].axhline(height, color='#8a6d3b', ls=':', label=f'sensed table {height:.3f} m')
    axes[0].set_ylabel('height (m)'); axes[0].legend(fontsize=8, loc='best')
    axes[1].plot(t, 1000 * (col('right_measured_z') - col('right_reference_z')))
    axes[1].set_ylabel('measured - reference z (mm)'); axes[1].set_xlabel('time (s)')
    fig.suptitle('Right hand height'); fig.tight_layout(); fig.savefig(out / 'hand_height.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, name, label in zip(axes, ('odom_x', 'odom_y', 'odom_yaw'), ('x (m)', 'y (m)', 'yaw (rad)')):
        shade(ax, table); ax.plot(t, col(name)); ax.set_ylabel(label)
    axes[-1].set_xlabel('time (s)'); fig.suptitle('Base odometry')
    fig.tight_layout(); fig.savefig(out / 'base_tracking.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    interval = col('loop_interval_ms')
    axes[0].plot(t, interval, lw=.5); axes[0].set_xlabel('time (s)'); axes[0].set_ylabel('loop interval (ms)')
    axes[1].hist(interval[np.isfinite(interval)], bins=60); axes[1].set_xlabel('loop interval (ms)')
    fig.tight_layout(); fig.savefig(out / 'loop_timing.png', dpi=150); plt.close(fig)


def draw_video(out, rows, plan, fps):
    import cv2
    view = (plan or {}).get('area_view') or {}
    pts = np.array([[r['odom_x'], r['odom_y']] for r in rows] + [[r[f'right_measured_{a}'] for a in 'xy'] for r in rows])
    for key in ('table', 'area'):
        if view.get(key):
            pts = np.vstack([pts, np.array(view[key])])
    low, high = pts.min(0) - .3, pts.max(0) + .3
    scale = 900 / max(high - low)
    size = (int((high[1] - low[1]) * scale), int((high[0] - low[0]) * scale))
    size = (size[0] // 2 * 2, size[1] // 2 * 2)
    px = lambda x, y: (int(size[0] - (y - low[1]) * scale), int(size[1] - (x - low[0]) * scale))   # x up, y left
    base = np.full((size[1], size[0], 3), 255, np.uint8)
    for key, color in (('table', (60, 109, 138)), ('area', (191, 127, 42))):
        if view.get(key):
            cv2.polylines(base, [np.array([px(*p) for p in view[key]])], True, color, 2)
    for tag in view.get('tags', []):
        cv2.circle(base, px(tag[1], tag[2]), 5, (0, 0, 0), -1)
    writer = cv2.VideoWriter(str(out / 'replay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    frame = base.copy()
    for i, r in enumerate(rows):
        if i:
            for side, color in (('right', (0, 140, 0)), ('left', (40, 40, 200))):
                a, b = rows[i - 1], r
                cv2.line(frame, px(a[f'{side}_measured_x'], a[f'{side}_measured_y']), px(b[f'{side}_measured_x'], b[f'{side}_measured_y']), color, 1)
            cv2.line(frame, px(rows[i - 1]['odom_x'], rows[i - 1]['odom_y']), px(r['odom_x'], r['odom_y']), (120, 120, 120), 1)
        shown = frame.copy()
        c = px(r['odom_x'], r['odom_y'])
        cv2.circle(shown, c, int(.3 * scale), (90, 90, 90), 2)
        nose = px(r['odom_x'] + .3 * math.cos(r['odom_yaw']), r['odom_y'] + .3 * math.sin(r['odom_yaw']))
        cv2.line(shown, c, nose, (90, 90, 90), 2)
        for side, color in (('right', (0, 140, 0)), ('left', (40, 40, 200))):
            cv2.circle(shown, px(r[f'{side}_measured_x'], r[f'{side}_measured_y']), 5, color, -1)
        cv2.putText(shown, f"{r['t_s']:6.1f} s   {r['stage']}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
        writer.write(shown)
    writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--every', type=int, default=4, help='keep every Nth control tick (default 4, about 20 Hz)')
    parser.add_argument('--video', action='store_true', help='also write replay.mp4')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    out = args.out or run / 'export'
    out.mkdir(parents=True, exist_ok=True)
    load = lambda name: yaml.safe_load((run / name).read_text()) if (run / name).exists() else None
    plan, sensed = load('plan.yaml'), load('sensed_table.yaml')
    final = json.loads((run / 'control_final.json').read_text()) if (run / 'control_final.json').exists() else {}
    rows = read_rows(run, args.every, plan)
    if not rows:
        raise SystemExit(f'{run} has no control rows with odometry')
    table = stage_table(rows)
    events = read_events(run)
    with (out / 'timeseries.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / 'stages.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['stage', 'start_s', 'end_s', 'mono_start_s'])
        writer.writeheader()
        writer.writerows(table)
    changes = [dict(event='stage', stage=s['stage'], mono_s=s['mono_start_s'], t_s=s['start_s']) for s in table]
    if final.get('fault'):
        changes.append(dict(event='fault', fault=final['fault'], t_s=rows[-1]['t_s']))
    (out / 'events.json').write_text(json.dumps(dict(run_events=events, control_events=changes), indent=1))
    (out / 'summary.json').write_text(json.dumps(summarize(run, rows, plan, sensed, final, events), indent=1))
    draw_plots(out, rows, table, plan, sensed)
    if args.video:
        draw_video(out, rows, plan, fps=max(1, round(100 / args.every)))
    print(f'exported {len(rows)} rows, {len(table)} stages to {out}')


if __name__ == '__main__':
    main()
