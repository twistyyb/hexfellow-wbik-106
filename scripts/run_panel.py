"""Live run panel: the planned trajectory in 2D (top view), where the robot is on it, velocity dots,
stage and progress, in a browser. scripts/robot_run.sh starts it and opens it on the monitor.

Reads only files the runtime writes (the newest run under --runs, or runs/preview.json before GO), never
the controller. Dots on the planned paths are 0.5 s apart, so their spacing shows the planned speed.

  nice -n 15 .venv/bin/python scripts/run_panel.py --runs runs --no-cameras
  then open http://localhost:8080

Cameras (optional): every /dev/video* that delivers frames; --cameras picks devices.
"""
import argparse
import glob
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STARTED = time.time()

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CARRY_QUAT = [0.7071067811865476, 0, 0.7071067811865476, 0]   # configs/hardware/keyboard_carry_ik.yaml
PREFIX = ['Connect to the robot', 'Locate the table (ArUco later; measured by hand today)',
          'Adjust lift height', 'Raise arms (carry pose)']


def describe(segment):
    kind = segment.get('type', '?')
    if kind == 'hold':
        return f"hold {segment['duration']:g} s"
    if kind == 'line':
        step = segment.get('by') or segment.get('to')
        return f"move [{', '.join(f'{x:+.2f}' for x in step)}] m"
    if kind == 'circle':
        return f"circles r {100 * segment['radius']:g} cm"
    return kind


def stages_for(document):
    """[(label, start_s, end_s)] of the trajectory: its own 'stages', else one per right-hand segment."""
    if document.get('stages'):
        return [tuple(s) for s in document['stages']]
    segments = (document.get('hands') or {}).get('right')
    if not isinstance(segments, list):
        return [('trajectory', 0., None)]
    stages, t = [], 0.
    for segment in segments:
        stages.append((describe(segment), t, t + segment['duration']))
        t += segment['duration']
    return stages


def plan(document, lift_m):
    """Planned hand and base paths in the odometry frame, from the nominal carry pose at this lift."""
    from scipy.spatial.transform import Rotation
    from hexfellow_deploy.trajectory import FollowOptions, trajectory_from_spec
    from hexfellow_deploy.trajectory.base_reference import auto_base_reference, path_reference
    rotation = Rotation.from_quat(CARRY_QUAT).as_matrix()
    z = 0.87837152 + lift_m - .30
    held = (document.get('plan') or {}).get('hand_offset') or (0., 0.)     # a follow-up plan starts with the hand held back from the carry pose
    start = {side: (np.array([0.5059 + held[0], sign * 0.2453 + held[1], z]), rotation) for side, sign in (('left', 1), ('right', -1))}
    options = FollowOptions.from_dict(document.get('options'))
    trajectory = trajectory_from_spec(document, start, base_xy_yaw=np.zeros(3))
    reference = None
    if options.base_reference and document.get('base'):
        reference = path_reference(document['base'], np.zeros(3))
    elif options.base_reference:
        reference = auto_base_reference(trajectory, np.zeros(3), window_s=options.base_reference_window_s,
                                        lead_s=options.base_reference_lead_s,
                                        sideways_only=options.base_reference_sideways_only,
                                        sideways_from_s=options.base_reference_sideways_from_s)
    times = np.arange(0., trajectory.duration + .05, .1)
    hand = [[round(float(t), 2), *np.round(trajectory.sample(t)['right'].position, 4).tolist()] for t in times]
    base = [] if reference is None else [[round(float(t), 2), *np.round(reference(t), 4).tolist()] for t in times]
    steps = stages_for(document)
    wipes = [[a, b] for label, a, b in steps if label.startswith('Wipe')] or [[steps[-1][1], None]]
    area = document.get('area_view')
    origin = document.get('origin_odom')
    if origin:      # a follow-up plan starts where the run stands: draw it there, in the run's odometry
        ox, oy, oyaw = origin
        c, s = math.cos(oyaw), math.sin(oyaw)
        move = lambda p: [round(ox + c * p[0] - s * p[1], 4), round(oy + s * p[0] + c * p[1], 4)]
        turn = lambda p: [round(c * p[0] - s * p[1], 6), round(s * p[0] + c * p[1], 6)]
        hand = [[t, *move(p), z] for t, *p, z in hand]
        base = [[t, *move(p), z] for t, *p, z in base]
        if area:
            area = dict(area)
            for key in ('area', 'table', 'dirt', 'trace', 'followed', 'reach', 'tags', 'corner', 'leg', 'right', 'inward'):
                value = area.get(key)
                if not value:
                    continue
                if key in ('corner', 'leg'):
                    area[key] = move(value)
                elif key in ('right', 'inward'):
                    area[key] = turn(value)
                elif key == 'tags':
                    area[key] = [[t[0], *move(t[1:3])] for t in value]
                elif key in ('dirt', 'reach'):
                    area[key] = [[move(p) for p in polygon] for polygon in value]
                else:
                    area[key] = [move(p) for p in value]
    return dict(duration_s=float(trajectory.duration), hand=hand, base=base, wipes=wipes, area=area)


FLOW_PREFIX = ['Connect to the robot', 'Adjust lift height', 'Raise arms (carry pose)']


def read_events(folder):
    try:
        return [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


def plan_stages(folder, *names):
    """[(label, start_s, end_s)] of the first of these plan files that exists in the run folder, else []."""
    for name in names:
        try:
            return stages_for(yaml.safe_load((folder / name).read_text()))
        except (OSError, ValueError, TypeError):
            continue
    return []


def flow(folder, mode, lift, log, row, closed):
    """The steps of a one-command two-plan run (scripts/trace_line.sh) from what the run has logged: what it did, what it
    is waiting for, and how far along the whole job is. Returns (stages, current, overall, step_progress, waiting)."""
    events = read_events(folder)
    count = lambda name: sum(1 for e in events if e['event'] == name)
    ready = {e.get('plan') for e in events if e['event'] == 'plan_ready'}
    diagnostic = (row or {}).get('diagnostic') or {}
    report = diagnostic.get('trajectory') or {}
    name, t, duration = report.get('name'), report.get('time_s'), report.get('duration_s')
    finished, ik_mode = bool(report.get('finished')), diagnostic.get('mode') or ''
    approach = plan_stages(folder, 'plan.yaml', 'plan.pending.yaml')
    scrub = plan_stages(folder, 'plan_2.yaml', 'plan_2.pending.yaml') or [('Scrub the line (planned from the close-up look)', 0., None)]
    approach_s = max([b for _, _, b in approach if b] or [15.])
    scrub_end = max([b for _, _, b in scrub if b] or [120.])
    verify = mode == 'robot'
    entries = [(l, 4.) for l in FLOW_PREFIX] + [
        ('Look at the sheet from the start', 6.), ('Plan the approach. Waiting for your GO (step 1 of 2)', 2.),
        ('Drive up to the table, arms up and held back', approach_s),
        ('Look at the sheet again from close and plan the scrub', 8.),
        ('Check the plan on the monitor. Waiting for your GO (step 2 of 2)', 2.)]
    first_scrub = len(entries)
    entries += [(label, max(1., (b if b else scrub_end) - a)) for label, a, b in scrub]
    park = len(entries)
    entries += [('Lower the arms', 45.)]
    check = len(entries)
    if verify:
        entries += [('Look at the sheet again and measure what was cleaned', 12.)]
    entries += [('Finished', 0.)]
    last = len(entries) - 1
    entries[2] = (entries[2][0] + (f' (lift {lift:g} m stays)' if lift is None else ''), entries[2][1])
    fraction, waiting = None, None
    go = count('go_confirmed')
    scrubbing = name not in (None, 'approach_close')
    if go >= 2:
        if scrubbing and not finished:
            current = first_scrub + next((i for i, (_, a, b) in enumerate(scrub) if b is None or t is None or t < b), len(scrub) - 1)
            fraction = None if t is None or not duration else min(1., t / duration)
        elif closed:
            current = last if not verify or (folder / 'verification.json').exists() else check
        elif scrubbing or ik_mode.startswith('startup'):
            current = park                          # the plan is done: the arms go down, then the run ends itself
        else:
            current = first_scrub                   # plan 2 is handed over and starts within a moment
    elif 'scrub' in ready:
        current, waiting = 7, 'Waiting for your GO to scrub'
    elif go == 1:
        arrived = name == 'approach_close' and finished
        current = 6 if arrived else 5
        if not arrived:
            fraction = None if t is None or not duration else min(1., t / duration)
    elif 'approach' in ready:
        current, waiting = 4, 'Waiting for your GO to drive up to the table'
    elif count('sensing_done') >= 1:
        current = 4
    elif count('lift_ready'):
        current = 3
    elif row:
        current = 2
    else:
        current = 2 if 'Startup lift complete' in log else 1 if 'Startup lift: positioning' in log else 0
    total = sum(w for _, w in entries) or 1.
    done = sum(w for _, w in entries[:current]) + entries[current][1] * (fraction or 0.)
    stages = [dict(label=l) if i < first_scrub or i >= park else dict(label=l, start_s=scrub[i - first_scrub][1], end_s=scrub[i - first_scrub][2])
              for i, (l, _) in enumerate(entries)]
    return stages, current, min(1., done / total), fraction, waiting


class RunWatcher:
    """Latest state of the newest run (or the preview before GO), refreshed a few times a second."""

    def __init__(self, runs):
        from hexfellow_deploy.robot.assembly import load_assembly
        from hexfellow_deploy.robot.kinematics import Kinematics
        self.kinematics = Kinematics(ROOT / 'robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf',
                                     load_assembly(ROOT / 'configs/hardware/lab_robot/assembly.yaml'))
        self.runs, self.state, self.lock = Path(runs), {}, threading.Lock()
        self.eraser = yaml.safe_load((ROOT / 'configs/wiping/eraser.yaml').read_text())
        self.key = None
        self.plan, self.plan_error = None, None
        self.overlay = None

    def source(self):
        """(key, folder or None, trajectory path, lift, mode) of what to show."""
        folders = [Path(p) for p in glob.glob(str(self.runs / '*')) if (Path(p) / 'invocation.json').exists()]
        folder = max(folders, key=lambda p: (p / 'invocation.json').stat().st_mtime) if folders else None
        preview = self.runs / 'preview.json'
        if preview.exists() and (folder is None or preview.stat().st_mtime > (folder / 'invocation.json').stat().st_mtime):
            data = json.loads(preview.read_text())
            shown = folder if folder is not None and (folder / 'multi_phase').exists() else None     # its steps stay visible while it waits for GO
            return (f'preview {preview.stat().st_mtime}', shown, data['trajectory'], data.get('lift'), data.get('mode'))
        if folder is None:
            return None
        data = json.loads((folder / 'invocation.json').read_text())
        mode = 'robot' if 'interface.backend.backend=hardware' in data.get('overrides', []) else 'sim'
        trajectory, key = data.get('trajectory'), folder.name
        later = sorted((f for f in folder.glob('plan_*.yaml') if f.stem[5:].isdigit()), key=lambda f: int(f.stem[5:]))   # follow-up plans
        if later:
            trajectory, key = str(later[-1]), f'{folder.name}#{later[-1].stem}'
        return (key, folder, trajectory, data.get('startup_lift_m'), mode)

    def reset(self, key, trajectory, lift):
        self.key, self.offset, self.rows, self.last = key, 0, 0, None
        self.trail, self.hand_trail, self.hand_speed, self.previous_hand, self.wiped = [], [], None, None, False
        self.plan, self.plan_error, self.document, self.overlay = None, None, None, None
        if trajectory and Path(trajectory).with_name('plan_overlay.jpg').exists():
            self.overlay = Path(trajectory).with_name('plan_overlay.jpg')     # the camera frame the plan was made from
        if trajectory and Path(trajectory).exists():
            self.document = yaml.safe_load(Path(trajectory).read_text())
            try:
                self.plan = plan(self.document, .422 if lift is None else lift)
            except Exception as error:
                self.plan_error = f'no 2D plan: {error}'

    def hand_now(self, row):
        self.kinematics.update(row['measured']['joint_positions'])
        p = self.kinematics.pose('right').translation
        o = row['odometry']['odom']
        c, s = math.cos(o[2]), math.sin(o[2])
        return np.array([o[0] + c * p[0] - s * p[1], o[1] + s * p[0] + c * p[1], p[2]])

    def read_rows(self, folder):
        path = folder / 'control.jsonl'
        if not path.exists():
            return
        with path.open('rb') as stream:
            stream.seek(self.offset)
            data = stream.read()
        end = data.rfind(b'\n')
        if end < 0:
            return
        self.offset += end + 1
        for line in data[:end].split(b'\n'):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            self.rows += 1
            self.last = row
            if row.get('odometry') and self.rows % 10 == 0:
                hand = self.hand_now(row)
                if self.previous_hand is not None:
                    dt = row['started_s'] - self.previous_hand[1]
                    self.hand_speed = float(np.linalg.norm(hand - self.previous_hand[0]) / max(dt, 1e-3))
                self.previous_hand = (hand, row['started_s'])
                self.trail.append(row['odometry']['odom'])
                self.hand_trail.append(np.round(hand, 4).tolist())

    def refresh(self):
        source = self.source()
        if source is None:
            return
        key, folder, trajectory, lift, mode = source
        if key != self.key:
            self.reset(key, trajectory, lift)
        fault, closed, log, success, cleared = None, False, '', False, None
        if folder is not None:
            self.read_rows(folder)
            for name in ('control_final.json', 'backend_final.json'):
                file = folder / name
                if file.exists():
                    try:
                        final = json.loads(file.read_text())
                    except ValueError:
                        continue
                    fault = fault or final.get('fault')
                    closed = closed or final.get('phase') in ('closed', 'fault')
            planned_end = (folder / 'finished_by_script').exists()
            if planned_end and str(fault or '').startswith('KeyboardInterrupt'):
                fault = None        # the run script ended the run after its last step (an older run's report still calls it a fault)
            try:
                report = json.loads((folder / 'run.json').read_text())
            except (OSError, ValueError):
                report = {}
            success = bool(closed and not fault and (planned_end or report.get('status') == 'finished'))
            try:
                cleared = json.loads((folder / 'verification.json').read_text()).get('cleared_pct')
            except (OSError, ValueError):
                cleared = None
            logfile = Path(f'{folder}.log')
            if logfile.exists() and self.rows == 0:
                log = logfile.read_text(errors='replace')
        row = self.last or {}
        diagnostic = row.get('diagnostic', {})
        progress = diagnostic.get('trajectory') or {}
        self.wiped = self.wiped or bool(progress.get('finished'))
        t, duration = progress.get('time_s'), progress.get('duration_s')
        steps = stages_for(self.document) if self.document else []
        stages = [dict(label=l) for l in PREFIX] + [dict(label=l, start_s=a, end_s=b) for l, a, b in steps] + \
                 [dict(label='Finished: holding')]
        stages[2]['label'] += ' (stays locked)' if lift is None else f' to {lift:g} m'
        overall, waiting, step = None, None, None
        if folder is not None and (folder / 'multi_phase').exists():
            stages, current, overall, step, waiting = flow(folder, mode, lift, log, self.last, closed)
            if step is None:
                progress, t, duration = {}, None, None
        elif folder is None:
            current = -1
        elif self.rows == 0:
            current = 3 if 'Startup lift complete' in log else 2 if 'Startup lift: positioning' in log else 0
        elif t is None or diagnostic.get('mode', '').startswith('startup'):
            current = len(stages) - 1 if self.wiped else 3
        elif progress.get('finished'):
            current = len(stages) - 1
        else:
            current = next((4 + i for i, (_, a, b) in enumerate(steps) if b is None or t < b), len(stages) - 2)
        odometry = row.get('odometry') or {}
        measured = row.get('measured')
        with self.lock:
            self.state = dict(
                eraser=self.eraser, key=key, run=folder.name if folder else 'planned, waiting for GO', mode=mode,
                trajectory=(self.document or {}).get('name'), plan=self.plan, plan_error=self.plan_error,
                overlay=int(self.overlay.stat().st_mtime) if self.overlay and self.overlay.exists() else None,
                stages=stages, current=current, time_s=t, duration_s=duration or (self.plan or {}).get('duration_s'),
                progress=step if overall is not None else None if t is None or not duration else min(1., t / duration),
                overall=overall, waiting=waiting,
                ik_mode=diagnostic.get('mode'), interval_ms=row.get('interval_ms'),
                lift_m=None if not measured else measured['joint_positions'].get('maver_x4_asm_URDF_joint_1'),
                odometry=odometry.get('odom'), body_velocity=odometry.get('body_velocity'),
                base_command=(row.get('reference') or {}).get('base_velocity_body'),
                hand=self.hand_trail[-1] if self.hand_trail else None, hand_speed=self.hand_speed,
                trail=self.trail[::max(1, len(self.trail) // 400)], hand_trail=self.hand_trail[::max(1, len(self.hand_trail) // 600)],
                fault=fault, closed=closed, success=success, cleared_pct=cleared)

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def run(self):
        while True:
            try:
                self.refresh()
            except Exception as error:   # a half-written file; try again next time
                with self.lock:
                    self.state = dict(self.state, panel_error=str(error))
            time.sleep(.25)


class Camera:
    def __init__(self, device, fps, width):
        self.device, self.period, self.width = device, 1. / fps, width
        self.jpeg, self.lock = None, threading.Lock()

    def run(self):
        capture = cv2.VideoCapture(self.device)
        while True:
            began = time.monotonic()
            ok, frame = capture.read()
            if not ok:
                time.sleep(1.)
                capture.release()
                capture = cv2.VideoCapture(self.device)
                continue
            height, width = frame.shape[:2]
            if width >= 3 * height:          # ZED side-by-side stereo: keep the left image
                frame = frame[:, :width // 2]
            frame = cv2.resize(frame, (self.width, int(frame.shape[0] * self.width / frame.shape[1])))
            ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                with self.lock:
                    self.jpeg = encoded.tobytes()
            time.sleep(max(0., self.period - (time.monotonic() - began)))


def find_cameras(selected):
    if selected is not None:
        return [int(x) if x.isdigit() else x for x in selected.split(',') if x]
    found = []
    for device in sorted(glob.glob('/dev/video*'), key=lambda p: int(p.rsplit('video', 1)[1])):
        capture = cv2.VideoCapture(device)
        if capture.isOpened() and capture.read()[0]:
            found.append(device)
        capture.release()
    return found


PAGE = """<!doctype html><html><head><meta charset=utf-8><title>Robot run</title><style>
body{font:15px system-ui,sans-serif;margin:12px;background:#111;color:#eee}h1{font-size:18px;margin:0 0 8px}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:14px}canvas{background:#181818;border:1px solid #333;width:100%}
.stage{padding:6px 8px;margin:3px 0;border-radius:4px;background:#222}.done{color:#8b8}.now{background:#2a4d7a;font-weight:600}
.bar{height:22px;background:#222;border-radius:4px;overflow:hidden}.fill{height:100%;background:#4a9;width:0;transition:width .3s}
.ok{background:#1f5c36;color:#d8ffe5;padding:8px;border-radius:4px;margin:8px 0;font-weight:600}.fault{background:#7a2020;padding:8px;border-radius:4px;margin:8px 0}table{border-collapse:collapse;margin-top:8px}td{padding:2px 10px 2px 0}
.big{font-size:22px;margin:6px 0}.wait{background:#5a4a12;color:#ffd866;padding:6px 8px;border-radius:4px;margin:4px 0;display:none;font-weight:600}.cams img{width:48%;margin-right:1%}.key span{margin-right:14px}</style></head><body>
<h1 id=title>Waiting for a run</h1><div class=grid><div><canvas id=map width=1000 height=760></canvas>
<div class=key><span style=color:#6cf>&#9473; planned hand</span><span style=color:#f9c46b>&#9473; planned base</span>
<span style=color:#fff>&#9473; actual hand</span><span style=color:#4d8>&#9473; actual base</span><span style=color:#5ab4ff>&#9632; eraser pad coverage (nominal)</span></div><div class=cams id=cams></div></div>
<div><img id=overlay style='display:none;width:100%;border:1px solid #333;margin-bottom:8px'><div class=big id=now></div><div id=wait class=wait></div><div class=bar><div class=fill id=fill></div></div><div id=pct></div>
<div class=bar style='height:10px;margin:8px 0 2px'><div class=fill id=ofill style='background:#c84'></div></div><div id=opct style='font-size:13px;color:#aaa'></div><div id=fault></div>
<div id=stages></div><table id=numbers></table></div></div><script>
const cams=CAMERAS;document.getElementById('cams').innerHTML=cams.map(c=>`<img src="/video/${c}">`).join('');
const f=(x,d=2)=>x==null?'-':x.toFixed(d);const $=id=>document.getElementById(id);
function draw(s){const c=$('map').getContext('2d'),W=1000,H=760;c.clearRect(0,0,W,H);if(!s.plan)return;
const V=s.plan.area,corners=V?V.area.concat(V.table||[],(V.tags||[]).map(t=>[t[1],t[2]])):[];const pts=[[0,0]].concat(corners,s.plan.hand.map(p=>[p[1],p[2]]),s.plan.base.map(p=>[p[1],p[2]]),(s.trail||[]).map(p=>[p[0],p[1]]));
let xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);const m=.45,x0=Math.min(...xs)-m,x1=Math.max(...xs)+m,y0=Math.min(...ys)-m,y1=Math.max(...ys)+m;
const k=Math.min(W/(y1-y0),H/(x1-x0));const P=(x,y)=>[W/2-(y-(y0+y1)/2)*k,H/2-(x-(x0+x1)/2)*k];
c.strokeStyle='#2a2a2a';c.fillStyle='#666';c.font='14px system-ui';for(let g=Math.ceil(x0*5)/5;g<x1;g+=.2){let a=P(g,y0),b=P(g,y1);c.beginPath();c.moveTo(0,a[1]);c.lineTo(W,a[1]);c.stroke();c.fillText(g.toFixed(1)+' m fwd',4,a[1]-3)}
for(let g=Math.ceil(y0*5)/5;g<y1;g+=.2){let a=P(x0,g);c.beginPath();c.moveTo(a[0],0);c.lineTo(a[0],H);c.stroke();c.fillText(g.toFixed(1),a[0]+3,H-5)}
const line=(q,color,w,dash)=>{c.strokeStyle=color;c.lineWidth=w;c.setLineDash(dash||[]);c.beginPath();q.forEach((p,i)=>{let a=P(p[0],p[1]);i?c.lineTo(...a):c.moveTo(...a)});c.stroke();c.setLineDash([])};
const dots=(rows,color,r)=>rows.forEach((p,i)=>{if(i%3)return;let a=P(p[1],p[2]);c.fillStyle=(s.time_s!=null&&p[0]<=s.time_s)?'#555':color;c.beginPath();c.arc(a[0],a[1],r,0,7);c.fill()});
const E=s.eraser,pad=(x,y)=>{let L=E.pad_size_m[0],Wd=E.pad_size_m[1],o=E.pad_offset_from_grasp_xy_m,a=P(x+o[0]+L/2,y+o[1]+Wd/2);return[a[0],a[1],Wd*k,L*k]};
const A=s.plan.area,poly=(q,fill,stroke,w)=>{c.beginPath();q.forEach((p,i)=>{let a=P(p[0],p[1]);i?c.lineTo(...a):c.moveTo(...a)});c.closePath();if(fill){c.fillStyle=fill;c.fill()}if(stroke){c.strokeStyle=stroke;c.lineWidth=w;c.stroke()}};
if(A){if(A.table){poly(A.table,'rgba(200,150,90,0.12)','#b84',2);c.fillStyle='#b84';c.fillText(`table ${A.height.toFixed(3)} m (${A.sensed?'sensed':'nominal'})`,...P(A.table[3][0]+.03,A.table[3][1]))}
if(A.reach){const pc=document.createElement('canvas');pc.width=pc.height=16;const pg=pc.getContext('2d');pg.strokeStyle='#f2d21b';pg.lineWidth=2.5;pg.beginPath();pg.moveTo(-2,18);pg.lineTo(18,-2);pg.moveTo(-2,2);pg.lineTo(2,-2);pg.moveTo(14,18);pg.lineTo(18,14);pg.stroke();poly(A.table,c.createPattern(pc,'repeat'),null);A.reach.forEach(q=>poly(q,'rgb(34,110,74)','#5d9',2));let q0=A.reach[0][0];c.fillStyle='#4c8';c.font='bold 14px system-ui';c.fillText('can reach (solid)  /  cannot reach (hatched)',...P(q0[0]-.03,q0[1]));c.font='14px system-ui'}
poly(A.area,'rgba(255,255,255,0.08)','#ddd',1.5);c.fillStyle='#ddd';c.fillText('wipe area',...P(A.area[3][0]+.02,A.area[3][1]));
(A.tags||[]).forEach(t=>{let h=A.tag_size/2,u=[A.inward[0]*h,A.inward[1]*h],v=[A.right[0]*h,A.right[1]*h],q=[[1,1],[1,-1],[-1,-1],[-1,1]].map(([i,j])=>[t[1]+i*u[0]+j*v[0],t[2]+i*u[1]+j*v[1]]);poly(q,'#eee','#000',1);c.fillStyle='#000';c.fillText(t[0],...P(t[1]-.012,t[2]+.012))});
(A.dirt||[]).forEach(q=>poly(q,'rgba(255,60,60,0.55)',null));if(A.trace)line(A.trace,'#f33',3);
if(A.leg){let q=P(A.leg[0],A.leg[1]);c.fillStyle='#f66';c.fillRect(q[0]-6,q[1]-6,12,12);c.fillText('leg',q[0]+9,q[1])}}
c.fillStyle='rgba(90,180,255,0.035)';s.plan.hand.forEach((p,i)=>{if(i%6==0&&s.plan.wipes.some(w=>p[0]>=w[0]&&(w[1]==null||p[0]<=w[1])))c.fillRect(...pad(p[1],p[2]))});
line(s.plan.hand.map(p=>[p[1],p[2]]),'#6cf',2.5);line(s.plan.base.map(p=>[p[1],p[2]]),'#f9c46b',1.5,[5,5]);
const mark=(p,t,col)=>{let a=P(p[0],p[1]);c.fillStyle=col;c.fillText(t,a[0]+8,a[1]-8)};let h=s.plan.hand;mark([h[0][1],h[0][2]],'hand start','#6cf');mark([h[h.length-1][1],h[h.length-1][2]],'hand end','#6cf');
line(s.trail||[],'#4d8',3);line(s.hand_trail||[],'#fff',1.5);
let o=s.odometry||[0,0,0],cs=Math.cos(o[2]),sn=Math.sin(o[2]),B=(x,y)=>P(o[0]+cs*x-sn*y,o[1]+sn*x+cs*y);
c.strokeStyle='#4d8';c.lineWidth=2;let a=B(0,0);c.beginPath();c.arc(a[0],a[1],.399*k,0,7);c.stroke();c.beginPath();c.moveTo(...B(.309,.25));c.lineTo(...B(.309,-.25));c.stroke();
c.fillStyle='#4d8';c.beginPath();c.arc(a[0],a[1],6,0,7);c.fill();
if(s.body_velocity){let v=s.body_velocity,e=B(v[0]*5,v[1]*5);c.strokeStyle='#f55';c.lineWidth=4;c.beginPath();c.moveTo(...a);c.lineTo(...e);c.stroke();c.fillStyle='#f55';c.fillText('base velocity x5 s',e[0]+5,e[1])}
if(s.hand){c.strokeStyle='#fff';c.lineWidth=2;c.strokeRect(...pad(s.hand[0],s.hand[1]));let q=P(s.hand[0],s.hand[1]);c.fillStyle='#fff';c.beginPath();c.arc(q[0],q[1],7,0,7);c.fill()}}
let planKey=null,planData=null;
async function tick(){try{let s=await(await fetch('/status')).json();if(s.key){
if(!s.plan){planKey=null;planData=null}else if(planKey!==s.key){let p=await(await fetch('/plan')).json();if(p){p.hand=p.hand.filter((q,i)=>i%2==0);p.base=p.base.filter((q,i)=>i%2==0);planKey=s.key;planData=p}}s.plan=planData;
if(s.overlay){let o=$('overlay'),u='/overlay.jpg?'+s.overlay;if(o.dataset.u!==u){o.src=u;o.dataset.u=u}o.style.display='block'}else $('overlay').style.display='none';
$('title').textContent=`${(s.mode||'').toUpperCase()}: ${s.trajectory||'no trajectory'} (${s.run})`;
$('now').textContent=s.fault?'FAULT':s.success?'Completed! Finished with no faults':s.current<0?'Planned trajectory, waiting for GO':s.stages[s.current].label;
$('fill').style.width=(s.progress==null?0:100*s.progress)+'%';
$('wait').style.display=s.waiting?'block':'none';$('wait').textContent=s.waiting?'\u23F8 '+s.waiting:'';
$('ofill').style.display=s.overall==null?'none':'block';$('ofill').style.width=(s.overall==null?0:100*s.overall)+'%';$('opct').textContent=s.overall==null?'':`whole job ${(100*s.overall).toFixed(0)}%`;
$('pct').textContent=s.progress==null?(s.overall!=null?'':`trajectory ${f(s.duration_s,0)} s`):`${(100*s.progress).toFixed(0)}%  (${f(s.time_s,0)} / ${f(s.duration_s,0)} s)`;
$('fault').innerHTML=s.fault?`<div class=fault>${s.fault}</div>`:(s.success?`<div class=ok>&#10003; Success: the run finished with no faults${s.cleared_pct!=null?` &middot; ${s.cleared_pct.toFixed(0)}% of the marked area cleared`:''}</div>`:s.closed?'<div class=stage>Run closed</div>':'')+(s.plan_error?`<div class=fault>${s.plan_error}</div>`:'');
$('stages').innerHTML=s.stages.map((g,i)=>`<div class="stage ${i<s.current?'done':''} ${i==s.current?'now':''}">${i<s.current?'&#10003; ':''}${g.label}${g.start_s!=null?` <small>(${g.start_s.toFixed(0)}-${g.end_s==null?'':g.end_s.toFixed(0)} s)</small>`:''}</div>`).join('');
let v=s.body_velocity;let n=[['Lift height',f(s.lift_m,3)+' m'],['Base speed',v?(Math.hypot(v[0],v[1])*100).toFixed(1)+' cm/s':'-'],
['Hand speed',s.hand_speed==null?'-':(s.hand_speed*100).toFixed(1)+' cm/s'],['Hand height',s.hand?f(s.hand[2])+' m':'-'],
['Base forward / left / yaw',s.odometry?`${f(s.odometry[0])} / ${f(s.odometry[1])} m / ${(s.odometry[2]*57.3).toFixed(1)} deg`:'-'],
['Tick interval',f(s.interval_ms,1)+' ms'],['Controller',s.ik_mode||'-']];
$('numbers').innerHTML=n.map(r=>`<tr><td>${r[0]}</td><td><b>${r[1]}</b></td></tr>`).join('');draw(s)}}catch(e){}setTimeout(tick,1000)}tick()
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', default='runs', help='folder holding the run folders (newest is shown)')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--cameras', default=None, help='comma-separated devices, e.g. /dev/video0,/dev/video4')
    parser.add_argument('--no-cameras', action='store_true')
    parser.add_argument('--fps', type=float, default=8.)
    parser.add_argument('--width', type=int, default=480)
    args = parser.parse_args()
    watcher = RunWatcher(args.runs)
    threading.Thread(target=watcher.run, daemon=True).start()
    cameras = {} if args.no_cameras else {str(i): Camera(d, args.fps, args.width)
                                          for i, d in enumerate(find_cameras(args.cameras))}
    for camera in cameras.values():
        threading.Thread(target=camera.run, daemon=True).start()
    page = PAGE.replace('CAMERAS', json.dumps(list(cameras))).encode()
    last_view = [0.]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == '/':
                self.reply(200, 'text/html', page)
            elif self.path == '/status':   # small and frequent; the plan is large and fetched once per key
                last_view[0] = time.monotonic()
                state = watcher.snapshot()
                state['plan'] = None if state.get('plan') is None else True
                self.reply(200, 'application/json', json.dumps(state).encode())
            elif self.path == '/plan':
                self.reply(200, 'application/json', json.dumps(watcher.snapshot().get('plan')).encode())
            elif self.path == '/runs':   # which checkout this panel serves (used by robot_run.sh)
                self.reply(200, 'text/plain', str(watcher.runs.resolve()).encode())
            elif self.path.startswith('/overlay.jpg'):   # the planning photo with the planned line drawn on it
                path = watcher.overlay
                if path and path.exists():
                    self.reply(200, 'image/jpeg', path.read_bytes())
                else:
                    self.reply(404, 'text/plain', b'no plan photo')
            elif self.path == '/started':   # epoch seconds this panel loaded its code (robot_run.sh restarts a stale one)
                self.reply(200, 'text/plain', str(int(STARTED)).encode())
            elif self.path == '/watched':   # is a browser tab polling? (used by robot_run.sh)
                self.reply(200, 'text/plain', b'yes' if time.monotonic() - last_view[0] < 5 else b'no')
            elif self.path.startswith('/video/') and self.path[7:] in cameras:
                camera = cameras[self.path[7:]]
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                try:
                    while True:
                        with camera.lock:
                            jpeg = camera.jpeg
                        if jpeg:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
                        time.sleep(camera.period)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.reply(404, 'text/plain', b'not found')

        def reply(self, code, kind, body):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f'Panel: http://localhost:{args.port}  (runs: {Path(args.runs).resolve()}, cameras: '
          f'{[c.device for c in cameras.values()] or "none"})', flush=True)
    ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
