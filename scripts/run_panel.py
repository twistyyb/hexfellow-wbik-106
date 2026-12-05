"""Live run panel: camera streams, the run's stages and progress, base path and faults, in a browser.

Reads only files the runtime already writes (the newest run folder under --runs) and the cameras, so it
never talks to the controller. Run it niced on spare cores so it doesn't load the control loop:

  nice -n 15 taskset -c 12-15 .venv/bin/python scripts/run_panel.py --runs runs
  then open http://<desktop>:8080

Cameras: every /dev/video* that delivers frames (the ZED head camera works as a plain webcam, left image
shown; RealSense colour streams too). --cameras 0,4 picks devices; --no-cameras turns video off.
"""
import argparse
import glob
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import yaml


def describe(segment):
    kind = segment.get('type', '?')
    if kind == 'hold':
        return f"hold {segment['duration']:g} s"
    if kind == 'line':
        step = segment.get('by') or segment.get('to')
        word = 'by' if 'by' in segment else 'to'
        return f"move {word} [{', '.join(f'{x:+.2f}' for x in step)}] m"
    if kind == 'circle':
        return f"circles r {100 * segment['radius']:g} cm x{segment.get('turns', 1):g}"
    return kind


def stages_for(document):
    """[(label, start_s, end_s)] for the trajectory's right hand, or one stage for a wiping lap."""
    if document.get('source') == 'wipe_lap':
        return [('wipe the table', 0., None)]
    hands = document.get('hands', {})
    segments = hands.get('right') if isinstance(hands.get('right'), list) else None
    if segments is None:
        return [('trajectory', 0., None)]
    stages, t = [], 0.
    for segment in segments:
        stroke = segment.get('type') == 'line' and 'by' in segment and abs(segment['by'][0]) > 1e-9 \
            and stages and stages[-1][0].startswith('wiping strokes')
        starts_strokes = segment.get('type') == 'line' and 'by' in segment and abs(segment['by'][0]) > 1e-9 \
            and abs(segment['by'][2]) < 1e-9
        if stroke:
            count = int(stages[-1][0].split('x')[-1]) + 1
            stages[-1] = (f'wiping strokes x{count}', stages[-1][1], t + segment['duration'], stages[-1][-1])
        elif starts_strokes:
            stages.append(('wiping strokes x1', t, t + segment['duration'], describe(segment)))
        else:
            stages.append((describe(segment), t, t + segment['duration']))
        t += segment['duration']
    return [(stage[3], stage[1], stage[2]) if stage[0] == 'wiping strokes x1' else stage[:3] for stage in stages]


class RunWatcher:
    """Latest state of the newest run folder, refreshed a few times a second."""

    def __init__(self, runs):
        self.runs, self.state, self.lock = Path(runs), {}, threading.Lock()
        self.folder, self.offset, self.path, self.document, self.rows = None, 0, [], None, 0
        self.last = None

    def newest(self):
        folders = [Path(p) for p in glob.glob(str(self.runs / '*')) if (Path(p) / 'invocation.json').exists()]
        return max(folders, key=lambda p: p.stat().st_mtime) if folders else None

    def reset(self, folder):
        self.folder, self.offset, self.path, self.rows, self.last = folder, 0, [], 0, None
        invocation = json.loads((folder / 'invocation.json').read_text())
        self.invocation = invocation
        source = invocation.get('trajectory')
        self.document = yaml.safe_load(Path(source).read_text()) if source and Path(source).exists() else None

    def read_rows(self):
        path = self.folder / 'control.jsonl'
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
            odometry = row.get('odometry')
            if odometry and (not self.path or self.rows % 10 == 0):
                self.path.append(odometry['odom'][:2])

    def refresh(self):
        folder = self.newest()
        if folder is None:
            return
        if folder != self.folder:
            self.reset(folder)
        self.read_rows()
        finals = {}
        for name in ('control_final.json', 'backend_final.json', 'termination.json'):
            file = folder / name
            if file.exists():
                try:
                    finals[name] = json.loads(file.read_text())
                except ValueError:
                    pass
        row = self.last or {}
        diagnostic = row.get('diagnostic', {})
        trajectory = diagnostic.get('trajectory') or {}
        t, duration = trajectory.get('time_s'), trajectory.get('duration_s')
        stages = [('connect to the robot', None, None), ('locate the table', None, None)]
        plan = stages_for(self.document) if self.document else []
        fault = (finals.get('control_final.json') or {}).get('fault') or (finals.get('backend_final.json') or {}).get('fault')
        closed = (finals.get('control_final.json') or {}).get('phase') in ('closed', 'fault')
        current = 0 if self.rows == 0 else 2
        listed = []
        for index, (label, start, end) in enumerate(stages + plan + [('finished, holding', None, None)]):
            listed.append(dict(label=label, start_s=start, end_s=end))
        if t is not None:
            for index, (label, start, end) in enumerate(plan):
                if end is None or t < end or index == len(plan) - 1:
                    current = 2 + index
                    break
            if trajectory.get('finished'):
                current = len(listed) - 1
        table = 'no table today' if not self.document or self.document.get('source') != 'wipe_lap' else 'from configs/scenes/wipe_table.yaml (measured)'
        listed[1]['label'] += f' ({table})'
        progress = None if t is None or not duration else min(1., t / duration)
        timing = row.get('timing') or {}
        with self.lock:
            self.state = dict(
                run=folder.name,
                mode='robot' if 'interface.backend.backend=hardware' in self.invocation.get('overrides', []) else 'simulation',
                trajectory=trajectory.get('name') or (self.document or {}).get('name'),
                stages=listed, current=current, progress=progress, time_s=t, duration_s=duration,
                ticks=self.rows, ik_mode=diagnostic.get('mode'), ik_status=diagnostic.get('ik_status'),
                interval_ms=row.get('interval_ms'), solve_ms=timing.get('elapsed_ms'),
                feedback_age_ms=None if not row else 1000 * (row['started_s'] - row['measured']['timestamp_s']),
                base_command=(row.get('reference') or {}).get('base_velocity_body'),
                odometry=(row.get('odometry') or {}).get('odom'), path=self.path[-2000:],
                fault=fault, closed=closed, updated_s=time.time())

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
        self.jpeg, self.lock, self.error = None, threading.Lock(), None

    def run(self):
        capture = cv2.VideoCapture(self.device)
        while True:
            began = time.monotonic()
            ok, frame = capture.read()
            if not ok:
                self.error = 'no frames'
                time.sleep(1.)
                capture.release()
                capture = cv2.VideoCapture(self.device)
                continue
            height, width = frame.shape[:2]
            if width >= 2 * height * 1.5:          # ZED side-by-side stereo: keep the left image
                frame = frame[:, :width // 2]
            scale = self.width / frame.shape[1]
            frame = cv2.resize(frame, (self.width, int(frame.shape[0] * scale)))
            ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                with self.lock:
                    self.jpeg, self.error = encoded.tobytes(), None
            time.sleep(max(0., self.period - (time.monotonic() - began)))


def find_cameras(selected):
    if selected is not None:
        return [int(x) if x.isdigit() else x for x in selected.split(',') if x]
    devices = sorted(glob.glob('/dev/video*'), key=lambda p: int(p.rsplit('video', 1)[1]))
    found = []
    for device in devices or range(3):   # macOS: first indices
        capture = cv2.VideoCapture(device)
        ok = capture.isOpened() and capture.read()[0]
        capture.release()
        if ok:
            found.append(device)
    return found


PAGE = """<!doctype html><html><head><meta charset=utf-8><title>Robot run</title><style>
body{font:14px system-ui,sans-serif;margin:16px;background:#111;color:#eee}h1{font-size:18px;margin:0 0 8px}
.grid{display:grid;grid-template-columns:2fr 1fr;gap:16px}.cams img{width:49%;margin:0 1% 8px 0;border:1px solid #333}
.stage{padding:6px 8px;margin:3px 0;border-radius:4px;background:#222}.done{color:#8b8}.now{background:#2a4d7a;font-weight:600}
.bar{height:22px;background:#222;border-radius:4px;overflow:hidden}.fill{height:100%;background:#4a9;transition:width .3s}
.fault{background:#7a2020;padding:8px;border-radius:4px;margin:8px 0}table{border-collapse:collapse}td{padding:2px 8px 2px 0}
canvas{background:#1a1a1a;border:1px solid #333}</style></head><body>
<h1 id=title>Waiting for a run</h1><div class=grid><div class=cams id=cams></div><div>
<div class=bar><div class=fill id=fill style=width:0></div></div><div id=pct></div><div id=fault></div><div id=stages></div>
<h1 style=margin-top:12px>Base path (odometry, top view)</h1><canvas id=map width=320 height=320></canvas>
<table id=numbers></table></div></div><script>
const cams=CAMERAS;document.getElementById('cams').innerHTML=cams.map(c=>`<img src="/video/${c}">`).join('')||'No cameras';
function fmt(x,d=1){return x==null?'-':(typeof x=='number'?x.toFixed(d):x)}
async function tick(){let s=await (await fetch('/status')).json();if(!s.run){setTimeout(tick,500);return}
document.getElementById('title').textContent=`${s.mode.toUpperCase()} run ${s.run}: ${s.trajectory||'no trajectory'}`;
let p=s.progress;document.getElementById('fill').style.width=(p==null?0:100*p)+'%';
document.getElementById('pct').textContent=p==null?'not started':`${(100*p).toFixed(0)}%  (${fmt(s.time_s)} / ${fmt(s.duration_s)} s)`;
document.getElementById('fault').innerHTML=s.fault?`<div class=fault>FAULT: ${s.fault}</div>`:(s.closed?'<div class=stage>Run closed</div>':'');
document.getElementById('stages').innerHTML=s.stages.map((g,i)=>`<div class="stage ${i<s.current?'done':''} ${i==s.current?'now':''}">${i<s.current?'&#10003; ':''}${g.label}${g.start_s!=null?` <small>(${fmt(g.start_s,0)}-${fmt(g.end_s,0)} s)</small>`:''}</div>`).join('');
let n=[['IK mode',s.ik_mode],['IK status',s.ik_status],['Ticks',s.ticks],['Tick interval ms',fmt(s.interval_ms)],['Solve ms',fmt(s.solve_ms)],
['Feedback age ms',fmt(s.feedback_age_ms)],['Base cmd vx vy wz',s.base_command?s.base_command.map(x=>x.toFixed(3)).join(' '):'-'],
['Odometry x y yaw',s.odometry?s.odometry.map(x=>x.toFixed(3)).join(' '):'-']];
document.getElementById('numbers').innerHTML=n.map(r=>`<tr><td>${r[0]}</td><td>${r[1]??'-'}</td></tr>`).join('');
let c=document.getElementById('map').getContext('2d');c.clearRect(0,0,320,320);c.strokeStyle='#333';c.strokeRect(160,0,0,320);c.strokeRect(0,160,320,0);
let k=320/3;c.strokeStyle='#4a9';c.beginPath();(s.path||[]).forEach((q,i)=>{let x=160-q[1]*k,y=160-q[0]*k;i?c.lineTo(x,y):c.moveTo(x,y)});c.stroke();
if(s.odometry){let o=s.odometry,x=160-o[1]*k,y=160-o[0]*k;c.fillStyle='#fc6';c.beginPath();c.arc(x,y,5,0,7);c.fill();
c.strokeStyle='#fc6';c.beginPath();c.moveTo(x,y);c.lineTo(x-Math.sin(o[2])*15,y-Math.cos(o[2])*15);c.stroke()}
setTimeout(tick,250)}tick()</script></body></html>"""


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
    print('Cameras:', {k: c.device for k, c in cameras.items()} or 'none', flush=True)
    page = PAGE.replace('CAMERAS', json.dumps(list(cameras))).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == '/':
                self.reply(200, 'text/html', page)
            elif self.path == '/status':
                self.reply(200, 'application/json', json.dumps(watcher.snapshot()).encode())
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

    print(f'Panel: http://0.0.0.0:{args.port}  (runs: {Path(args.runs).resolve()})', flush=True)
    ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
