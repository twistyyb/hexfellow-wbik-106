import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import make_pick_wipe as pw  # noqa: E402
import plan_trace_pick as P  # noqa: E402
from hexfellow_deploy.trajectory import trajectory_from_spec  # noqa: E402


def plan(tmp_path, top_xy):
    table = yaml.safe_load((ROOT / 'configs/scenes/whiteboard.yaml').read_text())
    table['table']['pose_odometry_xyyaw'] = [.974, 0., 0.]      # base front 0.38 m from the edge, as after the approach
    (tmp_path / 'table.yaml').write_text(yaml.safe_dump(table))
    (tmp_path / 'line.json').write_text(json.dumps([[.68 - .01 * i, .15 + .02 * math.sin(i / 8)] for i in range(66)]))
    subprocess.run([sys.executable, 'scripts/make_trace_plan.py', '--lift', '0.365', '--shape', 'circle', '--squiggle-file',
                    str(tmp_path / 'line.json'), '--table-file', str(tmp_path / 'table.yaml'), '--output',
                    str(tmp_path / 'trace.yaml')], cwd=ROOT, check=True, capture_output=True)
    document = yaml.safe_load((tmp_path / 'trace.yaml').read_text())
    return document, P.wrap(document, [*top_xy, .739 + P.OBJECT_HEIGHT_M], .365, .739)


def test_pick_before_and_place_after_the_eraser_passes(tmp_path):
    _, wrapped = plan(tmp_path, (.84, .33))
    lengths = [pw._duration(wrapped['hands'][s]) for s in ('left', 'right')] + [pw._duration(wrapped['base'])]
    assert max(lengths) - min(lengths) < 1e-6
    assert [k for _, k in pw.gripper_events(wrapped)] == ['open', 'close', 'open']
    assert wrapped['pick']['contact_s'] <= 120 - pw.GRIP_SPARE_S
    position, rotation = pw.carry_pose(.365)
    trajectory = trajectory_from_spec(wrapped, {'left': (position, rotation), 'right': (position * [1, -1, 1], rotation)})
    close, opened = [t for t, _ in pw.gripper_events(wrapped)][1:]
    top = np.array(wrapped['pick']['object_top_m'][:2])
    distance = lambda t: np.linalg.norm(trajectory.sample(t)['right'].position[:2] - top)
    assert min(distance(t) for t in np.arange(close, opened, .1)) < .02          # wiped under the object while held
    assert distance(close) > P.SEPARATION_M - .01                               # the eraser waits away from the pick


def test_no_pick_when_the_eraser_stays_away(tmp_path):
    _, wrapped = plan(tmp_path, (1.1, .30))
    assert wrapped is None
