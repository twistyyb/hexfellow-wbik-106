"""How far in from the table edge the right hand reaches, pointing down at the tabletop, with the base fixed.

  .venv/bin/python scripts/wipe_reach.py [--clearance M] [--margin M] [--step M]
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import argparse
import importlib.util
import json
import tempfile
from pathlib import Path

import qpsolvers  # noqa: F401  Required shared-library initialization order (see benchmark/run.py).
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('mac_interactive_ik', ROOT / 'scripts/mac_interactive_ik.py')
mik = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mik)
from hexfellow_deploy.sim.odometry import OdometrySettings  # noqa: E402

BASE_BODIES = ('mobile_base', 'maver_x4_asm_maver_x4', 'maver_x4_asm_robot_', 'maver_x4_asm_URDF_base_link',
               'maver_x4_asm_URDF_link_1')


def base_front_x(model, data, below_z):
    front = -np.inf
    for g in range(model.ngeom):
        name = model.body(model.geom_bodyid[g]).name
        if not name.startswith(BASE_BODIES):
            continue
        center, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        corners = center + half * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        world = data.geom_xpos[g] + corners @ data.geom_xmat[g].reshape(3, 3).T
        world = world[world[:, 2] < below_z]
        if len(world):
            front = max(front, world[:, 0].max())
    return front


def pointing_down(rotation, tilt_deg=0.):
    t = np.radians(tilt_deg)
    goal = np.array([np.sin(t), 0., -np.cos(t)])
    approach = rotation[:, 2]
    axis = np.cross(approach, goal)
    angle = np.arctan2(np.linalg.norm(axis), approach @ goal)
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K) @ rotation


def move(loop, position, rotation, move_s, hold_s):
    start, _ = loop.targets['right']
    steps = int((move_s + hold_s) / loop.dt)
    for i in range(steps):
        a = mik._smooth(i * loop.dt, move_s)
        loop.targets['right'] = (start + a * (position - start), rotation)
        loop.tick()
        if loop.fault is not None:
            return None
    return loop.errors()['right']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clearance', type=float, default=.03, help='target height above the tabletop, m')
    parser.add_argument('--margin', type=float, default=.05, help='gap between the base front and the table edge, m')
    parser.add_argument('--step', type=float, default=.05)
    parser.add_argument('--tilt-deg', type=float, default=0., help='tilt the tool from vertical toward the far edge')
    parser.add_argument('--tolerance-mm', type=float, default=5.)
    parser.add_argument('--tolerance-deg', type=float, default=2.)
    args = parser.parse_args()
    surface = yaml.safe_load((ROOT / 'configs/scenes/wipe_table.yaml').read_text())['table']['surface_height_m']

    make_adapter, plant, dt = mik.build(Path(tempfile.mkdtemp()), mik.DEFAULT_PROFILE, 'nominal', False,
                                        OdometrySettings())
    loop = mik.Loop(make_adapter, plant, dt)
    edge = base_front_x(plant.model, plant.data, surface) + args.margin
    start_position, start_rotation = loop.targets['right']
    down = pointing_down(start_rotation, args.tilt_deg)
    z = surface + args.clearance
    print(f'base front {edge - args.margin:.3f} m, table edge {edge:.3f} m, target height {z:.3f} m', flush=True)

    rows = []
    for inward in np.arange(0., 1.0 + 1e-9, args.step):
        target = np.array([edge + inward, start_position[1], z])
        error = move(loop, target, down, 2. if rows else 4., 1.5)
        ok = error is not None and error[0] <= args.tolerance_mm and error[1] <= args.tolerance_deg
        rows.append(dict(inward_m=round(float(inward), 3), ok=bool(ok), fault=loop.fault,
                         error_mm=None if error is None else round(float(error[0]), 2),
                         error_deg=None if error is None else round(float(error[1]), 2)))
        print(f'{inward:5.2f} m in: ' + ('FAULT ' + loop.fault if error is None else
                                         f'{error[0]:7.2f} mm {error[1]:6.2f} deg  {"ok" if ok else "MISS"}'), flush=True)
        if error is None or error[0] > 50:
            break
    plant.close()
    reach = next((r['inward_m'] for r, after in zip(rows, rows[1:] + [None]) if r['ok'] and (after is None or not after['ok'])), None)
    print(f'\nReach from the table edge: {reach} m (base front + {args.margin} m margin, hand '
          f'{args.clearance} m above the surface, pointing down)')
    out = ROOT / 'runs/wipe_reach.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(args), table_edge_x_m=float(edge), surface_m=surface, reach_m=reach, rows=rows),
                              indent=2))


if __name__ == '__main__':
    main()
