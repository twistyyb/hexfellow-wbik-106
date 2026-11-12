"""Cubes on the wiping table, as obstacles for sensing and pickup.

Each cube is the existing 5 cm, 0.15 kg free-floating cube asset
(``sim/assets/objects/cube/cube.xml``, the one ``configs/scenes/cube_on_table.yaml``
uses), added to the scene as a namespaced passive assembly ``cube_<i>``. Cubes
are dynamic: they rest on the table and can be pushed or picked up.

Positions are given in the table frame of the table description (origin at the
centre of the tabletop, x away from the robot's start, y left). Random placement
keeps cubes on the tabletop, off the ArUco markers and apart from each other.
The poses written here are simulator truth: for scoring a detector, never for
control.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import yaml

CUBE_MJCF = Path(__file__).resolve().parents[1] / 'sim/assets/objects/cube/cube.xml'
CUBE_SIZE_M = 0.05


def _table(table_path):
    return yaml.safe_load(Path(table_path).read_text())


def random_cube_positions(table_path, count, seed=0, existing=(), edge_margin_m=.06,
                          spacing_m=.10, marker_clearance_m=.10, attempts=20000):
    """``count`` (x, y, yaw) in the table frame, clear of edges, markers and other cubes."""
    config = _table(table_path)
    depth, width = config['table']['size_m']
    markers = [np.asarray(c['center_table_m']) for c in config['markers']['corners']]
    half_marker = config['markers']['size_m'] / 2
    rng = np.random.default_rng(seed)
    placed = [np.asarray(p[:2], dtype=float) for p in existing]
    out = []
    limit = np.array([depth / 2 - edge_margin_m, width / 2 - edge_margin_m])
    if np.any(limit <= 0):
        raise ValueError('table too small for cubes')
    for _ in range(attempts):
        if len(out) == count:
            return out
        xy = rng.uniform(-limit, limit)
        if any(np.max(np.abs(xy - m)) < half_marker + marker_clearance_m for m in markers):
            continue
        if any(np.linalg.norm(xy - p) < spacing_m for p in placed):
            continue
        placed.append(xy)
        out.append((float(xy[0]), float(xy[1]), float(rng.uniform(-math.pi / 4, math.pi / 4))))
    raise ValueError(f'could only place {len(out)} of {count} cubes on the table; use fewer')


def cube_assemblies(table_path, cubes_table_xyyaw):
    """Scene ``assemblies`` entries for cubes at (x, y, yaw) in the table frame."""
    config = _table(table_path)
    depth, width = config['table']['size_m']
    height = config['table']['surface_height_m']
    tx, ty, tyaw = config['table']['pose_odometry_xyyaw']
    digest = hashlib.sha256(CUBE_MJCF.read_bytes()).hexdigest()
    c, s = math.cos(tyaw), math.sin(tyaw)
    out = []
    for i, (x, y, yaw) in enumerate(cubes_table_xyyaw):
        if abs(x) > depth / 2 - CUBE_SIZE_M / 2 or abs(y) > width / 2 - CUBE_SIZE_M / 2:
            raise ValueError(f'cube {i} at ({x:.3f}, {y:.3f}) m is off the {depth} x {width} m tabletop')
        world_yaw = tyaw + yaw
        out.append(dict(name=f'cube_{i}', mjcf=str(CUBE_MJCF), sha256=digest,
                        # The asset's body sits 1 mm above its origin, so the origin goes on the surface.
                        position_m=[tx + c * x - s * y, ty + s * x + c * y, height],
                        quaternion_xyzw=[0., 0., math.sin(world_yaw / 2), math.cos(world_yaw / 2)],
                        initial_joints={}))
    return out


def write_cube_truth(path, table_path, cubes_table_xyyaw, assemblies):
    """Initial cube poses, in the table frame and the odometry frame (evaluation only)."""
    records = [dict(name=a['name'], body=f"entity_{a['name']}_block", size_m=CUBE_SIZE_M,
                    table_frame_xyyaw=[float(v) for v in xyyaw], odometry_position_m=a['position_m'])
               for xyyaw, a in zip(cubes_table_xyyaw, assemblies)]
    Path(path).write_text(yaml.safe_dump(dict(table_description=str(table_path), cubes=records), sort_keys=False))
