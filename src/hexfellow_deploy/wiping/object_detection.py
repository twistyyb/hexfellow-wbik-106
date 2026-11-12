"""Objects on the table (cubes, obstacles) from head-camera depth and the sensed table.

Algorithm, per camera frame (classical, no learning, no colour):
  1. Depth image -> 3D points: back-project every ``stride``-th pixel with the
     camera intrinsics (pinhole, rectified left ZED image; depth is optical z).
  2. Camera -> base frame by forward kinematics of the measured joints.
  3. Into the sensed table frame (pose, size and surface height from the ArUco
     estimate). Keep points over the tabletop, shrunk by ``edge_margin_m``, and
     between ``min_height_m`` and ``max_height_m`` above the surface. Points on
     the table, the markers and the floor fall out here.
  4. Robot self-filter: drop points inside any robot geom's bounding box, posed
     by forward kinematics and inflated by ``robot_margin_m``, so a hand over
     the table is not an object.
  5. Rasterise the survivors onto a ``cell_m`` grid in the table plane; keep cells
     with at least ``min_points_per_cell`` points; close small gaps; label
     8-connected components.
  6. Each component with enough area is one object. Its height is the 95th
     percentile of point heights above the table. Its footprint comes from the
     top-face points (above 60% of that height), which depth noise smears less
     than the front face: a minimum-area rectangle gives the orientation, and
     the 2.5-97.5th percentile extent along the rectangle's axes gives the
     centre, length and width, so stray points don't inflate it.
Across frames, ``ObjectTracker`` fuses detections in the odometry frame by
nearest-neighbour association and averaging; tracks seen in several frames are
reported.

Limits: the camera sees tops and front faces only, so an object hidden behind
another, or behind the robot's hand, is missed for that frame; objects touching
each other merge into one; anything within ``robot_margin_m`` of the robot is
removed with the robot. Simulator truth is never used here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class DetectionParameters:
    stride: int = 3                 # use every 3rd pixel in each direction
    edge_margin_m: float = .02
    min_height_m: float = .015      # below this, a point is the table (or a marker)
    max_height_m: float = .40
    robot_margin_m: float = .03
    cell_m: float = .01
    min_points_per_cell: int = 2
    min_area_m2: float = 6e-4       # 6 cm^2: about a 2.5 cm square
    max_range_m: float = 3.


# --------------------------------------------------------------------------- geometry
def depth_points(depth_m, k, stride=3, max_range_m=3.):
    """(N, 3) points in the optical frame and their (N, 2) pixel coordinates."""
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    z = depth_m[v, u]
    keep = np.isfinite(z) & (z > 0) & (z < max_range_m)
    u, v, z = u[keep].astype(float), v[keep].astype(float), z[keep]
    x = (u - k[0, 2]) * z / k[0, 0]
    y = (v - k[1, 2]) * z / k[1, 1]
    return np.stack([x, y, z], axis=1), np.stack([u, v], axis=1)


def robot_boxes_in_base(model, data, base_body):
    """Every robot geom's local bounding box, posed in the base (floor-level) frame:
    list of (centre (3,), rotation (3, 3), half sizes (3,)). Forward kinematics only;
    the base's own world pose cancels out."""
    base = model.body(base_body).id
    root = model.body_rootid[base]
    R_base = data.xmat[base].reshape(3, 3)
    p_base = data.xpos[base]
    out = []
    for g in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[g]] != root:
            continue
        aabb = model.geom_aabb[g]
        R = R_base.T @ data.geom_xmat[g].reshape(3, 3)
        centre = R_base.T @ (data.geom_xpos[g] - p_base) + R @ aabb[:3]
        centre[2] += p_base[2]
        out.append((centre, R, aabb[3:].copy()))
    return out


def outside_robot(points_base, boxes, margin_m):
    keep = np.ones(len(points_base), dtype=bool)
    for centre, R, half in boxes:
        local = (points_base - centre) @ R
        keep &= ~np.all(np.abs(local) <= half + margin_m, axis=1)
    return keep


def table_frame(points_base, table_base):
    """Points in the table frame (u along table x, v along table y, h above surface)."""
    cx, cy, yaw = table_base['pose_xyyaw']
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = points_base[:, 0] - cx, points_base[:, 1] - cy
    return np.stack([c * dx + s * dy, -s * dx + c * dy, points_base[:, 2] - table_base['surface_height_m']], axis=1)


def table_to_base(uvh, table_base):
    cx, cy, yaw = table_base['pose_xyyaw']
    c, s = math.cos(yaw), math.sin(yaw)
    u, v, h = uvh
    return np.array([cx + c * u - s * v, cy + s * u + c * v, table_base['surface_height_m'] + h])


# --------------------------------------------------------------------------- detection
def detect_objects(depth_m, k, R_base_cam, t_base_cam, table_base, robot_boxes, params=None):
    """Objects on the table in the base frame.

    table_base: {'pose_xyyaw': table centre and yaw in the base frame,
                 'size_m': (length along table x, width along table y),
                 'surface_height_m': height above the floor}.
    Returns a list of dicts: centre_base (box centre), size_m (l, w, h), yaw_base,
    points, area_m2, and corners_base (8 box corners, for drawing)."""
    import cv2
    p = params or DetectionParameters()
    points_cam, _ = depth_points(depth_m, k, p.stride, p.max_range_m)
    if not len(points_cam):
        return []
    points = points_cam @ R_base_cam.T + t_base_cam
    uvh = table_frame(points, table_base)
    half = np.asarray(table_base['size_m'], dtype=float) / 2 - p.edge_margin_m
    keep = ((np.abs(uvh[:, 0]) < half[0]) & (np.abs(uvh[:, 1]) < half[1]) &
            (uvh[:, 2] > p.min_height_m) & (uvh[:, 2] < p.max_height_m))
    points, uvh = points[keep], uvh[keep]
    if len(points) and robot_boxes:
        keep = outside_robot(points, robot_boxes, p.robot_margin_m)
        points, uvh = points[keep], uvh[keep]
    if len(points) < 3:
        return []
    shape = np.ceil(2 * half / p.cell_m).astype(int) + 1
    cells = np.floor((uvh[:, :2] + half) / p.cell_m).astype(int)
    cells = np.clip(cells, 0, shape - 1)
    counts = np.zeros(shape, dtype=np.int32)
    np.add.at(counts, (cells[:, 0], cells[:, 1]), 1)
    occupied = (counts >= p.min_points_per_cell).astype(np.uint8)
    occupied = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(occupied, connectivity=8)
    point_labels = labels[cells[:, 0], cells[:, 1]]
    objects = []
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] * p.cell_m ** 2 < p.min_area_m2:
            continue
        mine = uvh[point_labels == label]
        if len(mine) < 10:
            continue
        height = float(np.percentile(mine[:, 2], 95))
        top = mine[mine[:, 2] > .6 * height]
        footprint = (top if len(top) >= 10 else mine)[:, :2]
        _, _, angle = cv2.minAreaRect(footprint.astype(np.float32))
        yaw_table = math.radians(angle)
        axes = np.array([[math.cos(yaw_table), math.sin(yaw_table)], [-math.sin(yaw_table), math.cos(yaw_table)]])
        local = footprint @ axes.T
        low, high = np.percentile(local, 2.5, axis=0), np.percentile(local, 97.5, axis=0)
        a, b = high - low
        u, v = axes.T @ ((low + high) / 2)
        if a < b:                         # report length >= width, yaw along the length
            a, b, yaw_table = b, a, yaw_table + math.pi / 2
        yaw_table = (yaw_table + math.pi / 2) % math.pi - math.pi / 2
        centre = table_to_base((u, v, height / 2), table_base)
        yaw = table_base['pose_xyyaw'][2] + yaw_table
        objects.append(dict(centre_base=centre.tolist(), size_m=[float(a), float(b), height],
                            yaw_base=float(yaw), points=int(len(mine)),
                            area_m2=float(stats[label, cv2.CC_STAT_AREA] * p.cell_m ** 2),
                            corners_base=box_corners(centre, (a, b, height), yaw).tolist()))
    return objects


def box_corners(centre, size, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    signs = np.array([[sx, sy, sz] for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return np.asarray(centre) + (signs * np.asarray(size) / 2) @ R.T


def draw_boxes(image_rgb, objects, k, R_base_cam, t_base_cam, colour=(255, 0, 255)):
    """Project detected boxes into the camera image."""
    import cv2
    for obj in objects:
        corners = (np.asarray(obj['corners_base']) - t_base_cam) @ R_base_cam   # base -> camera
        if np.any(corners[:, 2] <= .05):
            continue
        px = (corners[:, :2] / corners[:, 2:]) * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
        px = px.astype(int)
        thickness = max(1, image_rgb.shape[1] // 640)
        for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
            cv2.line(image_rgb, tuple(px[a]), tuple(px[b]), colour, thickness, cv2.LINE_AA)
        l, w, h = obj['size_m']
        cv2.putText(image_rgb, f'{100 * l:.0f}x{100 * w:.0f}x{100 * h:.0f} cm', tuple(px[4:].min(0) - [0, 6 * thickness]),
                    cv2.FONT_HERSHEY_SIMPLEX, .45 * thickness, colour, thickness, cv2.LINE_AA)
    return image_rgb


# --------------------------------------------------------------------------- fusion
def to_odometry(obj, odom_xyyaw):
    x, y, yaw = odom_xyyaw
    c, s = math.cos(yaw), math.sin(yaw)
    bx, by, bz = obj['centre_base']
    return np.array([c * bx - s * by + x, s * bx + c * by + y, bz]), obj['yaw_base'] + yaw


class ObjectTracker:
    """Fuses per-frame detections in the odometry frame."""

    def __init__(self, gate_m=.05, min_frames=3):
        self.gate_m, self.min_frames = gate_m, min_frames
        self.tracks = []        # dicts: sum_centre, sum_size, yaw_vector, frames

    def add(self, objects, odom_xyyaw):
        used = set()
        for obj in objects:
            centre, yaw = to_odometry(obj, odom_xyyaw)
            best, best_d = None, self.gate_m
            for i, track in enumerate(self.tracks):
                if i in used:
                    continue
                d = np.linalg.norm(track['sum_centre'][:2] / track['frames'] - centre[:2])
                if d < best_d:
                    best, best_d = i, d
            if best is None:
                self.tracks.append(dict(sum_centre=np.zeros(3), sum_size=np.zeros(3), yaw_vector=np.zeros(2), frames=0))
                best = len(self.tracks) - 1
            track = self.tracks[best]
            used.add(best)
            track['sum_centre'] += centre
            track['sum_size'] += obj['size_m']
            # Footprint yaw is only defined modulo 90 deg for a square: average on 4x the angle.
            track['yaw_vector'] += [math.cos(4 * yaw), math.sin(4 * yaw)]
            track['frames'] += 1

    def objects(self):
        out = []
        for track in self.tracks:
            if track['frames'] < self.min_frames:
                continue
            n = track['frames']
            centre, size = track['sum_centre'] / n, track['sum_size'] / n
            yaw = math.atan2(track['yaw_vector'][1], track['yaw_vector'][0]) / 4
            out.append(dict(centre_odometry=centre.tolist(), size_m=size.tolist(), yaw_odometry=yaw, frames=n,
                            corners_odometry=box_corners(centre, size, yaw).tolist()))
        return out


def compare_to_truth(objects, truth_centres, size_m=None):
    """Match each true object to the nearest detection (evaluation only)."""
    rows, matched = [], set()
    for name, truth in truth_centres.items():
        truth = np.asarray(truth)
        best, best_d = None, math.inf
        for i, obj in enumerate(objects):
            d = np.linalg.norm(np.asarray(obj['centre_odometry'][:2]) - truth[:2])
            if d < best_d and i not in matched:
                best, best_d = i, d
        if best is None or best_d > .1:
            rows.append(dict(name=name, found=False))
            continue
        matched.add(best)
        obj = objects[best]
        row = dict(name=name, found=True, position_mm=1000 * best_d,
                   centre_height_mm=1000 * (obj['centre_odometry'][2] - truth[2]))
        if size_m is not None:
            row['size_mm'] = [1000 * (s - size_m) for s in obj['size_m']]
        rows.append(row)
    return dict(per_object=rows, found=sum(r['found'] for r in rows), truth=len(truth_centres),
                false_positives=len(objects) - len(matched))
