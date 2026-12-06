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
nearest-neighbour association and a running average that follows pushed
objects; tracks seen in several frames are reported, and tracks not seen for a
few seconds are dropped.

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
    """Fuses per-frame detections in the odometry frame.

    Nearest-neighbour association within ``gate_m``; a detection left over is then
    matched to a track left over within ``relocate_m`` and moves it there (an
    object pushed further than the gate between frames, rather than a second
    object). Each track keeps a running
    average that weights recent sightings at least ``min_weight``, so a track
    follows an object that is pushed. Tracks are reported once seen in
    ``min_frames`` frames. A track only ages while its position is in the camera's
    view and nothing is detected there; after ``max_age_s`` of that it is dropped
    (the object was taken away, or pushed faster than the gate). Out of view, a
    track is kept; hidden briefly, e.g. behind the arm, it is kept too."""

    def __init__(self, gate_m=.05, min_frames=3, min_weight=.2, max_age_s=5., relocate_m=.12):
        self.gate_m, self.min_frames, self.min_weight, self.max_age_s = gate_m, min_frames, min_weight, max_age_s
        self.relocate_m = relocate_m
        self.tracks = []        # dicts: centre, size, yaw_vector, frames, last_s
        self.time_s = 0.

    def add(self, objects, odom_xyyaw, time_s=None, in_view=None):
        """in_view(centre_odometry) -> bool: whether the camera could see that point
        in this frame; None means always."""
        self.time_s = self.time_s + 1. if time_s is None else float(time_s)
        detections = []
        for obj in objects:
            centre, yaw = to_odometry(obj, odom_xyyaw)
            # Footprint yaw is only defined modulo 90 deg for a square: average on 4x the angle.
            detections.append((centre, np.asarray(obj['size_m'], dtype=float),
                               np.array([math.cos(4 * yaw), math.sin(4 * yaw)])))
        used, leftover = set(), []
        for detection in detections:              # pass 1: same object, small motion
            best = self._nearest(detection[0], used, self.gate_m)
            if best is None:
                leftover.append(detection)
                continue
            used.add(best)
            self._update(self.tracks[best], *detection)
        for centre, size, yaw_vector in leftover:  # pass 2: pushed object, or a new one
            best = self._nearest(centre, used, self.relocate_m)
            if best is None:
                self.tracks.append(dict(centre=centre, size=size, yaw_vector=yaw_vector, frames=1, last_s=self.time_s))
                used.add(len(self.tracks) - 1)
                continue
            used.add(best)
            track = self.tracks[best]
            track.update(centre=centre, size=size, yaw_vector=yaw_vector, last_s=self.time_s)
            track['frames'] += 1
        for i, track in enumerate(self.tracks):
            if i not in used and in_view is not None and not in_view(track['centre']):
                track['last_s'] = self.time_s          # no evidence against it this frame
        self.tracks = [t for t in self.tracks if self.time_s - t['last_s'] <= self.max_age_s]

    def _nearest(self, centre, used, gate):
        best, best_d = None, gate
        for i, track in enumerate(self.tracks):
            if i in used:
                continue
            d = np.linalg.norm(track['centre'][:2] - centre[:2])
            if d < best_d:
                best, best_d = i, d
        return best

    def _update(self, track, centre, size, yaw_vector):
        track['frames'] += 1
        a = max(1. / track['frames'], self.min_weight)
        track['centre'] = (1 - a) * track['centre'] + a * centre
        track['size'] = (1 - a) * track['size'] + a * size
        track['yaw_vector'] = (1 - a) * track['yaw_vector'] + a * yaw_vector
        track['last_s'] = self.time_s

    def objects(self):
        out = []
        for track in self.tracks:
            if track['frames'] < self.min_frames:
                continue
            centre, size = track['centre'], track['size']
            yaw = math.atan2(track['yaw_vector'][1], track['yaw_vector'][0]) / 4
            out.append(dict(centre_odometry=centre.tolist(), size_m=size.tolist(), yaw_odometry=yaw,
                            frames=track['frames'], age_s=self.time_s - track['last_s'],
                            corners_odometry=box_corners(centre, size, yaw).tolist()))
        return out


def in_camera_view(R_base_cam, t_base_cam, k, image_wh, odom_xyyaw, margin=.03):
    """Function: is a point in the odometry frame inside this frame's image?"""
    x, y, yaw = odom_xyyaw
    c, s = math.cos(yaw), math.sin(yaw)
    R, t, k = np.asarray(R_base_cam), np.asarray(t_base_cam), np.asarray(k)
    width, height = image_wh

    def visible(point):
        dx, dy = point[0] - x, point[1] - y
        p_cam = R.T @ (np.array([c * dx + s * dy, -s * dx + c * dy, point[2]]) - t)
        if p_cam[2] < .1:
            return False
        u = k[0, 0] * p_cam[0] / p_cam[2] + k[0, 2]
        v = k[1, 1] * p_cam[1] / p_cam[2] + k[1, 2]
        return margin * width <= u <= (1 - margin) * width and margin * height <= v <= (1 - margin) * height
    return visible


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
