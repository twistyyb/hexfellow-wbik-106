"""Boxes on the table from one undistorted RGB image, the table pose and the box height. No depth.

A box of known height h standing on the table covers, in the image, exactly the
image of a prism: its footprint F swept from height 0 to h. Back-projected onto
the plane at height h, that silhouette is F plus a smear toward the camera
(front face); onto the table plane it is F plus a smear away from the camera
(top face). Along every line on the table from the point below the camera the
two smears lie on opposite sides of F, so for a convex F their intersection is
F itself, with no bias toward or away from the camera. Per frame:
  1. Foreground: pixels whose colour differs both from the table's (its median
     over the tabletop, or an image of the empty table from the same pose) and
     from the floor seen in a band just outside the table, so a sensed table a
     few cm too large, or an object's top seen past the far edge, does not
     merge with the floor. Lightness counts half as much as colour (shadows).
  2. A grid of cells over the tabletop (shrunk by ``edge_margin_m``, markers cut
     out). A cell is the object's if its points at height 0 and height h (and
     every ``plane_step_m`` between, if set) all project onto foreground; planes
     between drop what only the ends see, e.g. a bottle cap above the band seen
     past it.
  3. Connected cells form one object: minimum-area rectangle -> centre, yaw,
     length and width.
  4. The box is projected back. It is withheld if more than ``max_hidden`` of
     its silhouette lies in ``ignore_px`` (the robot: a partly hidden box comes
     out truncated), or rejected if less than ``min_fill`` of it is foreground.
With ``params.foreground_hsv`` set, step 1 is instead an HSV range (e.g. ``GREEN_HSV``
for an object whose colour nothing else in view shares). With ``bottom_m`` the two
planes are ``bottom_m`` and the height, for an object opaque and coloured only over
that band (a bottle with a clear base and neck); the result is then its footprint
in that band.
Limits: a flat patch of colour deeper than the parallax of h reads as a thinner
box (a silhouette alone cannot tell them apart); the object must contrast with
both the table and the floor; errors in the table plane's height and tilt move
the result about one-to-one with the parallax (see scripts/mono_objects_eval.py).
Frames: the table frame has its origin at the centre of the tabletop surface,
x along the table's length (``size_m[0]``), y along its width, z up.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class MonoParameters:
    cell_m: float = .002
    edge_margin_m: float = .02
    marker_margin_m: float = .02
    colour_threshold: float = 20.     # Lab distance, OpenCV 8-bit units
    lightness_weight: float = .5
    min_area_m2: float = 6e-4
    max_side_m: float = .30
    floor_band_m: float = .15
    min_fill: float = .75
    max_hidden: float = .05
    plane_step_m: float = math.inf
    foreground_hsv: tuple | None = None   # ((h, s, v) low, (h, s, v) high), OpenCV units (h in 0-180)


GREEN_HSV = ((30, 90, 60), (50, 255, 255))   # the green tea bottle and its cap; wood is H 18-24 (phone photo, 2026-12-05)


def project(points_table, k, R_cam_table, t_cam_table):
    """(N, 2) pixels and (N,) depths of table-frame points."""
    p = np.asarray(points_table, dtype=float) @ np.asarray(R_cam_table).T + np.asarray(t_cam_table)
    z = p[:, 2]
    return np.stack([k[0, 0] * p[:, 0] / z + k[0, 2], k[1, 1] * p[:, 1] / z + k[1, 2]], axis=1), z


def colour_distance(lab, background, params):
    difference = lab - background
    difference[..., 0] *= params.lightness_weight
    return np.linalg.norm(difference, axis=-1)


def _polygon_mask(shape, pixels):
    import cv2
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(pixels).astype(np.int32)], 1)
    return mask.astype(bool)


def _rectangle(half_x, half_y, z=0.):
    return np.array([[-half_x, -half_y, z], [half_x, -half_y, z], [half_x, half_y, z], [-half_x, half_y, z]])


def _lookup(mask, pixels, depth):
    u, v = np.round(pixels[:, 0]).astype(int), np.round(pixels[:, 1]).astype(int)
    inside = (depth > .05) & (u >= 0) & (v >= 0) & (u < mask.shape[1]) & (v < mask.shape[0])
    out = np.zeros(len(pixels), dtype=bool)
    out[inside] = mask[v[inside], u[inside]]
    return out


def box_silhouette(centre_xy, size_lw, yaw, height, k, R_cam_table, t_cam_table, bottom=0.):
    """Image polygon (convex hull) of a box from ``bottom`` to ``height`` above the table."""
    import cv2
    c, s = math.cos(yaw), math.sin(yaw)
    footprint = _rectangle(size_lw[0] / 2, size_lw[1] / 2)[:, :2] @ np.array([[c, s], [-s, c]]) + centre_xy
    corners = np.vstack([np.c_[footprint, np.full(4, bottom)], np.c_[footprint, np.full(4, height)]])
    pixels, _ = project(corners, k, R_cam_table, t_cam_table)
    return cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2)


def detect_boxes(image_rgb, k, R_cam_table, t_cam_table, table_size_m, object_height_m,
                 markers_xy=(), marker_size_m=0., reference_rgb=None, ignore_px=None, params=None, bottom_m=0.):
    """Boxes of height ``object_height_m`` on the table, in the table frame.

    image_rgb: undistorted RGB image with intrinsics ``k``.
    R_cam_table, t_cam_table: table frame -> camera optical frame (x right, y down,
      z forward): p_cam = R_cam_table @ p_table + t_cam_table.
    markers_xy: marker centres in the table frame, cut out with ``marker_size_m``.
    reference_rgb: the empty table from the same camera pose, instead of its median colour.
    ignore_px: bool image of pixels to leave out, e.g. the robot (``robot_mask``).
    Returns dicts: centre_table (x, y, z of the box centre), yaw_table (rad, along
    the longer side, in [-pi/2, pi/2)), size_m (length, width, height), area_m2,
    fill (fraction of the predicted silhouette that is foreground),
    silhouette_px (image polygon) and cells_table ((N, 2) occupied cell centres)."""
    import cv2
    p = params or MonoParameters()
    k = np.asarray(k, dtype=float)
    shape = image_rgb.shape
    usable = np.ones(shape[:2], bool) if ignore_px is None else ~ignore_px
    full = np.asarray(table_size_m, dtype=float) / 2
    half = full - p.edge_margin_m
    on_table = _polygon_mask(shape, project(_rectangle(*full), k, R_cam_table, t_cam_table)[0])
    floor = _polygon_mask(shape, project(_rectangle(*full + p.floor_band_m), k, R_cam_table, t_cam_table)[0])
    floor &= ~on_table & usable
    table_mask = _polygon_mask(shape, project(_rectangle(*half), k, R_cam_table, t_cam_table)[0]) & usable
    marker_half = marker_size_m / 2 + p.marker_margin_m
    for x, y in markers_xy:
        corners, _ = project(_rectangle(marker_half, marker_half) + [x, y, 0.], k, R_cam_table, t_cam_table)
        table_mask &= ~_polygon_mask(shape, corners)
    if not table_mask.any():
        return []
    if p.foreground_hsv:
        mask = cv2.inRange(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV), *map(np.array, p.foreground_hsv)) > 0
        mask &= usable
    else:
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        background = np.median(lab[table_mask], axis=0) if reference_rgb is None else \
            cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        mask = (colour_distance(lab, background, p) > p.colour_threshold) & usable
        if floor.any():
            mask &= colour_distance(lab, np.median(lab[floor], axis=0), p) > p.colour_threshold
    xs = np.arange(-half[0], half[0] + 1e-9, p.cell_m)
    ys = np.arange(-half[1], half[1] + 1e-9, p.cell_m)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    cells = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, bottom_m)]
    occupied = _lookup(mask & table_mask, *project(cells, k, R_cam_table, t_cam_table))
    planes = max(2, math.ceil((object_height_m - bottom_m) / p.plane_step_m) + 1)
    for height in np.linspace(bottom_m, object_height_m, planes)[1:]:
        cells[:, 2] = height
        occupied &= _lookup(mask, *project(cells, k, R_cam_table, t_cam_table))
    for x, y in markers_xy:
        occupied &= np.maximum(np.abs(cells[:, 0] - x), np.abs(cells[:, 1] - y)) > marker_half
    grid = occupied.reshape(gx.shape).astype(np.uint8)
    grid = cv2.morphologyEx(grid, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
    boxes = []
    for label in range(1, n):
        area = stats[label, cv2.CC_STAT_AREA] * p.cell_m ** 2
        if area < p.min_area_m2:
            continue
        i, j = np.nonzero(labels == label)
        points = np.c_[xs[i], ys[j]].astype(np.float32)
        (u, v), (a, b), angle = cv2.minAreaRect(points)
        a, b, yaw = a + p.cell_m, b + p.cell_m, math.radians(angle)
        if a < b:
            a, b, yaw = b, a, yaw + math.pi / 2
        if a > p.max_side_m:
            continue
        yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
        silhouette = box_silhouette((u, v), (a, b), yaw, object_height_m, k, R_cam_table, t_cam_table, bottom_m)
        predicted = _polygon_mask(shape, silhouette)
        if ignore_px is not None:
            around = cv2.dilate(predicted.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            if ignore_px[around].mean() > p.max_hidden:
                continue
        fill = float(mask[predicted].mean()) if predicted.any() else 0.
        if fill < p.min_fill:
            continue
        boxes.append(dict(centre_table=[float(u), float(v), (bottom_m + object_height_m) / 2], yaw_table=yaw,
                          size_m=[float(a), float(b), object_height_m - bottom_m], area_m2=float(area), fill=fill,
                          silhouette_px=silhouette.tolist(), cells_table=points))
    return boxes


def upright_cylinder_centre(image_rgb, cells_table, diameter_m, band_m, k, R_cam_table, t_cam_table):
    """Table-frame (x, y) centre of an upright cylinder from its ``detect_boxes`` cells, using its known diameter.

    Along the view, one radius beyond the cells' edge nearest the camera (the contact line, which neither the top
    face nor a missed side moves), taken from the band's bottom plane down to the table. Across it, the middle of
    the cells; when they are more than 1 cm narrower than the diameter (one side outside the colour range), one
    radius in from the edge beyond which the image looks like the table around the object rather than the rest of
    the object."""
    import cv2
    r = diameter_m / 2
    camera = -np.asarray(R_cam_table).T @ np.asarray(t_cam_table)
    middle = cells_table.mean(axis=0)
    away = (middle - camera[:2]) / np.linalg.norm(middle - camera[:2])
    side = np.array([-away[1], away[0]])
    from_camera = (cells_table @ away).min() - camera[:2] @ away
    near = camera[:2] @ away + from_camera * camera[2] / (camera[2] - band_m[0])
    low, high = (cells_table @ side).min(), (cells_table @ side).max()
    across = (low + high) / 2
    missing = diameter_m - (high - low)
    if missing > .01:
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

        def colours(points):
            pixels, depth = project(points, k, R_cam_table, t_cam_table)
            u, v = np.round(pixels).astype(int).T
            inside = (depth > .05) & (u >= 0) & (v >= 0) & (u < lab.shape[1]) & (v < lab.shape[0])
            return lab[v[inside], u[inside]]

        angles = np.linspace(0., 2 * math.pi, 72, endpoint=False)
        ring = np.concatenate([middle + radius * np.c_[np.cos(angles), np.sin(angles)] for radius in (2 * r, 3 * r)])
        table = np.median(colours(np.c_[ring, np.zeros(len(ring))]), axis=0)

        def unlike_table(edge, sign):
            a, o, h = np.meshgrid(np.linspace(near, near + diameter_m, 7), edge + sign * np.linspace(.003, missing, 5),
                                  np.linspace(*band_m, 4), indexing='ij')
            points = np.c_[a.reshape(-1, 1) * away + o.reshape(-1, 1) * side, h.ravel()]
            return np.linalg.norm(colours(points) - table, axis=1).mean()
        across = low + r if unlike_table(high, 1) > unlike_table(low, -1) else high - r
    return (near + r) * away + across * side


def table_in_camera(R_base_cam, t_base_cam, table_base):
    """Table frame -> camera optical frame from the camera pose in the base frame
    (``table_sensing.camera_in_base``) and the table in the base frame
    (``object_detection.detect_objects``' ``table_base``)."""
    cx, cy, yaw = table_base['pose_xyyaw']
    c, s = math.cos(yaw), math.sin(yaw)
    R_base_table = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    t_base_table = np.array([cx, cy, table_base['surface_height_m']])
    R_cam_base = np.asarray(R_base_cam).T
    return R_cam_base @ R_base_table, R_cam_base @ (t_base_table - np.asarray(t_base_cam))


def robot_mask(boxes_base, R_base_cam, t_base_cam, k, shape, margin_m=.02):
    """Pixels covered by the robot's geometry boxes (``object_detection.robot_boxes_in_base``),
    each inflated by ``margin_m``."""
    import cv2
    mask = np.zeros(shape[:2], np.uint8)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    for centre, R, half in boxes_base:
        corners = centre + (signs * (half + margin_m)) @ R.T
        p = (corners - t_base_cam) @ R_base_cam
        if np.any(p[:, 2] < .05):
            continue
        pixels = np.stack([k[0, 0] * p[:, 0] / p[:, 2] + k[0, 2], k[1, 1] * p[:, 1] / p[:, 2] + k[1, 2]], axis=1)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixels).astype(np.int32)), 1)
    return mask.astype(bool)
