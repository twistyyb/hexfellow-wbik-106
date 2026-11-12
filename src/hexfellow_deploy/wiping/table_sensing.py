"""Table pose from ArUco/AprilTag markers seen by the head camera.

Pipeline, one camera frame at a time:
  1. detect the corner markers named in the table description;
  2. solvePnP (IPPE_SQUARE) on each marker with the camera intrinsics and the
     marker size -> marker pose in the camera frame;
  3. camera -> base with forward kinematics of the measured joints;
  4. base -> odometry frame with the wheel-odometry pose at the frame's time.
Marker centers are averaged per ID in the odometry frame across frames, and a
table rectangle is fitted to them.

What is assumed known: the marker dictionary, size, IDs and which corner each ID
marks, and how far each marker sits in from the table edges (all from the table
description). What is sensed: the table's pose (x, y, yaw), surface height and,
with three or more markers, its length and width. Simulator truth is never used
here; it is only compared against afterwards.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

# OpenCV optical frame (x right, y down, z forward) from MuJoCo camera frame (x right, y up, -z forward).
MUJOCO_FROM_OPTICAL = np.diag([1., -1., -1.])


def _rotz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


# --------------------------------------------------------------------------- layout
@dataclass
class MarkerLayout:
    dictionary: str
    size_m: float
    centers_table: dict          # id -> (x, y) in the table frame, nominal
    nominal_size_m: tuple        # (depth along table x, width along table y)
    nominal: dict = field(repr=False, default_factory=dict)

    @classmethod
    def from_yaml(cls, path):
        config = yaml.safe_load(Path(path).read_text())
        markers = config['markers']
        centers = {int(c['id']): np.asarray(c['center_table_m'], dtype=float) for c in markers['corners']}
        return cls(markers['dictionary'], float(markers['size_m']), centers,
                   tuple(float(v) for v in config['table']['size_m']), config)

    @property
    def inset_m(self):
        """How far marker centers sit in from the table edges, per table axis (x, y)."""
        half = np.asarray(self.nominal_size_m) / 2
        return half - np.max([np.abs(c) for c in self.centers_table.values()], axis=0)

    def object_points(self):
        """Marker corners in the marker frame, in the order IPPE_SQUARE requires."""
        h = self.size_m / 2
        return np.array([[-h, h, 0.], [h, h, 0.], [h, -h, 0.], [-h, -h, 0.]], dtype=np.float64)


# --------------------------------------------------------------------------- detection
class MarkerDetector:
    def __init__(self, layout: MarkerLayout):
        import cv2
        self.cv2 = cv2
        self.layout = layout
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, layout.dictionary))
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    def detect(self, image_rgb, k):
        """Marker poses in the camera optical frame: list of dicts with id, corners_px,
        R_cam_marker, t_cam_marker and reprojection error in pixels."""
        cv2 = self.cv2
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        k = np.asarray(k, dtype=np.float64)
        object_points = self.layout.object_points()
        for marker_corners, marker_id in zip(corners, ids.ravel()):
            marker_id = int(marker_id)
            if marker_id not in self.layout.centers_table:
                continue
            image_points = marker_corners.reshape(4, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(object_points, image_points, k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            projected, _ = cv2.projectPoints(object_points, rvec, tvec, k, None)
            error = float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - image_points) ** 2, axis=1))))
            out.append(dict(id=marker_id, corners_px=image_points, rvec=rvec.ravel(), tvec=tvec.ravel(),
                            R_cam_marker=cv2.Rodrigues(rvec)[0], t_cam_marker=tvec.ravel(),
                            reprojection_px=error))
        return out

    def draw(self, image_rgb, detections, k):
        cv2 = self.cv2
        if detections:
            cv2.aruco.drawDetectedMarkers(image_rgb, [d['corners_px'].reshape(1, 4, 2).astype(np.float32) for d in detections],
                                          np.array([[d['id']] for d in detections]), borderColor=(0, 255, 0))
            for d in detections:
                cv2.drawFrameAxes(image_rgb, np.asarray(k, dtype=np.float64), None, d['rvec'], d['tvec'],
                                  self.layout.size_m * .75, 2)
        return image_rgb


# --------------------------------------------------------------------------- frames
def camera_in_base(data, camera_name, base_body):
    """Optical camera pose in the base frame, by forward kinematics of the joints.

    The base's own world pose cancels out of this relative transform; only its
    fixed height above the floor is kept, so the result is in a floor-level frame
    under the base (x forward, y left, z up from the floor)."""
    camera = data.camera(camera_name)
    base = data.body(base_body)
    R_base = base.xmat.reshape(3, 3)
    R = R_base.T @ camera.xmat.reshape(3, 3) @ MUJOCO_FROM_OPTICAL
    t = R_base.T @ (camera.xpos - base.xpos)
    t[2] += base.xpos[2]
    return R, t


def markers_in_base(detections, R_base_cam, t_base_cam):
    """Marker centers and normals in the base (floor-level) frame."""
    out = []
    for d in detections:
        center = R_base_cam @ d['t_cam_marker'] + t_base_cam
        normal = R_base_cam @ d['R_cam_marker'][:, 2]
        distance = float(np.linalg.norm(d['t_cam_marker']))
        out.append(dict(id=d['id'], center_base=center.tolist(), normal_base=normal.tolist(),
                        distance_m=distance, reprojection_px=d['reprojection_px']))
    return out


def base_to_odometry(point_base, odom_xyyaw):
    x, y, yaw = odom_xyyaw
    return _rotz(yaw) @ np.asarray(point_base, dtype=float) + np.array([x, y, 0.])


# --------------------------------------------------------------------------- estimation
class TableEstimator:
    """Fuses marker sightings in the odometry frame and fits the table rectangle."""

    # Sightings beyond 1.8 m see the far markers at a grazing angle: in sim their
    # PnP centres scatter by 30-70 mm RMS (and some flip), against about 10 mm
    # nearer in, and they pulled the fused pose off by up to 30 mm and 1 deg.
    def __init__(self, layout: MarkerLayout, min_normal_z=.9, max_distance_m=1.8):
        self.layout = layout
        self.min_normal_z, self.max_distance_m = min_normal_z, max_distance_m
        self.sums = {}            # id -> [sum of weighted centers (3), sum of weights, count]
        self.frames = 0
        self.rejected = 0

    def add(self, markers_base, odom_xyyaw):
        """markers_base: from markers_in_base(); odom_xyyaw: odometry at the image's time."""
        self.frames += 1
        seen = []
        for m in markers_base:
            normal = _rotz(odom_xyyaw[2]) @ np.asarray(m['normal_base'])
            if normal[2] < self.min_normal_z or m['distance_m'] > self.max_distance_m:
                self.rejected += 1      # flipped PnP solution or too far to trust
                continue
            center = base_to_odometry(m['center_base'], odom_xyyaw)
            weight = 1. / max(m['distance_m'], .3) ** 2     # nearer sightings count more
            entry = self.sums.setdefault(m['id'], [np.zeros(3), 0., 0])
            entry[0] += weight * center
            entry[1] += weight
            entry[2] += 1
            seen.append(m['id'])
        return seen

    def marker_centers(self):
        return {i: s[0] / s[1] for i, s in self.sums.items() if s[1] > 0}

    def estimate(self):
        """Table description in the odometry frame, or None with fewer than two markers."""
        centers = self.marker_centers()
        ids = sorted(centers)
        if len(ids) < 2:
            return None
        nominal = np.array([self.layout.centers_table[i] for i in ids])
        sensed = np.array([centers[i][:2] for i in ids])
        size = np.array(self.layout.nominal_size_m, dtype=float)
        size_sensed = [False, False]
        # Size from the spacing of sensed markers along each table axis, plus the known insets.
        for axis in (0, 1):
            spans = []
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    da, db = nominal[a], nominal[b]
                    if abs(da[1 - axis] - db[1 - axis]) < 1e-6 and abs(da[axis] - db[axis]) > 1e-6:
                        spans.append(np.linalg.norm(sensed[a] - sensed[b]))
            if spans:
                size[axis] = float(np.mean(spans)) + 2 * self.layout.inset_m[axis]
                size_sensed[axis] = True
        # Marker positions in a table frame scaled to the sensed size, then a 2D rigid fit.
        scale = (size / 2 - self.layout.inset_m) / (np.asarray(self.layout.nominal_size_m) / 2 - self.layout.inset_m)
        model = nominal * scale
        model_mean, sensed_mean = model.mean(0), sensed.mean(0)
        H = (model - model_mean).T @ (sensed - sensed_mean)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        t = sensed_mean - R @ model_mean
        yaw = float(math.atan2(R[1, 0], R[0, 0]))
        residual = float(np.sqrt(np.mean(np.sum((model @ R.T + t - sensed) ** 2, axis=1))))
        height = float(np.mean([centers[i][2] for i in ids]))
        half = size / 2
        corners = [(t + R @ np.array([sx * half[0], sy * half[1]])).tolist()
                   for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        return dict(pose_odometry_xyyaw=[float(t[0]), float(t[1]), yaw], size_m=size.tolist(),
                    size_sensed=size_sensed, surface_height_m=height, corners_odometry=corners,
                    markers_used=ids, fit_residual_m=residual, frames=self.frames,
                    sightings={i: int(self.sums[i][2]) for i in ids})


def write_table_description(estimate, layout: MarkerLayout, path, source='head camera ArUco'):
    """The sensed estimate in the shared table-description schema (configs/scenes/wipe_table.yaml)."""
    config = dict(schema_version=layout.nominal.get('schema_version', 1),
                  sensed=dict(source=source, markers_used=estimate['markers_used'],
                              size_sensed=estimate['size_sensed'], fit_residual_m=estimate['fit_residual_m'],
                              corners_odometry_m=estimate['corners_odometry'], frames=estimate['frames']),
                  table=dict(size_m=estimate['size_m'], surface_height_m=estimate['surface_height_m'],
                             pose_odometry_xyyaw=estimate['pose_odometry_xyyaw']),
                  markers=layout.nominal['markers'])
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False))


def compare_to_truth(estimate, truth_yaml):
    """Errors against the simulated table (evaluation only)."""
    truth = yaml.safe_load(Path(truth_yaml).read_text())['table']
    tx, ty, tyaw = truth['pose_odometry_xyyaw']
    ex, ey, eyaw = estimate['pose_odometry_xyyaw']
    yaw_error = (eyaw - tyaw + math.pi) % (2 * math.pi) - math.pi
    return dict(position_mm=1000 * math.hypot(ex - tx, ey - ty), yaw_deg=math.degrees(yaw_error),
                height_mm=1000 * (estimate['surface_height_m'] - truth['surface_height_m']),
                size_mm=[1000 * (a - b) for a, b in zip(estimate['size_m'], truth['size_m'])])
