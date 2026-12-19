"""Box and table pose from ArUco tags in the simulated head camera.

The camera renders in its own process (python -m hexfellow_deploy.box.sensing), so its OpenGL context never
meets the viewer's. Each request is one joint state; each answer is the table tags and the box pose in the
robot's base frame. Only the rendered image, the calibration and the joint encoders are used.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from ..wiping.table_sensing import (MarkerDetector, MarkerLayout, TableEstimator, base_to_odometry, camera_in_base,
                                    markers_in_base)
from .scene import tag_poses

RENDER_SCALE = 3.0      # the ZED's native 1920x1080
EXPOSURE = 0.5          # keeps the white tag borders unclipped
MAX_REPROJECTION_PX = 2.0
MAX_TILT_RAD = math.radians(10)


class BoxDetector:
    """One box pose from the corners of every box tag in view."""

    def __init__(self, box):
        half = box["tag_size_m"] / 2
        square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
        self.corners = {tag: center + square @ rotation.T for tag, (center, rotation) in tag_poses(box).items()}

    def detect(self, corners, ids, k, R_base_cam, t_base_cam):
        import cv2
        seen = [(int(i), c.reshape(4, 2)) for c, i in zip(corners, ids.ravel()) if int(i) in self.corners]
        if len(seen) < 2:
            return None
        model = np.concatenate([self.corners[i] for i, _ in seen])
        image = np.concatenate([c for _, c in seen]).astype(float)
        # One visible face is a plane, which has two possible poses; a box at rest has a vertical edge.
        flat = np.linalg.matrix_rank(model - model.mean(0), tol=1e-6) < 3
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(model, image, k, None,
                                                 flags=cv2.SOLVEPNP_IPPE if flat else cv2.SOLVEPNP_SQPNP)
        best = None
        for rvec, tvec in zip(rvecs, tvecs):
            rvec, tvec = cv2.solvePnPRefineLM(model, image, k, None, rvec, tvec)
            rotation = R_base_cam @ cv2.Rodrigues(rvec)[0]
            tilt = math.acos(np.clip(rotation[2, 2], -1, 1))
            projected = cv2.projectPoints(model, rvec, tvec, k, None)[0].reshape(-1, 2)
            error = float(np.sqrt(np.mean(np.sum((projected - image) ** 2, axis=1))))
            if error < MAX_REPROJECTION_PX and tilt < MAX_TILT_RAD and (best is None or error < best["reprojection_px"]):
                best = dict(center_base=(R_base_cam @ tvec.ravel() + t_base_cam).tolist(), reprojection_px=error,
                            yaw_base=math.atan2(rotation[1, 0], rotation[0, 0]), tags=sorted(i for i, _ in seen))
        return best


class HeadCamera:
    """Parent side: ``sense(qpos)`` returns {table: [...], box: {...} or None} for that joint state."""

    def __init__(self, scene, config_path):
        config = dict(model=str(scene.xml_path), k=np.asarray(scene.camera_k).tolist(), size=scene.camera_size_wh,
                      raw_size=scene.camera_raw_size_wh, description=str(config_path))
        src = str(Path(__file__).resolve().parents[2])
        self.process = subprocess.Popen(
            [str(Path(sys.prefix) / "bin/python"), "-m", "hexfellow_deploy.box.sensing", json.dumps(config)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=dict(os.environ, PYTHONPATH=src))

    def sense(self, qpos, picture=None):
        self.process.stdin.write(json.dumps(dict(qpos=list(map(float, qpos)), picture=picture and str(picture))) + "\n")
        self.process.stdin.flush()
        for line in self.process.stdout:
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError("The head camera process stopped")

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=5)


class WorkspaceEstimate:
    """Averages the table and box poses in the odometry frame over several frames."""

    def __init__(self, config_path):
        self.table = TableEstimator(MarkerLayout.from_yaml(config_path))
        self.boxes = []

    def add(self, sensed, odometry):
        self.table.add(sensed["table"], odometry)
        if sensed["box"] is not None:
            center = base_to_odometry(sensed["box"]["center_base"], odometry)
            yaw = sensed["box"]["yaw_base"] + odometry[2]
            self.boxes.append([*center, *(np.cos(4 * yaw), np.sin(4 * yaw))])    # a cube looks the same every 90 deg

    def box(self):
        """(x, y, z, yaw) with yaw within 45 deg of the odometry x axis, or None."""
        if not self.boxes:
            return None
        x, y, z, c, s = np.mean(self.boxes, axis=0)
        return np.array([x, y, z, math.atan2(s, c) / 4])


def main():
    import cv2
    import glfw
    import mujoco
    from ..robot.joints import BASE
    from ..sim.head_camera_window import PolicyCameraRenderer

    config = json.loads(sys.argv[1])
    description = yaml.safe_load(Path(config["description"]).read_text())
    glfw.init()
    glfw.window_hint(glfw.VISIBLE, 0)
    window = glfw.create_window(64, 64, "head camera", None, None)
    glfw.make_context_current(window)
    camera = PolicyCameraRenderer(mujoco.MjModel.from_xml_path(config["model"]), config["k"], config["size"],
                                  config["raw_size"], scale=RENDER_SCALE, exposure=EXPOSURE)
    table, box = MarkerDetector(MarkerLayout.from_yaml(config["description"])), BoxDetector(description["box"])
    for line in sys.stdin:
        request = json.loads(line)
        image = np.ascontiguousarray(camera.render(request["qpos"]))
        R, t = camera_in_base(camera.data, "policy_rgb", BASE)
        corners, ids, _ = table.detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
        answer = dict(table=markers_in_base(table.detect(image, camera.k), R, t),
                      box=None if ids is None else box.detect(corners, ids, camera.k, R, t))
        if request["picture"]:
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(image, corners, ids)
            cv2.imwrite(request["picture"], cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
