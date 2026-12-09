"""Correct the ZED head camera's height, pitch and roll on the robot from one AprilTag laid flat on the floor.

    .venv/bin/python scripts/zed_floor_calibration.py capture runs/zed_floor --lift-m 0.365
    .venv/bin/python scripts/zed_floor_calibration.py fit runs/zed_floor

`capture` averages the tag's corners over a few seconds of undistorted ZED frames and saves one sample. Move the
tag between captures (near and far, left and right, 4-5 spots); the robot and lift must not move. `fit` finds the
camera height, pitch and roll that put every sample flat on the floor (z = 0 in the base frame), together with each
sample's position, by minimising the corners' pixel error. Forward, sideways and yaw stay those of the ZED optical
frame in the robot model (the sim's camera), which the floor cannot see. The result is written as a new T_mount_from_camera.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from calibrate_zed import BOARD_FILE, ZedLeft
from zed_tags import load_intrinsics
from hexfellow_deploy.robot.joints import BASE
from hexfellow_deploy.sim.scene import build_scene
from hexfellow_deploy.sim.scene_config import load_scene
from hexfellow_deploy.wiping.table_sensing import MarkerDetector, MarkerLayout, camera_in_base
from tool_log import tool_session

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "configs/scenes/apple_on_table.yaml"
LIFT_JOINT, MOUNT = "maver_x4_asm_URDF_joint_1", "maver_x4_asm_URDF_link_1"


class RobotModel:
    """Base-frame poses of the lift carriage and of the model's ZED optical frame at a lift position."""
    def __init__(self):
        scene = build_scene(load_scene(SCENE), Path(tempfile.mkdtemp()) / "plant.xml")
        self.model, self.data = scene.model, scene.data

    def at(self, lift_m):
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.model.joint(LIFT_JOINT).qposadr[0]] = lift_m
        mujoco.mj_forward(self.model, self.data)
        base, mount = self.data.body(BASE), self.data.body(MOUNT)
        r_base = base.xmat.reshape(3, 3)
        base_mount = np.eye(4)
        base_mount[:3, :3] = r_base.T @ mount.xmat.reshape(3, 3)
        base_mount[:3, 3] = r_base.T @ (mount.xpos - base.xpos) + [0, 0, base.xpos[2]]
        base_camera = np.eye(4)
        base_camera[:3, :3], base_camera[:3, 3] = camera_in_base(self.data, "policy_rgb", BASE)
        return base_mount, base_camera


def tag_layout(tag_id, size_m):
    return MarkerLayout("DICT_APRILTAG_36h11", size_m, {tag_id: np.zeros(2)}, (0.0, 0.0))


def capture(out, lift_m, tag_id, size_m, seconds, device):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    zed = ZedLeft(device, "1080")
    intrinsics, k, dist = load_intrinsics(None, zed.width, zed.height)
    maps = cv2.initUndistortRectifyMap(k, dist, None, k, (zed.width, zed.height), cv2.CV_16SC2)
    find = MarkerDetector(tag_layout(tag_id, size_m))
    corners, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        found = find.detect(cv2.remap(zed.read(), *maps, cv2.INTER_LINEAR), k)
        corners += [d["corners_px"] for d in found]
    zed.cap.release()
    if len(corners) < 10:
        raise SystemExit(f"tag {tag_id} seen in only {len(corners)} frames; check it is in view and flat")
    corners = np.array(corners)
    name = out / f"sample_{len(list(out.glob('sample_*.json'))) + 1:02d}.json"
    name.write_text(json.dumps(dict(
        tag_id=tag_id, size_m=size_m, lift_m=lift_m, frames=len(corners), corners_px=corners.mean(0).tolist(),
        corner_std_px=float(corners.std(0).mean()), K=k.tolist(), intrinsics=intrinsics.name,
        time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    robot = RobotModel()
    _, base_camera = robot.at(lift_m)
    ok, rvec, tvec = cv2.solvePnP(tag_layout(tag_id, size_m).object_points(), corners.mean(0), k, None,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    centre = base_camera[:3, :3] @ tvec.ravel() + base_camera[:3, 3]
    print(f"{name.name}: {len(corners)} frames, corner jitter {corners.std(0).mean():.2f} px; with the model's "
          f"camera the tag is {centre[0]:.2f} m ahead, {centre[1]:+.2f} m left, {centre[2] * 1000:+.0f} mm up")


def correct(base_camera, p):
    """Camera pose after a roll and pitch about the base's x and y axes and a height change."""
    fixed = np.eye(4)
    fixed[:3, :3] = Rotation.from_euler("xy", p[:2]).as_matrix() @ base_camera[:3, :3]
    fixed[:3, 3] = base_camera[:3, 3] + [0, 0, p[2]]
    return fixed


def floor_corners(size_m, x, y, yaw):
    h = size_m / 2
    corners = np.array([[-h, h, 0.], [h, h, 0.], [h, -h, 0.], [-h, -h, 0.]])
    return corners @ Rotation.from_euler("z", yaw).as_matrix().T + [x, y, 0]


def project(k, base_camera, points):
    camera = (points - base_camera[:3, 3]) @ base_camera[:3, :3]
    pixels = camera @ np.asarray(k).T
    return pixels[:, :2] / pixels[:, 2:]


def fit(folder, out):
    samples = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("sample_*.json"))]
    if len(samples) < 3:
        raise SystemExit(f"{len(samples)} samples in {folder}; capture at least 3 spots, near and far, left and right")
    robot = RobotModel()
    poses = [robot.at(s["lift_m"]) for s in samples]
    start = []
    for s, (_, base_camera) in zip(samples, poses):
        ok, rvec, tvec = cv2.solvePnP(tag_layout(s["tag_id"], s["size_m"]).object_points(), np.array(s["corners_px"]),
                                      np.array(s["K"]), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        r = base_camera[:3, :3] @ cv2.Rodrigues(rvec)[0]
        t = base_camera[:3, :3] @ tvec.ravel() + base_camera[:3, 3]
        start += [t[0], t[1], np.arctan2(r[1, 0], r[0, 0])]

    def residuals(p):
        out = []
        for i, (s, (_, base_camera)) in enumerate(zip(samples, poses)):
            seen = project(s["K"], correct(base_camera, p[:3]), floor_corners(s["size_m"], *p[3 + 3 * i:6 + 3 * i]))
            out.append((seen - np.array(s["corners_px"])).ravel())
        return np.concatenate(out)

    before = residuals(np.r_[0, 0, 0, start]).reshape(-1, 4, 2)
    result = least_squares(residuals, np.r_[0, 0, 0, start])
    after = result.fun.reshape(-1, 4, 2)
    j = result.jac
    sd = np.sqrt(np.diag(np.linalg.pinv(j.T @ j)) * (result.fun @ result.fun) / max(len(result.fun) - len(result.x), 1))
    roll, pitch, dz = result.x[:3]
    base_mount, base_camera = poses[0]
    mount_camera = np.linalg.inv(base_mount) @ correct(base_camera, result.x[:3])
    print(f"{len(samples)} samples; corner error {np.sqrt((before ** 2).sum(-1).mean()):.1f} px with the model's "
          f"camera, {np.sqrt((after ** 2).sum(-1).mean()):.2f} px after")
    print(f"correction: roll {np.degrees(roll):+.2f} ± {np.degrees(sd[0]):.2f} deg, pitch {np.degrees(pitch):+.2f} ± "
          f"{np.degrees(sd[1]):.2f} deg, height {dz * 1000:+.1f} ± {sd[2] * 1000:.1f} mm")
    for i, s in enumerate(samples):
        x, y, _ = result.x[3 + 3 * i:6 + 3 * i]
        print(f"  sample {i + 1}: tag at {x:.2f} m ahead, {y:+.2f} m left, lift {s['lift_m']:.3f} m, "
              f"{np.sqrt((after[i] ** 2).sum(-1).mean()):.2f} px")
    camera = correct(base_camera, result.x[:3])
    print(f"camera at lift {samples[0]['lift_m']:.3f} m: {camera[2, 3]:.3f} m above the floor, pitched "
          f"{np.degrees(np.arcsin(-camera[2, 2])):.1f} deg down")
    out = Path(out or BOARD_FILE.parent / f"zed_raw_left_floor_extrinsics_{time.strftime('%Y%m%d')}.json")
    out.write_text(json.dumps(dict(
        T_mount_from_camera=mount_camera.tolist(), mount_frame=MOUNT, base_frame="maver_x4_asm_maver_x4_base_link",
        camera_frame=f"raw LEFT optical, undistorted with {samples[0]['intrinsics']}; x right, y down, z forward",
        method="robot model ZED optical frame with roll, pitch and height refitted to a floor AprilTag; forward, "
               "sideways and yaw from the model",
        correction=dict(roll_deg=np.degrees(roll), pitch_deg=np.degrees(pitch), height_mm=dz * 1000,
                        std=dict(roll_deg=np.degrees(sd[0]), pitch_deg=np.degrees(sd[1]), height_mm=sd[2] * 1000)),
        rms_px=dict(model=float(np.sqrt((before ** 2).sum(-1).mean())),
                    fitted=float(np.sqrt((after ** 2).sum(-1).mean()))),
        samples=[dict(file=p.name, lift_m=s["lift_m"], tag_xy_yaw=result.x[3 + 3 * i:6 + 3 * i].tolist())
                 for i, (p, s) in enumerate(zip(sorted(Path(folder).glob("sample_*.json")), samples))],
        calibration_accepted=False, date=time.strftime("%Y-%m-%d")), indent=1))
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("capture")
    p.add_argument("out")
    p.add_argument("--lift-m", type=float, required=True, help="the lift position the robot reports")
    p.add_argument("--tag-id", type=int, default=0)
    p.add_argument("--size-m", type=float, default=0.14, help="black square edge, measured")
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--device", default="/dev/video0")
    p = sub.add_parser("fit")
    p.add_argument("folder")
    p.add_argument("--out")
    a = parser.parse_args()
    if a.command == "capture":
        capture(a.out, a.lift_m, a.tag_id, a.size_m, a.seconds, a.device)
    else:
        fit(a.folder, a.out)


if __name__ == "__main__":
    with tool_session("zed_floor_calibration"):
        main()
