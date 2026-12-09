"""Live ArUco / AprilTag poses from the ZED head camera's raw left image, with the measured lens calibration.

    .venv/bin/python scripts/zed_tags.py --size-m 0.12
    .venv/bin/python scripts/zed_tags.py --table configs/scenes/wipe_table.yaml

Each frame is undistorted with calibration/config/camera/zed_raw_left_intrinsics_*.json, then the tags are found
and their poses solved by `wiping.table_sensing.MarkerDetector`. Once a second it prints each tag's distance and
position in the camera frame (x right, y down, z forward) and the distance between every pair of tags seen, which
a ruler can check without any robot calibration. http://localhost:8090 shows the camera with the tags drawn.

With --table, all tags seen are fitted together to the board's pose in the camera frame (tags placed with their
printed label side toward the far edge). The live view draws the board's edges and a line 5 cm inside them, and
the printout gives the fit error and how far each tag sits from where the table description puts it.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np

from calibrate_zed import BOARD_FILE, LiveView, ZedLeft, shrink
from hexfellow_deploy.wiping.table_sensing import MarkerDetector, MarkerLayout


def load_intrinsics(path, width, height):
    path = Path(path) if path else sorted(BOARD_FILE.parent.glob("zed_raw_left_intrinsics_*.json"))[-1]
    data = json.loads(path.read_text())
    if (data["width"], data["height"]) != (width, height):
        raise SystemExit(f"{path} is for {data['width']}x{data['height']}, the camera gives {width}x{height}")
    return path, np.array(data["K"]), np.array(data["distortion"])


def layout(table, dictionary, size_m):
    if table:
        return MarkerLayout.from_yaml(table)
    ids = range(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)).bytesList.shape[0])
    return MarkerLayout(dictionary, size_m, {i: np.zeros(2) for i in ids}, (0.0, 0.0))


MARKER_TO_TABLE = np.array([[0., 1, 0], [-1, 0, 0], [0, 0, 1]])   # marker up = table x (far), marker right = -y


def board_pose(found, tags, k):
    """Board pose in the camera frame from every tag corner seen, and the fit's RMS in pixels."""
    objects = np.concatenate([np.r_[tags.centers_table[d["id"]], 0] + tags.object_points() @ MARKER_TO_TABLE.T
                              for d in found])
    images = np.concatenate([d["corners_px"] for d in found])
    ok, rvec, tvec = cv2.solvePnP(objects, images, k, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    projected, _ = cv2.projectPoints(objects, rvec, tvec, k, None)
    return rvec, tvec, float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - images) ** 2, axis=1))))


def draw_board(image, rvec, tvec, k, size_m):
    for inset, color, width in ((0.0, (255, 255, 0), 4), (0.05, (0, 200, 255), 2)):
        half = np.asarray(size_m) / 2 - inset
        outline = np.array([[sx * half[0], sy * half[1], 0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        points, _ = cv2.projectPoints(outline, rvec, tvec, k, None)
        cv2.polylines(image, [points.reshape(-1, 1, 2).astype(np.int32)], True, color, width, cv2.LINE_AA)
    cv2.drawFrameAxes(image, k, None, rvec, tvec, 0.15, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size-m", type=float, help="black square edge of each tag, measured")
    parser.add_argument("--dictionary", default="DICT_APRILTAG_36h11")
    parser.add_argument("--table", help="a table description: its dictionary, tag size and IDs instead")
    parser.add_argument("--intrinsics", help="default: the newest zed_raw_left_intrinsics_*.json")
    parser.add_argument("--device", help="default: the ZED, found by name")
    parser.add_argument("--port", type=int, default=8090)
    a = parser.parse_args()
    if not a.table and not a.size_m:
        parser.error("give --size-m (measured tag size) or --table")
    zed = ZedLeft(a.device, "1080")
    path, k, dist = load_intrinsics(a.intrinsics, zed.width, zed.height)
    maps = cv2.initUndistortRectifyMap(k, dist, None, k, (zed.width, zed.height), cv2.CV_16SC2)
    tags = layout(a.table, a.dictionary, a.size_m)
    find = MarkerDetector(tags)
    live = LiveView(a.port)
    print(f"{tags.dictionary}, {tags.size_m * 1000:.1f} mm tags, intrinsics {path.name}; "
          f"live view on http://localhost:{a.port}; Ctrl-C to stop", flush=True)
    last = 0.0
    while True:
        image = cv2.remap(zed.read(), *maps, cv2.INTER_LINEAR)
        found = sorted(find.detect(image, k), key=lambda d: d["id"])
        board = board_pose(found, tags, k) if a.table and found else None
        find.draw(image, found, k)
        if board:
            draw_board(image, *board[:2], k, tags.nominal_size_m)
        small, _ = shrink(image)
        live.publish(small, "tags " + (" ".join(f"{d['id']}:{np.linalg.norm(d['t_cam_marker']):.2f}m" for d in found)
                                       or "none") + (f"   board fit {board[2]:.1f} px" if board else ""))
        if time.monotonic() - last < 1.0:
            continue
        last = time.monotonic()
        if not found:
            print("no tags", flush=True)
            continue
        for d in found:
            t = d["t_cam_marker"]
            tilt = np.degrees(np.arccos(abs(d["R_cam_marker"][2, 2])))
            print(f"tag {d['id']:3d}: {np.linalg.norm(t):.3f} m away at x {t[0]:+.3f} y {t[1]:+.3f} z {t[2]:+.3f}, "
                  f"tilted {tilt:4.1f} deg, reprojection {d['reprojection_px']:.2f} px", flush=True)
        for d, e in itertools.combinations(found, 2):
            print(f"  tags {d['id']}-{e['id']}: {np.linalg.norm(d['t_cam_marker'] - e['t_cam_marker']) * 1000:.0f} mm "
                  "apart (centres)", flush=True)
        if board:
            rvec, tvec, rms = board
            r = cv2.Rodrigues(rvec)[0]
            print(f"board centre {np.linalg.norm(tvec):.3f} m away, tilted {np.degrees(np.arccos(abs(r[2, 2]))):.1f} deg, "
                  f"fit {rms:.2f} px", flush=True)
            for d in found:
                seen = r.T @ (d["t_cam_marker"] - tvec.ravel())
                off = (seen[:2] - tags.centers_table[d["id"]]) * 1000
                print(f"  tag {d['id']} sits {off[0]:+4.0f} mm far, {off[1]:+4.0f} mm left, {seen[2] * 1000:+4.0f} mm up "
                      "of where the table description puts it", flush=True)


if __name__ == "__main__":
    main()
