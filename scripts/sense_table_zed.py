"""Sense the table from the real ZED head camera and write a table description for the wipe path and IK.

    .venv/bin/python scripts/sense_table_zed.py --table configs/scenes/whiteboard.yaml --lift-m 0.422

Averages a few seconds of undistorted frames, puts each tag in the base frame through the lift's forward
kinematics and the floor-fitted camera extrinsic (calibration/config/camera/zed_raw_left_floor_extrinsics_*.json),
and fits the table with `wiping.table_sensing.TableEstimator`. The robot must stay still while it runs; the base pose
at startup is the odometry origin. The height is corrected by the extrinsic's measured table_height_offset_m unless
--height-offset-m says otherwise. Writes the shared table-description schema (configs/scenes/wipe_table.yaml).
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np

from calibrate_zed import BOARD_FILE, ZedLeft
from zed_floor_calibration import RobotModel
from zed_tags import load_intrinsics
from hexfellow_deploy.wiping.table_sensing import (MarkerDetector, MarkerLayout, TableEstimator, markers_in_base,
                                                   write_table_description)
from tool_log import tool_session


def consistent_tags(frames, layout_xy, tolerance_m=.08):
    """The largest set of tag ids whose median spacing matches the table description; other sightings are
    dropped, e.g. the same ids printed on boxes elsewhere in view."""
    seen = {}
    for frame in frames:
        for m in frame:
            seen.setdefault(m['id'], []).append(m['center_base'][:2])
    centre = {i: np.median(v, axis=0) for i, v in seen.items() if i in layout_xy}
    def error(ids):
        return max(abs(np.linalg.norm(centre[a] - centre[b]) - np.linalg.norm(layout_xy[a] - layout_xy[b]))
                   for a, b in itertools.combinations(ids, 2))
    for size in range(len(centre), 1, -1):
        fits = [ids for ids in itertools.combinations(sorted(centre), size) if error(ids) < tolerance_m]
        if fits:
            return set(min(fits, key=error)), sorted(centre)
    return set(), sorted(centre)


def extrinsics_file(path=None):
    return Path(path) if path else sorted(BOARD_FILE.parent.glob("zed_raw_left_floor_extrinsics_*.json"))[-1]


def save_evidence(folder, raw_frames, image, found, k, find, meta):
    """What the camera saw, for figures later: the last undistorted frame with and without the tag overlay,
    and every tag detection of the capture (pixel corners, camera-frame pose, base-frame centre)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / 'frame.jpg'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    overlay = find.draw(image.copy(), found, k)
    cv2.imwrite(str(folder / 'frame_tags.jpg'), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (folder / 'detections.json').write_text(json.dumps(dict(**meta, intrinsics_k=np.asarray(k).tolist(), frames=raw_frames)))


def sense(table_path, lift_m, extrinsics_path, seconds, device, evidence_dir=None):
    """Table estimate in the base frame (odometry origin = the base now), before any height offset.
    With evidence_dir, also saves the frame and every tag detection there."""
    base_mount, _ = RobotModel().at(lift_m)
    base_camera = base_mount @ np.array(json.loads(Path(extrinsics_path).read_text())["T_mount_from_camera"])
    layout = MarkerLayout.from_yaml(table_path)
    find, table = MarkerDetector(layout), TableEstimator(layout)
    zed = ZedLeft(device, "1080")
    _, k, dist = load_intrinsics(None, zed.width, zed.height)
    maps = cv2.initUndistortRectifyMap(k, dist, None, k, (zed.width, zed.height), cv2.CV_16SC2)
    end = time.monotonic() + seconds
    frames, raw_frames, start = [], [], time.monotonic()
    while time.monotonic() < end:
        image = cv2.remap(zed.read(), *maps, cv2.INTER_LINEAR)
        found = find.detect(image, k)
        frames.append(markers_in_base(found, base_camera[:3, :3], base_camera[:3, 3]))
        raw_frames.append(dict(t_s=round(time.monotonic() - start, 3), tags=[
            dict(frame_tag, corners_px=np.round(d['corners_px'], 2).tolist(), t_cam_marker=np.round(d['t_cam_marker'], 5).tolist())
            for frame_tag, d in zip(frames[-1], found)]))
    zed.cap.release()
    layout_xy = {m["id"]: np.array(m["center_table_m"]) for m in layout.nominal["markers"]["corners"]}
    keep, seen = consistent_tags(frames, layout_xy)
    if set(seen) - keep:
        print(f"ignoring tags {sorted(set(seen) - keep)}: their spacing doesn't match the table description")
    for frame in frames:
        table.add([m for m in frame if m["id"] in keep], [0.0, 0.0, 0.0])
    estimate = table.estimate()
    if evidence_dir:
        save_evidence(evidence_dir, raw_frames, image, found, k, find, dict(
            lift_m=lift_m, extrinsics=Path(extrinsics_path).name, kept_ids=sorted(keep), seen_ids=seen,
            rejected_sightings=table.rejected, T_base_camera=base_camera.tolist(),
            fit_residual_m=None if estimate is None else float(estimate['fit_residual_m'])))
    if estimate is None:
        raise SystemExit(f"fewer than two tags seen ({table.frames} frames, {table.rejected} sightings rejected as "
                         "too far or tilted); check the live view with scripts/zed_tags.py")
    if estimate["fit_residual_m"] > .05:
        raise SystemExit(f"tags fit the table description only to {estimate['fit_residual_m'] * 1000:.0f} mm; "
                         "check the tags and the layout (scripts/zed_tags.py)")
    return estimate, layout, base_camera, table.rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", required=True, help="table description with the tag layout")
    parser.add_argument("--lift-m", type=float, required=True, help="the lift position the robot reports now")
    parser.add_argument("--extrinsics", help="default: the newest zed_raw_left_floor_extrinsics_*.json")
    parser.add_argument("--height-offset-m", type=float, help="added to the sensed height; default: the extrinsic's")
    parser.add_argument("--fixed-height", action="store_true", help="use the height in the --table file, not the camera's reading")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--out", default="runs/sensed_table.yaml")
    parser.add_argument("--device", help="default: the ZED, found by name")
    a = parser.parse_args()
    path = extrinsics_file(a.extrinsics)
    offset = a.height_offset_m if a.height_offset_m is not None else json.loads(path.read_text())["table_height_offset_m"]
    evidence = Path(a.out).with_name(Path(a.out).stem + '_evidence')
    estimate, layout, base_camera, rejected = sense(a.table, a.lift_m, path, a.seconds, a.device, evidence)
    raw = estimate["surface_height_m"]
    if a.fixed_height:
        import yaml
        offset = float(yaml.safe_load(Path(a.table).read_text())["table"]["surface_height_m"]) - raw
    estimate["surface_height_m"] = raw + offset
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_table_description(estimate, layout, a.out,
                            source=f"ZED head camera, {path.name}, lift {a.lift_m:.3f} m, height offset {offset:+.3f} m" + (" (fixed height from the table file)" if a.fixed_height else ""))
    x, y, yaw = estimate["pose_odometry_xyyaw"]
    print(f"camera {base_camera[2, 3]:.3f} m above the floor at lift {a.lift_m:.3f} m ({path.name})")
    print(f"tags {estimate['markers_used']}, sightings {estimate['sightings']}, {rejected} rejected, "
          f"fit residual {estimate['fit_residual_m'] * 1000:.0f} mm")
    print(f"table centre {x:.3f} m ahead, {y:+.3f} m left, yaw {np.degrees(yaw):+.1f} deg; size {estimate['size_m']} "
          f"(sensed {estimate['size_sensed']})")
    print(f"surface height {raw:.3f} m sensed, {estimate['surface_height_m']:.3f} m after the {offset:+.3f} m offset")
    print(f"wrote {a.out} and the camera evidence in {evidence}/")


if __name__ == "__main__":
    with tool_session("sense_table"):
        main()
