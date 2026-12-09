"""Find the green tea bottle, its lime cap alone, or a cube (--size, --hsv for its colour), on the table with the ZED head camera, for the left-hand pick.

    .venv/bin/python scripts/detect_object_zed.py --table runs/sensed_table.yaml --lift-m 0.422 --object bottle

Run right after scripts/sense_table_zed.py with the robot, lift and arms unmoved: the table description it wrote is
in the base frame at that pose (the odometry origin), and so is the output. Opens only the camera (/dev/video*).

Each undistorted frame goes through `wiping.mono_objects.detect_boxes` with the green HSV range: a table cell is the
object's if its points at the bottom and top of the object's opaque green band both image onto green. For an upright
bottle the band is the green body above the clear base and below the clear shoulder, and its centre is the cap's;
for the cap alone it is the whole cap. The largest detection of each frame is kept (for
the bottle, the cap seen past the body can add a smaller one farther away), and the median over frames is written to --out as the cap's top centre (the grasp point) with a confidence:
the fraction of frames with a detection times the median fill. --out's .jpg shows the last frame annotated, and its _mask.jpg the green pixels (GREEN_HSV) in magenta, to check the
thresholds on the real camera.
--image reads one raw frame from a file instead of the camera (offline checks, sim frames).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from calibrate_zed import BOARD_FILE, ZedLeft
from zed_floor_calibration import RobotModel
from zed_tags import load_intrinsics
from hexfellow_deploy.wiping.mono_objects import (GREEN_HSV, MonoParameters, _rectangle, detect_boxes, project,
                                                  table_in_camera)
from hexfellow_deploy.wiping.object_detection import table_to_base

OBJECTS = {
    "bottle": dict(band_m=(0.03, 0.15), cap_top_m=0.215, diameter_m=0.065, min_area_m2=15e-4),
    "cap": dict(band_m=(0.0, 0.018), cap_top_m=0.018, diameter_m=0.03, min_area_m2=3e-4),
}


def cube(size_m):
    return dict(band_m=(0.0, size_m), cap_top_m=size_m, diameter_m=size_m, min_area_m2=.3 * size_m ** 2)


def table_in_base(description):
    """The table description's table, read with the base at the odometry origin."""
    table = description["table"]
    return dict(pose_xyyaw=table["pose_odometry_xyyaw"], size_m=table["size_m"],
                surface_height_m=table["surface_height_m"])


def locate(image_rgb, k, base_camera, table_base, markers, kind, band_m=None, ignore_px=None, spec=None, hsv=GREEN_HSV):
    """Green objects in one undistorted image, largest first: `detect_boxes` dicts plus grasp_base, the cap's top
    centre in the base frame. markers: the table description's markers section."""
    spec = spec or OBJECTS[kind]
    bottom, top = band_m or spec["band_m"]
    params = MonoParameters(foreground_hsv=hsv, min_area_m2=spec["min_area_m2"], max_side_m=3 * spec["diameter_m"],
                            min_fill=.6, plane_step_m=.02)
    R, t = table_in_camera(base_camera[:3, :3], base_camera[:3, 3], table_base)
    found = detect_boxes(image_rgb, k, R, t, table_base["size_m"], top, [m["center_table_m"] for m in markers["corners"]],
                         markers["size_m"], ignore_px=ignore_px, params=params, bottom_m=bottom)
    for f in found:
        f["grasp_base"] = table_to_base((*f["centre_table"][:2], spec["cap_top_m"]), table_base).tolist()
    return sorted(found, key=lambda f: -f["area_m2"])


def draw(image_bgr, k, base_camera, table_base, best):
    R, t = table_in_camera(base_camera[:3, :3], base_camera[:3, 3], table_base)
    outline, _ = project(_rectangle(*np.asarray(table_base["size_m"]) / 2), k, R, t)
    cv2.polylines(image_bgr, [np.round(outline).astype(np.int32)], True, (255, 255, 0), 3)
    if best:
        cv2.polylines(image_bgr, [np.round(best["silhouette_px"]).astype(np.int32)], True, (255, 0, 255), 3)
        grasp = (np.asarray(best["grasp_base"]) - base_camera[:3, 3]) @ base_camera[:3, :3]
        u, v = (k @ grasp)[:2] / grasp[2]
        cv2.drawMarker(image_bgr, (round(u), round(v)), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
    return image_bgr


def mask_overlay(image_bgr, hsv=GREEN_HSV):
    """The image dimmed, with the HSV range's pixels in magenta: checks the thresholds on the real camera."""
    green = cv2.inRange(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV), *map(np.array, hsv)) > 0
    out = image_bgr // 3
    out[green] = (255, 0, 255)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", required=True, help="table description from scripts/sense_table_zed.py")
    parser.add_argument("--lift-m", type=float, required=True, help="the lift position the robot reports now")
    parser.add_argument("--object", choices=[*OBJECTS, "cube"], default="bottle")
    parser.add_argument("--size", type=float, help="cube side, m (--object cube)")
    parser.add_argument("--hsv", type=int, nargs=6, metavar=("H", "S", "V", "H", "S", "V"),
                        help="OpenCV HSV range (H 0-180) of the object's colour; default green")
    parser.add_argument("--band-m", type=float, nargs=2, help="bottom and top of the opaque green band above the table")
    parser.add_argument("--surface-height-m", type=float, help="tape-measured table height, instead of the sensed one")
    parser.add_argument("--extrinsics", help="default: the newest zed_raw_left_floor_extrinsics_*.json")
    parser.add_argument("--intrinsics", help="default: the newest zed_raw_left_intrinsics_*.json")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--out", default="runs/detected_object.yaml")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--image", help="a raw left frame (BGR image file) instead of the camera")
    a = parser.parse_args()
    if (a.object == "cube") != (a.size is not None):
        parser.error("--size goes with --object cube, and is required for it")
    spec = cube(a.size) if a.object == "cube" else OBJECTS[a.object]
    hsv = (tuple(a.hsv[:3]), tuple(a.hsv[3:])) if a.hsv else GREEN_HSV
    path = Path(a.extrinsics) if a.extrinsics else sorted(BOARD_FILE.parent.glob("zed_raw_left_floor_extrinsics_*.json"))[-1]
    base_mount, _ = RobotModel().at(a.lift_m)
    base_camera = base_mount @ np.array(json.loads(path.read_text())["T_mount_from_camera"])
    description = yaml.safe_load(Path(a.table).read_text())
    table = table_in_base(description)
    if a.surface_height_m:
        table["surface_height_m"] = a.surface_height_m

    if a.image:
        still = cv2.imread(a.image)
        size, read = still.shape[1::-1], still.copy
    else:
        zed = ZedLeft(a.device, "1080")
        size, read = (zed.width, zed.height), zed.read
    intrinsics, k, dist = load_intrinsics(a.intrinsics, *size)
    maps = cv2.initUndistortRectifyMap(k, dist, None, k, size, cv2.CV_16SC2)
    end = time.monotonic() + a.seconds
    best, frames = [], 0
    while frames == 0 or not a.image and time.monotonic() < end:
        image = cv2.remap(read(), *maps, cv2.INTER_LINEAR)
        found = locate(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), k, base_camera, table, description["markers"], a.object,
                       a.band_m, spec=spec, hsv=hsv)
        frames += 1
        if found:
            best.append(found[0])
    if not a.image:
        zed.cap.release()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    cv2.imwrite(str(out.with_name(out.stem + "_mask.jpg")), mask_overlay(image, hsv))
    cv2.imwrite(str(out.with_suffix(".jpg")), draw(image, k, base_camera, table, best[-1] if best else None))
    if not best:
        raise SystemExit(f"no {a.object} in {hsv} on the table in {frames} frames; see {out.with_suffix('.jpg')} and "
                         f"{out.with_name(out.stem + '_mask.jpg')}")
    grasp = np.median([b["grasp_base"] for b in best], axis=0)
    spread = np.median([np.linalg.norm(np.asarray(b["grasp_base"][:2]) - grasp[:2]) for b in best])
    fill = float(np.median([b["fill"] for b in best]))
    size_m = np.median([b["size_m"][:2] for b in best], axis=0)
    result = dict(
        object=a.object, grasp_point_odometry_m=[round(float(v), 4) for v in grasp],
        confidence=round(len(best) / frames * fill, 3), frames_seen=len(best), frames=frames, fill=round(fill, 3),
        spread_mm=round(float(spread) * 1000, 1), footprint_m=[round(float(v), 4) for v in size_m],
        expected_diameter_m=spec["diameter_m"], band_m=list(a.band_m or spec["band_m"]),
        object_top_m=spec["cap_top_m"],
        surface_height_m=table["surface_height_m"],
        source=f"ZED head camera, {path.name}, {intrinsics.name}, lift {a.lift_m:.3f} m, table {a.table}")
    Path(a.out).write_text(yaml.safe_dump(result, sort_keys=False))
    print(f"{a.object} grasp point (top centre) at {grasp[0]:.3f} m ahead, {grasp[1]:+.3f} m left, {grasp[2]:.3f} m up; seen in "
          f"{len(best)} of {frames} frames, fill {fill:.2f}, spread {spread * 1000:.1f} mm, footprint "
          f"{size_m[0] * 100:.1f} x {size_m[1] * 100:.1f} cm (expected {spec['diameter_m'] * 100:.1f})")
    print(f"wrote {out}, {out.with_suffix('.jpg')} and {out.with_name(out.stem + '_mask.jpg')}")


if __name__ == "__main__":
    main()
