"""Find the grey printed tube (the demo object, closed end up), the green tea bottle, its lime cap alone, or a cube (--size, --hsv), on the table with the ZED head camera, for the left-hand pick.

    .venv/bin/python scripts/detect_object_zed.py --table runs/sensed_table.yaml --lift-m 0.422 --surface-height-m 0.739

Run right after scripts/sense_table_zed.py with the robot, lift and arms unmoved: the table description it wrote is
in the base frame at that pose (the odometry origin), and so is the output. Opens only the camera (/dev/video*).

Each undistorted frame goes through `wiping.mono_objects.detect_boxes` with the object's HSV range (grey for the tube, green
otherwise): a table cell is the object's if its points at the bottom and top of the object's band both image onto
that colour. For the tube, stood upside down (closed end up: its open inside is darker and bluer), the band is the lower two thirds of its wall (the lit top face is brighter); for an upright
bottle the band is the green body above the clear base and below the clear shoulder, and its centre is the cap's;
for the cap alone it is the whole cap. The largest detection of each frame is kept (for
the bottle, the cap seen past the body can add a smaller one farther away), and the median over frames is written to --out as the cap's top centre (the grasp point) with a confidence:
the fraction of frames with a detection times the median fill. --out's .jpg shows the last frame annotated, and its _mask.jpg the pixels in the HSV range in magenta, to check the
thresholds on the real camera.
--image reads one raw frame from a file instead of the camera (offline checks, sim frames).
"""
import argparse
import json
import math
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
from tool_log import tool_session

GREY_HSV = ((0, 0, 15), (180, 65, 150))   # tube wall S 7-47 (the shaded side reaches 47, 2026-12-09), V 65-135; wood table S >= 57 but V >= 150; paper V >= 150
OBJECTS = {
    "tube": dict(band_m=(0.005, 0.06), cap_top_m=0.09, diameter_m=0.06, min_area_m2=12e-4, hsv=GREY_HSV),
    "bottle": dict(band_m=(0.03, 0.15), cap_top_m=0.215, diameter_m=0.065, min_area_m2=15e-4),
    "cap": dict(band_m=(0.0, 0.018), cap_top_m=0.018, diameter_m=0.03, min_area_m2=3e-4),
}


def cube(size_m):
    return dict(band_m=(0.0, size_m), cap_top_m=size_m, diameter_m=size_m, min_area_m2=.3 * size_m ** 2)


def tube(diameter_m, height_m):
    return dict(OBJECTS["tube"], band_m=(0.005, 2 * height_m / 3), cap_top_m=height_m, diameter_m=diameter_m,
                min_area_m2=.35 * diameter_m ** 2)


def table_in_base(description):
    """The table description's table, read with the base at the odometry origin."""
    table = description["table"]
    return dict(pose_xyyaw=table["pose_odometry_xyyaw"], size_m=table["size_m"],
                surface_height_m=table["surface_height_m"])


def locate(image_rgb, k, base_camera, table_base, markers, kind, band_m=None, ignore_px=None, spec=None, hsv=None):
    """Green objects in one undistorted image, largest first: `detect_boxes` dicts plus grasp_base, the cap's top
    centre in the base frame. markers: the table description's markers section."""
    spec = spec or OBJECTS[kind]
    hsv = hsv or spec.get("hsv", GREEN_HSV)
    bottom, top = band_m or spec["band_m"]
    params = MonoParameters(foreground_hsv=hsv, min_area_m2=spec["min_area_m2"], max_side_m=3 * spec["diameter_m"],
                            min_fill=.6, plane_step_m=.02)
    R, t = table_in_camera(base_camera[:3, :3], base_camera[:3, 3], table_base)
    found = detect_boxes(image_rgb, k, R, t, table_base["size_m"], top, [m["center_table_m"] for m in markers["corners"]],
                         markers["size_m"], ignore_px=ignore_px, params=params, bottom_m=bottom)
    for f in found:
        f["grasp_base"] = table_to_base((*f["centre_table"][:2], spec["cap_top_m"]), table_base).tolist()
        fit = fit_cylinder(image_rgb, k, R, t, f["centre_table"][:2], spec, hsv)
        if fit and fit[3] >= FIT_MIN_IOU:
            f["fit"] = dict(radius_m=fit[2], iou=fit[3])
            f["grasp_base"] = table_to_base((fit[0], fit[1], spec["cap_top_m"]), table_base).tolist()
    return sorted(found, key=lambda f: -f["area_m2"])


FIT_MIN_IOU = .75


def fit_cylinder(image_rgb, k, R, t, centre_xy, spec, hsv, radii_m=None, span_m=.07):
    """Fit an upright cylinder to the object's grey silhouette: search its axis position (table frame) and radius for the
    projected outline (bottom and top circles, hull) that best overlaps the filled mask. Uses the whole outline, so a dark or
    blown-out part of the wall cannot pull the centre sideways (the box method lost the shaded side of the tube and read
    2 cm left). Returns (x, y, radius_m, iou) or None. Positions are the axis in the table frame."""
    height = spec["cap_top_m"]
    radii = radii_m or [spec["diameter_m"] / 2 * f for f in (.85, .95, 1.05, 1.15, 1.3)]
    cx, cy = centre_xy
    pix, _ = project(np.array([[cx, cy, 0.], [cx, cy, height]]), k, R, t)
    reach = int(max(60, 1.8 * np.linalg.norm(pix[0] - pix[1]) + 90))
    u0, v0 = np.round(pix.mean(axis=0)).astype(int) - reach
    h, w = image_rgb.shape[:2]
    u0, v0 = max(u0, 0), max(v0, 0)
    u1, v1 = min(u0 + 2 * reach, w), min(v0 + 2 * reach, h)
    crop = image_rgb[v0:v1, u0:u1]
    mask = (cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV), np.array(hsv[0]), np.array(hsv[1])) > 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels = cv2.connectedComponents(mask)
    seed = np.round(pix.mean(axis=0)).astype(int) - [u0, v0]
    if count < 2 or not (0 <= seed[0] < mask.shape[1] and 0 <= seed[1] < mask.shape[0]):
        return None
    near = [labels[min(max(seed[1] + dy, 0), mask.shape[0] - 1), min(max(seed[0] + dx, 0), mask.shape[1] - 1)]
            for dy in range(-25, 26, 5) for dx in range(-25, 26, 5)]
    near = [n for n in near if n > 0]
    if not near:
        return None
    blob = (labels == np.bincount(near).argmax()).astype(np.uint8)
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(blob)
    cv2.drawContours(filled, contours, -1, 1, -1)
    angles = np.linspace(0, 2 * math.pi, 28, endpoint=False)

    def iou(x, y, r):
        ring = np.c_[x + r * np.cos(angles), y + r * np.sin(angles)]
        pts = np.vstack([np.c_[ring, np.zeros(len(ring))], np.c_[ring, np.full(len(ring), height)]])
        px, _ = project(pts, k, R, t)
        hull = cv2.convexHull(np.round(px - [u0, v0]).astype(np.int32))
        model = np.zeros_like(filled)
        cv2.fillConvexPoly(model, hull, 1)
        union = np.logical_or(model, filled).sum()
        return np.logical_and(model, filled).sum() / union if union else 0.

    best = (-1., cx, cy, radii[0])
    for r in radii:
        for dx in np.arange(-span_m, span_m + 1e-9, .005):
            for dy in np.arange(-span_m, span_m + 1e-9, .005):
                score = iou(cx + dx, cy + dy, r)
                if score > best[0]:
                    best = (score, cx + dx, cy + dy, r)
    _, bx, by, br = best
    for step in (.002, .001):
        for dx in (-step, 0., step):
            for dy in (-step, 0., step):
                score = iou(bx + dx, by + dy, br)
                if score > best[0]:
                    best = (score, bx + dx, by + dy, br)
        _, bx, by, br = best
    return bx, by, br, float(best[0])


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
    parser.add_argument("--object", choices=[*OBJECTS, "cube"], default="tube")
    parser.add_argument("--size", type=float, nargs="+", help="cube side, or tube diameter and height, m (tube default "
                        "0.06 0.09, estimated from a photo: measure it)")
    parser.add_argument("--hsv", type=int, nargs=6, metavar=("H", "S", "V", "H", "S", "V"),
                        help="OpenCV HSV range (H 0-180) of the object's colour; default grey for the tube, else green")
    parser.add_argument("--band-m", type=float, nargs=2, help="bottom and top of the object's coloured band above the table")
    parser.add_argument("--surface-height-m", type=float, help="tape-measured table height, instead of the sensed one")
    parser.add_argument("--extrinsics", help="default: the newest zed_raw_left_floor_extrinsics_*.json")
    parser.add_argument("--intrinsics", help="default: the newest zed_raw_left_intrinsics_*.json")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--out", default="runs/detected_object.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--image", help="a raw left frame (BGR image file) instead of the camera")
    a = parser.parse_args()
    sizes = {"cube": 1, "tube": 2}
    if a.size and len(a.size) != sizes.get(a.object) or a.object == "cube" and not a.size:
        parser.error("--size: one value (side) for --object cube, two (diameter height) for --object tube")
    spec = cube(*a.size) if a.object == "cube" else tube(*a.size) if a.size else OBJECTS[a.object]
    hsv = (tuple(a.hsv[:3]), tuple(a.hsv[3:])) if a.hsv else spec.get("hsv", GREEN_HSV)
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
        raw = read()
        image = cv2.remap(raw, *maps, cv2.INTER_LINEAR)
        found = locate(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), k, base_camera, table, description["markers"], a.object,
                       a.band_m, spec=spec, hsv=hsv)
        frames += 1
        if found:
            best.append(found[0])
    if not a.image:
        zed.cap.release()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    cv2.imwrite(str(out.with_name(out.stem + "_raw.png")), raw)        # the camera's own frame: replay with --image
    cv2.imwrite(str(out.with_name(out.stem + "_mask.jpg")), mask_overlay(image, hsv))
    cv2.imwrite(str(out.with_suffix(".jpg")), draw(image, k, base_camera, table, best[-1] if best else None))
    if not best:
        raise SystemExit(f"no {a.object} in {hsv} on the table in {frames} frames; see {out.with_suffix('.jpg')} and "
                         f"{out.with_name(out.stem + '_mask.jpg')}")
    grasp = np.median([b["grasp_base"] for b in best], axis=0)
    spread = np.median([np.linalg.norm(np.asarray(b["grasp_base"][:2]) - grasp[:2]) for b in best])
    fill = float(np.median([b["fill"] for b in best]))
    size_m = np.median([b["size_m"][:2] for b in best], axis=0)
    # The silhouette stretches away from the camera along the table; a round object's centre is one radius from its
    # near side, so take back half the excess length (ruler check 2026-12-08: 9.8 cm long footprint, centre 2.6 cm far).
    fits = [b["fit"] for b in best if "fit" in b]
    fitted = len(fits) > len(best) / 2          # most frames fitted: the grasp points are the fitted axes, no stretch correction
    stretch = 0. if fitted else max(0., float(size_m[0]) - spec["diameter_m"]) / 2
    yaw = table["pose_xyyaw"][2]
    grasp[:2] -= stretch * np.array([np.cos(yaw), np.sin(yaw)])
    result = dict(
        object=a.object, grasp_point_odometry_m=[round(float(v), 4) for v in grasp],
        confidence=round(len(best) / frames * fill, 3), frames_seen=len(best), frames=frames, fill=round(fill, 3),
        spread_mm=round(float(spread) * 1000, 1), footprint_m=[round(float(v), 4) for v in size_m],
        stretch_correction_m=round(stretch, 4),
        cylinder_fit=dict(frames=len(fits), radius_m=round(float(np.median([f["radius_m"] for f in fits])), 4),
                          iou=round(float(np.median([f["iou"] for f in fits])), 3)) if fitted else None,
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
    with tool_session("detect_object"):
        main()
