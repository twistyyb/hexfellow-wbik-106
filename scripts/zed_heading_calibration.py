"""Correct the ZED head camera's heading on the robot from tape measurements of the robot's angle to the table.

    .venv/bin/python scripts/zed_heading_calibration.py capture runs/zed_heading --table configs/scenes/whiteboard.yaml \\
        --lift-m 0.422 --d-left 0.412 --d-right 0.405 --span-m 0.458
    .venv/bin/python scripts/zed_heading_calibration.py fit runs/zed_heading

Park the robot roughly facing the table's near edge. Measure, perpendicular to that edge, from two points on the
robot's front face (its front corners, or the ends of a straight edge held flat against it) to the edge: --d-left
and --d-right, and the distance between the two points: --span-m (0.458 m between the base's front corners in the
model; tape-check it). The robot's true angle to the table is then asin((d_left - d_right) / span). `capture` senses
the table as scripts/sense_table_zed.py does and saves both angles; their difference is the camera's heading error.
`fit` averages it over the captures and writes the newest zed_raw_left_floor_extrinsics_*.json with the camera
turned by that much about the vertical, which sense_table_zed.py then uses.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from sense_table_zed import extrinsics_file, sense
from zed_floor_calibration import RobotModel
from tool_log import tool_session


def capture(out, table, lift_m, d_left, d_right, span_m, extrinsics, seconds, device):
    path = extrinsics_file(extrinsics)
    estimate, _, _, _ = sense(table, lift_m, path, seconds, device)
    sensed = estimate["pose_odometry_xyyaw"][2]
    true = -np.arcsin((d_left - d_right) / span_m)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = out / f"sample_{len(list(out.glob('sample_*.json'))) + 1:02d}.json"
    name.write_text(json.dumps(dict(
        extrinsics=path.name, lift_m=lift_m, d_left_m=d_left, d_right_m=d_right, span_m=span_m,
        table_yaw_measured_rad=float(true), table_yaw_sensed_rad=sensed, table_xy_sensed=estimate["pose_odometry_xyyaw"][:2],
        markers_used=estimate["markers_used"], fit_residual_m=estimate["fit_residual_m"],
        time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    print(f"{name.name}: table yaw by tape {np.degrees(true):+.2f} deg, sensed {np.degrees(sensed):+.2f} deg; "
          f"camera heading error {np.degrees(true - sensed):+.2f} deg")


def fit(folder, out):
    files = sorted(Path(folder).glob("sample_*.json"))
    samples = [json.loads(f.read_text()) for f in files]
    if not samples:
        raise SystemExit(f"no samples in {folder}")
    sources = {s["extrinsics"] for s in samples}
    if len(sources) > 1:
        raise SystemExit(f"samples were sensed with different extrinsics {sorted(sources)}; capture them again")
    errors = np.array([s["table_yaw_measured_rad"] - s["table_yaw_sensed_rad"] for s in samples])
    for f, s, e in zip(files, samples, errors):
        print(f"  {f.name}: by tape {np.degrees(s['table_yaw_measured_rad']):+.2f}, sensed "
              f"{np.degrees(s['table_yaw_sensed_rad']):+.2f}, error {np.degrees(e):+.2f} deg")
    heading = float(errors.mean())
    spread = float(errors.std(ddof=1)) if len(errors) > 1 else float("nan")
    print(f"camera heading correction {np.degrees(heading):+.2f} deg, spread {np.degrees(spread):.2f} deg over "
          f"{len(errors)} captures")
    source = extrinsics_file().parent / sources.pop()
    calibration = json.loads(source.read_text())
    base_mount, _ = RobotModel().at(samples[0]["lift_m"])
    base_camera = base_mount @ np.array(calibration["T_mount_from_camera"])
    base_camera[:3, :3] = Rotation.from_euler("z", heading).as_matrix() @ base_camera[:3, :3]
    calibration["T_mount_from_camera"] = (np.linalg.inv(base_mount) @ base_camera).tolist()
    calibration["method"] += f"; heading turned {np.degrees(heading):+.2f} deg from tape-measured robot angles"
    calibration["heading"] = dict(source=source.name, correction_deg=np.degrees(heading),
                                  spread_deg=np.degrees(spread), samples=samples)
    calibration["date"] = time.strftime("%Y-%m-%d")
    out = Path(out or source.parent / f"zed_raw_left_floor_extrinsics_{time.strftime('%Y%m%d')}_heading.json")
    out.write_text(json.dumps(calibration, indent=1))
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("capture")
    p.add_argument("out")
    p.add_argument("--table", required=True)
    p.add_argument("--lift-m", type=float, required=True)
    p.add_argument("--d-left", type=float, required=True, help="m, left measuring point to the table's near edge")
    p.add_argument("--d-right", type=float, required=True, help="m, right measuring point to the table's near edge")
    p.add_argument("--span-m", type=float, required=True, help="m between the two measuring points")
    p.add_argument("--extrinsics", help="default: the newest zed_raw_left_floor_extrinsics_*.json")
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--device", help="default: the ZED, found by name")
    p = sub.add_parser("fit")
    p.add_argument("folder")
    p.add_argument("--out")
    a = parser.parse_args()
    if a.command == "capture":
        capture(a.out, a.table, a.lift_m, a.d_left, a.d_right, a.span_m, a.extrinsics, a.seconds, a.device)
    else:
        fit(a.folder, a.out)


if __name__ == "__main__":
    with tool_session("zed_heading_calibration"):
        main()
