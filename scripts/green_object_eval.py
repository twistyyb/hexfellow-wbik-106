"""Score the grey tube / green bottle / lime cap detector (scripts/detect_object_zed.py `locate`) on rendered head-camera images.

    .venv/bin/python scripts/green_object_eval.py runs/green_object [--layouts 4] [--save-images] [--save-frame]

Per layout, a 500 mL bottle (green body 2-16 cm, clear base, shoulder and neck, lime cap 19.7-21.5 cm, 3 cm across)
or the cap alone stands at a random spot with two red cubes, and one layout has no green object. The table is sensed
from its markers (as scripts/mono_objects_eval.py, exposure 0.5), then each object is viewed from the same base poses
at --exposure 1 (at 0.5 the body's V is about 50; a phone photo of the real one in the lab gave 134-196). Detection
runs as on the robot, without a robot mask; the grasp point (cap top centre) goes base -> odometry and is scored
against the simulated object, used for scoring only. Also: with the true table, with a tape-measured height, with
the robot masked, and (bottle) with the green band 1 cm narrower or wider at both ends. --save-frame writes one view
as a raw frame with zero-distortion intrinsics, the sim's camera extrinsic and the table description, to run
detect_object_zed.py on with --image.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from detect_object_zed import OBJECTS, locate
from mono_objects_eval import LIFT_M, SENSE_POSES, VIEW_POSES, qpos_at, table_in_base
from zed_floor_calibration import RobotModel
from hexfellow_deploy.benchmark.run import initial_state, scene_for_run
from hexfellow_deploy.robot.joints import BASE
from hexfellow_deploy.sim.head_camera_window import PolicyCameraRenderer, apply_exposure
from hexfellow_deploy.sim.scene import build_scene
from hexfellow_deploy.sim.scene_config import load_scene
from hexfellow_deploy.wiping import mono_objects, object_detection, table_sensing
from hexfellow_deploy.wiping.obstacles import cube_assemblies, random_cube_positions
from hexfellow_deploy.wiping.table import TABLE_CONFIG, table_entity

CLEAR, GREEN, LIME = "0.85 0.9 0.9 0.25", "0.45 0.7 0.2 1", "0.6 0.9 0.1 1"   # hues 45 and 41 of 180
GREY = "0.5 0.51 0.53 1"   # IMG_6016's tube, stood closed end up
GEOMS = {
    "tube": [(.03, 0., .09, GREY)],
    "bottle": [(.0325, 0., .02, CLEAR), (.0325, .02, .16, GREEN), (.025, .16, .185, CLEAR), (.0145, .185, .197, CLEAR),
               (.015, .197, .215, LIME)],
    "cap": [(.015, 0., .018, LIME)],
}


def object_mjcf(kind):
    geoms = "\n".join(f'      <geom type="cylinder" size="{r} {(top - bottom) / 2}" pos="0 0 {(top + bottom) / 2}" '
                      f'rgba="{rgba}" mass="0.01" />' for r, bottom, top, rgba in GEOMS[kind])
    return (f'<mujoco model="{kind}">\n  <worldbody>\n    <body name="block" pos="0 0 0.001">\n'
            f'      <freejoint name="block_joint" />\n{geoms}\n    </body>\n  </worldbody>\n</mujoco>\n')


def build(output, table_path, kind, spots):
    path = scene_for_run(output, initial_state(), .01)
    scene = yaml.safe_load(path.read_text())
    scene["entities"].append(table_entity(output, table_path))
    assemblies = cube_assemblies(table_path, spots[1:])
    if kind:
        xml = output / f"{kind}.xml"
        xml.write_text(object_mjcf(kind))
        entry = cube_assemblies(table_path, spots[:1])[0]
        entry.update(name=kind, mjcf=str(xml), sha256=hashlib.sha256(xml.read_bytes()).hexdigest())
        assemblies.append(entry)
    scene["assemblies"] = assemblies
    path.write_text(yaml.safe_dump(scene, sort_keys=False))
    built = build_scene(load_scene(path), output / "plant.xml")
    return built, built.data.body(f"entity_{kind}_block").xpos[:2].copy() if kind else None


def to_odometry(xy, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * xy[0] - s * xy[1], pose[1] + s * xy[0] + c * xy[1]])


def score(found, truth, pose, gate=.05):
    """Error (mm) of the detection kept (the first), whether it is more than `gate` from the object (or there is
    no object), and the number of other detections that far from it."""
    errors = [np.linalg.norm(to_odometry(f["grasp_base"][:2], pose) - truth) if truth is not None else math.inf
              for f in found]
    best = errors[0] * 1000 if errors and errors[0] <= gate else None
    return best, bool(errors) and best is None, sum(e > gate for e in errors[1:])


def in_view(truth, kind, pose, table, base_camera, k, shape, robot):
    """The object's band corners all in the image, its centre not behind the robot."""
    if truth is None:
        return False
    c, s = math.cos(pose[2]), math.sin(pose[2])
    d = truth - pose[:2]
    xy = [c * d[0] + s * d[1], -s * d[0] + c * d[1]]
    r = OBJECTS[kind]["diameter_m"] / 2
    points = np.array([[xy[0] + dx, xy[1] + dy, table["surface_height_m"] + h] for dx in (-r, r) for dy in (-r, r)
                       for h in OBJECTS[kind]["band_m"]])
    p = (points - base_camera[:3, 3]) @ base_camera[:3, :3]
    if np.any(p[:, 2] < .05):
        return False
    px = p[:, :2] / p[:, 2:] * [k[0, 0], k[1, 1]] + k[:2, 2]
    if np.any(px < 20) or np.any(px > np.array(shape[1::-1]) - 20):
        return False
    u, v = np.round(px.mean(0)).astype(int)
    return not robot[v, u]


def save_frame(folder, image, k, base_camera, table_base, layout):
    import cv2
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "frame.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    (folder / "intrinsics.json").write_text(json.dumps(dict(width=image.shape[1], height=image.shape[0], K=k.tolist(),
                                                            distortion=[0.] * 5)))
    base_mount, _ = RobotModel().at(LIFT_M)
    (folder / "extrinsics.json").write_text(json.dumps(dict(T_mount_from_camera=(np.linalg.inv(base_mount) @ base_camera).tolist())))
    (folder / "table.yaml").write_text(yaml.safe_dump(dict(table=dict(
        size_m=list(table_base["size_m"]), surface_height_m=float(table_base["surface_height_m"]),
        pose_odometry_xyyaw=[float(v) for v in table_base["pose_xyyaw"]]), markers=layout.nominal["markers"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layouts", type=int, default=4)
    parser.add_argument("--table", type=Path, default=TABLE_CONFIG)
    parser.add_argument("--exposure", type=float, default=1., help="for the object views; the markers are sensed at 0.5")
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--save-frame", action="store_true")
    args = parser.parse_args()
    import cv2
    layout = table_sensing.MarkerLayout.from_yaml(args.table)
    nominal = yaml.safe_load(args.table.read_text())["table"]
    runs = [(kind, seed) for seed in range(args.layouts) for kind in OBJECTS] + [(None, args.layouts)]
    gl, results = None, []
    for kind, seed in runs:
        folder = args.output.resolve() / f"{kind or 'empty'}_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        spots = random_cube_positions(args.table, 3, seed=seed, spacing_m=.15, edge_margin_m=.08)
        built, truth = build(folder, args.table, kind, spots)
        if gl is None:
            gl = mujoco.GLContext(2400, 1500)
            gl.make_current()
        renderer = PolicyCameraRenderer(built.model, built.camera_k, built.camera_size_wh, built.camera_raw_size_wh,
                                        scale=3., exposure=.5)
        detector, estimator = table_sensing.MarkerDetector(layout), table_sensing.TableEstimator(layout)
        for pose in SENSE_POSES:
            image = renderer.render(qpos_at(built, pose))
            R, t = table_sensing.camera_in_base(renderer.data, "policy_rgb", BASE)
            estimator.add(table_sensing.markers_in_base(detector.detect(image, renderer.k), R, t), pose)
        table = estimator.estimate()
        apply_exposure(renderer.model, args.exposure / .5)
        error = table_sensing.compare_to_truth(table, args.table)
        print(f"{kind or 'empty'} {seed}: table {error['position_mm']:.1f} mm, height {error['height_mm']:+.1f} mm", flush=True)
        for view, pose in VIEW_POSES.items():
            image = renderer.render(qpos_at(built, pose))
            base_camera = np.eye(4)
            base_camera[:3, :3], base_camera[:3, 3] = table_sensing.camera_in_base(renderer.data, "policy_rgb", BASE)
            robot = mono_objects.robot_mask(object_detection.robot_boxes_in_base(renderer.model, renderer.data, BASE),
                                            base_camera[:3, :3], base_camera[:3, 3], renderer.k, image.shape)
            sensed = table_in_base(table, pose)
            seen = in_view(truth, kind, pose, sensed, base_camera, renderer.k, image.shape, robot)
            row = dict(object=kind, layout=seed, view=view, visible=seen, table_error=error)
            variants = {"sensed": (sensed, None, None), "true table": (table_in_base(nominal, pose), None, None),
                        "measured height": (dict(sensed, surface_height_m=nominal["surface_height_m"]), None, None),
                        "robot masked": (sensed, None, robot)}
            if kind == "bottle":
                bottom, top = OBJECTS[kind]["band_m"]
                variants["band 1 cm narrower"] = (sensed, (bottom + .01, top - .01), None)
                variants["band 1 cm wider"] = (sensed, (bottom - .01, top + .01), None)
            for label, (table_base, band, ignore) in variants.items():
                found = locate(image, renderer.k, base_camera, table_base, layout.nominal["markers"], kind or "bottle",
                               band, ignore) if kind else \
                    locate(image, renderer.k, base_camera, table_base, layout.nominal["markers"], "bottle") + \
                    locate(image, renderer.k, base_camera, table_base, layout.nominal["markers"], "cap")
                error_mm, wrong, extra = score(found, truth, pose)
                row[label] = dict(error_mm=error_mm if seen else None, wrong=wrong,
                                  extra=extra,
                                  fill=found[0]["fill"] if found else None,
                                  footprint_mm=[1000 * v for v in found[0]["size_m"][:2]] if found else None)
                if label == "sensed":
                    best = found[0] if found else None
            results.append(row)
            s = row["sensed"]
            print(f"  {view:18s} {'visible' if seen else 'hidden '} "
                  + (f"{s['error_mm']:.1f} mm, fill {s['fill']:.2f}, footprint {s['footprint_mm'][0]:.0f}x{s['footprint_mm'][1]:.0f} mm"
                     if s["error_mm"] is not None else "not found") + f", wrong {s['wrong']}, extra {s['extra']}", flush=True)
            if args.save_images:
                import detect_object_zed
                drawn = detect_object_zed.draw(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), renderer.k, base_camera, sensed, best)
                cv2.imwrite(str(folder / f"{view.replace(' ', '_')}.jpg"), drawn)
            if args.save_frame and kind and seed == 0 and view == "wipe stance":
                save_frame(args.output / f"frame_{kind}", image, renderer.k, base_camera, sensed, layout)
                c, s = math.cos(pose[2]), math.sin(pose[2])
                d = truth - pose[:2]
                print(f"    saved; object truth in that base frame: {c * d[0] + s * d[1]:.4f}, {-s * d[0] + c * d[1]:+.4f}",
                      flush=True)
    (args.output / "green_object_eval.json").write_text(json.dumps(results, indent=1, default=float))
    summarise(results)


def summarise(results):
    def stats(values):
        values = np.asarray(values)
        return f"median {np.median(values):.1f}, p95 {np.percentile(values, 95):.1f}, max {values.max():.1f}" if len(values) else "-"
    labels = [k for k in results[0] if isinstance(results[0][k], dict) and "error_mm" in results[0][k]]
    labels += [k for k in ("band 1 cm narrower", "band 1 cm wider") if k not in labels]
    for kind in OBJECTS:
        rows = [r for r in results if r["object"] == kind]
        for label in labels:
            cells = [r[label] for r in rows if label in r]
            if not cells:
                continue
            errors = [c["error_mm"] for r, c in zip(rows, cells) if r["visible"] and c["error_mm"] is not None]
            print(f"{kind:6s} {label:18s}: found {len(errors)} of {sum(r['visible'] for r in rows)} visible; "
                  f"error mm {stats(errors)}; wrong {sum(c['wrong'] for c in cells)}, extra {sum(c['extra'] for c in cells)} in {len(cells)} images")
    empty = [r for r in results if r["object"] is None]
    print(f"no green object: detections in {sum(r['sensed']['wrong'] for r in empty)} of {len(empty)} images "
          f"unmasked, {sum(r['robot masked']['wrong'] for r in empty)} with the robot masked")


if __name__ == "__main__":
    main()
