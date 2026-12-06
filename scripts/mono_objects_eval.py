"""Score the RGB-only box detector (wiping/mono_objects.py) on rendered head-camera images.

    .venv/bin/python scripts/mono_objects_eval.py runs/mono_objects [--layouts 4] [--save-images]

The table is sensed from its markers at a few backed-off poses (wiping/table_sensing.py, perfect
odometry), then each layout of three 5 cm cubes and one 12 x 6 x 5 cm box is viewed from several
base poses; the robot's own pixels are masked from its geometry by forward kinematics. Detections
go table frame (sensed) -> base -> odometry and are matched to the simulated objects, which are used
for scoring only. Also reported, as position error against the same objects: with the true table;
with the sensed table but the true surface height (a tape-measured height); with the table pose
fitted to all tags in the same image (as Eva's zed_tags.board_pose; views with two tags or more);
with the camera-to-table rotation off by 1 deg of pitch; and with the object height off by 1 cm.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from hexfellow_deploy.benchmark.run import initial_state, scene_for_run
from hexfellow_deploy.robot.joints import BASE, LIFT
from hexfellow_deploy.robotics.control.robot import BASE_JOINTS
from hexfellow_deploy.sim.head_camera_window import PolicyCameraRenderer
from hexfellow_deploy.sim.scene import build_scene
from hexfellow_deploy.sim.scene_config import load_scene
from hexfellow_deploy.wiping import mono_objects, object_detection, table_sensing
from hexfellow_deploy.wiping.obstacles import cube_assemblies, random_cube_positions
from hexfellow_deploy.wiping.table import TABLE_CONFIG, table_entity

HEIGHT_M = .05
BOX_SIZE_M = (.12, .06, HEIGHT_M)
BOX_MJCF = """<mujoco model="box_object">
  <worldbody>
    <body name="block" pos="0 0 {z}">
      <freejoint name="block_joint" />
      <geom type="box" size="{x} {y} {z}" rgba="0.15 0.3 0.8 1" mass="0.15" />
    </body>
  </worldbody>
</mujoco>
"""
SENSE_POSES = [(-.6, 0., 0.), (-.6, .5, 0.), (-.6, -.5, 0.)]
VIEW_POSES = {'wipe stance': (.15, 0., 0.), 'wipe stance left': (.15, .5, 0.), 'wipe stance right': (.15, -.5, 0.),
              'backed off': (-.6, 0., 0.), 'turned left': (.1, .3, .35), 'turned right': (.1, -.3, -.35),
              'short side': (.85, -1.45, math.pi / 2)}
LIFT_M = .42


def scene_with_objects(output, table_path, cubes, box):
    path = scene_for_run(output, initial_state(), .01)
    scene = yaml.safe_load(path.read_text())
    scene['entities'].append(table_entity(output, table_path))
    assemblies = cube_assemblies(table_path, cubes)
    box_xml = output / 'box.xml'
    box_xml.write_text(BOX_MJCF.format(x=BOX_SIZE_M[0] / 2, y=BOX_SIZE_M[1] / 2, z=BOX_SIZE_M[2] / 2))
    entry = cube_assemblies(table_path, [box])[0]
    entry.update(name='box', mjcf=str(box_xml), sha256=hashlib.sha256(box_xml.read_bytes()).hexdigest())
    scene['assemblies'] = assemblies + [entry]
    path.write_text(yaml.safe_dump(scene, sort_keys=False))
    built = build_scene(load_scene(path), output / 'plant.xml')
    names = [a['name'] for a in assemblies] + ['box']
    truth = {}
    for name in names:
        body = built.data.body(f'entity_{name}_block')
        R = body.xmat.reshape(3, 3)
        truth[name] = dict(xy=body.xpos[:2].copy(), yaw=math.atan2(R[1, 0], R[0, 0]),
                           period=math.pi / 2 if name != 'box' else math.pi)
    return built, truth


def qpos_at(built, pose, lift=LIFT_M):
    q = built.data.qpos.copy()
    for name, value in zip(BASE_JOINTS, pose):
        q[built.model.joint(name).qposadr[0]] = value
    q[built.model.joint(LIFT).qposadr[0]] = lift
    return q


def table_in_base(estimate, pose):
    x, y, yaw = pose
    tx, ty, tyaw = estimate['pose_odometry_xyyaw']
    c, s = math.cos(yaw), math.sin(yaw)
    return dict(pose_xyyaw=[c * (tx - x) + s * (ty - y), -s * (tx - x) + c * (ty - y), tyaw - yaw],
                size_m=estimate['size_m'], surface_height_m=estimate['surface_height_m'])


def via_table(table):
    """Table frame -> odometry frame through a table description."""
    tx, ty, tyaw = table['pose_odometry_xyyaw']
    c, s = math.cos(tyaw), math.sin(tyaw)

    def to_odometry(box):
        u, v = box['centre_table'][:2]
        return np.array([tx + c * u - s * v, ty + s * u + c * v]), box['yaw_table'] + tyaw
    return to_odometry


def via_camera(R_cam_table, t_cam_table, R_base_cam, t_base_cam, pose):
    """Table frame -> odometry frame through the camera (board pose) and forward kinematics."""
    R_odom_base = table_sensing._rotz(pose[2])

    def to_odometry(box):
        R = R_odom_base @ R_base_cam @ R_cam_table
        p = R_odom_base @ (R_base_cam @ (R_cam_table @ box['centre_table'] + t_cam_table) + t_base_cam)
        return p[:2] + pose[:2], box['yaw_table'] + math.atan2(R[1, 0], R[0, 0])
    return to_odometry


def board_in_camera(found, layout, k):
    """Table frame -> camera from every tag corner in one image (as Eva's zed_tags.board_pose), trying the
    four tag orientations; None with fewer than two tags."""
    import cv2
    if len(found) < 2:
        return None
    images = np.concatenate([d['corners_px'] for d in found])
    best = None
    for quarter in range(4):
        M = table_sensing._rotz(quarter * math.pi / 2)
        objects = np.concatenate([np.r_[layout.centers_table[d['id']], 0] + layout.object_points() @ M.T for d in found])
        ok, rvec, tvec = cv2.solvePnP(objects, images, k, None, flags=cv2.SOLVEPNP_IPPE)
        projected, _ = cv2.projectPoints(objects, rvec, tvec, k, None)
        rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - images) ** 2, axis=1))))
        if ok and (best is None or rms < best[2]):
            best = cv2.Rodrigues(rvec)[0], tvec.ravel(), rms
    return best


def wrap(angle, period):
    return (angle + period / 2) % period - period / 2


def score(boxes, truth, to_odometry, visible):
    rows, used = [], set()
    for name, t in truth.items():
        if name not in visible:
            continue
        found = [(np.linalg.norm(to_odometry(b)[0] - t['xy']), i) for i, b in enumerate(boxes) if i not in used]
        d, i = min(found, default=(math.inf, None))
        if d > .05:
            rows.append(dict(name=name, found=False))
            continue
        used.add(i)
        xy, yaw = to_odometry(boxes[i])
        rows.append(dict(name=name, found=True, error_mm=1000 * d, error_xy_mm=(1000 * (xy - t['xy'])).tolist(),
                         yaw_deg=math.degrees(wrap(yaw - t['yaw'], t['period'])),
                         size_mm=[1000 * v for v in boxes[i]['size_m'][:2]], fill=boxes[i]['fill']))
    return rows, len(boxes) - len(used)


def visible_objects(truth, k, R_cam_table, t_cam_table, table, robot):
    out = []
    tx, ty, tyaw = table['pose_odometry_xyyaw']
    c, s = math.cos(tyaw), math.sin(tyaw)
    for name, t in truth.items():
        d = t['xy'] - [tx, ty]
        local = np.array([[c * d[0] + s * d[1], -s * d[0] + c * d[1], h] for h in (0., HEIGHT_M)])
        px, z = mono_objects.project(local, k, R_cam_table, t_cam_table)
        size_wh = np.array(robot.shape[1::-1])
        if np.all(z > 0) and np.all((px > 20) & (px < size_wh - 20)) and not robot[tuple(np.round(px.mean(0)[::-1]).astype(int))]:
            out.append(name)
    return out


def pitched(R, degrees):
    a = math.radians(degrees)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]) @ R


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('--layouts', type=int, default=4)
    parser.add_argument('--table', type=Path, default=TABLE_CONFIG)
    parser.add_argument('--save-images', action='store_true')
    args = parser.parse_args()
    import cv2
    layout = table_sensing.MarkerLayout.from_yaml(args.table)
    markers = list(layout.centers_table.values())
    nominal = yaml.safe_load(args.table.read_text())['table']
    gl = None
    results = []
    for seed in range(args.layouts):
        folder = args.output / f'layout_{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        cubes = random_cube_positions(args.table, 4, seed=seed, spacing_m=.15, edge_margin_m=.08)
        built, truth = scene_with_objects(folder, args.table, cubes[:3], cubes[3])
        if gl is None:
            gl = mujoco.GLContext(2400, 1500)
            gl.make_current()
        renderer = PolicyCameraRenderer(built.model, built.camera_k, built.camera_size_wh, built.camera_raw_size_wh,
                                        scale=3., exposure=.5)
        detector = table_sensing.MarkerDetector(layout)
        estimator = table_sensing.TableEstimator(layout)
        for pose in SENSE_POSES:
            image = renderer.render(qpos_at(built, pose))
            R, t = table_sensing.camera_in_base(renderer.data, 'policy_rgb', BASE)
            estimator.add(table_sensing.markers_in_base(detector.detect(image, renderer.k), R, t), pose)
        table = estimator.estimate()
        table_error = table_sensing.compare_to_truth(table, args.table)
        print(f'layout {seed}: table from markers {table["markers_used"]}: {table_error["position_mm"]:.1f} mm, '
              f'{table_error["yaw_deg"]:+.2f} deg, height {table_error["height_mm"]:+.1f} mm', flush=True)
        for view, pose in VIEW_POSES.items():
            image = renderer.render(qpos_at(built, pose))
            R_base_cam, t_base_cam = table_sensing.camera_in_base(renderer.data, 'policy_rgb', BASE)
            R, t = mono_objects.table_in_camera(R_base_cam, t_base_cam, table_in_base(table, pose))
            robot = mono_objects.robot_mask(object_detection.robot_boxes_in_base(renderer.model, renderer.data, BASE),
                                            R_base_cam, t_base_cam, renderer.k, image.shape)
            visible = visible_objects(truth, renderer.k, R, t, table, robot)

            def detect(R=R, t=t, height=HEIGHT_M, size=table['size_m'], ignore=robot):
                return mono_objects.detect_boxes(image, renderer.k, R, t, size, height, markers, layout.size_m,
                                                 ignore_px=ignore)
            boxes = detect()
            rows, false_positives = score(boxes, truth, via_table(table), visible)
            _, unmasked_false_positives = score(detect(ignore=None), truth, via_table(table), truth)
            shifts = {}
            for label, reference in (('true table', nominal), ('measured height', dict(table, surface_height_m=nominal['surface_height_m']))):
                R_ref, t_ref = mono_objects.table_in_camera(R_base_cam, t_base_cam, table_in_base(reference, pose))
                shifted, _ = score(detect(R_ref, t_ref, size=reference['size_m']), truth, via_table(reference), visible)
                shifts[label] = [r.get('error_mm') for r in shifted]
            board = board_in_camera(detector.detect(image, renderer.k), layout, renderer.k)
            if board is not None:
                shifted, _ = score(detect(*board[:2]), truth, via_camera(*board[:2], R_base_cam, t_base_cam, pose), visible)
                shifts['board pose'] = [r.get('error_mm') for r in shifted]
            for label, other in (('pitch +1 deg', detect(R=pitched(R, 1.))), ('height +1 cm', detect(height=HEIGHT_M + .01)),
                                 ('height -1 cm', detect(height=HEIGHT_M - .01))):
                shifted, _ = score(other, truth, via_table(table), visible)
                shifts[label] = [r.get('error_mm') for r in shifted]
            range_m = float(np.linalg.norm(t))
            results.append(dict(layout=seed, view=view, pose=pose, table_error=table_error, visible=visible,
                                camera_to_table_centre_m=range_m, objects=rows, false_positives=false_positives,
                                false_positives_without_robot_mask=unmasked_false_positives,
                                perturbed_error_mm=shifts))
            found = [r for r in rows if r['found']]
            print(f'  {view:18s} sees {len(visible)}, found {len(found)}, false {false_positives} ({unmasked_false_positives} unmasked): ' +
                  ', '.join(f"{r['name']} {r['error_mm']:.1f} mm {r['yaw_deg']:+.1f} deg" for r in found), flush=True)
            if args.save_images:
                drawn = image.copy()
                for b in boxes:
                    cv2.polylines(drawn, [np.round(b['silhouette_px']).astype(np.int32)], True, (255, 0, 255), 3)
                cv2.imwrite(str(folder / f"{view.replace(' ', '_')}.jpg"), cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR))
    (args.output / 'mono_objects_eval.json').write_text(json.dumps(results, indent=1, default=float))
    summarise(results)


def summarise(results):
    def stats(values):
        values = np.asarray([v for v in values if v is not None])
        return f'median {np.median(values):.1f}, p95 {np.percentile(values, 95):.1f}, max {values.max():.1f}' if len(values) else '-'
    for kind in ('cube', 'box'):
        rows = [r for res in results for r in res['objects'] if r['name'].startswith(kind)]
        found = [r for r in rows if r['found']]
        print(f'{kind}: found {len(found)} of {len(rows)} visible; position mm {stats([r["error_mm"] for r in found])}; '
              f'|yaw| deg {stats([abs(r["yaw_deg"]) for r in found])}')
    print(f'false positives: {sum(r["false_positives"] for r in results)} in {len(results)} images; without the robot '
          f'mask {sum(r["false_positives_without_robot_mask"] for r in results)}')
    for label in ('true table', 'measured height', 'board pose', 'pitch +1 deg', 'height +1 cm', 'height -1 cm'):
        errors = [e for r in results for e in r['perturbed_error_mm'].get(label, [])]
        print(f'{label}: found {sum(e is not None for e in errors)} of {len(errors)}; position mm {stats(errors)}')


if __name__ == '__main__':
    main()
