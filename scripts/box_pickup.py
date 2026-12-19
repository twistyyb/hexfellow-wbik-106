"""Squeeze a tagged box between the arms and move it between the table and the platform under it, in simulation.

    PYTHONPATH=src .venv/bin/python .venv/bin/mjpython scripts/box_pickup.py --from table
    PYTHONPATH=src .venv/bin/python .venv/bin/mjpython scripts/box_pickup.py --from platform
    PYTHONPATH=src .venv/bin/python scripts/box_pickup.py --from table --headless     # pictures and report only

--from only says where the simulator puts the box; the robot finds out from the tags. See docs/BOX_PICKUP.md.
"""
import qpsolvers  # noqa: F401  (must load its libraries before mujoco and pinocchio)

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import yaml

from hexfellow_deploy.box.control import BoxController, LiftingWholeBodyIK
from hexfellow_deploy.box.plan import UNDER_WAY_M
from hexfellow_deploy.box.scene import BOX_BODY, CONTROLLER, PLATFORM, SCENE, TABLE, build_plant
from hexfellow_deploy.box.sensing import HeadCamera
from hexfellow_deploy.robot.assembly import load_assembly
from hexfellow_deploy.robot.kinematics import Kinematics
from hexfellow_deploy.robot.upstream import PROJECT_ROOT

URDF = PROJECT_ROOT / "robot_resources/urdf/maver_x4_gp80_zed_40deg.urdf"
ASSEMBLY = PROJECT_ROOT / "configs/robot/maver_gp80.yaml"
VIEW = dict(lookat=(0.9, 0.0, 0.6), distance=2.5, azimuth=60, elevation=-12)
HOLD_S = 1.0
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


class Score:
    """What really happened, from simulator truth. Never fed back to the controller."""

    def __init__(self, plant):
        self.model, self.data = plant.model, plant.data
        self.box = self.model.body(BOX_BODY).id
        self.shell = self.model.geom("entity_box_shell").id
        self.slabs = [self.model.geom(name).id for name in ("entity_wipe_table_top", f"entity_{PLATFORM}_top")]
        self.robot_base = self.model.body_rootid[self.model.site("left_tcp").bodyid[0]]
        self.furniture = {i for i in range(self.model.ngeom)
                          if self.model.geom(i).name.startswith(("entity_wipe_table", f"entity_{PLATFORM}"))}
        self.rows, self.touched = [], set()

    def add(self, stage):
        force, squeeze = np.zeros(6), {"left": 0.0, "right": 0.0}
        for i, contact in enumerate(self.data.contact):
            pair = {contact.geom1, contact.geom2}
            robot = [g for g in pair if self.model.body_rootid[self.model.geom_bodyid[g]] == self.robot_base]
            if robot and (pair & self.furniture or len(robot) == 2):
                self.touched.add(f"{stage}: {' and '.join(self._name(g) for g in sorted(pair))}")
            if robot and self.shell in pair:
                mujoco.mj_contactForce(self.model, self.data, i, force)
                side = "left" if (contact.pos - self.data.xpos[self.box]) @ self.data.xmat[self.box][[1, 4, 7]] > 0 else "right"
                squeeze[side] += force[0]
                if not self._name(robot[0]).startswith(("left_", "right_")):
                    self.touched.add(f"{stage}: box and {self._name(robot[0])}")
        tilt = math.acos(min(self.data.xmat[self.box][8], 1.0))
        self.rows.append((stage, self.data.time, *self.data.xpos[self.box], tilt, self._gap(), squeeze["left"], squeeze["right"]))

    def _gap(self):
        """Least distance from the box to the tabletop and the platform, seen from the side of their near edges."""
        corners = self.data.xpos[self.box] + CORNERS * self.model.geom_size[self.shell] @ self.data.xmat[self.box].reshape(3, 3).T
        gaps = []
        for slab in self.slabs:
            local = (corners - self.data.geom_xpos[slab]) @ self.data.geom_xmat[slab].reshape(3, 3)
            half = self.model.geom_size[slab]
            outside = max(-half[0] - local[:, 0].max(), 0.0)
            above_or_below = max(local[:, 2].min() - half[2], -half[2] - local[:, 2].max(), 0.0)
            gaps.append(math.hypot(outside, above_or_below))
        return min(gaps)

    def _name(self, geom):
        return self.model.geom(geom).name or self.model.body(self.model.geom_bodyid[geom]).name

    def summary(self, controller):
        out = dict(succeeded=bool(controller.done), failure=controller.failure, time_s=self.rows[-1][1],
                   unwanted_contacts=sorted(self.touched))
        carry = np.array([r[1:] for r in self.rows if r[0] == "carry"])
        if controller.failure or not len(carry):
            return out
        t, position, tilt, gap, squeeze = carry[:, 0], carry[:, 1:4], carry[:, 4], carry[:, 5], carry[:, 6:8]
        under_way = np.min([np.linalg.norm(position[:, :2] - position[end, :2], axis=1) for end in (0, -1)], axis=0) > UNDER_WAY_M
        speed = np.linalg.norm(np.gradient(position, t, axis=0), axis=1)
        smooth = np.convolve(speed, np.ones(20) / 20, "same")
        moving = slice(200, -250)
        out.update(carry_s=float(t[-1] - t[0]), squeeze_n=[float(squeeze.min()), float(squeeze.max())],
                   box_tilt_max_deg=math.degrees(tilt.max()),
                   box_speed_m_s=dict(slowest_mid_carry=float(smooth[moving].min()), fastest=float(smooth.max())))
        goal = np.r_[controller.move.odometry(controller.move.goal[[0, 1, 3]])[:2], controller.move.goal[2]]
        out.update(clearance_min_m=float(gap[under_way].min()),
                   placed_error_true_m=(np.array(self.rows[-1][2:5]) - goal).tolist(),
                   placed_error_camera_m=controller.placed["error_m"])
        return out


def contact_sheet(frames, path, columns=4):
    frames = frames + [np.zeros_like(frames[0])] * (-len(frames) % columns)
    rows = [np.hstack(frames[i:i + columns]) for i in range(0, len(frames), columns)]
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def run_headless(controller, plant, score, output, every_s):
    camera = mujoco.MjvCamera()
    for name, value in VIEW.items():
        setattr(camera, name, value)
    renderer, frames, next_picture, end = mujoco.Renderer(plant.model, 360, 480), [], 0.0, None
    while end is None or controller.time < end:
        controller.tick()
        score.add(controller.stage)
        if end is None and (controller.done or controller.failure):
            end = controller.time + HOLD_S
        if controller.time >= next_picture:
            next_picture += every_s
            renderer.update_scene(plant.data, camera)
            frame = renderer.render().copy()
            cv2.putText(frame, f"{controller.time:.0f} s  {controller.stage}", (8, 24), 0, 0.7, (255, 255, 0), 2)
            frames.append(frame)
    contact_sheet(frames, output / "pictures.png")


def run_viewer(controller, plant, score, dt):
    with mujoco.viewer.launch_passive(plant.model, plant.data, show_left_ui=False, show_right_ui=False) as viewer:
        for name, value in VIEW.items():
            setattr(viewer.cam, name, value)
        start, steps = time.perf_counter(), 0
        while viewer.is_running():
            with viewer.lock():
                controller.tick()
            if not (controller.done or controller.failure):
                score.add(controller.stage)
            steps += 1
            if steps % 3 == 0:
                state = f"STOPPED: {controller.failure}" if controller.failure else controller.stage
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  state, f"squeeze {controller.squeeze_n():.0f} N   lift {controller.lift:.2f} m"))
                viewer.sync()
            time.sleep(max(0.0, start + steps * dt - time.perf_counter()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="support", choices=(TABLE, PLATFORM), default=TABLE, help="where the box starts")
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--headless", action="store_true", help="no window; save pictures instead")
    parser.add_argument("--picture-every", type=float, default=4.0, metavar="SECONDS")
    parser.add_argument("--output", type=Path, help="default: runs/box_pickup/<start>")
    args = parser.parse_args()
    output = (args.output or PROJECT_ROOT / "runs/box_pickup" / args.support).resolve()
    output.mkdir(parents=True, exist_ok=True)

    plant, dt = build_plant(output, args.scene, args.support)
    camera = HeadCamera(plant.scene, args.scene)
    try:
        adapter = LiftingWholeBodyIK(Kinematics(URDF, load_assembly(ASSEMBLY)), CONTROLLER)
        controller = BoxController(adapter, plant, dt, camera, args.scene, yaml.safe_load(args.scene.read_text()))
        score = Score(plant)
        if args.headless:
            run_headless(controller, plant, score, output, args.picture_every)
        else:
            run_viewer(controller, plant, score, dt)
        camera.sense(plant.data.qpos, output / "head_camera.png")
    finally:
        camera.close()
    report = json.dumps(score.summary(controller), indent=2)
    (output / "report.json").write_text(report + "\n")
    print(report)
    print(f"Saved in {output}")


if __name__ == "__main__":
    main()
