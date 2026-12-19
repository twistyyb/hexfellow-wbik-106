"""The box pickup scene: robot, tagged table, platform and tagged box, from configs/scenes/box_pickup.yaml."""
import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pinocchio as pin
import yaml

from ..benchmark.run import initial_state, scene_for_run
from ..robot.upstream import PROJECT_ROOT
from ..robotics.control.motion_profile import controller_config_for_profile, load_motion_profile
from ..wiping.table import _marker_png, _v, table_entity

SCENE = PROJECT_ROOT / "configs/scenes/box_pickup.yaml"
CONTROLLER = PROJECT_ROOT / "configs/controller/box_pickup.yaml"
PLATFORM, TABLE = "platform", "table"
BOX_BODY = "entity_box_body"

# Outward normal and the direction that is up on the printed tags, per face.
FACES = [((-1, 0, 0), (0, 0, 1)), ((1, 0, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)),
         ((0, 0, 1), (1, 0, 0)), ((0, 0, -1), (1, 0, 0))]
CORNERS = [(-1, 1), (1, 1), (1, -1), (-1, -1)]


def tag_poses(box):
    """{tag id: (centre, rotation)} in the box frame; tag x is right, y up and z out of the face."""
    out = {}
    for f, (normal, up) in enumerate(FACES):
        rotation = np.column_stack([np.cross(up, normal), up, normal]).astype(float)
        for c, (right, above) in enumerate(CORNERS):
            local = [right * box["tag_center_m"], above * box["tag_center_m"], box["size_m"] / 2]
            out[box["first_tag_id"] + 4 * f + c] = (rotation @ local, rotation)
    return out


def write_box_mjcf(config, output):
    box = config["box"]
    root = ET.Element("mujoco", model="tagged_box")
    asset = ET.SubElement(root, "asset")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="body")
    ET.SubElement(body, "freejoint", name="free")
    ET.SubElement(body, "geom", name="shell", type="box", size=_v([box["size_m"] / 2] * 3), mass=str(box["mass_kg"]),
                  rgba="0.72 0.53 0.34 1", friction=f"{box['friction']} 0.005 0.0001", priority="1", condim="4")
    dictionary = getattr(cv2.aruco, config["markers"]["dictionary"])
    for tag, (center, rotation) in tag_poses(box).items():
        png = Path(output) / f"box_tag_{tag}.png"
        half = box["tag_size_m"] * _marker_png(dictionary, tag, png) / 2
        ET.SubElement(asset, "texture", name=f"tag_{tag}", type="2d", file=str(png))
        ET.SubElement(asset, "material", name=f"tag_{tag}", texture=f"tag_{tag}")
        x, y, z, w = pin.Quaternion(rotation).coeffs()
        ET.SubElement(body, "geom", type="box", material=f"tag_{tag}", contype="0", conaffinity="0", mass="0",
                      pos=_v(center + rotation[:, 2] * 0.0003), quat=_v([w, x, y, z]), size=_v([half, half, 0.0003]))
    path = Path(output) / "tagged_box.xml"
    ET.indent(root)
    path.write_text(ET.tostring(root, encoding="unicode") + "\n")
    return path


def support_height(config, support):
    return config["table"]["surface_height_m"] if support == TABLE else config["platform"]["height_m"]


def from_edge(config, inset, left, yaw=0.0):
    """Odometry (x, y, yaw) of a point given from the middle of the table's near edge."""
    x, y, turn = config["table"]["pose_odometry_xyyaw"]
    u = inset - config["table"]["size_m"][0] / 2
    c, s = math.cos(turn), math.sin(turn)
    return np.array([x + c * u - s * left, y + s * u + c * left, turn + yaw])


def build_plant(output, config_path, support):
    """The simulated robot and workspace, with the box starting on ``support`` ('table' or 'platform')."""
    from ..simulation import SimulationPlant

    config = yaml.safe_load(Path(config_path).read_text())
    settings = yaml.safe_load(CONTROLLER.read_text())
    profile = load_motion_profile(PROJECT_ROOT / "robot_resources/config/control/motion_profiles"
                                  / f"{settings['motion_profile']}.yaml")
    control = controller_config_for_profile(profile, lift_position_margin=0.0)
    scene_path = scene_for_run(output, initial_state(), control.control_dt)
    scene = yaml.safe_load(scene_path.read_text())
    scene["robot"]["base_bounds"]["x_m"] = [-9.0, 9.0]
    scene["robot"]["base_actuation"]["angular_velocity_limit_rad_s"] = control.base.angular_velocity_limit
    scene["entities"].append(table_entity(output, config_path))
    platform = config["platform"]
    x, y, yaw = from_edge(config, platform["front_inset_m"] + platform["size_m"][0] / 2, 0.0)
    scene["entities"].append(dict(
        name=PLATFORM, static=True, position_m=[float(x), float(y), 0.0],
        quaternion_xyzw=[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)],
        boxes=[dict(name="top", position_m=[0.0, 0.0, platform["height_m"] / 2],
                    size_m=[*platform["size_m"], platform["height_m"]], rgba=[0.45, 0.50, 0.55, 1.0])]))
    start = config["box_start"][support]
    x, y, yaw = from_edge(config, start["inset_m"], start["left_m"], math.radians(start["yaw_deg"]))
    mjcf = write_box_mjcf(config, output)
    scene["assemblies"] = [dict(
        name="box", mjcf=str(mjcf), sha256=hashlib.sha256(mjcf.read_bytes()).hexdigest(),
        position_m=[float(x), float(y), support_height(config, support) + config["box"]["size_m"] / 2 + 0.001],
        quaternion_xyzw=[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], initial_joints={})]
    scene_path.write_text(yaml.safe_dump(scene, sort_keys=False))
    plant = SimulationPlant(scene_path, Path(output) / "plant", profile=profile, realtime=False,
                            effort_limits=profile.mit_servo.torque_limit_nm,
                            lift_speed_limit_m_s=settings["lift_velocity_limit_m_s"])
    plant.acquire()
    mujoco.mj_forward(plant.model, plant.data)
    return plant, control.control_dt
