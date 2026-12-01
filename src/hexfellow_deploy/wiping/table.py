import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import yaml

TABLE_CONFIG = Path(__file__).resolve().parents[3] / "configs/scenes/wipe_table.yaml"
TOP_THICKNESS_M = 0.03
LEG_SIZE_M = 0.05


def leg_centers(table, leg=LEG_SIZE_M):
    """Centers of the square legs in the table frame, one leg size in from each corner, as the sim table is
    built. table: the description's table section. The description doesn't record legs yet."""
    depth, width = table["size_m"]
    return [(sx * (depth / 2 - leg), sy * (width / 2 - leg)) for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]


def _v(values):
    return " ".join(f"{float(x):.6g}" for x in values)


def _marker_png(dictionary, marker_id, path, pixels=240):
    image = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(dictionary), marker_id, pixels)
    border = pixels // 8
    cv2.imwrite(str(path), cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_CONSTANT, value=255))
    return (pixels + 2 * border) / pixels


def write_table_mjcf(config, output_dir, thickness=TOP_THICKNESS_M, leg=LEG_SIZE_M):
    table, markers = config["table"], config["markers"]
    depth, width = table["size_m"]
    height = table["surface_height_m"]
    root = ET.Element("mujoco", model="wipe_table")
    asset = ET.SubElement(root, "asset")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="table")
    ET.SubElement(body, "inertial", pos=_v([0, 0, height / 2]), mass="30", diaginertia="5 5 5")
    wood = "0.85 0.85 0.82 1"
    ET.SubElement(body, "geom", name="top", type="box", rgba=wood,
                  pos=_v([0, 0, height - thickness / 2]), size=_v([depth / 2, width / 2, thickness / 2]))
    for i, (x, y) in enumerate(leg_centers(table, leg)):
        ET.SubElement(body, "geom", name=f"leg{i}", type="box", rgba=wood,
                      pos=_v([x, y, (height - thickness) / 2]),
                      size=_v([leg / 2, leg / 2, (height - thickness) / 2]))
    dictionary = getattr(cv2.aruco, markers["dictionary"])
    for corner in markers["corners"]:
        name = f"aruco_{corner['id']}"
        png = Path(output_dir) / f"{name}.png"
        half = markers["size_m"] * _marker_png(dictionary, corner["id"], png) / 2
        ET.SubElement(asset, "texture", name=name, type="2d", file=str(png))
        ET.SubElement(asset, "material", name=name, texture=name)
        ET.SubElement(body, "geom", name=name, type="box", material=name, contype="0", conaffinity="0",
                      pos=_v([*corner["center_table_m"], height + 0.0005]), size=_v([half, half, 0.0005]))
    path = Path(output_dir) / "wipe_table.xml"
    ET.indent(root)
    path.write_text(ET.tostring(root, encoding="unicode") + "\n")
    return path


def table_entity(output_dir, path=TABLE_CONFIG):
    config = yaml.safe_load(Path(path).read_text())
    x, y, yaw = config["table"]["pose_odometry_xyyaw"]
    mjcf = write_table_mjcf(config, output_dir)
    return dict(name="wipe_table", static=True, position_m=[x, y, 0.0],
                quaternion_xyzw=[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)],
                mesh_asset=dict(mjcf=str(mjcf), scale=1.0, mass_kg=30.0))
