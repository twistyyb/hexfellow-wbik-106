from pathlib import Path

import mujoco
import numpy as np
import yaml

from .table import TABLE_CONFIG

PAINT = np.array([.1, .85, .3, .35], dtype=np.float32)


class Coverage:
    """Tabletop grid painted where the pad passes within height_tolerance_m of the surface.

    The pad is a disc of pad_radius_m centered on the hand point. Hand positions are in the odometry frame.
    """

    def __init__(self, table_path=TABLE_CONFIG, cell_m=0.02, pad_radius_m=0.04, height_tolerance_m=0.05):
        table = yaml.safe_load(Path(table_path).read_text())["table"]
        self.x0, self.y0, self.yaw = table["pose_odometry_xyyaw"]
        self.depth, self.width = table["size_m"]
        self.surface = table["surface_height_m"]
        self.cell, self.pad_radius, self.height_tolerance = cell_m, pad_radius_m, height_tolerance_m
        self.shape = (int(round(self.depth / cell_m)), int(round(self.width / cell_m)))
        self.painted = np.zeros(self.shape, dtype=bool)
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        self.rotation = np.array([[c, -s], [s, c]])
        u = (np.arange(self.shape[0]) + .5) * cell_m - self.depth / 2
        v = (np.arange(self.shape[1]) + .5) * cell_m - self.width / 2
        self.u, self.v = np.meshgrid(u, v, indexing="ij")

    @property
    def fraction(self):
        return float(self.painted.mean())

    def update(self, hand_position):
        if hand_position[2] - self.surface > self.height_tolerance:
            return
        u, v = self.rotation.T @ (np.asarray(hand_position[:2]) - [self.x0, self.y0])
        if abs(u) > self.depth / 2 + self.pad_radius or abs(v) > self.width / 2 + self.pad_radius:
            return
        self.painted |= (self.u - u) ** 2 + (self.v - v) ** 2 <= self.pad_radius ** 2

    def draw(self, scene):
        size = np.array([self.cell / 2, self.cell / 2, .0005])
        mat = np.eye(3)
        mat[:2, :2] = self.rotation
        for i, j in zip(*np.nonzero(self.painted)):
            if scene.ngeom >= scene.maxgeom:
                break
            center = np.r_[self.rotation @ [self.u[i, j], self.v[i, j]] + [self.x0, self.y0], self.surface + .002]
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, size, center, mat.ravel(), PAINT)
            scene.ngeom += 1
