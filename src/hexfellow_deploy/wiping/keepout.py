"""Base keep-out around the wiping table: geometry only, no solver.

The table is a rectangle in the odometry frame, inflated by the base footprint (a circle of
``radius_m`` around the base origin) plus ``margin_m``. All positions are base x, y in the odometry
frame; the base yaw does not matter for a circular footprint.

``constraint(p0)`` linearizes the keep-out at ``p0`` into one half-plane ``n @ p >= b``. Outside the
table, ``n`` points from the closest point on the table to ``p0``, so it is an edge's outward normal
beside a side and turns smoothly around a corner. Because the inflated table is convex, every point
of that half-plane satisfies the keep-out; the row is exact at ``p0``. Inside the table, ``n`` is the
outward normal of the nearest edge, so a base that got in is pushed out the shortest way.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .table import LEG_SIZE_M, TABLE_CONFIG, leg_centers

_EPS = 1e-12


@dataclass(frozen=True)
class TableKeepOut:
    center_xy: tuple
    yaw: float
    size_m: tuple  # (depth along table x, width along table y)
    radius_m: float
    margin_m: float = 0.0

    def __post_init__(self):
        values = [*self.center_xy, self.yaw, *self.size_m, self.radius_m, self.margin_m]
        if len(self.center_xy) != 2 or len(self.size_m) != 2 or not np.all(np.isfinite(values)):
            raise ValueError("Keep-out needs a finite 2D center, yaw and size")
        if min(self.size_m) <= 0 or self.radius_m < 0 or self.margin_m < 0:
            raise ValueError("Table size must be positive; radius and margin must not be negative")

    @classmethod
    def from_table(cls, table, radius_m, margin_m=0.0):
        """From the ``table`` section of the shared table description."""
        x, y, yaw = table["pose_odometry_xyyaw"]
        return cls((float(x), float(y)), float(yaw), tuple(map(float, table["size_m"])),
                   float(radius_m), float(margin_m))

    @classmethod
    def from_config(cls, radius_m, margin_m=0.0, path=TABLE_CONFIG):
        return cls.from_table(yaml.safe_load(Path(path).read_text())["table"], radius_m, margin_m)

    def for_table(self, table):
        """The same footprint and margin around another table section."""
        return TableKeepOut.from_table(table, self.radius_m, self.margin_m)

    @property
    def inflation_m(self):
        return self.radius_m + self.margin_m

    @property
    def _rotation(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    @property
    def _half(self):
        return np.asarray(self.size_m) / 2

    def polygon(self):
        """Table corners in the odometry frame, counterclockwise from above, starting near-right."""
        local = self._half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return local @ self._rotation.T + np.asarray(self.center_xy)

    def _nearest(self, xy):
        """Signed distance to the table (negative inside), closest boundary point and outward normal."""
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            raise ValueError("Base position must be a finite (x, y)")
        rotation, half = self._rotation, self._half
        local = rotation.T @ (xy - np.asarray(self.center_xy))
        outside = np.abs(local) - half
        if np.any(outside > _EPS):
            closest = np.clip(local, -half, half)
            offset = local - closest
            distance = float(np.linalg.norm(offset))
            normal = offset / distance
        else:
            # Inside or on the boundary: the edge with the least depth, ties to the table's x edges.
            axis = int(np.argmax(outside))
            sign = 1.0 if local[axis] >= 0 else -1.0
            distance = float(outside[axis])
            normal = np.zeros(2)
            normal[axis] = sign
            closest = local.copy()
            closest[axis] = sign * half[axis]
        return distance, rotation @ closest + np.asarray(self.center_xy), rotation @ normal

    def table_distance(self, xy):
        """Signed distance from the base origin to the bare table, negative inside it."""
        return self._nearest(xy)[0]

    def clearance(self, xy):
        """Signed distance to the inflated table: at least zero means the keep-out holds."""
        return self._nearest(xy)[0] - self.inflation_m

    def closest_point(self, xy):
        return self._nearest(xy)[1]

    def normal(self, xy):
        """Unit direction in which the clearance grows fastest at this base position."""
        return self._nearest(xy)[2]

    def constraint(self, xy):
        """Half-plane ``(n, b)`` with ``n @ p >= b`` for base positions ``p``, linearized at ``xy``.

        ``n @ xy - b`` equals ``clearance(xy)``.
        """
        _, closest, normal = self._nearest(xy)
        return normal, float(normal @ closest + self.inflation_m)


@dataclass(frozen=True)
class UnderTableKeepOut:
    """Lets the low chassis go under the tabletop. ``top`` keeps what is at tabletop height (the column) out of
    the table; ``legs`` keep the chassis clear of each leg. Same queries as TableKeepOut, answered by whichever
    is closest, so the IK's half-plane each tick comes from the nearest obstacle."""
    top: TableKeepOut
    legs: tuple

    @classmethod
    def from_table(cls, table, column_radius_m, chassis_radius_m, margin_m=0.0):
        x, y, yaw = (float(v) for v in table["pose_odometry_xyyaw"])
        c, s = np.cos(yaw), np.sin(yaw)
        legs = tuple(TableKeepOut((x + c * lx - s * ly, y + s * lx + c * ly), yaw, (LEG_SIZE_M, LEG_SIZE_M),
                                  float(chassis_radius_m), float(margin_m)) for lx, ly in leg_centers(table))
        return cls(TableKeepOut.from_table(table, column_radius_m, margin_m), legs)

    @classmethod
    def from_config(cls, column_radius_m, chassis_radius_m, margin_m=0.0, path=TABLE_CONFIG):
        return cls.from_table(yaml.safe_load(Path(path).read_text())["table"], column_radius_m, chassis_radius_m,
                              margin_m)

    def for_table(self, table):
        return UnderTableKeepOut.from_table(table, self.top.radius_m, self.legs[0].radius_m, self.top.margin_m)

    @property
    def radius_m(self):
        return self.top.radius_m

    @property
    def margin_m(self):
        return self.top.margin_m

    def _nearest(self, xy):
        return min((self.top, *self.legs), key=lambda keepout: keepout.clearance(xy))

    def polygon(self):
        return self.top.polygon()

    def table_distance(self, xy):
        return self.top.table_distance(xy)

    def clearance(self, xy):
        return self._nearest(xy).clearance(xy)

    def closest_point(self, xy):
        return self._nearest(xy).closest_point(xy)

    def normal(self, xy):
        return self._nearest(xy).normal(xy)

    def constraint(self, xy):
        return self._nearest(xy).constraint(xy)
