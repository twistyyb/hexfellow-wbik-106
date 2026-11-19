"""Recommended base trajectory for wiping: a soft reference the whole-body IK follows.

The base pose is placed in the frame of the current stroke: ``behind_m`` out from the stroke center (away
from the table), ``ahead_m`` along the direction of travel, and yawed ``yaw_offset_rad`` from the side.

Defaults are chosen for reach, not just comfort. Left alone, the whole-body IK sits on average 0.70 m out,
0.38 m ahead and yawed 26 degrees, but it only reaches the far end of the wiping band (0.28 m in from the
edge) by lunging the base in on every stroke. Holding the base still on the sim model with the
GP80 pad tilted 30 degrees, the hand reaches the whole band (0.03-0.28 m in, error < 1 mm) from
0.62 m out and 0.25 m ahead; 0.66 m out already leaves it 17 mm short at the far end, and 0.70 m 72 mm short.
0.62 m out puts the base origin about 0.47 m from the edge, just outside the 0.449 m keep-out line, so
``min_clearance_m`` holds it 3 cm beyond the line. Re-check reach if the band, tilt, footprint or margin change.

The stroke frame comes from ``wipe_lap``'s ``pose.stroke_frame(t)``, which is smooth through corners.
With a keep-out, the reference is pushed out to at least ``min_clearance_m`` beyond the keep-out line;
the hard keep-out still applies on top of it. All poses are base origin (x, y, yaw) in the odometry frame.
"""
from dataclasses import dataclass

import numpy as np

from .path import rz


@dataclass(frozen=True)
class BaseReferenceSettings:
    behind_m: float = 0.62        # out from the stroke center, away from the table
    ahead_m: float = 0.25         # along the direction of travel
    yaw_offset_rad: float = np.radians(26.)
    min_clearance_m: float = 0.03  # beyond the keep-out line

    def __post_init__(self):
        values = (self.behind_m, self.ahead_m, self.yaw_offset_rad, self.min_clearance_m)
        if not np.all(np.isfinite(values)) or self.behind_m <= 0 or self.min_clearance_m < 0:
            raise ValueError("Base reference needs a finite positive behind_m and non-negative clearance")


def base_reference(pose, start_xy_yaw, keepout=None, settings=BaseReferenceSettings()):
    """Returns reference(t) -> np.array([x, y, yaw]) for a ``wipe_lap`` pose function.

    start_xy_yaw: the base pose when the lap starts; the lead-in blends from it to the first reference
    with the same timing as the hands. keepout: a TableKeepOut, or None.
    """
    if not callable(getattr(pose, "stroke_frame", None)) or not hasattr(pose, "lead_in_s"):
        raise ValueError("Base reference needs a wipe_lap pose with stroke_frame()")
    start = np.asarray(start_xy_yaw, dtype=float)
    if start.shape != (3,) or not np.all(np.isfinite(start)):
        raise ValueError("Start pose must be a finite (x, y, yaw)")
    inward0 = np.asarray(pose.inward0, dtype=float)
    along0 = np.array([-inward0[1], inward0[0]])
    yaw0 = float(np.arctan2(inward0[1], inward0[0]))

    def on_side(center, turn):
        R = rz(turn)[:2, :2]
        return np.asarray(center[:2]) - settings.behind_m * (R @ inward0) + settings.ahead_m * (R @ along0)

    def in_stroke_frame(t):
        frame = pose.stroke_frame(t)
        turn, corner = frame["turn"], frame["corner"]
        if corner is None:
            xy = on_side(frame["center"], turn)
        else:
            # Swing around the table corner: interpolate angle and radius about it between the side
            # poses before and after, so the base keeps its distance instead of cutting across.
            pivot = np.asarray(corner["table_corner"])
            a0, a1 = (on_side(*corner["before"]) - pivot), (on_side(*corner["after"]) - pivot)
            angle0, angle1 = np.arctan2(a0[1], a0[0]), np.arctan2(a1[1], a1[0])
            sweep = corner["after"][1] - corner["before"][1]          # the side's turn, e.g. -pi/2
            delta = np.arctan2(np.sin(angle1 - angle0), np.cos(angle1 - angle0))
            if np.sign(delta) != np.sign(sweep):                     # go round the same way as the hand
                delta -= np.sign(delta) * 2 * np.pi
            f = corner["fraction"]
            angle = angle0 + f * delta
            radius = (1 - f) * np.linalg.norm(a0) + f * np.linalg.norm(a1)
            xy = pivot + radius * np.array([np.cos(angle), np.sin(angle)])
        if keepout is not None:
            short = settings.min_clearance_m - keepout.clearance(xy)
            if short > 0:
                xy = xy + short * keepout.normal(xy)
        return np.r_[xy, yaw0 + turn + settings.yaw_offset_rad], frame["lead"]

    first_pose = in_stroke_frame(pose.lead_in_s)[0]

    def reference(t):
        target, lead = in_stroke_frame(t)
        if lead >= 1.:
            return target
        # Lead-in: the hands move from their start to the first stroke with smooth(t), and lead is that blend.
        # The base blends the same way to its first-stroke pose, so it keeps up when it starts far away.
        target, a = first_pose, lead
        yaw = start[2] + a * np.arctan2(np.sin(target[2] - start[2]), np.cos(target[2] - start[2]))
        xy = start[:2] + a * (target[:2] - start[:2])
        if keepout is not None:
            short = settings.min_clearance_m - keepout.clearance(xy)
            if short > 0:
                xy = xy + short * keepout.normal(xy)
        return np.r_[xy, yaw]

    return reference
