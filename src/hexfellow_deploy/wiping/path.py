from pathlib import Path

import numpy as np
import yaml

from .table import TABLE_CONFIG


def smooth(t, duration):
    a = np.clip(t / duration, 0., 1.)
    return a * a * a * (a * (6 * a - 15) + 10)


def tilted_down(rotation, toward, tilt_deg, fraction=1.0):
    t = np.radians(tilt_deg)
    goal = np.sin(t) * np.asarray(toward, dtype=float) + np.array([0., 0., -np.cos(t)])
    approach = rotation[:, 2]
    axis = np.cross(approach, goal)
    angle = fraction * np.arctan2(np.linalg.norm(axis), approach @ goal)
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K) @ rotation


def zigzag(start, table_path=TABLE_CONFIG, band=(0.03, 0.25), end_margin=0.1, advance_m_s=0.03,
           stroke_period_s=3.0, clearance=0.03, tilt_deg=30.0, lead_in_s=4.0):
    """Right hand zigzags across the near long side's reachable band; the left hand slides along the table with it.

    start: {side: (position, rotation)} in the odometry frame, with the base at the odometry origin.
    Returns (pose(t) -> same form, duration_s).
    """
    table = yaml.safe_load(Path(table_path).read_text())["table"]
    x0, y0, yaw = table["pose_odometry_xyyaw"]
    depth, width = table["size_m"]
    c, s = np.cos(yaw), np.sin(yaw)
    to_odometry = np.array([[c, -s], [s, c]])
    inward, along = to_odometry[:, 0], to_odometry[:, 1]
    z = table["surface_height_m"] + clearance
    near_edge, half_length = -depth / 2, width / 2 - end_margin
    sweep_s = 2 * half_length / advance_m_s

    def table_point(u, v):
        return np.r_[np.array([x0, y0]) + to_odometry @ [u, v], z]

    first = table_point(near_edge + band[0], -half_length)

    def right(t):
        if t < lead_in_s:
            return start["right"][0] + smooth(t, lead_in_s) * (first - start["right"][0])
        t = min(t - lead_in_s, sweep_s)
        u = near_edge + band[0] + (band[1] - band[0]) * (1 - np.cos(2 * np.pi * t / stroke_period_s)) / 2
        return table_point(u, -half_length + advance_m_s * t)

    def pose(t, base_xyyaw=None):
        p = right(t)
        left = (start["left"][0] + np.r_[along * (along @ (p - start["right"][0])[:2]), 0.], start["left"][1])
        rotation = tilted_down(start["right"][1], [*inward, 0.], tilt_deg, smooth(t, lead_in_s))
        return {"right": (p, rotation), "left": left}

    return pose, lead_in_s + sweep_s
