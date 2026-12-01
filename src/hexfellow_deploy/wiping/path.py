from pathlib import Path

import numpy as np
import yaml

from .table import TABLE_CONFIG


def smooth(t, duration):
    a = np.clip(t / duration, 0., 1.)
    return a * a * a * (a * (6 * a - 15) + 10)


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def tilted_down(rotation, toward, tilt_deg, fraction=1.0):
    t = np.radians(tilt_deg)
    goal = np.sin(t) * np.asarray(toward, dtype=float) + np.array([0., 0., -np.cos(t)])
    approach = rotation[:, 2]
    axis = np.cross(approach, goal)
    angle = fraction * np.arctan2(np.linalg.norm(axis), approach @ goal)
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K) @ rotation


def facing_side(table, base_xy):
    """Index of the table side the base is outside of: 0 the -x side (the near side in the nominal
    description), then 1 +y, 2 +x, 3 -y, the order a lap goes round. table: the description's table section."""
    x0, y0, yaw = table["pose_odometry_xyyaw"]
    local = rz(yaw)[:2, :2].T @ (np.asarray(base_xy, dtype=float) - [x0, y0])
    depth, width = table["size_m"]
    outside = [-local[0] - depth / 2, local[1] - width / 2, local[0] - depth / 2, -local[1] - width / 2]
    return int(np.argmax(outside))


def wipe_lap(start, table_path=TABLE_CONFIG, pattern="zigzag", sides=4, band=(0.03, 0.28), end_margin=0.03,
             stroke_spacing_m=0.09, stroke_period_s=3.0, clearance=0.03, tilt_deg=30.0, lead_in_s=4.0, corner_s=10.0,
             base_xy_yaw=None):
    """Right hand wipes the reachable band of each side in turn, going around the table.

    pattern: "zigzag" sweeps back and forth across the band; "circles" traces circles as wide as the band.
    stroke_spacing_m: how far along the edge the hand moves per stroke.

    Sides start with the near long side and continue around its left-hand end. Each side repeats the same
    pattern; at a corner the hand, its tilt and the left hand turn 90 degrees together. The left hand
    keeps its starting offset from the stroke center, turned with the side.
    start: {side: (position, rotation)} in the odometry frame. Returns (pose(t) -> same form, duration_s).
    table_path: a table description, nominal or sensed (same schema).
    base_xy_yaw: the base's odometry pose at the start. When given, the lap starts on the side the base is
    outside of (``facing_side``), and the hands turn during the lead-in by the base's heading relative to
    that side. Without it, the lap starts on the near (-x) side with the base assumed to face it.
    """
    table = yaml.safe_load(Path(table_path).read_text())["table"]
    advance_m_s = stroke_spacing_m / stroke_period_s
    x0, y0, yaw = table["pose_odometry_xyyaw"]
    depth, width = table["size_m"]
    z = table["surface_height_m"] + clearance
    first = 0 if base_xy_yaw is None else facing_side(table, base_xy_yaw[:2])
    edges = []
    for k in range(sides):
        turn, side_turn = -k * np.pi / 2, -(first + k) * np.pi / 2   # from the first side; from the table's -x side
        inward, along = rz(yaw + side_turn)[:2, 0], rz(yaw + side_turn)[:2, 1]
        across, length = (depth, width) if (first + k) % 2 == 0 else (width, depth)
        corner = rz(yaw + side_turn)[:2, :2] @ [-across / 2, -length / 2] + [x0, y0]
        edges.append((turn, inward, along, corner, length - 2 * end_margin))
    align = 0.
    if base_xy_yaw is not None:
        inward_yaw = yaw - first * np.pi / 2
        align = float(np.arctan2(np.sin(inward_yaw - base_xy_yaw[2]), np.cos(inward_yaw - base_xy_yaw[2])))

    radius = (band[1] - band[0]) / 2

    def on_side(k, t, stroke=True):
        _, inward, along, corner, _ = edges[k]
        phase = 2 * np.pi * t / stroke_period_s
        u = band[0] + radius * (1 - np.cos(phase) if stroke else 1)
        v = end_margin + advance_m_s * t + (radius * np.sin(phase) if stroke and pattern == "circles" else 0)
        return np.r_[corner + along * v + inward * u, z]

    def side_s(k):
        return edges[k][4] / advance_m_s

    segments = []
    for k in range(sides):
        segments.append(("side", k, side_s(k)))
        if k + 1 < sides:
            segments.append(("corner", k, corner_s))

    right_start, left_start = start["right"][0], start["left"][0]
    first_stroke, first_center = on_side(0, 0.), on_side(0, 0., False)
    inward0 = np.r_[edges[0][1], 0.]
    behind = inward0 * (inward0 @ (right_start - first_center))
    offset = left_start - right_start

    def state(t):
        if t < lead_in_s:
            a = smooth(t, lead_in_s)
            return right_start + a * (first_stroke - right_start), right_start + a * (first_center - right_start), 0., a
        t -= lead_in_s
        for i, (kind, k, duration) in enumerate(segments):
            if t <= duration or i == len(segments) - 1:
                t = min(t, duration)
                if kind == "side":
                    return on_side(k, t), on_side(k, t, False), edges[k][0], 1.
                a = smooth(t, duration)
                p0, p1 = on_side(k, side_s(k)), on_side(k + 1, 0.)
                c0, c1 = on_side(k, side_s(k), False), on_side(k + 1, 0., False)
                return p0 + a * (p1 - p0), c0 + a * (c1 - c0), edges[k][0] - a * np.pi / 2, 1.
            t -= duration

    def pose(t):
        p, c, turn, lead = state(t)
        R, R_hands = rz(turn), rz(turn + lead * align)
        right_rotation = tilted_down(R_hands @ start["right"][1], R @ inward0, tilt_deg, lead)
        left = c + R_hands @ offset + lead * (R @ behind)
        return {"right": (p, right_rotation), "left": (left, R_hands @ start["left"][1])}

    def stroke_frame(t):
        """The band center the strokes oscillate about and the side's rotation from the first side.

        Returns dict(center, turn, lead, corner): lead is the lead-in fraction (1 after it); corner is
        None on a side, else dict(fraction, table_corner, before=(center, turn), after=(center, turn))
        with the smooth 0-1 progress through the corner and the stroke frames it joins.
        """
        _, c, turn, lead = state(t)
        corner = None
        rest = t - lead_in_s
        if rest > 0:
            for i, (kind, k, duration) in enumerate(segments):
                if rest <= duration or i == len(segments) - 1:
                    if kind == "corner":
                        _, _, along, start_corner, usable = edges[k]
                        corner = dict(
                            fraction=float(smooth(min(rest, duration), duration)),
                            table_corner=start_corner + along * (usable + 2 * end_margin),
                            before=(on_side(k, side_s(k), False), edges[k][0]),
                            after=(on_side(k + 1, 0., False), edges[k + 1][0]))
                    break
                rest -= duration
        return dict(center=c, turn=turn, lead=lead, corner=corner)

    pose.stroke_frame = stroke_frame
    pose.inward0 = inward0[:2].copy()
    pose.lead_in_s = lead_in_s
    return pose, lead_in_s + sum(duration for *_, duration in segments)
