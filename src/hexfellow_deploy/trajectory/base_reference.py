"""Base reference computed from any hand trajectory, so the base anticipates the hand instead of
waiting until the arm strains.

The reference keeps the hand's starting offset from the base: base(t) = hand(t) - R(yaw(t)) * offset,
with yaw following the hand's turn about z. It is averaged over a time window, so small motions
(circles, wiping strokes) are left to the arm while the base glides along the overall path. Wiping laps
use Eva's recommended trajectory (wiping/base_reference.py) instead.
"""
import numpy as np


def _yaw_of(rotation):
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def auto_base_reference(trajectory, start_xy_yaw, side="right", window_s=3.0, lead_s=0.0, step_s=0.05,
                        keepout=None, min_clearance_m=0.03, sideways_only=False, sideways_from_s=0.):
    """Returns reference(t) -> np.array([x, y, yaw]) (odometry frame) for the trajectory.

    start_xy_yaw: the base pose at t = 0. window_s: averaging window (0 = none). lead_s: evaluate the
    reference this far ahead, so the base starts moving early. keepout: optional TableKeepOut; the
    reference is pushed out to min_clearance_m beyond it (the hard keep-out still applies on top).
    sideways_only: from sideways_from_s on, keep the forward position and heading the reference has then;
    only that base frame's y moves.
    """
    if not (np.isfinite(window_s) and window_s >= 0 and np.isfinite(lead_s) and lead_s >= 0):
        raise ValueError("window_s and lead_s must be finite and non-negative")
    start = np.asarray(start_xy_yaw, dtype=float)
    times = np.arange(0., trajectory.duration + step_s / 2, step_s)
    first = trajectory.sample(0.)[side]
    yaw0 = start[2]
    c, s = np.cos(yaw0), np.sin(yaw0)
    offset = np.array([[c, s], [-s, c]]) @ (first.position[:2] - start[:2])   # hand in the start base frame
    poses = np.empty((len(times), 3))
    for i, t in enumerate(times):
        hand = trajectory.sample(t)[side]
        turn = _yaw_of(hand.rotation @ first.rotation.T)
        yaw = yaw0 + turn
        c, s = np.cos(yaw), np.sin(yaw)
        poses[i] = np.r_[hand.position[:2] - np.array([[c, -s], [s, c]]) @ offset, yaw]
    poses[:, 2] = np.unwrap(poses[:, 2])
    if sideways_only:
        held = times >= sideways_from_s - 1e-9
        anchor = poses[held][0].copy()
        lateral = np.array([-np.sin(anchor[2]), np.cos(anchor[2])])
        poses[held, :2] = anchor[:2] + ((poses[held, :2] - anchor[:2]) @ lateral)[:, None] * lateral
        poses[held, 2] = anchor[2]
    half = int(round(window_s / step_s / 2))
    if half > 0:
        # Centered average whose window narrows toward the ends, so the reference starts at the start
        # pose and ends at the end pose instead of anticipating motion at t = 0.
        n = len(poses)
        sums = np.vstack([np.zeros(3), np.cumsum(poses, axis=0)])
        width = np.minimum(np.minimum(np.arange(n), n - 1 - np.arange(n)), half)
        lo, hi = np.arange(n) - width, np.arange(n) + width + 1
        poses = (sums[hi] - sums[lo]) / (2 * width + 1)[:, None]

    def reference(t):
        t = float(np.clip(t + lead_s, 0., trajectory.duration))
        pose = np.array([np.interp(t, times, poses[:, k]) for k in range(3)])
        if keepout is not None:
            short = min_clearance_m - keepout.clearance(pose[:2])
            if short > 0:
                pose[:2] += short * keepout.normal(pose[:2])
        return pose

    return reference



def path_reference(segments, start_xy_yaw):
    """reference(t) from an explicit base path: the trajectory document's 'base' list of segments (positions
    and rotations about z relative to the base's start pose). For paths the hand-path reference can't express,
    such as turning to face a table or stepping in and out between wiping rows."""
    from .trajectory import SegmentTrajectory
    origin = (np.zeros(3), np.eye(3))
    path = SegmentTrajectory({"hands": {"right": segments, "left": "hold"}}, {"right": origin, "left": origin})
    start = np.asarray(start_xy_yaw, dtype=float)
    c, s = np.cos(start[2]), np.sin(start[2])

    def reference(t):
        sample = path.sample(float(np.clip(t, 0., path.duration)))["right"]
        turn = np.arctan2(sample.rotation[1, 0], sample.rotation[0, 0])
        return np.r_[start[:2] + np.array([[c, -s], [s, c]]) @ sample.position[:2], start[2] + turn]

    return reference
