"""Where the right hand can write, given where the chassis may not go.

Everything is in the sheet frame: u to the right and v inward from the area's close-left corner (the same frame the
wipe plans use). The hand sits a fixed distance ahead of and to the right of the base centre; the arm reaches a little
further around that point. The chassis may not go further under the table than max_under, and its right side must stay
clear of the table's right leg, so the points the hand can hold while the chassis obeys that form a rectangle; the
arm's reach rounds its corners. Intersected with the film, that is the writable area.
"""
import cv2
import numpy as np

GRASP_AHEAD_M = .5659          # hand ahead of the base centre
HAND_RIGHT_M = .2453           # hand right of the base centre
FRONT_M = .309                 # chassis front ahead of the base centre
CHASSIS_HALF_WIDTH_M = .23
LEG_CLEARANCE_M = .05
ARM_REACH_M = .075             # how far the arm reaches around its nominal hand point (the wipe circles use 0.08)


def hand_limits(leg_u_m=None, max_under_m=.11):
    """(u_max, v_max) of the nominal hand point: where the hand is held with the arm at its usual posture."""
    u_max = np.inf if leg_u_m is None else leg_u_m - LEG_CLEARANCE_M - CHASSIS_HALF_WIDTH_M + HAND_RIGHT_M
    return u_max, GRASP_AHEAD_M - FRONT_M + max_under_m


def reach_mask(film_uv, leg_u_m=None, max_under_m=.11, arm_reach_m=ARM_REACH_M, step_m=.005, margin_m=.05):
    """(mask, u0, v0, step): True where the hand can write on the film (rows are v, columns are u)."""
    film = np.asarray(film_uv, float)
    u0, v0 = film.min(axis=0) - margin_m
    u1, v1 = film.max(axis=0) + margin_m
    u = u0 + step_m * np.arange(int(np.ceil((u1 - u0) / step_m)) + 1)
    v = v0 + step_m * np.arange(int(np.ceil((v1 - v0) / step_m)) + 1)
    uu, vv = np.meshgrid(u, v)
    u_max, v_max = hand_limits(leg_u_m, max_under_m)
    outside_u, outside_v = np.maximum(uu - u_max, 0.), np.maximum(vv - v_max, 0.)
    near = np.hypot(outside_u, outside_v) <= arm_reach_m
    inside = np.zeros(uu.shape, np.uint8)
    cv2.fillPoly(inside, [np.round((film - [u0, v0]) / step_m).astype(np.int32)], 1)
    return near & (inside > 0), u0, v0, step_m


def contains(mask_info, points_uv):
    """Boolean per point: inside the writable area."""
    mask, u0, v0, step = mask_info
    pts = np.asarray(points_uv, float)
    col = np.round((pts[:, 0] - u0) / step).astype(int)
    row = np.round((pts[:, 1] - v0) / step).astype(int)
    ok = (col >= 0) & (col < mask.shape[1]) & (row >= 0) & (row < mask.shape[0])
    result = np.zeros(len(pts), bool)
    result[ok] = mask[row[ok], col[ok]]
    return result


def polygons(mask_info, epsilon_m=.004):
    """The writable area's outline(s) as lists of [u, v] points."""
    mask, u0, v0, step = mask_info
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for contour in found:
        contour = cv2.approxPolyDP(contour, epsilon_m / step, True).reshape(-1, 2)
        if len(contour) >= 3:
            out.append([[round(float(u0 + c * step), 4), round(float(v0 + r * step), 4)] for c, r in contour])
    return out


def to_uv(view, points_odom):
    """Odometry-frame points -> sheet frame of a plan's area_view."""
    corner, right, inward = (np.asarray(view[k], float) for k in ('corner', 'right', 'inward'))
    d = np.asarray(points_odom, float) - corner
    return np.c_[d @ right, d @ inward]


def to_odom(view, points_uv):
    corner, right, inward = (np.asarray(view[k], float) for k in ('corner', 'right', 'inward'))
    p = np.asarray(points_uv, float)
    return corner + np.outer(p[:, 0], right) + np.outer(p[:, 1], inward)


def reach_polygons_odom(view, leg_u_m=None, max_under_m=.11):
    """The writable area's outline(s) in the odometry frame, for a plan's area_view (needs table, corner, right, inward)."""
    info = reach_mask(to_uv(view, view['table']), leg_u_m, max_under_m)
    return [[[round(float(x), 4) for x in p] for p in to_odom(view, poly)] for poly in polygons(info)]
