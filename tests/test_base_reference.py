"""Recommended base trajectory around the wiping table (no simulator or solver)."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from hexfellow_deploy.workspace import activate

WORKSPACE = activate(Path(__file__).resolve().parents[1])
from hexfellow_deploy.wiping.base_reference import BaseReferenceSettings, base_reference
from hexfellow_deploy.wiping.keepout import TableKeepOut
from hexfellow_deploy.wiping.path import facing_side, rz, wipe_lap

START = {"right": (np.array([0.45, -0.25, 0.9]), np.eye(3)), "left": (np.array([0.45, 0.25, 0.9]), np.eye(3))}
KEEPOUT = TableKeepOut.from_config(0.399, 0.05)


def lap(sides=4):
    pose, duration = wipe_lap(START, sides=sides)
    return pose, np.arange(0., duration, 0.05)


def test_starts_at_the_current_base_pose_and_moves_smoothly():
    pose, times = lap()
    reference = base_reference(pose, [0.02, -0.01, 0.1], KEEPOUT)
    path = np.array([reference(t) for t in times])
    np.testing.assert_allclose(path[0], [0.02, -0.01, 0.1], atol=1e-9)
    speed = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1) / 0.05
    wiping = times[1:] > 4.
    assert speed[wiping].max() < 0.2
    assert speed.max() < 0.45     # the 4 s lead-in to the first stroke briefly exceeds the IK's 0.4 m/s
    assert np.abs(np.diff(path[:, 2])).max() / 0.05 < 0.5     # the IK's yaw rate limit


def test_on_a_side_the_base_sits_behind_and_ahead_of_the_strokes():
    pose, _ = lap(sides=1)
    settings = BaseReferenceSettings()
    reference = base_reference(pose, np.zeros(3), settings=settings)
    t = 60.
    center = pose.stroke_frame(t)["center"][:2]
    np.testing.assert_allclose(reference(t), [center[0] - settings.behind_m, center[1] + settings.ahead_m,
                                              settings.yaw_offset_rad], atol=1e-9)


def test_stays_out_past_the_keep_out_line_all_the_way_round():
    pose, times = lap()
    settings = BaseReferenceSettings()
    reference = base_reference(pose, np.zeros(3), KEEPOUT, settings)
    clearance = [KEEPOUT.clearance(reference(t)[:2]) for t in times if pose.stroke_frame(t)["lead"] >= 1.]
    assert min(clearance) >= settings.min_clearance_m - 1e-9


def test_stays_close_enough_for_the_hand_to_reach_the_band():
    # Verified statically in sim: from 0.62 m out and 0.25 m ahead the hand reaches the far end of the band.
    pose, times = lap()
    settings = BaseReferenceSettings()
    reference = base_reference(pose, np.zeros(3), KEEPOUT, settings)
    for t in times:
        frame = pose.stroke_frame(t)
        if frame["lead"] < 1. or frame["corner"] is not None:
            continue
        hand = pose(t)["right"][0][:2]
        assert np.linalg.norm(hand - reference(t)[:2]) < np.hypot(settings.behind_m + 0.125, settings.ahead_m) + 0.02


def test_corners_swing_round_the_table_corner_without_cutting_in():
    pose, times = lap()
    reference = base_reference(pose, np.zeros(3), KEEPOUT)
    turned = []
    for t in times:
        corner = pose.stroke_frame(t)["corner"]
        if corner is None:
            continue
        xy = reference(t)[:2]
        assert np.linalg.norm(xy - corner["table_corner"]) > KEEPOUT.inflation_m
        turned.append(reference(t)[2])
    assert np.ptp(turned) > np.radians(260)                    # three corners, turning the same way


@pytest.mark.parametrize("changes", [dict(behind_m=0.), dict(ahead_m=np.nan), dict(min_clearance_m=-0.01)])
def test_rejects_bad_settings(changes):
    with pytest.raises(ValueError):
        BaseReferenceSettings(**changes)


def test_needs_a_wipe_lap_pose():
    with pytest.raises(ValueError):
        base_reference(lambda t: None, np.zeros(3))


def sensed_table(tmp_path, pose_xyyaw, size_m=(0.6, 1.8)):
    """A table description as table sensing writes it: same schema, different pose and size."""
    path = tmp_path / "sensed_table.yaml"
    path.write_text(yaml.safe_dump({"table": {"size_m": list(size_m), "surface_height_m": 0.74,
                                              "pose_odometry_xyyaw": [float(v) for v in pose_xyyaw]}}))
    return path


@pytest.mark.parametrize("base_xy, side", [([0., 0.], 0), ([0.85, 1.6], 1), ([1.9, 0.], 2), ([0.85, -1.6], 3)])
def test_facing_side_is_the_side_the_base_is_outside_of(base_xy, side):
    assert facing_side({"pose_odometry_xyyaw": [0.85, 0., 0.], "size_m": [0.5, 2.0]}, base_xy) == side


def test_a_base_facing_the_near_side_plans_the_same_lap_as_before():
    pose, duration = wipe_lap(START)
    placed, _ = wipe_lap(START, base_xy_yaw=[0., 0., 0.])
    for t in np.linspace(0., duration, 40):
        for side in ("left", "right"):
            np.testing.assert_allclose(placed(t)[side][0], pose(t)[side][0], atol=1e-12)
            np.testing.assert_allclose(placed(t)[side][1], pose(t)[side][1], atol=1e-12)


def test_plans_around_a_sensed_table_from_where_the_robot_is(tmp_path):
    center, table_yaw = np.array([0.3, 1.5]), 2.0
    table = sensed_table(tmp_path, [*center, table_yaw])
    to_odometry = rz(table_yaw)[:2, :2]
    inward = to_odometry @ [0., -1.]                       # into the table from its +y side (side 1)
    inward_yaw = np.arctan2(inward[1], inward[0])
    base = np.r_[center + to_odometry @ [0., 1.4], inward_yaw + 0.4]   # beside that side, 0.4 rad off square
    carried = rz(base[2])
    start = {s: (np.r_[base[:2], 0.] + carried @ p, carried @ R) for s, (p, R) in START.items()}
    assert facing_side(yaml.safe_load(table.read_text())["table"], base[:2]) == 1

    pose, duration = wipe_lap(start, table, sides=4, base_xy_yaw=base)
    np.testing.assert_allclose(pose.inward0, inward, atol=1e-12)
    first_stroke = pose(4.)["right"][0]                    # the end of wipe_lap's 4 s lead-in
    local = to_odometry.T @ (first_stroke[:2] - center)
    np.testing.assert_allclose([local[1], first_stroke[2]], [1.8 / 2 - 0.03, 0.74 + 0.03], atol=1e-9)
    # The pad meets the side as in the nominal lap, where the base starts square to the near side.
    nominal, _ = wipe_lap(START)
    np.testing.assert_allclose(pose(4.)["right"][1], rz(inward_yaw) @ nominal(4.)["right"][1], atol=1e-9)

    keepout = TableKeepOut.from_config(0.399, 0.05, path=table)
    reference = base_reference(pose, base, keepout)
    np.testing.assert_allclose(reference(0.), base, atol=1e-9)
    wiping = [t for t in np.arange(0., duration, 0.05) if pose.stroke_frame(t)["lead"] >= 1.]
    assert min(keepout.clearance(reference(t)[:2]) for t in wiping) >= BaseReferenceSettings().min_clearance_m - 1e-9


def test_from_far_away_the_base_keeps_pace_with_the_hand_in_the_lead_in():
    # After backing off to sense the table, the base starts about 1 m from its first-stroke pose.
    base = np.array([-0.85, 0., 0.])
    start = {s: (p + [-0.85, 0., 0.], R) for s, (p, R) in START.items()}
    pose, _ = wipe_lap(start, lead_in_s=10., base_xy_yaw=base)
    reference = base_reference(pose, base, KEEPOUT)
    first = reference(pose.lead_in_s)
    for t in np.linspace(0., pose.lead_in_s, 21):
        lead = pose.stroke_frame(t)["lead"]
        np.testing.assert_allclose(reference(t)[:2], base[:2] + lead * (first[:2] - base[:2]), atol=1e-9)
        hand = pose(t)["right"][0]
        np.testing.assert_allclose(hand, start["right"][0] + lead * (pose(pose.lead_in_s)["right"][0] - start["right"][0]),
                                   atol=1e-9)
