"""Recommended base trajectory around the wiping table (no simulator or solver)."""
from pathlib import Path

import numpy as np
import pytest

from hexfellow_deploy.workspace import activate

WORKSPACE = activate(Path(__file__).resolve().parents[1])
from hexfellow_deploy.wiping.base_reference import BaseReferenceSettings, base_reference
from hexfellow_deploy.wiping.keepout import TableKeepOut
from hexfellow_deploy.wiping.path import wipe_lap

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
