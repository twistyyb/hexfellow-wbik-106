"""Box pickup: the planner's choices and refusals, and the box pose from tag corners."""
import math

import cv2
import numpy as np
import pytest
import yaml

from hexfellow_deploy.box.plan import LIFT_M, MIN_CLEARANCE_M, BoxMove, Unreachable
from hexfellow_deploy.box.scene import PLATFORM, SCENE, TABLE, from_edge, support_height, tag_poses
from hexfellow_deploy.box.sensing import BoxDetector

CONFIG = yaml.safe_load(SCENE.read_text())
HALF = CONFIG["box"]["size_m"] / 2


def move(support, height=None, **start):
    start = {**CONFIG["box_start"][support], **start}
    x, y, yaw = from_edge(CONFIG, start["inset_m"], start["left_m"], math.radians(start["yaw_deg"]))
    z = (support_height(CONFIG, support) if height is None else height) + HALF
    table = dict(CONFIG["table"])
    return BoxMove(table, np.array([x, y, z, yaw]), CONFIG)


@pytest.mark.parametrize("source, target", [(TABLE, PLATFORM), (PLATFORM, TABLE)])
def test_carry_uses_the_lift_keeps_clear_and_does_not_stop(source, target):
    plan = move(source)
    carry = plan.carry()
    assert (plan.source, plan.target) == (source, target)
    assert (float(carry.lift(0)), float(carry.lift(carry.duration))) == pytest.approx((LIFT_M[source], LIFT_M[target]))
    assert plan.planned_clearance_m >= MIN_CLEARANCE_M
    times = np.linspace(0, carry.duration, 600)
    hands = [carry.hands(t, 0.0) for t in times]
    middle = np.array([(h["left"][0] + h["right"][0]) / 2 for h in hands])
    speed = np.linalg.norm(np.diff(middle, axis=0), axis=1) / np.diff(times)
    assert speed[30:-30].min() > 0.01
    base = np.linalg.norm(np.gradient([carry.base(t)[:2] for t in times], times, axis=0), axis=1)
    lift = np.abs(np.gradient([float(carry.lift(t)) for t in times], times))
    assert np.mean((base > 0.01) & (lift > 0.005)) > 0.5
    assert middle[-1][2] - middle[0][2] == pytest.approx(plan.goal[2] - plan.start[2])


@pytest.mark.parametrize("support, start, reason", [
    (PLATFORM, dict(height=0.0), "too low"),
    (TABLE, dict(inset_m=0.30), "in from the table edge"),
    (TABLE, dict(yaw_deg=35), "is turned"),
    (PLATFORM, dict(yaw_deg=15), "is turned"),
])
def test_boxes_out_of_reach_are_refused(support, start, reason):
    with pytest.raises(Unreachable, match=reason):
        move(support, **start)


def test_box_pose_from_tag_corners():
    detector = BoxDetector(CONFIG["box"])
    k = np.array([[1055.0, 0, 960], [0, 1055.0, 540], [0, 0, 1]])
    pitch = math.radians(40)
    R = np.column_stack([[0, -1, 0], [-math.sin(pitch), 0, -math.cos(pitch)], [math.cos(pitch), 0, -math.sin(pitch)]])
    camera = np.array([0.1, 0.0, 1.3])
    yaw, center = math.radians(20), np.array([1.0, 0.1, 0.8])
    box = cv2.Rodrigues(np.array([0, 0, yaw]))[0]
    corners, ids = [], []
    for tag, (middle, rotation) in tag_poses(CONFIG["box"]).items():
        if (box @ rotation[:, 2]) @ (camera - center - box @ middle) > 0.05:
            points = (detector.corners[tag] @ box.T + center - camera) @ R
            corners.append(((points[:, :2] / points[:, 2:]) * k[0, 0] + k[:2, 2]).astype(np.float32).reshape(1, 4, 2))
            ids.append(tag)
    seen = detector.detect(corners, np.array(ids), k, R, camera)
    np.testing.assert_allclose(seen["center_base"], center, atol=1e-3)
    assert seen["yaw_base"] == pytest.approx(yaw, abs=1e-3)
