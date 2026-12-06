"""The pick-wipe trajectory: both hands, gripper tags, the grip time budget and where the fingertips go."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from hexfellow_deploy.workspace import activate

WORKSPACE = activate(Path(__file__).resolve().parents[1])
from hexfellow_deploy.trajectory import FollowOptions, trajectory_from_spec

spec = importlib.util.spec_from_file_location("make_pick_wipe", WORKSPACE / "scripts/make_pick_wipe.py")
pick = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pick)
TABLE, LIFT, FORWARD = 0.75, 0.365, 0.30
BOTTLE = [0.85, 0.25, TABLE + 0.215]


def _start(lift=LIFT):
    position, rotation = pick.carry_pose(lift)
    return {"left": (position, rotation), "right": (position * [1, -1, 1], rotation)}


def _fingertip(sample):
    return sample.position + sample.rotation @ pick.FINGERTIP_IN_PAD_M


def test_both_hands_last_equally_and_the_tags_are_open_close_open():
    document = yaml.safe_load(yaml.safe_dump(pick.build(BOTTLE, LIFT, FORWARD, table_height_m=TABLE)))
    left, right = (sum(s["duration"] for s in document["hands"][side]) for side in ("left", "right"))
    assert left == pytest.approx(right)
    assert document["stages"][-1][2] == pytest.approx(left)
    events = pick.gripper_events(document)
    assert [kind for _, kind in events] == ["open", "close", "open"]
    pick_from = document["stages"][2][1]
    assert events[1][0] == pytest.approx(pick_from + pick.APPROACH_S + pick.DESCEND_S)
    assert events[2][0] > document["stages"][4][2]          # opens only after the wipe
    assert FollowOptions.from_dict(document["options"]).idle_arm == "trajectory"


def test_the_hold_fits_the_grip_limit_or_is_refused():
    document = pick.build(BOTTLE, LIFT, FORWARD, table_height_m=TABLE)
    events = pick.gripper_events(document)
    assert document["pick"]["contact_s"] == pytest.approx(events[2][0] - events[1][0], abs=0.1)
    assert document["pick"]["contact_s"] <= 120 - pick.GRIP_SPARE_S
    with pytest.raises(ValueError, match="grip_max_s"):
        pick.build(BOTTLE, LIFT, FORWARD, table_height_m=TABLE, grip_max_s=60.)


def test_fingertips_reach_the_cap_ride_with_the_wipe_and_return_to_the_spot():
    document = pick.build(BOTTLE, LIFT, FORWARD, table_height_m=TABLE)
    trajectory = trajectory_from_spec(document, _start())
    close, release = (t for t, kind in pick.gripper_events(document)[1:])
    want = np.array(BOTTLE) - [0., 0., pick.GRASP_DEPTH_M]
    assert np.linalg.norm(_fingertip(trajectory.sample(close)["left"]) - want) < 5e-4
    placed = _fingertip(trajectory.sample(release)["left"])
    assert np.linalg.norm(placed - want - [0., 0., pick.PLACE_ABOVE_M]) < 5e-4
    wipe_from, wipe_to = document["stages"][4][1:]
    for side in ("left", "right"):
        moved = trajectory.sample(wipe_to)[side].position - trajectory.sample(wipe_from)[side].position
        assert moved[1] == pytest.approx(0.40, abs=1e-6)
    home = trajectory.sample(trajectory.duration)["left"]
    assert np.allclose(home.position, _start()["left"][0] + [FORWARD, 0., 0.], atol=1e-4)
    assert np.allclose(home.rotation, _start()["left"][1], atol=1e-4)


def test_refuses_wiping_away_from_the_object_and_a_steep_tilt_over_a_low_object():
    with pytest.raises(ValueError, match="negative"):
        pick.build(BOTTLE, LIFT, FORWARD, right_m=0.4)
    with pytest.raises(ValueError, match="housing"):
        pick.build([0.85, 0.25, TABLE + 0.018], LIFT, FORWARD, tilt_deg=75., table_height_m=TABLE)
    cap = pick.build([0.85, 0.25, TABLE + 0.018], LIFT, FORWARD, tilt_deg=pick.LOW_TILT_DEG, table_height_m=TABLE)
    assert "all the clearance" in pick.clearance_note(cap)
