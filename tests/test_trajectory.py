"""Trajectories, follow options, the predicted base estimate and a short closed-loop playback."""
import importlib.util
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest
import yaml

from hexfellow_deploy.workspace import activate

WORKSPACE = activate(Path(__file__).resolve().parents[1])
from hexfellow_deploy.control.base_estimate import PredictedBaseEstimate
from hexfellow_deploy.trajectory import FollowOptions, FunctionTrajectory, SegmentTrajectory, trajectory_from_spec
from hexfellow_deploy.trajectory.base_reference import auto_base_reference, path_reference
from hexfellow_deploy.trajectory.trajectory import ramped

START = {"right": (np.array([0.5, -0.3, 1.0]), np.eye(3)),
         "left": (np.array([0.5, 0.3, 1.0]), pin.exp3(np.array([0., 0., 0.3])))}


def _numeric(trajectory, side, t, h=1e-4):
    """Finite-difference velocity and acceleration of position and rotation."""
    before, now, after = (trajectory.sample(x)[side] for x in (t - h, t, t + h))
    velocity = (after.position - before.position) / (2 * h)
    acceleration = (after.position - 2 * now.position + before.position) / h ** 2
    angular = now.rotation @ pin.log3(before.rotation.T @ after.rotation) / (2 * h)
    return velocity, acceleration, angular


SEGMENTS = {"hands": {
    "right": [{"type": "hold", "duration": 0.5},
              {"type": "line", "by": [0.2, 0.1, -0.05], "duration": 2.0, "rotate": {"axis": [0, 0, 1], "angle_deg": 30}},
              {"type": "circle", "radius": 0.05, "turns": 2, "duration": 4.0, "ramp": 1.0, "drift": [0.3, 0., 0.]}],
    "left": {"follow": "right"}}}


@pytest.mark.parametrize("t", [0.9, 1.5, 2.7, 3.0, 4.2, 5.9])
def test_segment_derivatives_match_finite_differences(t):
    trajectory = SegmentTrajectory(SEGMENTS, START)
    for side in ("right", "left"):
        sample = trajectory.sample(t)[side]
        velocity, acceleration, angular = _numeric(trajectory, side, t)
        np.testing.assert_allclose(sample.linear_velocity, velocity, atol=1e-5)
        np.testing.assert_allclose(sample.linear_acceleration, acceleration, atol=1e-3)
        np.testing.assert_allclose(sample.angular_velocity, angular, atol=1e-5)


def test_segments_join_at_rest_and_end_where_specified():
    trajectory = SegmentTrajectory(SEGMENTS, START)
    assert trajectory.duration == pytest.approx(6.5)
    for t in (0.5, 2.5, 6.5):
        sample = trajectory.sample(t)["right"]
        np.testing.assert_allclose(sample.linear_velocity, 0., atol=1e-9)
    end = trajectory.sample(10.)["right"]
    np.testing.assert_allclose(end.position, START["right"][0] + [0.2 + 0.3, 0.1, -0.05], atol=1e-9)
    np.testing.assert_allclose(end.rotation, pin.exp3(np.radians([0, 0, 30])), atol=1e-9)


def test_follower_keeps_its_offset_and_world_frame_is_absolute():
    trajectory = SegmentTrajectory(SEGMENTS, START)
    for t in (1.0, 3.3):
        right, left = trajectory.sample(t)["right"], trajectory.sample(t)["left"]
        offset0 = START["right"][1].T @ (START["left"][0] - START["right"][0])
        np.testing.assert_allclose(right.rotation.T @ (left.position - right.position), offset0, atol=1e-9)
    world = SegmentTrajectory({"frame": "world", "hands": {"right": [{"type": "line", "to": [1., 0., 1.], "duration": 1.}]}},
                              START)
    np.testing.assert_allclose(world.sample(1.)["right"].position, [1., 0., 1.])


def test_body_acceleration_is_the_derivative_of_the_body_twist():
    trajectory = SegmentTrajectory(SEGMENTS, START)
    h, t = 1e-4, 1.7
    twists = [trajectory.sample(x)["right"].body_twist() for x in (t - h, t + h)]
    np.testing.assert_allclose(trajectory.sample(t)["right"].body_acceleration(), (twists[1] - twists[0]) / (2 * h),
                               atol=1e-3)


def test_ramped_profile_is_continuous_and_reaches_one():
    times = np.linspace(0, 5, 2001)
    values = np.array([ramped(t, 5., 1.) for t in times])
    assert values[0, 0] == pytest.approx(0.) and values[-1, 0] == pytest.approx(1.)
    step = times[1] - times[0]
    # Speed has no jumps: it never changes faster than the profile's own acceleration allows.
    assert np.max(np.abs(np.diff(values[:, 1]))) <= np.max(np.abs(values[:, 2])) * step * 1.01
    np.testing.assert_allclose(np.gradient(values[:, 0], times), values[:, 1], atol=1e-3)


def test_function_trajectory_differentiates_numerically():
    def pose(t):
        return {"right": (np.array([np.sin(t), 0., 1.]), pin.exp3(np.array([0., 0., 0.5 * t]))),
                "left": START["left"]}
    sample = FunctionTrajectory(pose, 10.).sample(2.)["right"]
    np.testing.assert_allclose(sample.linear_velocity, [np.cos(2.), 0, 0], atol=1e-4)
    np.testing.assert_allclose(sample.linear_acceleration, [-np.sin(2.), 0, 0], atol=1e-3)
    np.testing.assert_allclose(sample.angular_velocity, [0, 0, 0.5], atol=1e-6)


def test_bad_specs_are_rejected():
    with pytest.raises(ValueError, match="Unknown segment type"):
        SegmentTrajectory({"hands": {"right": [{"type": "spiral", "duration": 1}]}}, START)
    with pytest.raises(ValueError, match="exactly one"):
        SegmentTrajectory({"hands": {"right": [{"type": "line", "duration": 1}]}}, START)
    with pytest.raises(ValueError, match="other hand"):
        SegmentTrajectory({"hands": {"right": {"follow": "right"}}}, START)
    with pytest.raises(ValueError, match="Unknown trajectory source"):
        trajectory_from_spec({"source": "nope"}, START)


@pytest.mark.parametrize("path", sorted((WORKSPACE / "configs/trajectories").glob("*.yaml")))
def test_example_trajectory_files_load(path):
    document = yaml.safe_load(path.read_text())
    trajectory = trajectory_from_spec(document, START)
    FollowOptions.from_dict(document.get("options"))
    assert trajectory.duration > 0
    assert set(trajectory.sample(trajectory.duration / 2)) == {"left", "right"}


def test_options_validate_and_override():
    with pytest.raises(ValueError, match="Unknown options"):
        FollowOptions.from_dict({"glide": True})
    with pytest.raises(ValueError, match="idle_arm"):
        FollowOptions(idle_arm="limp")
    options = FollowOptions.from_dict({"free_pad_roll": True}).updated(free_pad_roll=None, base_damping_linear=5.)
    assert options.free_pad_roll and options.base_damping_linear == 5.


def test_predicted_base_estimate_integrates_commands_over_the_delay():
    estimate = PredictedBaseEstimate()
    for k in range(20):
        estimate.record_command(1.0 + 0.01 * k, [0.2, 0., 0.1])
    report = dict(odom=[1., 2., 0.3], body_velocity=[0., 0., 0.], timestamp_s=1.09, received_s=1.19)
    pose, velocity = estimate(report, 1.19)
    np.testing.assert_allclose(pose, [1. + 0.2 * 0.1, 2., 0.3 + 0.1 * 0.1], atol=1e-9)
    np.testing.assert_allclose(velocity, [0.2, 0., 0.1])
    assumed = PredictedBaseEstimate(assumed_delay_s=0.05)
    for k in range(20):
        assumed.record_command(1.0 + 0.01 * k, [0.2, 0., 0.])
    assert assumed(report, 1.19)[0][0] == pytest.approx(1. + 0.2 * 0.05)


def test_auto_base_reference_keeps_the_start_offset_and_smooths_circles():
    spec = {"hands": {"right": [{"type": "circle", "radius": 0.05, "turns": 6, "duration": 12., "ramp": 1.,
                                 "drift": [1.0, 0., 0.]}]}}
    trajectory = SegmentTrajectory(spec, START)
    reference = auto_base_reference(trajectory, [0., 0., 0.], window_s=3.)
    np.testing.assert_allclose(reference(0.), [0., 0., 0.], atol=1e-3)
    np.testing.assert_allclose(reference(12.), [1.0, 0., 0.], atol=1e-3)
    # The circles' center is 5 cm to the left of their start point; averaged over the window, the
    # reference follows the center, not each circle.
    sideways = [abs(reference(t)[1] - 0.05) for t in np.linspace(3, 9, 50)]
    assert max(sideways) < 0.01


def _script():
    spec = importlib.util.spec_from_file_location("mac_interactive_ik", WORKSPACE / "scripts/mac_interactive_ik.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_playback_tracks_a_drifting_circle_beyond_reach(tmp_path):
    script = _script()
    make_adapter, plant, dt = script.build(tmp_path, script.WHOLE_BODY_PROFILE, "nominal", whole_body=True)
    document = {"name": "short_circle", "hands": {
        "right": [{"type": "circle", "radius": 0.05, "turns": 2, "duration": 8., "ramp": 1., "drift": [0.5, 0., 0.]}],
        "left": "hold"}, "options": {"idle_arm": "hold_in_base", "delay_compensation": True,
                                     "base_damping_linear": 10., "base_damping_yaw": 10., "free_pad_roll": True}}
    try:
        loop = script.Loop(make_adapter, plant, dt, whole_body=True)
        playback = script.load_playback(loop, document)
        base_start = script.planar_pose(plant.data)
        worst = 0.
        while not playback.done:
            playback.before_tick()
            loop.tick()
            playback.after_tick()
            worst = max(worst, loop.errors()["right"][0])
        assert loop.faults == 0
        assert loop.adapter.core.base_damping_task is not None
        assert playback.reference is not None
        assert script.planar_pose(plant.data)[0] - base_start[0] > 0.3
        assert worst < 20.
    finally:
        plant.close()


def test_a_trajectory_can_raise_the_arm_speed_cap_for_its_own_controller(tmp_path):
    script = _script()
    from hexfellow_deploy.robot.joints import RIGHT
    document, options = script.trajectory_options({"hands": {"right": "hold"}, "options": {"arm_speed_cap_rad_s": 1.8}})
    assert options.arm_speed_cap_rad_s == 1.8
    with pytest.raises(ValueError, match="arm_speed_cap"):
        FollowOptions(arm_speed_cap_rad_s=0.)
    for cap, expected in ((None, 1.2), (1.8, 1.8)):
        (tmp_path / str(cap)).mkdir()
        make_adapter, plant, dt = script.build(tmp_path / str(cap), script.WHOLE_BODY_PROFILE, "nominal",
                                               whole_body=True, arm_velocity_limit=cap)
        try:
            model = make_adapter().core.model
            limits = [model.velocityLimit[model.joints[model.getJointId(n)].idx_v] for n in RIGHT]
            assert max(limits) == pytest.approx(expected)
        finally:
            plant.close()


def test_sideways_only_base_reference_keeps_forward_position_and_heading():
    spec = {"hands": {"right": [{"type": "line", "by": [0.2, -0.3, 0.0], "duration": 6.0,
                                 "rotate": {"axis": [0, 0, 1], "angle_deg": 20}}], "left": "hold"}}
    start = {"right": (np.array([0.5, -0.25, 1.0]), np.eye(3)), "left": (np.array([0.5, 0.25, 1.0]), np.eye(3))}
    trajectory = SegmentTrajectory(spec, start)
    reference = auto_base_reference(trajectory, [0.1, 0.2, 0.3], window_s=0., sideways_only=True)
    lateral = np.array([-np.sin(0.3), np.cos(0.3)])
    for t in np.linspace(0, 6, 13):
        pose = reference(t)
        assert abs(pose[2] - 0.3) < 1e-12
        assert abs((pose[:2] - [0.1, 0.2]) @ np.array([np.cos(0.3), np.sin(0.3)])) < 1e-12
    assert reference(6.)[:2] @ lateral < np.array([0.1, 0.2]) @ lateral - 0.2


def test_wipe_side_builder_drives_forward_then_only_slides_sideways():
    spec = importlib.util.spec_from_file_location("make_wipe_side", WORKSPACE / "scripts/make_wipe_side.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    document = module.build(0.3, 0.36)
    options = FollowOptions.from_dict(document["options"])
    start = {"right": (np.array([0.5, -0.25, 1.0]), np.eye(3)), "left": (np.array([0.5, 0.25, 1.0]), np.eye(3))}
    trajectory = trajectory_from_spec(document, start)
    reference = auto_base_reference(trajectory, [0., 0., 0.], window_s=options.base_reference_window_s,
                                    sideways_only=True, sideways_from_s=options.base_reference_sideways_from_s)
    late = [reference(t) for t in np.linspace(options.base_reference_sideways_from_s + 6, trajectory.duration, 40)]
    assert max(abs(p[0] - 0.3) for p in late) < 1e-6
    assert abs(late[-1][1] + 0.36) < 1e-3


def test_run_panel_plans_the_wipe_with_the_approach_in_two_dimensions():
    def load(name):
        spec = importlib.util.spec_from_file_location(name, WORKSPACE / f"scripts/{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    wipe, panel = load("make_wipe_side"), load("run_panel")
    document = wipe.build(0.2, 0.36)
    plan = panel.plan(document, 0.31)
    labels = [label for label, _, _ in panel.stages_for(document)]
    assert labels[0].startswith("Approach") and labels[-1].startswith("Wipe")
    assert abs(plan["base"][-1][1] - 0.2) < 1e-3 and abs(plan["base"][-1][2] + 0.36) < 1e-3
    hand_x = [row[1] for row in plan["hand"] if row[0] > document["stages"][-1][1] + 2]
    assert max(hand_x) - min(hand_x) > 0.19


def test_wipe_side_circles_and_lift_from_the_contact_calibration():
    spec = importlib.util.spec_from_file_location("make_wipe_side", WORKSPACE / "scripts/make_wipe_side.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.lift_for_table(0.739) == (0.365, 0.1)
    assert module.lift_for_table(0.749, press_m=0.005)[0] == 0.37
    with pytest.raises(ValueError):
        module.lift_for_table(0.9)
    document = module.build(0.2, 0.36, pattern="circles", radius_m=0.06)
    start = {"right": (np.array([0.5, -0.25, 1.0]), np.eye(3)), "left": (np.array([0.5, 0.25, 1.0]), np.eye(3))}
    trajectory = trajectory_from_spec(document, start)
    wipe_from = document["stages"][-1][1]
    hand = np.array([trajectory.sample(t)["right"].position for t in np.linspace(wipe_from + 8, trajectory.duration - 8, 400)])
    assert abs(np.ptp(hand[:, 0]) - 0.12) < 0.005
    assert abs(trajectory.sample(trajectory.duration)["right"].position[1] - start["right"][0][1] + 0.36) < 0.01


def test_wipe_area_plans_three_rows_far_first_within_the_limits():
    spec = importlib.util.spec_from_file_location("make_wipe_area", WORKSPACE / "scripts/make_wipe_area.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    document = module.build()
    plan = document["plan"]
    assert plan["chassis_gaps"][0] >= -0.11 and plan["chassis_gaps"][0] < plan["chassis_gaps"][1] < plan["chassis_gaps"][2]
    assert plan["sideways_travel"] <= 0.50 and document["park"]
    end = path_reference(document["base"], [0., 0., 0.])(sum(s["duration"] for s in document["base"]))
    assert np.allclose(end, 0., atol=1e-3)
    labels = [label for label, _, _ in document["stages"]]
    assert [l.split()[1] for l in labels if l.startswith("Wipe")] == ["far", "middle", "near"]
    reference = path_reference(document["base"], [0., 0., 0.])
    far = next(s for s in document["stages"] if s[0].startswith("Wipe far"))
    assert abs(reference(far[1] + 1)[0] - (0.30 - plan["chassis_gaps"][0])) < 1e-3
    assert module.coverage(document) > 0.9
    with pytest.raises(ValueError, match="leg"):
        module.build(leg_right_m=0.40)
    with pytest.raises(ValueError, match="under"):
        module.build(depth_m=0.55)
    with pytest.raises(ValueError, match="0.30 m"):
        module.build(gap_m=0.2)


def test_wipe_area_plans_from_a_turned_table_description(tmp_path):
    spec = importlib.util.spec_from_file_location("make_wipe_area", WORKSPACE / "scripts/make_wipe_area.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = yaml.safe_load((WORKSPACE / "configs/scenes/whiteboard.yaml").read_text())
    table["table"]["pose_odometry_xyyaw"] = [1.15, -0.1, 0.14]
    path = tmp_path / "table.yaml"
    path.write_text(yaml.safe_dump(table))
    gap, corner_right, yaw, height, view = module.table_geometry(path)
    document = module.build(gap_m=gap, corner_right_m=corner_right, yaw_rad=yaw, table_view=view)
    yaml.safe_dump(document)
    reference = path_reference(document["base"], [0., 0., 0.])
    inward, corner = np.array(document["area_view"]["inward"]), np.array(document["area_view"]["corner"])
    for index, label in enumerate(("far", "middle", "near")):
        start = next(s for s in document["stages"] if s[0].startswith(f"Wipe {label}"))[1]
        base = reference(start + 5)
        assert abs(base[2] - 0.14) < 1e-3
        assert abs((corner - base[:2]) @ inward - 0.309 - document["plan"]["chassis_gaps"][index]) < 2e-3
    assert module.coverage(document) > 0.9
    assert len(view["tags"]) == 4 and abs(height - 0.739) < 1e-9


def test_wipe_area_yaw_correction_turns_the_table_about_the_area_corner():
    spec = importlib.util.spec_from_file_location("make_wipe_area", WORKSPACE / "scripts/make_wipe_area.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = WORKSPACE / "configs/scenes/whiteboard.yaml"
    plain = module.build(**_planned(module, path, 0.))["area_view"]
    turned = module.build(**_planned(module, path, np.radians(-5)))["area_view"]
    assert np.allclose(plain["corner"], turned["corner"], atol=1e-3)
    assert abs(np.degrees(np.arctan2(turned["inward"][1], turned["inward"][0])) + 5) < 1e-3


def _planned(module, path, correction):
    gap, corner_right, yaw, _, view = module.table_geometry(path, correction)
    return dict(gap_m=gap, corner_right_m=corner_right, yaw_rad=yaw, table_view=view)
