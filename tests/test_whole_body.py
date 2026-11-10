"""Whole-body (planar base) IK: profile contract, simulated odometry and a short closed-loop run."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from hexfellow_deploy.workspace import activate

WORKSPACE = activate(Path(__file__).resolve().parents[1])
from hexfellow_deploy.robotics.control.motion_profile import MOTION_PROFILE_DIR, load_motion_profile
from hexfellow_deploy.sim.odometry import OdometrySettings, SimulatedOdometry

WHOLE_BODY = "x7-gp80-whole-body-sim-v3"
WHOLE_BODY_V1 = "x7-gp80-whole-body-sim-v1"
FIXED_BASE = "x7-gp80-general-trajectory-sim-v2"


def _profile_variant(tmp_path, source, **changes):
    document = yaml.safe_load((MOTION_PROFILE_DIR / f"{source}.yaml").read_text())
    document.update(changes)
    path = tmp_path / "variant.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


def test_whole_body_profile_is_schema_24_with_base_and_default_stays_fixed():
    whole_body, fixed = load_motion_profile(WHOLE_BODY), load_motion_profile(FIXED_BASE)
    assert (whole_body.schema_version, whole_body.base_control_enabled) == (24, True)
    assert load_motion_profile(WHOLE_BODY_V1).base_control_enabled
    # Since v2: targets stay within what the arms can brake from when the base lags behind.
    assert whole_body.target_linear_velocity_m_s == 1. and whole_body.target_angular_velocity_rad_s == 1.5
    assert (fixed.schema_version, fixed.base_control_enabled) == (23, False)
    assert whole_body.control_dt_s == fixed.control_dt_s == .01


def test_schema_23_still_rejects_the_base_and_schema_24_requires_it(tmp_path):
    with pytest.raises(ValueError, match="schema 23 requires the 15-variable"):
        load_motion_profile(_profile_variant(tmp_path, FIXED_BASE, base_control_enabled=True))
    with pytest.raises(ValueError, match="schema 24 requires"):
        load_motion_profile(_profile_variant(tmp_path, WHOLE_BODY, base_control_enabled=False))


class _FakeBase:
    """Minimal MuJoCo-like model/data with three planar base coordinates."""
    names = ("mobile_base_x", "mobile_base_y", "mobile_base_yaw")

    def __init__(self, pose=(0., 0., 0.)):
        self.data = SimpleNamespace(qpos=np.array(pose, dtype=float), qvel=np.zeros(3))
        self.model = SimpleNamespace(joint=lambda name: SimpleNamespace(
            qposadr=[self.names.index(name)], dofadr=[self.names.index(name)]))

    def odometry(self, settings=None):
        return SimulatedOdometry(self.model, self.data, self.names, settings)

    def drive(self, odometry, body_velocity, seconds, dt=.002, start_s=0.):
        for i in range(1, round(seconds / dt) + 1):
            yaw = self.data.qpos[2]
            c, s = np.cos(yaw), np.sin(yaw)
            vx, vy, wz = body_velocity
            self.data.qvel[:] = (c*vx - s*vy, s*vx + c*vy, wz)
            self.data.qpos += self.data.qvel * dt
            odometry.sample(self.data, start_s + i*dt)
        return start_s + seconds


def test_ideal_odometry_is_true_pose_relative_to_a_rotated_startup_pose():
    base = _FakeBase(pose=(2., -1., np.pi / 2))
    odometry = base.odometry()
    base.drive(odometry, (.3, 0., .2), 2.)
    report = odometry.read()
    yaw0 = np.pi / 2
    relative = np.array([[np.cos(yaw0), np.sin(yaw0)], [-np.sin(yaw0), np.cos(yaw0)]]) @ (base.data.qpos[:2] - [2., -1.])
    np.testing.assert_allclose(report["odom"], [*relative, base.data.qpos[2] - yaw0], atol=1e-12)
    # The fake integrates yaw after setting velocity, so body velocity lags by one step.
    np.testing.assert_allclose(report["body_velocity"], (.3, 0., .2), atol=1e-3)


def test_odometry_delay_and_rate_hold_back_reports():
    base = _FakeBase()
    odometry = base.odometry(OdometrySettings(delay_s=.05, rate_hz=50.))
    now = base.drive(odometry, (.5, 0., 0.), .04)
    assert odometry.read()["odom"] == [0., 0., 0.]           # nothing measured 50 ms ago yet
    now = base.drive(odometry, (.5, 0., 0.), .06, start_s=now)
    report = odometry.read()
    assert report["received_s"] - report["timestamp_s"] == pytest.approx(.05, abs=.002)
    assert report["odom"][0] == pytest.approx(.5 * report["timestamp_s"], abs=1e-9)
    assert report["odom"][0] < base.data.qpos[0] - .02


def test_distance_scale_error_accumulates_as_drift():
    base = _FakeBase()
    odometry = base.odometry(OdometrySettings(xy_scale=1.02))
    base.drive(odometry, (.5, 0., 0.), 2.)
    assert odometry.read()["odom"][0] - base.data.qpos[0] == pytest.approx(.02, abs=1e-9)


@pytest.mark.parametrize("field, value", [("delay_s", -.01), ("xy_scale", 0.), ("rate_hz", float("nan"))])
def test_invalid_odometry_settings_are_rejected(field, value):
    with pytest.raises(ValueError):
        OdometrySettings(**{field: value})


def _script():
    path = WORKSPACE / "scripts/mac_interactive_ik.py"
    spec = importlib.util.spec_from_file_location("mac_interactive_ik", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_base_adapter_still_rejects_the_whole_body_profile(tmp_path):
    from hexfellow_deploy.control.umi_ik import UMIPinkIK
    script = _script()
    config = tmp_path / "controller.yaml"
    config.write_text(yaml.safe_dump(dict(motion_profile=WHOLE_BODY, measured_pose_tracking=False,
                                          arm_velocity_limit_rad_s="profile", lift_velocity_limit_m_s=.025)))
    from hexfellow_deploy.robot.assembly import load_assembly
    from hexfellow_deploy.robot.kinematics import Kinematics
    with pytest.raises(ValueError, match="fixed-base"):
        UMIPinkIK(Kinematics(script.URDF, load_assembly(script.ASSEMBLY)), config)


def test_whole_body_loop_drives_the_base_to_reach_a_far_target(tmp_path):
    script = _script()
    make_adapter, plant, dt = script.build(tmp_path, script.WHOLE_BODY_PROFILE, "nominal", whole_body=True)
    try:
        loop = script.Loop(make_adapter, plant, dt, whole_body=True)
        start = dict(loop.targets)
        base_start = script.planar_pose(plant.data)
        for i in range(int(5. / dt)):
            shift = .6 * script._smooth(i * dt, 3.)
            loop.targets = {s: (p + [shift, 0., 0.], r) for s, (p, r) in start.items()}
            loop.tick()
        assert loop.faults == 0
        assert script.planar_pose(plant.data)[0] - base_start[0] > .4
        assert max(e[0] for e in loop.errors().values()) < 2.
        assert loop.plant.read_odometry()["odom"][0] > .4
        # Stale odometry is a fault, not a silent hold.
        stale = dict(plant.read_odometry(), received_s=plant.read_odometry()["received_s"] - 1.)
        with pytest.raises(RuntimeError, match="stale"):
            loop.adapter.step(script.packet(plant.read()), stale)
    finally:
        plant.close()


def test_shipped_whole_body_config_caps_arm_speed_and_uses_the_default_profile():
    settings = yaml.safe_load((WORKSPACE / "configs/controller/whole_body_sim.yaml").read_text())
    assert settings["motion_profile"] == WHOLE_BODY
    assert settings["arm_velocity_limit_rad_s"] == 1.2


def test_fault_message_names_the_conflicting_joint_and_limits():
    from hexfellow_deploy.control.whole_body_ik import describe_conflicts
    message = describe_conflicts({"scalar_conflicts": [dict(
        joint="maver_x4_asm_7_urdf_SLDASM2_joint_3", lower_constraint="JerkLimit", minimum_velocity=2.16,
        upper_constraint="JerkEffortPreviewLimit", maximum_velocity=2.11)]})
    assert message == "; right arm joint 3: JerkLimit needs >= 2.16 but JerkEffortPreviewLimit allows <= 2.11"
    assert describe_conflicts(None) == ""


def test_whole_body_base_speed_is_capped_as_a_combined_planar_speed(tmp_path):
    script = _script()
    make_adapter, plant, dt = script.build(tmp_path, script.WHOLE_BODY_PROFILE, "nominal", whole_body=True)
    try:
        loop = script.Loop(make_adapter, plant, dt, whole_body=True)
        start = dict(loop.targets)
        peak = 0.
        for i in range(int(4. / dt)):
            shift = 1.2 * script._smooth(i * dt, 2.5)
            loop.targets = {s: (p + [shift, shift, 0.], r) for s, (p, r) in start.items()}
            loop.tick()
            peak = max(peak, float(np.hypot(*loop.base_command[:2])))
        assert loop.faults == 0
        limit = load_motion_profile(WHOLE_BODY).base_linear_velocity_m_s
        assert .25 < peak <= limit + 1e-6       # diagonal motion no longer reaches sqrt(2) times the cap
    finally:
        plant.close()


@pytest.mark.parametrize("shift, moves", [(.05, False), (.4, True)])
def test_base_stays_parked_for_small_linked_drags_and_drives_for_large_ones(tmp_path, shift, moves):
    script = _script()
    make_adapter, plant, dt = script.build(tmp_path, script.WHOLE_BODY_PROFILE, "nominal", whole_body=True)
    try:
        loop = script.Loop(make_adapter, plant, dt, whole_body=True)
        start, base_start = dict(loop.targets), script.planar_pose(plant.data)
        for i in range(int(4. / dt)):
            a = shift * script._smooth(i * dt, 1.5)
            loop.targets = {s: (p + [a, 0., 0.], r) for s, (p, r) in start.items()}
            loop.tick()
        travel = np.linalg.norm(script.planar_pose(plant.data)[:2] - base_start[:2])
        assert loop.faults == 0 and max(e[0] for e in loop.errors().values()) < 1.
        assert (travel > .15) if moves else (travel < .002)
    finally:
        plant.close()


@pytest.mark.parametrize("keepout", [False, True])
def test_table_keepout_stops_the_base_short_of_the_table(tmp_path, keepout):
    """Hand targets pushed 1 m forward, through the table: without the keep-out the base drives
    into it; with it the base stops at the margin, without a fault, and the hands fall short."""
    from hexfellow_deploy.wiping.keepout import TableKeepOut
    from hexfellow_deploy.wiping.table import TABLE_CONFIG
    script = _script()
    make_adapter, plant, dt = script.build(tmp_path, script.WHOLE_BODY_PROFILE, "nominal", True, None,
                                           TABLE_CONFIG, keepout_margin=.05 if keepout else None)
    try:
        loop = script.Loop(make_adapter, plant, dt, whole_body=True)
        start = dict(loop.targets)
        # Scored with simulator truth; the controller sees only odometry.
        score = TableKeepOut.from_config(.399, 0.)
        worst = np.inf
        for i in range(int(6. / dt)):
            shift = 1. * script._smooth(i * dt, 3.)
            loop.targets = {s: (p + [shift, 0., 0.], r) for s, (p, r) in start.items()}
            loop.tick()
            worst = min(worst, score.clearance(script.planar_pose(plant.data)[:2]))
        assert loop.faults == 0
        report = loop.adapter.report["base_keepout"]
        if keepout:
            assert worst > .04
            assert report["margin_m"] == .05 and report["footprint_radius_m"] == pytest.approx(.399, abs=.002)
            assert loop.adapter.core.last_base_keepout_clearance >= -1e-3
            assert min(e[0] for e in loop.errors().values()) > 300.   # targets unreachable, not chased
        else:
            assert worst < -.1
            assert report is None
    finally:
        plant.close()


def test_base_keepout_needs_a_constraint(tmp_path):
    script = _script()
    make_adapter, plant, dt = script.build(tmp_path, script.WHOLE_BODY_PROFILE, "nominal", whole_body=True)
    try:
        with pytest.raises(ValueError, match="constraint"):
            make_adapter().core.set_base_keepout(object())
    finally:
        plant.close()


def test_base_follows_a_soft_reference_while_the_hands_hold_still(tmp_path):
    script = _script()
    make_adapter, plant, dt = script.build(tmp_path, script.WHOLE_BODY_PROFILE, "nominal", whole_body=True)
    try:
        loop = script.Loop(make_adapter, plant, dt, whole_body=True)
        start = script.planar_pose(plant.data)
        goal = start + [0., .15, np.radians(10.)]
        for i in range(int(6. / dt)):
            loop.adapter.set_base_reference(start + script._smooth(i * dt, 3.) * (goal - start))
            loop.tick()
        assert loop.faults == 0
        base = script.planar_pose(plant.data)
        assert np.linalg.norm(base[:2] - goal[:2]) < .02 and abs(base[2] - goal[2]) < np.radians(2.)
        assert max(e[0] for e in loop.errors().values()) < 10.     # soft: it costs the hands a few mm
        core = loop.adapter.core
        loop.adapter.set_base_reference(None)
        assert core.base_reference_task not in core.tasks
    finally:
        plant.close()
