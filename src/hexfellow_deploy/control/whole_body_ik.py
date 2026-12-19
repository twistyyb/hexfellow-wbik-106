"""Whole-body adapter: the same PinkIKCore with planar base coordinates.

State is [odometry x, y, yaw, lift, 14 arm joints]. The base pose comes only
from wheel odometry (the simulated sensor or the robot's), never from simulator
truth. Targets are pad-centre TCP poses in the odometry frame, which is the
base pose at startup. Outputs are the arm/lift joint references with their MIT
command, plus a body-frame base velocity [vx, vy, wz].

The lift stays hard-locked by default, as in the fixed-base adapter.
``box.control.LiftingWholeBodyIK`` frees it and tracks a lift reference.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from ..interfaces.contract import validate_sensor_packet
from ..robot.joints import JOINTS, LIFT, SIDES
from ..robotics.control.robot import BASE_JOINTS
from ..robot.upstream import PROJECT_ROOT, umi_revision
from .lift_limits import FIXED_LIFT_MAX_M
from .umi_ik import LOCKED_JOINTS, UMIPinkIK
from .velocity_limits import arm_velocity_bounds


DEFAULT_CONFIG = PROJECT_ROOT / "configs/controller/whole_body_sim.yaml"


def passthrough_base_estimate(report, control_timestamp_s):
    """Use the latest odometry report as the current base state.

    This is the hook for latency compensation: an estimator can predict the
    report forward from report['timestamp_s'] to control_timestamp_s.
    """
    yaw = report['odom'][2]
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy, wz = report['body_velocity']
    return np.asarray(report['odom'], dtype=float), np.array([c*vx - s*vy, s*vx + c*vy, wz])


def _joint_label(name):
    for side, part in (("right", "SLDASM2_joint_"), ("left", "SLDASM_joint_")):
        if part in name:
            return f"{side} arm joint {name.rsplit('_', 1)[-1]}"
    return {LIFT: "lift"}.get(name, name)


def describe_conflicts(details):
    """Name the joint whose hard limits contradict, from the core's QP failure capture."""
    conflicts = (details or {}).get("scalar_conflicts") or []
    return "".join(f"; {_joint_label(c['joint'])}: {c['lower_constraint']} needs >= {c['minimum_velocity']:.2f} "
                   f"but {c['upper_constraint']} allows <= {c['maximum_velocity']:.2f}"
                   for c in conflicts)


class WholeBodyPinkIK(UMIPinkIK):
    """Reuses UMIPinkIK's target handling (track, hold, timing checks); replaces its state model."""

    def __init__(self, kinematics, config_path=DEFAULT_CONFIG, *, runtime_effort_limits_nm=None,
                 runtime_velocity_bounds=None, base_estimate=passthrough_base_estimate,
                 maximum_odometry_age_s=.1, base_keepout=None, locked_joints=LOCKED_JOINTS):
        try:
            import _hexfellow_collision_kernel as native
        except ImportError as error:
            raise RuntimeError("Build the owned native extension with ./scripts/setup_sim.sh") from error
        if Path(native.__file__).resolve().parent != PROJECT_ROOT / "src":
            raise RuntimeError("The native extension must come from this hexfellow-deploy installation")
        # Preserve the upstream shared-library import order (qpsolvers first).
        from hexfellow_deploy.robotics.control.ik_core import PinkIKCore
        from hexfellow_deploy.robotics.control.motion_profile import controller_config_for_profile, load_motion_profile
        import pinocchio as pin

        self.pin = pin
        self.kinematics = kinematics
        self.config_path = Path(config_path).resolve()
        settings = yaml.safe_load(self.config_path.read_text())
        if set(settings) != {"motion_profile", "measured_pose_tracking", "arm_velocity_limit_rad_s",
                             "lift_velocity_limit_m_s"}:
            raise ValueError("Unexpected whole-body adapter configuration")
        if not np.isfinite(maximum_odometry_age_s) or maximum_odometry_age_s <= 0:
            raise ValueError("Maximum odometry age must be finite and positive")
        profile = load_motion_profile(settings["motion_profile"])
        config = replace(controller_config_for_profile(profile), lift_position_margin=0.)
        if not config.base_control_enabled or config.robot_model is None:
            raise ValueError("The whole-body adapter requires a base-enabled robot profile")
        bounds = arm_velocity_bounds(settings["arm_velocity_limit_rad_s"], profile)
        bounds[LIFT] = settings["lift_velocity_limit_m_s"]
        for name, value in (runtime_velocity_bounds or {}).items():
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0 or name not in (*JOINTS, *BASE_JOINTS):
                raise ValueError(f"Invalid runtime velocity bound: {name}")
            bounds[name] = min(bounds.get(name, value), value)
        self.core = PinkIKCore(config=config, base_mode="planar",
                              locked_joint_names=locked_joints,
                              runtime_position_bounds={LIFT: (0., FIXED_LIFT_MAX_M)},
                              runtime_velocity_bounds=bounds,
                              runtime_effort_limits_nm=runtime_effort_limits_nm,
                              measured_pose_tracking=settings["measured_pose_tracking"])
        self.core.set_base_keepout(base_keepout)
        model = self.core.model
        if model.nq != len(JOINTS) + 3 or model.nv != len(JOINTS) + 3:
            raise RuntimeError("Whole-body model must have three base and fifteen encoder coordinates")
        base_index = model.joints[model.getJointId("root_joint")].idx_q
        self.base_slice = slice(base_index, base_index + 3)
        self.indices = {n: model.joints[model.getJointId(n)].idx_q for n in JOINTS}
        self.data = model.createData()
        self.frame_ids = {s: model.getFrameId(s + "_tcp") for s in SIDES}
        neutral = {n: 0. for n in JOINTS}
        kinematics.update(neutral)
        umi_poses = self.poses(neutral, np.zeros(3))
        self.policy_T_umi = {side: kinematics.pose(side).inverse() * umi_poses[side] for side in SIDES}
        self.base_estimate = base_estimate
        self.maximum_odometry_age_s = float(maximum_odometry_age_s)
        self.initialized = False
        self.control_clock = None
        self.feedback_provider = None  # Private per-device timestamps from hardware.
        self.odometry_provider = None  # Wheel odometry published with each encoder sample.
        self.last_result = None
        self.last_source = None
        self.last_base_state = None
        self.tracking_requested = False
        self.targets = None
        self.target_twists = None
        self.target_accelerations = None
        self.target_sample_timestamp = None
        self.report = {
            "implementation": "hexfellow_deploy.robotics.control.ik_core.PinkIKCore",
            "upstream_commit": umi_revision(), "motion_profile": settings["motion_profile"],
            "motion_profile_sha256": config.motion_profile_sha256,
            "base_mode": "planar", "base_state_source": "wheel_odometry",
            "state_coordinates": ["odom_x", "odom_y", "odom_yaw", *JOINTS],
            "locked_joints": list(locked_joints), "controlled_arms": list(SIDES),
            "lift_control": "hold_initial_reference" if LIFT in locked_joints else "tracked",
            "measured_pose_tracking": settings["measured_pose_tracking"],
            "runtime_velocity_bounds": bounds,
            "lift_position_max_m": FIXED_LIFT_MAX_M,
            "maximum_odometry_age_s": self.maximum_odometry_age_s,
            "policy_T_umi_tcp": {side: pose.homogeneous.tolist() for side, pose in self.policy_T_umi.items()},
            "self_collision_enabled": config.self_collision_enabled,
            "base_keepout": None if base_keepout is None else dict(
                polygon_odometry_xy=np.asarray(base_keepout.polygon()).tolist(),
                footprint_radius_m=base_keepout.radius_m, margin_m=base_keepout.margin_m),
        }

    def vector(self, values, base):
        q = np.empty(len(JOINTS) + 3)
        q[self.base_slice] = base
        for name, index in self.indices.items():
            q[index] = values[name]
        return q

    def poses(self, joints, base=(0., 0., 0.)):
        self.pin.framesForwardKinematics(self.core.model, self.data, self.vector(joints, base))
        return {s: self.data.oMf[i].copy() for s, i in self.frame_ids.items()}

    def _base_state(self, odometry, control_timestamp):
        if odometry is None or not {"timestamp_s", "received_s", "odom", "body_velocity"} <= set(odometry):
            raise ValueError("Whole-body IK requires a wheel-odometry report")
        values = [odometry["timestamp_s"], odometry["received_s"], *odometry["odom"], *odometry["body_velocity"]]
        if len(odometry["odom"]) != 3 or len(odometry["body_velocity"]) != 3 or not np.all(np.isfinite(values)):
            raise ValueError("Invalid wheel-odometry report")
        age = control_timestamp - odometry["received_s"]
        if age > self.maximum_odometry_age_s:
            raise RuntimeError(f"Wheel odometry is stale: received {age:.3f}s ago")
        pose, velocity = self.base_estimate(odometry, control_timestamp)
        self.last_base_state = dict(pose=pose.tolist(), velocity_world=velocity.tolist(),
                                    report_timestamp_s=odometry["timestamp_s"], age_s=float(age))
        return pose, velocity

    def _odometry(self, measured, odometry):
        if odometry is None and self.odometry_provider is not None:
            odometry = self.odometry_provider(measured)
        return odometry

    def initialize_reference(self, measured, odometry=None, *, stationary_reference=False):
        """One-shot command-history seed from encoders and odometry."""
        if self.initialized:
            raise RuntimeError('Whole-body reference is already initialized; cannot rearm/reset history')
        validate_sensor_packet(measured)
        odometry = self._odometry(measured, odometry)
        base, base_velocity = self._base_state(odometry, measured['timestamp_s'])
        q = self.vector(measured['joint_positions'], base)
        velocity = self.vector(measured['joint_velocities'], base_velocity)
        poses = self.poses(measured['joint_positions'], base)
        self.core.reset(q, poses, measured_velocity=velocity, state_timestamp=measured['timestamp_s'],
                        stationary_reference=stationary_reference)
        self.targets = poses
        self.initialized = True
        if not self.tracking_requested:
            self.core.request_stop()

    def set_base_reference(self, xy_yaw, **costs):
        """Soft recommended base pose (odometry x, y, yaw) for the next steps, or None."""
        self.core.set_base_reference(xy_yaw, **costs)

    def set_free_pad_roll(self, side, free, roll_cost=0.):
        """Loosen the pad's rotation about its own axis to roll_cost (the pad frame shares the IK hand
        frame's z axis)."""
        if not np.allclose(self.policy_T_umi[side].rotation, np.eye(3), atol=1e-9):
            raise RuntimeError("Free pad roll needs the pad and IK hand frames to share their z axis")
        self.core.set_free_tool_roll(side, free, roll_cost)

    def set_arm_posture_scale(self, scale=1.):
        """Scale the pull of both arms toward their rest pose, within the hands' null space."""
        self.core.set_arm_posture_scale(scale)

    def set_arm_rest_pose(self, side, joints):
        """Pose the arm is pulled toward where the hand leaves it free (joint angles, rad)."""
        self.core.set_arm_rest_pose(side, joints)

    def set_base_damping(self, linear_cost=0., yaw_cost=0.):
        """Soft cost on base speed and yaw rate so the base glides; both zero turns it off."""
        self.core.set_base_damping(linear_cost, yaw_cost)

    def reference_pad_poses(self):
        """Pad-centre poses (odometry frame) of the IK's own current reference, not a measurement."""
        model, data = self.core.model, self.data
        self.pin.framesForwardKinematics(model, data, self.core.configuration.q)
        return {s: data.oMf[i] * self.policy_T_umi[s].inverse() for s, i in self.frame_ids.items()}

    def base_estimate_pose(self):
        """Latest base (x, y, yaw) estimate used by the IK, odometry frame."""
        return np.asarray(self.last_base_state["pose"], dtype=float)

    def base_estimate_velocity(self):
        """Latest base velocity estimate (vx, vy, wz), odometry frame."""
        return np.asarray(self.last_base_state["velocity_world"], dtype=float)

    def step(self, measured, odometry=None):
        """Returns (joint references, body-frame base velocity, diagnostics)."""
        validate_sensor_packet(measured)
        control_timestamp = self.control_clock() if self.control_clock else measured['timestamp_s']
        self.check_target_time(control_timestamp)
        odometry = self._odometry(measured, odometry)
        if not self.initialized:
            self.initialize_reference(measured, odometry)
        base, base_velocity = self._base_state(odometry, control_timestamp)
        q = self.vector(measured["joint_positions"], base)
        velocity = self.vector(measured["joint_velocities"], base_velocity)
        if self.tracking_requested:
            if self.core.control_state == "HOLD":
                self.core.resume_tracking()
            self.targets = self.requested_targets
        received = self.feedback_provider(measured) if self.feedback_provider else None
        state_timestamp = min(received.values()) if received is not None else measured['timestamp_s']
        result = self.core.step(q, self.targets, measured_velocity=velocity,
                                state_timestamp=state_timestamp,
                                control_timestamp=control_timestamp,
                                feedback_received=received, feedback_policy="strict",
                                target_twists=self.target_twists,
                                target_accelerations=self.target_accelerations)
        if not result.executable or result.diagnostics.fault:
            raise RuntimeError(f"Whole-body IK stopped: {result.diagnostics.fault or result.diagnostics.status}"
                               + describe_conflicts(result.diagnostics.fault_details))
        self.last_result = result
        self.last_source = dict(timestamp_s=measured['timestamp_s'],
                                joint_positions=dict(measured['joint_positions']),
                                feedback_received=dict(received) if received is not None else None,
                                odometry=dict(odometry))
        joints = {n: float(result.positions[i]) for n, i in self.indices.items()}
        base_command = np.zeros(3) if result.base is None else np.asarray(result.base.velocity_body, dtype=float)
        record = getattr(self.base_estimate, "record_command", None)
        if record is not None and result.base is not None:
            record(control_timestamp, np.asarray(result.base.velocity_world, dtype=float))
        return joints, base_command.tolist(), result.diagnostics
