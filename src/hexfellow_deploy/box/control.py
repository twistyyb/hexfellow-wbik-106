"""Runs a box move: whole-body IK with a moving lift, and a squeeze held by force.

The squeeze force is estimated from how far the arm joints are pushed off their references (the servos act as
springs of known stiffness), so nothing here needs a force sensor or simulator truth. Squeezing bends the arms, which
would turn the hands off the box's faces and let it swing: the encoders show that bend, and the targets lean against it.
"""
import math

import numpy as np
import pinocchio as pin

from ..control.whole_body_ik import WholeBodyPinkIK
from ..robot.joints import JOINTS, LEFT, LIFT, RIGHT, SIDES
from ..trajectory.trajectory import FunctionTrajectory
from .plan import OPEN_GAP_M, TOE_IN, BoxMove, rest_pose
from .sensing import WorkspaceEstimate

SQUEEZE_N = 40.0
CLOSE_SPEED_M_S = 0.04
CLOSE_GAIN_M_S_N = 0.002
FORCE_FILTER_S = 0.15
FLATTEN_GAIN_S_INV = 2.0
MAX_LEAN_M, MAX_LEAN_RAD = 0.06, 0.35
MAX_PRESS_M = 0.03              # hand measured this far past the box's face: nothing is there
FLAT_RAD = math.radians(1.0)    # the hands lie on the box's faces within this before it is raised
HOLD_FRACTION = 0.4             # carrying below this share of the squeeze: the box is slipping or gone
SETTLE_S = 0.5
LOOK_FRAMES = 5
ARM_POSTURE_COST = 5.0
PLACED_WITHIN_M = 0.03


class LiftingWholeBodyIK(WholeBodyPinkIK):
    """The whole-body IK with the lift free, pulled to a height and arm posture reference each step.

    Low down, joints 3 and 5 of each arm are nearly parallel and can spin against each other without moving the
    hand, which swings the elbow up into the tabletop; the profile's own posture pull is too weak to stop that.
    """

    def __init__(self, kinematics, config_path):
        super().__init__(kinematics, config_path, locked_joints=())
        from pink.tasks import PostureTask
        self.lift_task = PostureTask(cost=np.r_[5000.0, np.zeros(14)], gain=0.2)
        self.arm_task = PostureTask(cost=np.r_[0.0, np.full(14, ARM_POSTURE_COST)], gain=0.05)
        self.core.tasks += [self.lift_task, self.arm_task]

    def set_posture_reference(self, height):
        q = self.core.configuration.q.copy()
        q[self.indices[LIFT]] = height
        for side, names in (("left", LEFT), ("right", RIGHT)):
            for name, angle in zip(names, rest_pose(side, height)):
                q[self.indices[name]] = angle
        self.lift_task.set_target(q)
        self.arm_task.set_target(q)

    def hand_force(self, side, measured, reference, kp):
        """Force the hand applies to what it touches (N, odometry axes), from joint deflection."""
        names = LEFT if side == "left" else RIGHT
        model = self.core.model
        q = self.vector(measured, self.base_estimate_pose())
        J = self.pin.computeFrameJacobian(model, self.data, q, self.frame_ids[side],
                                          self.pin.LOCAL_WORLD_ALIGNED)
        columns = [model.joints[model.getJointId(n)].idx_v for n in names]
        torque = np.array([k * (reference[n] - measured[n]) for n, k in zip(names, kp)])
        return np.linalg.lstsq(J[:, columns].T, torque, rcond=1e-2)[0][:3]


class Stopped(RuntimeError):
    pass


class BoxController:
    """Call tick() once per control period until ``done``; ``stage`` says what it is doing."""

    def __init__(self, adapter, plant, dt, camera, config_path, description, log=print):
        self.adapter, self.plant, self.dt, self.camera = adapter, plant, dt, camera
        self.config_path, self.description, self.log = config_path, description, log
        self.stage, self.stage_start, self.step_index = "look", 0.0, 0
        self.phase = self.trajectory = self.move = self.command = self.placed = None
        self.gap, self.force, self.zero = OPEN_GAP_M, dict.fromkeys(SIDES, 0.0), dict.fromkeys(SIDES, 0.0)
        self.lean = {s: np.zeros(6) for s in SIDES}      # extra target offset: odometry position, hand-frame rotation
        self.pressed, self.turned = dict.fromkeys(SIDES, 0.0), dict.fromkeys(SIDES, 0.0)   # measured against the plan
        self.firm_since = None
        self.done, self.failure = False, None
        self.estimate, self.frames = WorkspaceEstimate(config_path), 0
        measured = self._packet()
        odometry = plant.read_odometry()
        self.hands = self._hand_poses(measured, odometry)
        self.base, self.lift = np.array(odometry["odom"], dtype=float), measured["joint_positions"][LIFT]
        self.hands_home = BoxMove.relative(self.hands, self.base, self.lift)
        adapter.track(self.hands)
        adapter.initialize_reference(measured, odometry)

    # ------------------------------------------------------------------ robot I/O
    @property
    def time(self):
        return float(self.plant.data.time)

    def _packet(self):
        measured = self.plant.read()
        return dict(timestamp_s=measured["timestamp_s"],
                    joint_positions={n: float(measured["joint_positions"][n]) for n in JOINTS},
                    joint_velocities={n: float(measured["joint_velocities"][n]) for n in JOINTS},
                    gripper_state=dict(left="closed", right="closed"))

    def _hand_poses(self, measured, odometry):
        poses = self.adapter.poses(measured["joint_positions"], odometry["odom"])
        poses = {s: poses[s] * self.adapter.policy_T_umi[s].inverse() for s in SIDES}
        return {s: (p.translation.copy(), p.rotation.copy()) for s, p in poses.items()}

    # ------------------------------------------------------------------ stages
    def _enter(self, stage, phase=None):
        self.stage, self.stage_start, self.phase = stage, self.time, phase
        self.trajectory = phase and FunctionTrajectory(lambda t: phase.hands(t, self.gap),
                                                       phase.duration if math.isfinite(phase.duration) else 1.0)
        self.log(f"[{self.time:6.2f} s] {stage}")

    def _look(self):
        self.estimate.add(self.camera.sense(self.plant.data.qpos), self.plant.read_odometry()["odom"])
        self.frames += 1
        return self.frames >= LOOK_FRAMES

    def _advance(self, elapsed):
        """Move to the next stage when this one has finished."""
        if self.stage == "look" and elapsed >= SETTLE_S and self._look():
            table, box = self.estimate.table.estimate(), self.estimate.box()
            if table is None or box is None:
                raise Stopped(f"The camera doesn't see {'the table' if table is None else 'the box'}")
            self.move = BoxMove(table, box, self.description)
            self.log(f"Box seen at {np.round(box[:3], 3).tolist()} m, {math.degrees(box[3]):.1f} deg: "
                     f"moving it from the {self.move.source} to the {self.move.target}")
            self._enter("approach", self.move.approach(self.base, self.lift, self.hands))
        elif self.stage == "approach" and elapsed >= self.phase.duration + SETTLE_S:
            self.zero = dict(self.force)
            self._enter("squeeze", self.move.squeeze())
        elif self.stage == "squeeze":
            self._close(CLOSE_SPEED_M_S)
            firm = self.squeeze_n() >= 0.9 * SQUEEZE_N and max(self.turned.values()) < FLAT_RAD
            self.firm_since = (self.firm_since or self.time) if firm else None
            if firm and self.time - self.firm_since >= SETTLE_S:
                self._enter("carry", self.move.carry())
                self.log(f"Squeezing at {self.squeeze_n():.0f} N; carrying for {self.phase.duration:.0f} s, planned "
                         f"clearance {1000 * self.move.planned_clearance_m:.0f} mm")
            elif max(self.pressed.values()) > MAX_PRESS_M:
                raise Stopped(f"The hands closed past the box faces at {self.squeeze_n():.0f} N: no box between them")
        elif self.stage == "carry":
            self._close(CLOSE_SPEED_M_S / 4)
            if self.squeeze_n() < HOLD_FRACTION * SQUEEZE_N:
                raise Stopped(f"The squeeze fell to {self.squeeze_n():.0f} N while carrying: the box slipped")
            if elapsed >= self.phase.duration + SETTLE_S:
                self.closed_gap, self.closed_lean = self.gap, dict(self.lean)
                self._enter("release", self.move.release())
        elif self.stage == "release":
            s = min(elapsed / self.phase.duration, 1.0)
            s = s ** 3 * (s * (6 * s - 15) + 10)
            self.gap = self.closed_gap + s * (OPEN_GAP_M - self.closed_gap)
            self.lean = {side: (1 - s) * self.closed_lean[side] for side in SIDES}
            if elapsed >= self.phase.duration:
                self._enter("retreat", self.move.retreat(self.hands_home))
        elif self.stage == "retreat" and elapsed >= self.phase.duration + SETTLE_S:
            self.estimate, self.frames = WorkspaceEstimate(self.config_path), 0
            self._enter("check", self.phase)
            self.stage_start = -math.inf
        elif self.stage == "check" and self._look():
            box = self.estimate.box()
            if box is None:
                raise Stopped("The camera doesn't see the box where it was put down")
            goal = self.move.odometry(self.move.goal[[0, 1, 3]])
            error = np.r_[box[:2] - goal[:2], box[2] - self.move.goal[2]]
            self.placed = dict(error_m=error.tolist(), yaw_error_rad=float(box[3] - goal[2]))
            distance = f"{1000 * np.linalg.norm(error):.0f} mm from its goal on the {self.move.target}"
            if np.linalg.norm(error) > PLACED_WITHIN_M:
                raise Stopped(f"The camera sees the box {distance}")
            self.log(f"Camera check: the box is {distance}")
            self.stage, self.done = "done", True

    def squeeze_n(self):
        return min(self.force[s] - self.zero[s] for s in SIDES)

    def _close(self, speed):
        force = np.mean([self.force[s] - self.zero[s] for s in SIDES])
        self.gap -= self.dt * float(np.clip(CLOSE_GAIN_M_S_N * (SQUEEZE_N - force), -speed, speed))

    def _flatten(self, measured, odometry):
        """Lean each target against the hand's measured offset from its plan, except along the squeeze."""
        for side, (position, rotation) in self._hand_poses(measured, odometry).items():
            planned_position, planned_rotation = self.hands[side]
            normal = planned_rotation @ TOE_IN[:, 0]
            slip = planned_position - position
            error = np.r_[slip - normal * (normal @ slip), pin.log3(rotation.T @ planned_rotation)]
            self.pressed[side] = -self.gap - float(normal @ slip)
            self.turned[side] = float(np.linalg.norm(error[3:]))
            limit = np.r_[[MAX_LEAN_M] * 3, [MAX_LEAN_RAD] * 3]
            self.lean[side] = np.clip(self.lean[side] + self.dt * FLATTEN_GAIN_S_INV * error, -limit, limit)

    def _targets(self):
        return {s: (p + self.lean[s][:3], R @ pin.exp3(self.lean[s][3:])) for s, (p, R) in self.hands.items()}

    # ------------------------------------------------------------------ control period
    def tick(self):
        measured, odometry = self._packet(), self.plant.read_odometry()
        try:
            if not self.done and self.failure is None:
                self._advance(self.time - self.stage_start)
        except (Stopped, ValueError) as error:
            self.failure = str(error)
            self.log(f"STOPPED in {self.stage}: {error}")
        if self.failure is not None:
            self._hold()
            return
        twists = accelerations = None
        if self.phase is not None:
            elapsed = min(self.time - self.stage_start, self.phase.duration)
            samples = self.trajectory.sample(elapsed)
            self.hands = {s: samples[s].pose for s in SIDES}
            twists = {s: samples[s].body_twist() for s in SIDES}
            accelerations = {s: samples[s].body_acceleration() for s in SIDES}
            self.base, self.lift = self.phase.base(elapsed), float(self.phase.lift(elapsed))
            if self.stage in ("squeeze", "carry"):
                self._flatten(measured, odometry)
        self.adapter.track(self._targets(), body_twists=twists, body_accelerations=accelerations,
                           sample_timestamp_s=measured["timestamp_s"] if twists else None)
        self.adapter.set_base_reference(self.base, position_cost=1000.0, yaw_cost=500.0)
        self.adapter.set_posture_reference(self.lift)
        try:
            joints, base_velocity, diagnostics = self.adapter.step(measured, odometry)
            if diagnostics.stop_reason:
                raise RuntimeError(f"braked without a fault: {diagnostics.stop_reason}")
        except RuntimeError as error:
            self.failure = f"IK fault: {error}"
            self.log(f"STOPPED in {self.stage}: {self.failure}")
            self._hold()
            return
        mit = self.adapter.last_result.mit
        kp = mit.select(self.plant.arm_names).kp
        for i, side in enumerate(SIDES):
            force = self.adapter.hand_force(side, measured["joint_positions"], joints, kp[7 * i:7 * i + 7])
            inward = self.hands[side][1] @ TOE_IN[:, 0]
            self.force[side] += self.dt / FORCE_FILTER_S * (float(force @ inward) - self.force[side])
        # The QP's own lift output restarts from the measured height each step and lags; the lift servo gets the plan.
        joints[LIFT] = self.lift
        self.command = dict(joint_positions=joints, base_velocity_body=list(base_velocity),
                            gripper_open=dict.fromkeys(SIDES, 0)), mit
        self._submit()

    def _hold(self):
        """Keep the last arm and lift reference and stop the base."""
        if self.command is not None:
            self.command = dict(self.command[0], base_velocity_body=[0.0, 0.0, 0.0]), self.command[1]
            self._submit()

    def _submit(self):
        self.step_index += 1
        self.plant.submit(self.step_index, *self.command)
        self.plant.advance(self.dt)
