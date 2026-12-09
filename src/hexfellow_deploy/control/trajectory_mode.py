"""Play a trajectory YAML through the whole-body IK in the deployment runtime (simulation or robot).

The trajectory starts from the IK's own hand reference and the odometry base pose at the moment it
starts, so it is written in the odometry frame, as in scripts/run_trajectory.py. Time is the control
clock, so a slow or uneven control loop still follows the trajectory's schedule. After the end the
hands hold the last pose.
"""
from pathlib import Path

import numpy as np
import yaml


class TrajectoryRun:
    def __init__(self, ik, source, table=None):
        from hexfellow_deploy.trajectory import FollowOptions
        self.ik, self.table = ik, table
        self.document = source if isinstance(source, dict) else yaml.safe_load(Path(source).read_text())
        self.options = FollowOptions.from_dict(self.document.get('options'))
        if self.options.arm_speed_cap_rad_s is not None:
            raise ValueError('arm_speed_cap_rad_s shapes the controller at build time; the runtime uses the '
                             "deployment's arm limits, so remove it from the trajectory options")
        self.name = self.document.get('name') or (Path(source).stem if not isinstance(source, dict) else 'trajectory')
        self.trajectory = self.follower = self.reference = None
        self.started_s = None
        self.finished = False
        self.hold_pose = None

    def start(self, now_s):
        from hexfellow_deploy.trajectory import trajectory_from_spec
        from hexfellow_deploy.trajectory.follow import TrajectoryFollower
        ik, options = self.ik, self.options
        start = {s: (p.translation.copy(), p.rotation.copy()) for s, p in ik.reference_pad_poses().items()}
        base = ik.base_estimate_pose()
        self.trajectory = trajectory_from_spec(self.document, start, self.table, base_xy_yaw=base)
        keepout = ik.core._base_keepout
        if options.base_reference and callable(getattr(self.trajectory, 'stroke_frame', None)):
            from hexfellow_deploy.wiping.base_reference import BaseReferenceSettings, base_reference
            self.reference = base_reference(self.trajectory, base, keepout,
                                            BaseReferenceSettings(**self.document.get('base_reference', {})))
        elif options.base_reference and self.document.get('base'):
            from hexfellow_deploy.trajectory.base_reference import path_reference
            self.reference = path_reference(self.document['base'], base)
        elif options.base_reference:
            from hexfellow_deploy.trajectory.base_reference import auto_base_reference
            self.reference = auto_base_reference(self.trajectory, base, window_s=options.base_reference_window_s,
                                                 lead_s=options.base_reference_lead_s, keepout=keepout,
                                                 sideways_only=options.base_reference_sideways_only,
                                                 sideways_from_s=options.base_reference_sideways_from_s)
        ik.set_base_reference(None)   # drop the carry startup's hold; the trajectory sets its own below
        ik.set_base_damping(options.base_damping_linear, options.base_damping_yaw)
        ik.set_free_pad_roll('right', options.free_pad_roll, options.pad_roll_cost)
        ik.set_arm_posture_scale(options.arm_posture_scale)
        if options.right_arm_rest_rad is not None:
            ik.set_arm_rest_pose('right', options.right_arm_rest_rad)
        if options.delay_compensation:
            from hexfellow_deploy.control.base_estimate import PredictedBaseEstimate
            ik.base_estimate = PredictedBaseEstimate(options.assumed_odometry_delay_s)
        if self.document.get('table_tracking'):
            from hexfellow_deploy.control.table_tracking import TableAnchoredBaseEstimate
            ik.base_estimate = TableAnchoredBaseEstimate(ik.base_estimate, **self.document['table_tracking'])
        self.follower = TrajectoryFollower(self.trajectory, options, (np.zeros(3), np.eye(3)))
        self.started_s = now_s

    def step(self, now_s):
        """Send this tick's hand targets and base reference to the IK. Returns elapsed trajectory time."""
        if self.started_s is None:
            self.start(now_s)
        t = min(now_s - self.started_s, self.trajectory.duration)
        poses, twists, accelerations = self.follower.targets(t, self.ik)
        if t >= self.trajectory.duration:
            self.finished = True
            self.ik.track(poses)
            if self.reference is not None:
                # Hold where the base stands: chasing the plan's last pose through a small leftover error made the
                # base command a steady turn that never closed (wheel dead band), and it crept round on its own.
                if self.hold_pose is None:
                    self.hold_pose = self.ik.base_estimate_pose()
                self.ik.set_base_reference(self.hold_pose, position_cost=self.options.base_reference_cost,
                                           yaw_cost=self.options.base_reference_yaw_cost)
                return t
        elif twists is None:
            self.ik.track(poses)
        else:
            self.ik.track(poses, body_twists=twists, body_accelerations=accelerations, sample_timestamp_s=now_s)
        if self.reference is not None:
            self.ik.set_base_reference(self.reference(t), position_cost=self.options.base_reference_cost,
                                       yaw_cost=self.options.base_reference_yaw_cost)
        return t

    def report(self):
        return dict(name=self.name, duration_s=None if self.trajectory is None else self.trajectory.duration,
                    base_reference=self.reference is not None, finished=self.finished,
                    table_tracking=getattr(self.ik.base_estimate, 'status', lambda: None)())
